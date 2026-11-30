"""Write report/numbers.typ: every number quoted in the report and one-pager, read from results/.

Run after experiments/make_figures.py:   .venv\\Scripts\\python report\\make_numbers.py
Nothing in the report text is typed by hand; it imports these variables.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def f(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def typ(v) -> str:
    """Python value -> Typst literal (strings, dicts, lists)."""
    if isinstance(v, dict):
        return "(" + ", ".join(f"{k.replace('_', '-')}: {typ(x)}" for k, x in v.items()) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(typ(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> None:
    S = json.loads((RES / "summary.json").read_text())
    D = json.loads((RES / "data_stats.json").read_text())
    runs = {p.stem: json.loads(p.read_text()) for p in (RES / "runs").glob("*.json")}
    out: dict[str, object] = {}

    # --- data ---
    for key, name in (("sh", "shakespeare"), ("ts", "tinystories")):
        d = D[name]
        out[f"{key}-vocab"] = str(d["vocab_size"])
        out[f"{key}-train-tok"] = f"{d['train_tokens']:,}"
        out[f"{key}-val-tok"] = f"{d['val_tokens']:,}"
        out[f"{key}-bpt"] = f(d["val_bytes_per_token"], 2)
    out["sh-eval-bpt"] = f(S["shakespeare_eval_bytes_per_token"], 3)
    out["ts-eval-bpt"] = f(S["tinystories_eval_bytes_per_token"], 3)
    out["unigram-h"] = f(S["shakespeare_unigram_entropy"], 2)

    # --- ablations ---
    abl = {}
    for row in csv.DictReader(open(RES / "ablations.csv")):
        v = row["variant"]
        abl[v] = {"n": row["n_seeds"], "mean": f(float(row["best_val_mean"])), "sd": f(float(row["best_val_sd"])),
                  "min": f(float(row["best_val_min"])), "max": f(float(row["best_val_max"])),
                  "bpb": f(float(row["bpb_mean"])), "params": f"{int(row['params_total']):,}",
                  "seeds": ", ".join(f(x) for x in S[f"ablation_{v}"]["seeds"])}
    out["abl"] = abl
    m = {v: S[f"ablation_{v}"]["best_val_mean"] for v in abl}
    out["gap-learned"] = f(m["learned"] - m["rope"], 2)
    out["gap-nopos"] = f(m["nopos"] - m["rope"], 2)
    out["gap-nopos-learned"] = f(m["nopos"] - m["learned"], 2)
    heads = [m[v] for v in ("heads1", "heads2", "rope", "heads8") if v in m]
    out["heads-range"] = f(max(heads) - min(heads), 3)

    # --- LN sweep ---
    sweep = []
    for row in csv.DictReader(open(RES / "ln_sweep.csv")):
        sweep.append({"ln": row["ln"], "lr": f"{float(row['lr']):g}", "wu": row["warmup"], "n": row["n_seeds"],
                      "mean": f(float(row["best_val_mean"])),
                      "sd": "–" if row["best_val_sd"] == "nan" else f(float(row["best_val_sd"])),
                      "stalled": row["n_stalled"], "plateau": ", ".join(row["plateau_steps"].split()), "vals": ", ".join(row["best_vals"].split())})
    out["sweep"] = sweep
    post = [r for r in sweep if r["ln"] == "post"]
    out["post-stalled-total"] = str(sum(int(r["stalled"]) for r in post))
    out["post-runs-total"] = str(sum(int(r["n"]) for r in post))
    out["pre-stalled-total"] = str(sum(int(r["stalled"]) for r in sweep if r["ln"] == "pre"))
    out["pre-runs-total"] = str(sum(int(r["n"]) for r in sweep if r["ln"] == "pre"))

    # Gradient norms around the plateau of the seed-2 post-LN run vs the seed-2 pre-LN run.
    # grad_norm_mean[i] is the mean pre-clip norm over the interval ending at step[i].
    ps, rs2 = runs["abl_postln_s2"], runs["abl_rope_s2"]
    i_flat = ps["step"].index(100)  # interval 50-100: on the plateau
    out["gn-stall"] = f(ps["grad_norm_mean"][i_flat], 2)
    out["gn-pre-same"] = f(rs2["grad_norm_mean"][i_flat], 2)
    out["gn-escape"] = f(ps["grad_norm_mean"][i_flat + 1], 2)
    out["gn-escape-max"] = f(ps["grad_norm_max"][i_flat + 1], 2)
    out["s2-plateau-loss"] = f(ps["val_loss"][i_flat], 2)
    cells = {(r["ln"], r["lr"], r["wu"]): r for r in sweep}
    out["post-wu300-mean"] = cells[("post", "0.003", "300")]["mean"]
    out["pre-wu300-mean"] = cells[("pre", "0.003", "300")]["mean"]
    out["post-wu50-stalled"] = cells[("post", "0.003", "50")]["stalled"]
    out["post-wu50-plateaus"] = cells[("post", "0.003", "50")]["plateau"]
    # Plateau of the stalled original post-LN run.
    r0 = runs["abl_postln_s0"]
    plateau = [v for s, v in zip(r0["step"], r0["val_loss"]) if 50 <= s <= 250]
    out["stall-plateau"] = f(float(np.mean(plateau)), 2)
    out["stall-final"] = f(r0["best_val_loss"], 2)

    # --- scaling ---
    sc = list(csv.DictReader(open(RES / "scaling.csv")))
    out["scale-rows"] = [{"name": r["name"].replace("scale_", ""), "d": r["d_model"], "L": r["n_layer"], "H": r["n_head"],
                     "n": f"{int(r['params_non_embedding']):,}", "total": f"{int(r['params_total']):,}",
                     "loss": f(float(r["final_val_loss"])), "bpb": f(float(r["bpb"])),
                     "min": f"{float(r['wall_s']) / 60:.0f}"} for r in sc]
    # Closed-form non-embedding parameter count for pre-LN blocks: L(12d^2 + 13d) + 2d (final LN).
    formula = [int(r["n_layer"]) * (12 * int(r["d_model"]) ** 2 + 13 * int(r["d_model"])) + 2 * int(r["d_model"])
               for r in sc]
    out["param-formula-ok"] = "yes" if formula == [int(r["params_non_embedding"]) for r in sc] else "NO"
    fit = S["scaling_fit"]
    out["alpha-fit"] = f(fit["alpha"], 3)
    out["alpha-se"] = f(fit["alpha_se"], 3)
    out["alpha-r2"] = f(fit["r2_loglog"], 4)
    n = np.array([float(r["params_non_embedding"]) for r in sc])
    y = np.log([float(r["final_val_loss"]) for r in sc])
    local = -np.diff(y) / np.diff(np.log(n))  # slope between consecutive sizes
    out["local-slopes"] = ", ".join(f(s, 3) for s in local)
    loo = []
    for i in range(len(n)):
        k = np.arange(len(n)) != i
        loo.append(-np.polyfit(np.log(n[k]), y[k], 1)[0])
    out["alpha-loo-min"] = f(min(loo), 3)
    out["alpha-loo-max"] = f(max(loo), 3)
    out["scale-loss-first"] = f(float(sc[0]["final_val_loss"]))
    out["scale-loss-last"] = f(float(sc[-1]["final_val_loss"]))
    xl = runs["scale_xl"]
    out["xl-train-gap"] = f(xl["final_val_loss"] - xl["train_loss"][-1], 3)

    # --- KV cache ---
    kv = json.loads((RES / "kvcache.json").read_text())["rows"]
    out["kv"] = [{"model": r["model"], "params": f"{r['params_total'] / 1e6:.2f}M", "n": str(r["new_tokens"]),
                  "cache": f"{r['tok_per_s_cache']:.0f}", "nocache": f"{r['tok_per_s_no_cache']:.1f}",
                  "speedup": f"{r['speedup']:.1f}", "same": "yes" if r["identical_output"] else "NO"} for r in kv]
    big = [r for r in kv if r["new_tokens"] == max(x["new_tokens"] for x in kv)]
    out["kv-speedup-max"] = f"{max(r['speedup'] for r in big):.1f}"
    out["kv-speedup-min-long"] = f"{min(r['speedup'] for r in big):.1f}"
    out["kv-all-identical"] = "yes" if all(r["identical_output"] for r in kv) else "no"

    # --- baseline curve, compute, tests ---
    rb = runs["abl_rope_s0"]
    out["base-final-train"] = f(rb["train_loss"][-1])
    out["base-final-val"] = f(rb["final_val_loss"])
    out["total-cpu-h"] = f"{sum(r['wall_s'] for r in runs.values()) / 3600:.1f}"
    out["n-runs"] = str(len(runs))
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                               capture_output=True, text=True).stdout
    out["n-tests"] = str(sum(1 for line in collected.splitlines() if "::" in line))

    lines = ["// Generated by report/make_numbers.py from results/. Do not edit by hand."]
    lines += [f"#let {k} = {typ(v)}" for k, v in out.items()]
    (ROOT / "report" / "numbers.typ").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

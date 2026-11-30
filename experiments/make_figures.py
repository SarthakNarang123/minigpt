"""Build every figure and summary table in results/ from results/runs/*.json and results/kvcache.json."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from minigpt.data import eval_bytes_per_token, load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
BLUE, ORANGE, GRAY = "#1f5fa8", "#d9822b", "#888888"
ABL_ORDER = ["rope", "learned", "nopos", "postln", "heads1", "heads2", "heads8"]
ABL_LABELS = {"rope": "baseline\n(RoPE, pre-LN,\n4 heads)", "learned": "learned\npositions",
              "nopos": "no positional\nencoding", "postln": "post-LN", "heads1": "1 head",
              "heads2": "2 heads", "heads8": "8 heads"}


def load_runs() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted((RES / "runs").glob("*.json"))}


def loss_curves(runs: dict, summary: dict) -> None:
    pairs = [("abl_rope_s0", "TinyShakespeare, baseline model"), ("scale_xl", "TinyStories, largest sweep model")]
    pairs = [(k, t) for k, t in pairs if k in runs]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 3.6), squeeze=False)
    for ax, (k, title) in zip(axes[0], pairs):
        r = runs[k]
        tokens = np.array(r["step"]) * r["train"]["batch_size"] * r["model"]["block_size"] / 1e6
        ax.plot(tokens[1:], r["train_loss"][1:], color=GRAY, label="train (mean over eval interval)")
        ax.plot(tokens, r["val_loss"], color=BLUE, label="validation")
        ax.set(title=title, xlabel="training tokens (millions)", ylabel="cross-entropy (nats/token)")
        ax.legend()
        summary[f"curve_{k}"] = {"best_val": r["best_val_loss"], "final_val": r["final_val_loss"],
                                 "final_train": r["train_loss"][-1]}
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.png")
    plt.close(fig)


def scaling(runs: dict, summary: dict) -> None:
    rs = sorted([r for k, r in runs.items() if k.startswith("scale_")], key=lambda r: r["params_non_embedding"])
    if len(rs) < 3:
        return
    n = np.array([r["params_non_embedding"] for r in rs], dtype=float)
    y = np.log([r["final_val_loss"] for r in rs])
    # Pure power law L = a * N^(-alpha), fitted as a straight line in log-log space.
    # No irreducible-loss term: 3 free parameters on 5 points would be overfit.
    X = np.vstack([np.ones_like(n), np.log(n)]).T
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ coef
    cov = resid @ resid / (len(n) - 2) * np.linalg.inv(X.T @ X)
    alpha, alpha_se = -coef[1], float(np.sqrt(cov[1, 1]))
    r2 = 1 - resid @ resid / np.sum((y - y.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.loglog(n, np.exp(y), "o", color=BLUE, label="measured (final val loss)")
    grid = np.geomspace(n.min() / 1.5, n.max() * 1.5, 50)
    ax.loglog(grid, np.exp(coef[0]) * grid ** (-alpha), "--", color=ORANGE,
              label=f"fit $L \\propto N^{{-{alpha:.3f}}}$ (s.e. {alpha_se:.3f}, {len(n)} pts)")
    for r, xx, yy in zip(rs, n, np.exp(y)):
        ax.annotate(r["name"].replace("scale_", ""), (xx, yy), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set(xlabel="non-embedding parameters N", ylabel="validation loss (nats/token)",
           title="TinyStories, fixed 3.1M-token budget")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "scaling.png")
    plt.close(fig)
    bpt_ts = bytes_per_token("tinystories")
    summary["tinystories_eval_bytes_per_token"] = bpt_ts
    with open(RES / "scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "d_model", "n_layer", "n_head", "params_non_embedding", "params_total",
                    "final_val_loss", "bpb", "wall_s"])
        for r in rs:
            m = r["model"]
            w.writerow([r["name"], m["d_model"], m["n_layer"], m["n_head"], r["params_non_embedding"],
                        r["params_total"], round(r["final_val_loss"], 4), round(bpb(r["final_val_loss"], bpt_ts), 4), round(r["wall_s"])])
    summary["scaling_fit"] = {"alpha": float(alpha), "alpha_se": alpha_se, "log_a": float(coef[0]),
                              "r2_loglog": float(r2), "n_points": len(n),
                              "caveat": "few points, fixed token budget (not compute-optimal), no irreducible term"}


def bytes_per_token(dataset: str, batch_size: int = 16, block_size: int = 128, n_batches: int = 20) -> float:
    """Exact bytes per scored token in the fixed validation batches (see data.eval_bytes_per_token)."""
    d = load_dataset(dataset)
    return eval_bytes_per_token(d.val, d.tokenizer, batch_size, block_size, n_batches)


def bpb(loss_nats, bpt: float):
    """Convert nats per token to bits per byte: divide by ln 2 (nats -> bits) and by bytes per token."""
    return loss_nats / np.log(2) / bpt


def unigram_entropy(dataset: str) -> float:
    """Entropy (nats) of the training-set token frequencies: the loss of the best context-free model."""
    d = load_dataset(dataset)
    p = np.bincount(d.train, minlength=d.tokenizer.vocab_size) / len(d.train)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def ablations(runs: dict, summary: dict) -> None:
    groups = defaultdict(list)
    for k, r in runs.items():
        if k.startswith("abl_"):
            groups[k[4:].rsplit("_s", 1)[0]].append(r)
    order = [v for v in ABL_ORDER if v in groups]
    if not order:
        return
    bpt = bytes_per_token("shakespeare")
    summary["shakespeare_eval_bytes_per_token"] = bpt
    best = {v: [r["best_val_loss"] for r in groups[v]] for v in order}
    mean = {v: float(np.mean(best[v])) for v in order}
    # Sample standard deviation across seeds (ddof=1); undefined for a single seed.
    std = {v: float(np.std(best[v], ddof=1)) if len(best[v]) > 1 else float("nan") for v in order}
    lo = min(min(b) for b in best.values())
    hi = max(max(b) for b in best.values())

    fig, ax = plt.subplots(figsize=(8, 3.9))
    x = np.arange(len(order))
    ax.bar(x, [mean[v] for v in order], yerr=[std[v] if len(best[v]) > 1 else 0 for v in order],
           capsize=4, color=[ORANGE if v == "rope" else BLUE for v in order], alpha=0.85,
           error_kw={"elinewidth": 1, "ecolor": "black"})
    for i, v in enumerate(order):
        ax.plot([i + 0.18] * len(best[v]), best[v], "k.", ms=6)
    ax.set_ylim(lo - 0.08, hi + 0.06)
    ax.set_xticks(x, [ABL_LABELS[v] + f"\n(n={len(best[v])})" for v in order], fontsize=8)
    ax.set_ylabel("best validation loss (nats/token)")
    ax.set_title("TinyShakespeare ablations (bar: mean, error bar: 1 s.d. over seeds, dots: seeds)", fontsize=9.5)
    sec = ax.secondary_yaxis("right", functions=(lambda y: bpb(y, bpt), lambda b: b * np.log(2) * bpt))
    sec.set_ylabel("bits per byte")
    fig.tight_layout()
    fig.savefig(FIG / "ablations.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for v in order:
        r = next((r for r in groups[v] if r["train"]["seed"] == 0), groups[v][0])
        ax.plot(r["step"], r["val_loss"], label=ABL_LABELS[v].replace("\n", " "), lw=2.2 if v == "rope" else 1.1)
    ax.set(xlabel="step", ylabel="validation loss", title="Ablation validation curves (seed 0)",
           ylim=(lo - 0.1, lo + 1.3))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "ablation_curves.png")
    plt.close(fig)

    with open(RES / "ablations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "n_seeds", "best_val_mean", "best_val_sd", "best_val_min", "best_val_max",
                    "bpb_mean", "final_val_mean", "params_total"])
        for v in order:
            w.writerow([v, len(best[v]), round(mean[v], 4), round(std[v], 4), round(min(best[v]), 4),
                        round(max(best[v]), 4), round(bpb(mean[v], bpt), 4),
                        round(float(np.mean([r["final_val_loss"] for r in groups[v]])), 4),
                        groups[v][0]["params_total"]])
            summary[f"ablation_{v}"] = {"best_val_mean": mean[v], "best_val_sd": std[v], "seeds": best[v],
                                        "bpb_mean": bpb(mean[v], bpt)}


SWEEP_CELLS = [(3e-3, 50), (3e-3, 300), (1e-3, 50), (1e-3, 300)]


def sweep_runs(runs: dict, ln: str, lr: float, wu: int) -> list:
    """Runs for one LN-placement x (lr, warmup) cell; the (3e-3, 50) cell reuses the ablation runs."""
    if (lr, wu) == (3e-3, 50):
        prefix = "abl_rope_s" if ln == "pre" else "abl_postln_s"
    else:
        prefix = f"lnsweep_{ln}_" + f"lr{lr:.0e}_wu{wu}".replace("-0", "-") + "_s"
    return [r for k, r in sorted(runs.items()) if k.startswith(prefix)]


UNIGRAM_H = None  # set in __main__: unigram entropy of the Shakespeare training tokens (nats)


def plateau_steps(r: dict, tol: float = 0.15, flat: float = 0.03) -> int:
    """Number of training steps a run spent stuck on the unigram-entropy plateau.

    An evaluation interval counts as "on the plateau" if the validation loss at both of its ends
    is within `tol` nats of the unigram entropy and changed by less than `flat` nats over the
    interval. Such a model predicts token frequencies but is not yet using context.
    A first version of this rule ("loss above 5.0 at step 200") wrongly flagged runs with a long
    warmup that were still falling steeply, so the rule now requires the loss to be flat.
    """
    st, v = r["step"], r["val_loss"]
    n = 0
    for i in range(1, len(v)):
        on = abs(v[i] - UNIGRAM_H) < tol and abs(v[i - 1] - UNIGRAM_H) < tol and abs(v[i] - v[i - 1]) < flat
        n += (st[i] - st[i - 1]) if on else 0
    return n


def stalled(r: dict) -> bool:
    """A run stalled if it sat on the unigram plateau for at least one evaluation interval."""
    return plateau_steps(r) > 0


def ln_sweep(runs: dict, summary: dict) -> None:
    rows = []
    for lr, wu in SWEEP_CELLS:
        for ln in ("pre", "post"):
            rs = sweep_runs(runs, ln, lr, wu)
            if not rs:
                continue
            b = [r["best_val_loss"] for r in rs]
            rows.append({"ln": ln, "lr": lr, "warmup": wu, "n": len(rs), "best_vals": b,
                         "mean": float(np.mean(b)), "sd": float(np.std(b, ddof=1)) if len(b) > 1 else float("nan"),
                         "n_stalled": sum(stalled(r) for r in rs),
                         "plateau_steps": [plateau_steps(r) for r in rs]})
    if not rows:
        return
    summary["ln_sweep"] = rows
    with open(RES / "ln_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ln", "lr", "warmup", "n_seeds", "best_val_mean", "best_val_sd", "n_stalled", "plateau_steps", "best_vals"])
        for r in rows:
            w.writerow([r["ln"], r["lr"], r["warmup"], r["n"], round(r["mean"], 4), round(r["sd"], 4),
                        r["n_stalled"], " ".join(str(x) for x in r["plateau_steps"]),
                        " ".join(f"{v:.4f}" for v in r["best_vals"])])

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for ln, color, dx in (("pre", ORANGE, -0.15), ("post", BLUE, 0.15)):
        for i, (lr, wu) in enumerate(SWEEP_CELLS):
            row = next((r for r in rows if r["ln"] == ln and r["lr"] == lr and r["warmup"] == wu), None)
            if row is None:
                continue
            ax.plot([i + dx] * row["n"], row["best_vals"], "o", color=color, ms=5, alpha=0.8,
                    label=f"{ln}-LN" if i == 0 else None)
            ax.plot([i + dx - 0.1, i + dx + 0.1], [row["mean"]] * 2, color=color, lw=2)
    ax.set_xticks(range(len(SWEEP_CELLS)), [f"lr {lr:g}\nwarmup {wu}" for lr, wu in SWEEP_CELLS], fontsize=8)
    ax.set_ylabel("best validation loss (nats/token)")
    ax.set_title("LN placement vs peak lr and warmup (dots: seeds, line: mean)", fontsize=9.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ln_sweep.png")
    plt.close(fig)

    # Failure analysis: validation loss and pre-clip gradient norm in the original setting.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ln, color in (("pre", ORANGE), ("post", BLUE)):
        for r in sweep_runs(runs, ln, 3e-3, 50):
            lab = f"{ln}-LN seed {r['train']['seed']}"
            ls = ":" if stalled(r) else "-"
            axes[0].plot(r["step"], r["val_loss"], ls, color=color, lw=1.2, label=lab)
            if r.get("grad_norm_mean"):
                axes[1].plot(r["step"][1:], r["grad_norm_mean"][1:], ls, color=color, lw=1.2, label=lab)
    axes[0].axhline(summary["shakespeare_unigram_entropy"], color=GRAY, lw=0.8, ls="--")
    axes[0].text(1000, summary["shakespeare_unigram_entropy"] + 0.05, "unigram entropy", ha="right",
                 fontsize=7, color=GRAY)
    axes[0].set(xlabel="step", ylabel="validation loss", title="lr 3e-3, warmup 50 (dotted: stalled)")
    axes[1].set(xlabel="step", ylabel="mean pre-clip gradient norm", yscale="log",
                title="gradient norm (seed-2 runs log it)")
    axes[0].legend(fontsize=7, loc="center right")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "postln_failure.png")
    plt.close(fig)


def kvcache(summary: dict) -> None:
    p = RES / "kvcache.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text())["rows"]
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for mname, ls in zip(sorted({r["model"] for r in rows}), ["-", "--"]):
        rr = [r for r in rows if r["model"] == mname]
        x = [r["new_tokens"] for r in rr]
        ax.plot(x, [r["tok_per_s_cache"] for r in rr], ls, marker="o", color=BLUE, label=f"{mname}, KV cache")
        ax.plot(x, [r["tok_per_s_no_cache"] for r in rr], ls, marker="s", color=ORANGE, label=f"{mname}, no cache")
    ax.set(xscale="log", yscale="log", xlabel="tokens generated (from a 1-token prompt)", ylabel="tokens / second",
           title="Generation throughput (CPU, batch 1)")
    ax.set_xticks([64, 128, 256, 511], ["64", "128", "256", "511"])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "kvcache.png")
    plt.close(fig)
    summary["kvcache"] = rows


if __name__ == "__main__":
    runs = load_runs()
    summary: dict = {}
    loss_curves(runs, summary)
    scaling(runs, summary)
    summary["shakespeare_unigram_entropy"] = UNIGRAM_H = unigram_entropy("shakespeare")
    ablations(runs, summary)
    ln_sweep(runs, summary)
    kvcache(summary)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "kvcache"}, indent=1))

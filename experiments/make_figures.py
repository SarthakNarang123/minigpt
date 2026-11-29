"""Build every figure and summary table in results/ from results/runs/*.json and results/kvcache.json."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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
    with open(RES / "scaling.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "d_model", "n_layer", "n_head", "params_non_embedding", "params_total",
                    "final_val_loss", "wall_s"])
        for r in rs:
            m = r["model"]
            w.writerow([r["name"], m["d_model"], m["n_layer"], m["n_head"], r["params_non_embedding"],
                        r["params_total"], round(r["final_val_loss"], 4), round(r["wall_s"])])
    summary["scaling_fit"] = {"alpha": float(alpha), "alpha_se": alpha_se, "log_a": float(coef[0]),
                              "r2_loglog": float(r2), "n_points": len(n),
                              "caveat": "few points, fixed token budget (not compute-optimal), no irreducible term"}


def ablations(runs: dict, summary: dict) -> None:
    groups = defaultdict(list)
    for k, r in runs.items():
        if k.startswith("abl_"):
            groups[k[4:].rsplit("_s", 1)[0]].append(r)
    order = [v for v in ABL_ORDER if v in groups]
    if not order:
        return
    best = {v: [r["best_val_loss"] for r in groups[v]] for v in order}
    lo = min(min(b) for b in best.values())
    hi = max(max(b) for b in best.values())

    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.bar(range(len(order)), [np.mean(best[v]) for v in order],
           color=[ORANGE if v == "rope" else BLUE for v in order], alpha=0.85)
    for i, v in enumerate(order):
        ax.plot([i] * len(best[v]), best[v], "k.", ms=7)
    ax.set_ylim(lo - 0.08, hi + 0.04)
    ax.set_xticks(range(len(order)), [ABL_LABELS[v] for v in order], fontsize=8)
    ax.set_ylabel("best validation loss (nats/token)")
    ax.set_title("TinyShakespeare ablations (bars: mean over seeds; dots: each seed)")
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
        w.writerow(["variant", "n_seeds", "best_val_mean", "best_val_min", "best_val_max", "final_val_mean",
                    "params_total", "train_tok_per_s_mean"])
        for v in order:
            w.writerow([v, len(best[v]), round(float(np.mean(best[v])), 4), round(min(best[v]), 4),
                        round(max(best[v]), 4), round(float(np.mean([r["final_val_loss"] for r in groups[v]])), 4),
                        groups[v][0]["params_total"],
                        round(float(np.mean([r["train_tokens_per_s"] for r in groups[v]])))])
            summary[f"ablation_{v}"] = {"best_val_mean": float(np.mean(best[v])), "seeds": best[v]}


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
    ablations(runs, summary)
    kvcache(summary)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "kvcache"}, indent=1))

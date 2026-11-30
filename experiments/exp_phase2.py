"""Phase-2 experiments on TinyShakespeare (same model and data as exp_ablations.py).

1. A third seed (seed 2) for the key ablations: RoPE / learned / no positions, pre- vs post-LN.
2. A post-LN stability sweep over peak learning rate {3e-3, 1e-3} x warmup {50, 300} steps,
   3 seeds per cell, plus one pre-LN control run per new cell. The (3e-3, 50) cell is the
   original ablation setting, so its runs are abl_postln_s* and abl_rope_s*.

To share the CPU, the job list is split into two halves run as two processes with one torch
thread each (2 threads total):  python exp_phase2.py 0   and   python exp_phase2.py 1
"""

import sys

from common import run
from exp_ablations import BASE, TRAIN, VARIANTS

THREADS = 1


def jobs() -> list[tuple[str, dict, dict]]:
    out = []
    for v in ["rope", "learned", "nopos", "postln"]:
        out.append((f"abl_{v}_s2", {**BASE, **VARIANTS[v]}, {**TRAIN, "seed": 2}))
    for lr, wu in [(3e-3, 300), (1e-3, 50), (1e-3, 300)]:
        tag = f"lr{lr:.0e}_wu{wu}".replace("-0", "-")
        for seed in (0, 1, 2):
            out.append((f"lnsweep_post_{tag}_s{seed}", {**BASE, "ln_placement": "post"},
                        {**TRAIN, "lr": lr, "warmup_steps": wu, "seed": seed}))
        out.append((f"lnsweep_pre_{tag}_s0", BASE, {**TRAIN, "lr": lr, "warmup_steps": wu, "seed": 0}))
    return out


if __name__ == "__main__":
    part = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for i, (name, mkw, tkw) in enumerate(jobs()):
        if part is None or i % 2 == part:
            run(name, "shakespeare", mkw, {**tkw, "threads": THREADS})

"""Architecture ablations on TinyShakespeare (small model, 2 seeds each).

Baseline: d_model=96, 3 layers, 4 heads, RoPE, pre-LN, context 128.
Each variant changes exactly one thing.
"""

from common import run

BASE = dict(block_size=128, n_layer=3, n_head=4, d_model=96, pos_encoding="rope", ln_placement="pre")
TRAIN = dict(steps=1000, batch_size=16, lr=3e-3, warmup_steps=50, eval_interval=50)

VARIANTS = {
    "rope": {},
    "learned": {"pos_encoding": "learned"},
    "nopos": {"pos_encoding": "none"},
    "postln": {"ln_placement": "post"},
    "heads1": {"n_head": 1},
    "heads2": {"n_head": 2},
    "heads8": {"n_head": 8},
}

if __name__ == "__main__":
    for seed in (0, 1):
        for vname, change in VARIANTS.items():
            run(f"abl_{vname}_s{seed}", "shakespeare", {**BASE, **change}, {**TRAIN, "seed": seed})

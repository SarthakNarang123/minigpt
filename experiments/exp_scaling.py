"""Model-size sweep on TinyStories at a fixed token budget.

All models see the same 1500 steps x 16 x 128 = 3.07M tokens (~0.65 epoch of
our 4.7M-token training split, so no repeated data). This is a fixed-data
sweep, NOT a compute-optimal one: larger models are under-trained relative
to their size, which biases the fitted exponent. Only 5 points; see
make_figures.py for the fit and its caveats.
"""

from common import run

SIZES = {  # name: (d_model, n_layer, n_head)
    "xs": (48, 2, 4),
    "s": (64, 3, 4),
    "m": (96, 4, 4),
    "l": (128, 5, 4),
    "xl": (192, 6, 6),
}
TRAIN = dict(steps=1500, batch_size=16, lr=2e-3, warmup_steps=75, eval_interval=100)

if __name__ == "__main__":
    for name, (d, L, H) in SIZES.items():
        run(f"scale_{name}", "tinystories",
            dict(block_size=128, n_layer=L, n_head=H, d_model=d, pos_encoding="rope"), TRAIN)

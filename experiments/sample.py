"""Generate text samples from trained checkpoints; writes results/samples.md.

Fixed seed, so samples are reproducible on the same machine and torch version.
"""

from pathlib import Path

import torch

from minigpt.data import load_dataset
from minigpt.model import GPT, GPTConfig
from minigpt.sampling import generate

ROOT = Path(__file__).resolve().parents[1]
JOBS = [  # (checkpoint, dataset, prompt)
    ("abl_rope_s0", "shakespeare", "ROMEO:\n"),
    ("scale_xl", "tinystories", "Once upon a time, there was a little dog named"),
]
SETTINGS = [
    ("greedy", dict(temperature=0.0)),
    ("top-k 40, temperature 0.8", dict(temperature=0.8, top_k=40)),
    ("nucleus p=0.9, temperature 1.0", dict(temperature=1.0, top_p=0.9)),
]

if __name__ == "__main__":
    torch.set_num_threads(3)
    lines = ["# Generated samples", "",
             "Produced by `experiments/sample.py` (seed 0, 200 new tokens, KV cache on). Unedited model output.", ""]
    for ckpt, ds, prompt in JOBS:
        path = ROOT / "checkpoints" / f"{ckpt}.pt"
        if not path.exists():
            print(f"missing {path}, skipping")
            continue
        blob = torch.load(path)
        model = GPT(GPTConfig(**blob["model"]))
        model.load_state_dict(blob["state"])
        tok = load_dataset(ds).tokenizer
        lines += [f"## {ds}: checkpoint `{ckpt}`", ""]
        for label, kw in SETTINGS:
            g = torch.Generator().manual_seed(0)
            out = generate(model, torch.tensor([tok.encode(prompt)]), 200, generator=g, **kw)
            lines += [f"### {label}", "", "```text", tok.decode(out[0].tolist()), "```", ""]
    (ROOT / "results" / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

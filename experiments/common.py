"""Shared helper: run one training job, save its history to results/runs/<name>.json.

Runs are skipped if their JSON already exists, so an interrupted sweep can be
resumed by re-running the script. The final weights go to checkpoints/<name>.pt
(gitignored) for sampling.
"""

import json
from pathlib import Path

import torch

from minigpt.data import load_dataset
from minigpt.model import GPTConfig
from minigpt.train import TrainConfig, train

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
CKPT = ROOT / "checkpoints"


def run(name: str, dataset: str, model_kw: dict, train_kw: dict) -> dict:
    out = RUNS / f"{name}.json"
    if out.exists():
        print(f"[skip] {name}")
        return json.loads(out.read_text())
    data = load_dataset(dataset)
    mcfg = GPTConfig(vocab_size=data.tokenizer.vocab_size, **model_kw)
    tcfg = TrainConfig(**train_kw)
    print(f"[run] {name}", flush=True)
    model, hist = train(mcfg, tcfg, data.train, data.val)
    record = {"name": name, "dataset": dataset, "model": mcfg.to_dict(), "train": tcfg.to_dict(), **hist}
    RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    CKPT.mkdir(exist_ok=True)
    torch.save({"model": mcfg.to_dict(), "state": model.state_dict()}, CKPT / f"{name}.pt")
    print(f"[done] {name}: best val {hist['best_val_loss']:.4f}, {hist['wall_s']:.0f}s", flush=True)
    return record

"""Training loop: AdamW, linear warmup + cosine decay, gradient clipping, periodic eval."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from minigpt.data import get_batch
from minigpt.model import GPT, GPTConfig


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 32
    lr: float = 3e-3
    min_lr_frac: float = 0.1  # cosine decays to lr * min_lr_frac
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20  # fixed validation batches, identical for every run
    seed: int = 0
    threads: int = 3  # the laptop is shared with other jobs

    def to_dict(self) -> dict:
        return asdict(self)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to ``lr``, then cosine decay to ``lr * min_lr_frac`` at the last step."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * coeff)


def make_optimizer(model: GPT, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay only on matrices (not biases, LayerNorm gains, or embeddings)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 and "emb" not in name else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    losses = [model(x, y)[1].item() for x, y in batches]
    model.train()
    return float(np.mean(losses))


def train(
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    train_data: np.ndarray,
    val_data: np.ndarray,
    log: bool = True,
) -> tuple[GPT, dict]:
    """Train a model from scratch and return it with a history dict (JSON-serializable)."""
    torch.set_num_threads(train_cfg.threads)
    torch.manual_seed(train_cfg.seed)
    model = GPT(model_cfg)
    opt = make_optimizer(model, train_cfg)

    # Validation batches come from a fixed seed so all runs are scored on the same text.
    g_val = torch.Generator().manual_seed(1234)
    val_batches = [get_batch(val_data, train_cfg.batch_size, model_cfg.block_size, g_val)
                   for _ in range(train_cfg.eval_batches)]
    g_train = torch.Generator().manual_seed(train_cfg.seed)

    hist = {"step": [], "train_loss": [], "val_loss": [], "elapsed_s": [], "lr": [],
            "grad_norm_mean": [], "grad_norm_max": []}
    tokens_per_step = train_cfg.batch_size * model_cfg.block_size
    running, n_running = 0.0, 0
    gn_sum, gn_max = 0.0, 0.0  # pre-clipping gradient norm statistics over the eval interval
    t0 = time.perf_counter()
    train_time = 0.0  # excludes evaluation time, for throughput
    for step in range(train_cfg.steps + 1):
        if step % train_cfg.eval_interval == 0 or step == train_cfg.steps:
            val = evaluate(model, val_batches)
            tr = running / n_running if n_running else float("nan")
            hist["step"].append(step)
            hist["train_loss"].append(tr)
            hist["val_loss"].append(val)
            hist["elapsed_s"].append(time.perf_counter() - t0)
            hist["lr"].append(lr_at(step, train_cfg))
            hist["grad_norm_mean"].append(gn_sum / n_running if n_running else float("nan"))
            hist["grad_norm_max"].append(gn_max if n_running else float("nan"))
            if log:
                print(f"step {step:5d} | train {tr:.4f} | val {val:.4f} | {time.perf_counter() - t0:6.0f}s", flush=True)
            running, n_running, gn_sum, gn_max = 0.0, 0, 0.0, 0.0
            if not math.isfinite(val):
                break
        if step == train_cfg.steps:
            break
        ts = time.perf_counter()
        for group in opt.param_groups:
            group["lr"] = lr_at(step, train_cfg)
        x, y = get_batch(train_data, train_cfg.batch_size, model_cfg.block_size, g_train)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # clip_grad_norm_ returns the total norm *before* clipping; logged for stability analysis.
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
        opt.step()
        train_time += time.perf_counter() - ts
        running += loss.item()
        n_running += 1
        gn_sum += gnorm
        gn_max = max(gn_max, gnorm)

    hist["final_val_loss"] = hist["val_loss"][-1]
    hist["best_val_loss"] = float(np.nanmin(hist["val_loss"]))
    hist["train_tokens_per_s"] = tokens_per_step * train_cfg.steps / max(train_time, 1e-9)
    hist["wall_s"] = time.perf_counter() - t0
    hist["params_total"] = model.num_params(non_embedding=False)
    hist["params_non_embedding"] = model.num_params(non_embedding=True)
    return model, hist

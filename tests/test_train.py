"""Tests for batching, the LR schedule, and a short end-to-end training run."""

import numpy as np
import torch

from minigpt.data import get_batch
from minigpt.model import GPTConfig
from minigpt.train import TrainConfig, lr_at, train


def test_get_batch_targets_are_shifted_inputs():
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, 4, 16, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 16)
    assert torch.equal(y, x + 1)


def test_lr_schedule_warmup_and_decay():
    cfg = TrainConfig(steps=1000, lr=1.0, warmup_steps=100, min_lr_frac=0.1)
    assert abs(lr_at(0, cfg) - 0.01) < 1e-9
    assert abs(lr_at(99, cfg) - 1.0) < 1e-9
    assert abs(lr_at(1000, cfg) - 0.1) < 1e-9
    assert all(lr_at(s, cfg) >= lr_at(s + 1, cfg) for s in range(100, 1000))


def test_short_training_run_reduces_loss():
    rng = np.random.default_rng(0)
    # A learnable sequence: a repeating pattern of 7 tokens with light noise.
    data = np.tile(np.arange(7, dtype=np.uint16), 400)
    data[rng.random(len(data)) < 0.02] = 9
    cfg = GPTConfig(vocab_size=10, block_size=16, n_layer=1, n_head=2, d_model=16, pos_encoding="rope")
    tcfg = TrainConfig(steps=60, batch_size=8, lr=1e-2, warmup_steps=5, eval_interval=30, eval_batches=2, threads=1)
    _, hist = train(cfg, tcfg, data, data, log=False)
    assert hist["val_loss"][-1] < 0.5 * hist["val_loss"][0]

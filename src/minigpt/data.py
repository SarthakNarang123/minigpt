"""Dataset preparation: train/val split, tokenizer training, cached token arrays, batching.

Two corpora (both real text, downloaded by ``experiments/download_data.py``):

* ``shakespeare``: TinyShakespeare (Karpathy, 2015, char-rnn repository),
  ~1.1 MB. Split by characters: first 90% train, last 10% validation.
* ``tinystories``: the official *validation* file of TinyStories (Eldan & Li,
  2023), ~19 MB, ~22k short stories. We use only this file to keep the
  download small, and split it by story: first 90% of stories train, last 10%
  validation. Stories are joined with the ``<|endoftext|>`` special token.

The tokenizer is trained on the training split only, so validation text is
never seen during tokenizer or model training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from minigpt.tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EOT = "<|endoftext|>"

DATASETS = {
    # name: (raw file, tokenizer vocab size, tokenizer training chars (None = all of train))
    "shakespeare": ("tinyshakespeare.txt", 1024, None),
    "tinystories": ("tinystories_valid.txt", 2048, 4_000_000),
}


@dataclass
class TokenData:
    train: np.ndarray  # uint16 token ids
    val: np.ndarray
    tokenizer: BPETokenizer


def _split(name: str, text: str) -> tuple[str, str]:
    if name == "tinystories":
        stories = [s.strip() for s in text.split(EOT) if s.strip()]
        n = int(0.9 * len(stories))
        return EOT.join(stories[:n]) + EOT, EOT.join(stories[n:]) + EOT
    n = int(0.9 * len(text))
    return text[:n], text[n:]


def load_dataset(name: str, verbose: bool = True) -> TokenData:
    """Return tokenized train/val arrays, building and caching them on first use."""
    raw_file, vocab_size, tok_chars = DATASETS[name]
    cache = DATA_DIR / name
    cache.mkdir(parents=True, exist_ok=True)
    tok_path = cache / "tokenizer.json"
    tr_path, va_path = cache / "train.npy", cache / "val.npy"
    if tok_path.exists() and tr_path.exists() and va_path.exists():
        return TokenData(np.load(tr_path), np.load(va_path), BPETokenizer.load(tok_path))

    raw = DATA_DIR / raw_file
    if not raw.exists():
        raise FileNotFoundError(f"{raw} missing: run `python experiments/download_data.py`")
    text = raw.read_text(encoding="utf-8")
    train_text, val_text = _split(name, text)
    tok = BPETokenizer()
    specials = [EOT] if name == "tinystories" else []
    if verbose:
        print(f"[{name}] training BPE tokenizer, vocab {vocab_size}")
    tok.train(train_text[:tok_chars] if tok_chars else train_text, vocab_size, specials)
    tok.save(tok_path)
    if verbose:
        print(f"[{name}] encoding {len(train_text):,} + {len(val_text):,} chars")
    train = np.array(tok.encode(train_text), dtype=np.uint16)
    val = np.array(tok.encode(val_text), dtype=np.uint16)
    np.save(tr_path, train)
    np.save(va_path, val)
    return TokenData(train, val, tok)


def eval_bytes_per_token(data: np.ndarray, tokenizer: BPETokenizer, batch_size: int, block_size: int,
                         n_batches: int, seed: int = 1234) -> float:
    """Average UTF-8 bytes per *target* token in the fixed validation batches used by ``train``.

    Re-creates exactly the batches ``train`` scores (same generator seed and call order), so
    ``loss_nats / ln(2) / bytes_per_token`` is the exact bits-per-byte on that evaluation text.
    """
    g = torch.Generator().manual_seed(seed)
    n_bytes = n_tok = 0
    for _ in range(n_batches):
        _, y = get_batch(data, batch_size, block_size, g)
        n_bytes += sum(len(tokenizer.vocab[int(t)]) for t in y.view(-1))
        n_tok += y.numel()
    return n_bytes / n_tok


def get_batch(
    data: np.ndarray, batch_size: int, block_size: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows. Targets are inputs shifted by one token."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator).numpy()
    x = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)

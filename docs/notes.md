# Lab notebook: minigpt

## 2026-11-29: phase 1

**Goal.** A small GPT written from basic PyTorch ops, plus a tokenizer, and a *measured* study at
laptop scale (CPU only, shared with other jobs, torch capped at 3 threads).

### Decisions
- **Tokenizer: byte-level BPE, own implementation.** Base vocab = 256 bytes, so it is lossless on any
  input. GPT-2's pre-tokenizer regex needs `\p{L}` (not in Python's `re`), so I used an ASCII version;
  non-ASCII text still round-trips, it just never merges with ASCII letters. Training uses an inverted
  index `pair -> chunks` so each merge only rescans the chunks that contain the pair. A test checks the
  fast trainer produces exactly the same merges as a naive recount-everything trainer.
- **Vocab sizes.** 1024 for TinyShakespeare (1 MB of text; a larger vocab would make most tokens rare),
  2048 for TinyStories. Measured compression on the validation split: 2.26 bytes/token (Shakespeare),
  3.65 bytes/token (TinyStories); see `results/data_stats.json`.
- **TinyStories subset.** Only the official validation file (19 MB, ~22k stories) is downloaded, split
  90/10 by story into our own train/val. 4.7M train tokens is plenty for models this size.
- **Attention is explicit** (`softmax(QK^T/sqrt(d) + mask) V`), no `scaled_dot_product_attention`.
  The causal mask is a stored boolean upper-triangular matrix; with a KV cache the query rows are
  sliced at offset `past` so query `i` sees keys `0..past+i`.
- **Hand-written backward for attention** (`manual_attention.py`): derived softmax Jacobian, checked
  against autograd (1e-10) and finite differences (`torch.autograd.gradcheck`), plus a full-model
  finite-difference spot check of every parameter tensor in float64.
- **KV cache** is preallocated `(B, H, block, D)` per layer to avoid `torch.cat` each step. When it
  fills up during long generation it is rebuilt from the last `block/2` tokens (positions restart at
  0), which keeps the cost amortized.
- **Param counting** follows Kaplan et al. (2020): scaling plots use non-embedding parameters.
- **Metric for ablations** is the best validation loss over training (evaluated every 50 steps on 20
  fixed batches). Small Shakespeare models start to overfit after a few epochs, so "best" is
  equivalent to early stopping; final loss is also saved in `results/ablations.csv`.

### Bugs found
- `logits.view(-1, V)` failed for inputs that were slices (non-contiguous); switched to `reshape`.
- Tokenizer test assumed the vocab always reaches the requested size; a tiny repeated corpus runs out
  of pairs first. The trainer now stops early and the special token always takes the last id.

### Compute notes
- Throughput with 3 threads while other jobs run: ~3k train tokens/s for a 0.8M-param model at
  context 128 (1.3 s/step at batch 32). This is why every run is small (batch 16, 1000-1500 steps).

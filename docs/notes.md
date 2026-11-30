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

### Results (runs finished the same day; ~4.2 h of CPU on 3 shared threads)
- **Scaling** (`results/scaling.csv`): five TinyStories models, 57k to 2.67M non-embedding params, all
  on the same 3.1M tokens. Loss falls 3.41 to 2.72. A log-log line fits extremely well (alpha = 0.059,
  R^2 0.999), but with 5 points and a fixed token budget that tightness says little about the true
  functional form; it is just "no curvature visible yet in this range".
- **Ablations** (`results/ablations.csv`): RoPE > learned (0.25 nats) > none (0.35 nats). Head count
  1/2/4/8 indistinguishable. Post-LN seed 0 sat on a plateau at ~5.72 (near unigram entropy) for
  ~250 steps, then partly recovered to 4.59; seed 1 trained fine (3.60). Same lr/warmup as pre-LN,
  which never showed this. Consistent with Xiong et al. (2020): post-LN needs gentler warmup.
- **KV cache** (`results/kvcache.json`): speed-up grows with generated length, 2.6-2.7x at 128 tokens,
  5.5x/7.1x at 511 tokens (1M/3M params). Cached tok/s stays roughly flat with length as expected.
  Absolute tok/s (~60-100) is low because Python overhead per step dominates at this model size.
- **Training throughput is not comparable across runs**: e.g. the no-position run logged 2.3k tok/s vs
  6k for RoPE, which is impossible to attribute to the model (it does strictly less work); other
  sessions were training at the same time. Throughput numbers are kept in the JSON only as logs.

### Ideas for phase 2
- 3-5 seeds for every ablation; post-LN with a warmup/lr sweep to map where it becomes stable.
- Longer runs for learned vs RoPE (does the gap close?).
- Scaling: vary tokens too (2-3 budgets) to separate under-training from capacity; add bits/byte.
- Profile generation to separate Python overhead from matmul time.

## 2026-11-30: phase 2

### Experiments
- Third seed for RoPE / learned / none / post-LN, plus a post-LN sweep over peak lr {3e-3, 1e-3}
  x warmup {50, 300} (3 seeds each, 1 pre-LN control per new cell). Ran as two 1-thread
  processes (`exp_phase2.py 0|1`) because the CPU was shared with two other projects.
- Training now logs the pre-clip gradient norm (mean and max per eval interval).
- Bits per byte: computed from the *exact* bytes of the target tokens in the 20 fixed validation
  batches (`data.eval_bytes_per_token`), not from the split-average bytes/token.

### Findings
- With 3 seeds the positional-encoding ordering holds for every seed: RoPE 3.548 ± 0.016,
  learned 3.800 ± 0.019, none 3.897 ± 0.011.
- Post-LN at lr 3e-3 / warmup 50: 2 of 3 seeds sat on the unigram-entropy plateau (5.75 nats vs
  unigram entropy 5.76) for 350 and 50 steps. Seed 2 (the only stalled run with grad logging) had a
  mean grad norm of 0.27 on the plateau (pre-LN at the same steps: 0.73), then escaped with a
  max pre-clip norm of 22.5.
- A 300-step warmup at the same peak lr fixed post-LN completely: 3.540 ± 0.018, same as pre-LN
  (3.538, 1 seed). Lowering lr to 1e-3 also avoids stalls but under-trains in 1000 steps.

### Mistakes caught
- First "stalled" rule (val loss > 5.0 at step 200) flagged all three lr 1e-3 / warmup 300 post-LN
  runs. They were not stuck, just warming up slowly (5.88, 5.53, 5.08, ...). Replaced by a plateau
  rule: within 0.15 nats of the unigram entropy and changing by < 0.03 over a 50-step interval.
- A Python `read_text()` without `encoding="utf-8"` on Windows wrote report text as cp1252 and
  doubled CRs, breaking Typst parsing. All writes now pass the encoding and `newline="\n"`.
- Two phase-2 runs recorded 294 min of wall time (overnight; the machine likely slept). Per-run wall
  time is therefore not used as a compute measure anywhere.

### Template note (proposal, not applied)
- The shared `onepager.typ` table wraps long labels in the "Measured" table. An option to set the
  first column's width would help. I shortened my labels instead.

# minigpt: a from-scratch GPT and a measured CPU-scale study

**[Technical report (PDF, 27 pp.)](report/minigpt-report.pdf) · [One-pager (PDF)](onepager/minigpt-onepager.pdf)**

This repo has a decoder-only transformer and a byte-level BPE tokenizer, both written from basic PyTorch ops.
It does not use `nn.Transformer`, `nn.MultiheadAttention`, `scaled_dot_product_attention` or Hugging Face.
All training ran on a 4-core laptop CPU that other jobs were also using.
The focus is the measurements, not the model size: a model-size scaling sweep, architecture ablations with two seeds each, and a KV-cache speed benchmark.
Every number below is produced by a script in [`experiments/`](experiments) and stored in [`results/`](results).

![scaling](results/figures/scaling.png)

## Measured results

All losses are mean cross-entropy in nats per BPE token on a held-out validation split.
Each validation score uses the same 20 fixed batches for every run.

**Scaling (TinyStories, 5 models, each trained on the same 3.1M tokens)**: [`results/scaling.csv`](results/scaling.csv)

| model | d_model / layers / heads | non-embedding params | val loss |
|---|---|---|---|
| xs | 48 / 2 / 4 | 56.6k | 3.406 |
| s | 64 / 3 / 4 | 150k | 3.234 |
| m | 96 / 4 / 4 | 448k | 3.029 |
| l | 128 / 5 / 4 | 992k | 2.889 |
| xl | 192 / 6 / 6 | 2.67M | 2.720 |

A pure power law L ∝ N^(-α), fitted in log-log space, gives **α = 0.059** (standard error 0.001, R² = 0.999 in log space).
Treat this exponent with caution:
- It rests on only 5 points.
- The budget is a fixed number of tokens, not compute-optimal training, so the larger models are relatively under-trained.
- The fit has no irreducible-loss term.

The exponent describes *this* setup. It is not a scaling law for language models in general.

**Ablations (TinyShakespeare, 434k-parameter model, best validation loss)**: [`results/ablations.csv`](results/ablations.csv)

| variant (one change from baseline) | seeds | mean ± s.d. | bits/byte |
|---|---|---|---|
| **baseline**: RoPE, pre-LN, 4 heads | 3 | **3.548 ± 0.016** | 2.267 |
| learned absolute positions | 3 | 3.800 ± 0.019 | 2.428 |
| no positional encoding | 3 | 3.897 ± 0.011 | 2.490 |
| post-LN (lr 3e-3, 50 warmup steps) | 3 | 3.967 ± 0.542 | 2.534 |
| 1 head | 2 | 3.552 ± 0.005 | 2.269 |
| 2 heads | 2 | 3.543 ± 0.022 | 2.263 |
| 8 heads | 2 | 3.548 ± 0.015 | 2.267 |

![ablations](results/figures/ablations.png)

What the ablations show, at this scale and training length (1000 steps, about 5 epochs):
- **Positional information matters, and RoPE helps most.** RoPE beats learned positions by 0.25 nats, and learned positions beat no positional encoding by 0.10 nats. Every seed keeps this order.
- **A model with no positional encoding still learns.** It reaches 3.90, far below the 5.76-nat unigram entropy that a model ignoring context would get. The causal mask leaks position (Haviv et al., 2022).
- **The number of heads (1 to 8 at fixed width 96) made no measurable difference.**

**Post-LN stability sweep (peak lr × warmup, 3 seeds per post-LN cell)**: [`results/ln_sweep.csv`](results/ln_sweep.csv)
- **The failure.** With a 50-step warmup at lr 3e-3, 2 of 3 post-LN seeds stalled on the unigram-entropy plateau (5.75 nats) for 350 and 50 steps.
- **The escape.** The seed with gradient logging escaped with a pre-clip gradient spike of 22.5, against a clip threshold of 1.0.
- **The fix.** A 300-step warmup at the same peak lr removed the stall in every seed. Post-LN then matched pre-LN (3.540 vs 3.538).
- **Lowering the lr instead also prevented stalls, but cost 0.13–0.19 nats** within the 1000-step budget.
- **Pre-LN never stalled** (0 of 6 runs).

![postln](results/figures/postln_failure.png)

**KV cache (generation, batch 1, context 512, random-init weights)**: [`results/kvcache.json`](results/kvcache.json)

| model | tokens generated | with cache (tok/s) | without cache (tok/s) | speed-up |
|---|---|---|---|---|
| 1.06M params | 128 | 108 | 40 | 2.7× |
| 1.06M params | 511 | 100 | 18 | 5.5× |
| 3.06M params | 128 | 61 | 23 | 2.6× |
| 3.06M params | 511 | 59 | 8.4 | 7.1× |

- **Outputs match.** Cached and uncached greedy decoding produced identical tokens in every setting.
- **Why the gap grows with length.** With the cache, each new token costs about the same no matter how long the context is. Without it, every step re-processes the whole context.
- **Absolute speeds are noisy.** They were measured while other training jobs shared the CPU, and Python overhead dominates at this size. The ratio between the two columns is the meaningful number.

![kv](results/figures/kvcache.png)

More figures:
- [loss curves](results/figures/loss_curves.png)
- [ablation validation curves](results/figures/ablation_curves.png)
- [generated samples](results/samples.md): greedy, top-k and nucleus sampling

Tokenizer compression on the validation splits ([`results/data_stats.json`](results/data_stats.json)):
- TinyShakespeare (vocabulary 1024): 2.26 bytes per token.
- TinyStories (vocabulary 2048): 3.65 bytes per token.

Losses from different datasets or tokenizers are therefore not directly comparable. For example, the Shakespeare baseline's 3.557 nats/token is 3.557 / ln 2 / 2.26 ≈ 2.27 bits per byte.

## What is implemented

| file | contents |
|---|---|
| [`src/minigpt/tokenizer.py`](src/minigpt/tokenizer.py) | Byte-level BPE: train, encode, decode, save/load, special tokens, and an incremental merge trainer that uses an inverted index |
| [`src/minigpt/model.py`](src/minigpt/model.py) | Causal multi-head attention with an explicit mask; pre-LN or post-LN; GELU MLP; weight tying; RoPE, learned or no positions; preallocated KV cache |
| [`src/minigpt/manual_attention.py`](src/minigpt/manual_attention.py) | Attention with a hand-derived backward pass (softmax Jacobian), selectable with `attn_impl="manual"` |
| [`src/minigpt/sampling.py`](src/minigpt/sampling.py) | Temperature, top-k and nucleus (top-p) sampling; generation with and without the cache |
| [`src/minigpt/data.py`](src/minigpt/data.py), [`train.py`](src/minigpt/train.py) | Dataset splits and caching; AdamW with warmup, cosine decay and gradient clipping |
| [`tests/`](tests) | 46 tests, listed below |

What the tests cover:
- **Tokenizer:** lossless round trips (including non-ASCII text), and the fast trainer matches a naive reference trainer.
- **Model:** causality, cached logits equal full-pass logits for all 6 position/LN variants, and the RoPE relative-position property.
- **Gradients:** the manual backward matches autograd (to 1e-10) and finite differences (`gradcheck`), plus a finite-difference spot check of every parameter tensor in the full model.
- **Sampling and training:** sampling filters, and a model can overfit one batch.

## Reproduce

```powershell
python -m venv --system-site-packages .venv; .venv\Scripts\pip install -e . --no-deps
.venv\Scripts\python -m pytest -q
cd experiments
..\.venv\Scripts\python download_data.py      # TinyShakespeare + TinyStories validation file (about 20 MB)
..\.venv\Scripts\python prepare_data.py       # trains both tokenizers, caches tokens
..\.venv\Scripts\python exp_ablations.py      # 14 runs, about 2.5 h on 3 shared threads
..\.venv\Scripts\python exp_scaling.py        # 5 runs, about 1.7 h
..\.venv\Scripts\python exp_phase2.py 0       # phase 2: 3rd seed + post-LN sweep, 16 runs split
..\.venv\Scripts\python exp_phase2.py 1       #   over two 1-thread processes, ~10-11 min per run
..\.venv\Scripts\python exp_kvcache.py
..\.venv\Scripts\python sample.py
..\.venv\Scripts\python make_figures.py
cd ..
.venv\Scripts\python report\make_numbers.py          # every number in the report -> report/numbers.typ
..\_tools\.venv\Scripts\python report\compile.py     # report + one-pager PDFs (Typst)
```

Requirements:
- **Packages:** Python 3.12, torch 2.15 (CPU), numpy, matplotlib (see `requirements.txt`).
- **Threads:** runs use 3 threads (`TrainConfig.threads`).
- **Skipping finished runs:** sweeps skip any run whose JSON already exists.

## Data

- **TinyShakespeare** (Karpathy, 2015, char-rnn repository). Split by characters: the first 90% is training data and the last 10% is validation.
- **TinyStories** (Eldan & Li, 2023). Only the official validation file is used (about 22k stories). It is re-split 90/10 by story.

## Limitations

- **Few seeds.** Key ablations use 3 seeds, head count uses 2, and the scaling sweep uses 1.
- **Short training.** Runs are short (1000–1500 steps), so conclusions are about this training length. Learned positions, for example, might close the gap with longer training.
- **Not compute-optimal.** The scaling sweep uses a fixed token budget with 5 points.
- **Training throughput isn't comparable between runs.** The CPU was shared, so the `train_tok_per_s` values in `results/ablations.csv` are confounded by other jobs.
- **Small models make poor text.** Samples are locally fluent and globally incoherent, as expected at 0.4M–3M parameters.

## References

- Vaswani et al. (2017), *Attention Is All You Need*.
- Radford et al. (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Sennrich, Haddow & Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*.
- Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
- Press & Wolf (2017), *Using the Output Embedding to Improve Language Models*.
- Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture*.
- Haviv et al. (2022), *Transformer Language Models without Positional Encodings Still Learn Positional Information*.
- Holtzman et al. (2020), *The Curious Case of Neural Text Degeneration*.
- Kaplan et al. (2020), *Scaling Laws for Neural Language Models*.
- Eldan & Li (2023), *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*

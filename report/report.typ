// minigpt technical report. Build (from the repo root):
//   .venv\Scripts\python experiments\make_figures.py
//   .venv\Scripts\python report\make_numbers.py
//   ..\_tools\.venv\Scripts\python report\compile.py
// Every number comes from results/ via numbers.typ.
#import "../../_templates/report.typ": *
#import "numbers.typ": *

#show: report.with(
  title: "minigpt",
  subtitle: "A from-scratch GPT and a measured CPU-scale study",
  author: "Sarthak Narang",
  date: "December 2026",
  repo: "https://github.com/SarthakNarang123/minigpt",
  keywords: ("transformer", "language model", "BPE", "RoPE", "layer normalization", "scaling", "KV cache"),
  abstract: [
    I implemented a decoder-only transformer language model and a byte-level BPE tokenizer from
    basic PyTorch tensor operations. The attention backward pass is derived and implemented by
    hand. I then used them to run a small but carefully controlled study on a shared 4-core laptop
    CPU. All runs use real text (TinyShakespeare and a subset of TinyStories). Measured results:
    (i) across five model sizes from 57k to 2.67M non-embedding parameters trained on the same
    3.1M tokens, validation loss falls from #scale-loss-first to #scale-loss-last nats/token and
    follows a power law $L prop N^(-alpha)$ with $alpha = #alpha-fit$. This exponent is specific to a
    fixed-token, 5-point sweep and is reported with its caveats.
    (ii) Rotary position embeddings beat learned absolute positions by #gap-learned nats and no
    positional encoding by #gap-nopos nats (3 seeds each, standard deviation $<= 0.02$), while the
    number of heads (1 to 8 at fixed width) changes the loss by at most #heads-range nats.
    (iii) Post-LN transformers stalled at the unigram-entropy plateau in #post-stalled-total of
    #post-runs-total runs, depending on learning rate and warmup; pre-LN never stalled
    (#pre-stalled-total of #pre-runs-total).
    (iv) A preallocated KV cache gives identical greedy output and is #kv-speedup-min-long to
    #kv-speedup-max$times$ faster when generating 511 tokens. The report derives every component
    (BPE, masking, the softmax-attention backward pass, LayerNorm placement, RoPE, cache
    complexity) and states which conclusions the data can and cannot support.
  ],
)

= Introduction and motivation

Large language models are built from a small number of ideas: a subword tokenizer, causal
self-attention, residual blocks with normalization, a positional signal, and autoregressive
sampling. Libraries hide all of them behind one constructor call. This project rebuilds them
from scratch at a scale a laptop can train, for two reasons.

The first is *understanding*. Writing the attention backward pass by hand, proving that RoPE's
dot product depends only on relative position, and making cached decoding agree bit-for-bit
with a full forward pass each force a precise understanding of something usually taken on trust.
Every such claim in this report is backed by a unit test.

The second is *measurement*. Small models cannot say much about frontier systems, but they can
answer controlled questions cleanly if the experiments are designed honestly: one change at a
time, several seeds, fixed evaluation data, and limitations stated up front. The study asks four
questions:

+ How does validation loss scale with model size when data is held fixed (@sec-scaling)?
+ Which architectural choices matter at this scale: positional encoding, head count and
  LayerNorm placement (@sec-ablations)?
+ Why does post-LN training fail, and do the standard remedies (lower learning rate, longer
  warmup) fix it (@sec-ln-results)?
+ How much faster is generation with a KV cache, and how close is it to the theoretical gain
  (@sec-kv-results)?

*Scope and honesty.* All numbers are measurements on real text. Nothing is simulated. The models
are tiny (0.15M to 3.1M parameters in total) and trained for minutes to an hour, so the
conclusions concern *this* regime. I flag every place where the evidence is thin. These include
the 5-point scaling fit and the small number of seeds. Absolute speeds were also measured on a
CPU shared with other jobs.

#include "theory.typ"

= System design and implementation <sec-impl>

== Repository structure

#figure(
  table(columns: (auto, 1fr), align: (left, left),
    table.header([*file*], [*responsibility*]),
    [`src/minigpt/tokenizer.py`], [byte-level BPE: incremental trainer, rank-ordered encoder, decoder, special tokens, JSON save/load],
    [`src/minigpt/model.py`], [`GPTConfig`; attention with explicit mask; RoPE tables; `KVCache`; MLP; pre/post-LN `Block`; `GPT`],
    [`src/minigpt/manual_attention.py`], [attention as a `torch.autograd.Function` with the hand-derived backward pass],
    [`src/minigpt/sampling.py`], [temperature, top-k, nucleus filtering; `generate` with/without cache],
    [`src/minigpt/data.py`], [train/val splits, tokenizer training and caching, random-window batches, bytes-per-token],
    [`src/minigpt/train.py`], [AdamW, warmup + cosine schedule, clipping, fixed-batch evaluation, gradient-norm logging],
    [`experiments/*.py`], [one script per experiment; each writes JSON/CSV to `results/`],
    [`report/make_numbers.py`], [reads `results/` and writes every number in this report to `numbers.typ`],
  ),
  caption: [Code map. The library has no dependencies beyond PyTorch and NumPy.],
)

The model is configured by one dataclass, `GPTConfig`. Its fields are `pos_encoding` ∈
{learned, rope, none}, `ln_placement` ∈ {pre, post}, `n_head`, `tie_weights` and `attn_impl` ∈
{autograd, manual}. Every ablation is a single field change, so a variant cannot accidentally
differ from the baseline in some other way.

#figure(
  {
    set text(8.5pt)
    let b(t, f: shade) = rect(fill: f, stroke: 0.6pt + accent, radius: 2pt, inset: 5pt, width: 100%, align(center, t))
    grid(columns: (1fr, 10pt, 1fr, 10pt, 1fr, 10pt, 1fr), row-gutter: 6pt, align: horizon,
      b[*text* \ UTF-8 bytes], [→], b[*BPE encode* \ regex chunks, \ rank-ordered merges], [→],
      b[*token + position* \ $E_(x_t)$ (+ $P_t$ if learned)], [→], b(f: rgb("#dde6f5"))[*$L$ blocks* \ LN · masked MHA (RoPE on $Q,K$) · LN · GELU MLP],
      [], [], [], [], [], [], [↓],
      b[*text* \ bytes → UTF-8], [←], b[*sampler* \ $tau$, top-k, top-p], [←],
      b[*logits* \ $"LN" dot.c E^top$ (tied)], [←], b[*KV cache* \ $(B,H,T_max,d_h)$ per layer],
    )
  },
  caption: [Data flow for training (top row) and generation (bottom row). During generation the
  blocks read and append to the KV cache, so each step processes only the newest token.],
) <fig-arch>

== Testing strategy

The test suite has #n-tests tests and runs in under a minute on the CPU. It targets properties
rather than examples:

- *Tokenizer.* Lossless pre-tokenization on adversarial strings. The incremental trainer equals
  the naive trainer. Encoding equals the trainer's segmentation. Round trips work for unseen,
  non-ASCII and empty strings. Special tokens are handled. Save/load is exact. Decoding invalid
  bytes does not crash (possible when sampling).
- *Model.* Causality and cache equivalence for all 6 variants. Greedy generation is the same with
  and without the cache. Weight-tying storage and parameter counts are correct. RoPE is relative
  and preserves norms. A model can overfit one batch.
- *Gradients.* The manual backward pass matches autograd and finite differences, and a
  finite-difference check covers every parameter tensor (the note in @sec-backward).
- *Training.* Targets are inputs shifted by one. The learning-rate schedule hits its endpoints and
  decreases monotonically. A short end-to-end run more than halves the loss on a learnable
  sequence.

== Bugs found along the way

Two real bugs were caught by the tests and are recorded in `docs/notes.md`. First, the loss used
`logits.view(-1, V)`, which fails when the input is a non-contiguous slice. It now uses
`reshape`. Second, a tokenizer test assumed the vocabulary always reaches the requested size; a
tiny repeated corpus runs out of pairs first. The trainer now stops early, and special tokens
always take the last ids.

= Experimental setup <sec-setup>

== Data

*TinyShakespeare* (Karpathy, 2015) is about 1.1 MB of Shakespeare's plays. It is split by
character: the first 90% is training data and the last 10% is validation. *TinyStories* (Eldan &
Li, 2023) is a corpus of short, simple stories generated by GPT-3.5 and GPT-4. To keep the download
small I use only the official validation file (19 MB, about 22k stories) and re-split it 90/10 *by
story* into my own training and validation sets. Each corpus gets its own tokenizer, trained on its
training split only (@tab-tok).

== Training procedure

All runs use AdamW (Loshchilov & Hutter, 2019) with $beta = (0.9, 0.95)$ and weight decay 0.1 on
weight matrices only (not on biases, LayerNorm parameters or embeddings). The learning rate warms
up linearly, then follows a cosine decay to 10% of its peak at the final step. Gradients are
clipped to global norm 1.0, and the pre-clipping norm is logged. Batches are random windows of
128 tokens. No dropout is used.

*Evaluation.* Validation loss is the mean over 20 *fixed* batches of $16 times 128$ tokens
(40,960 target tokens), drawn once with a fixed seed. Every run is therefore scored on exactly the
same text, which removes evaluation noise from comparisons between runs. For bits per byte I
recompute exactly which tokens those batches contain: they average #sh-eval-bpt bytes/token for
Shakespeare and #ts-eval-bpt for TinyStories.

*Metric for ablations.* The ablation models make about 5 passes over the 411k-token Shakespeare
training set and begin to overfit. I report the *best* validation loss over training, evaluated
every 50 steps, which is equivalent to early stopping. The final loss is also saved in
`results/ablations.csv`. For the baseline it differs from the best by under 0.01. For the scaling
sweep (less than one pass over the data) I report the final loss.

#figure(
  table(columns: 3, align: (left, left, left),
    table.header([*setting*], [*ablations / LN sweep (Shakespeare)*], [*scaling (TinyStories)*]),
    [model], [$d = 96$, $L = 3$, $H = 4$, RoPE, pre-LN], [5 sizes, @tab-scale],
    [context, batch], [128 tokens, 16 sequences], [128 tokens, 16 sequences],
    [steps (tokens)], [1000 (2.05M)], [1500 (3.07M)],
    [peak lr, warmup], [$3 times 10^(-3)$, 50 steps (swept in @sec-ln-results)], [$2 times 10^(-3)$, 75 steps],
    [eval interval], [50 steps], [100 steps],
    [seeds], [3 (key ablations), 2 (head count)], [1],
    [threads], [3 (phase 1), 1 per process (phase 2)], [3],
  ),
  caption: [Hyperparameters. The seed controls initialization and batch order; validation batches are identical across seeds.],
) <tab-hparams>

*Compute.* The #n-runs training runs add up to #total-cpu-h hours of per-run wall-clock time on a
laptop CPU (Intel Tiger Lake, 4 cores / 8 threads) that was shared with other training jobs. Phase-2
runs used a single thread each, two at a time. 14 of the 16 took 10 to 11 minutes. The two runs in
progress overnight each recorded 294 minutes, which points to the machine sleeping or being heavily
loaded, so the total above overstates the compute actually needed.
Throughput numbers are therefore unreliable *between* runs and are not used for any conclusion.

#include "results.typ"

= Limitations <sec-limits>

- *Scale.* The largest model has 3.1M parameters and trains for 3M tokens. Effects that appear only
  at scale (in-context learning, the behaviour of very deep post-LN stacks) are out of reach. Gaps
  measured here may shrink or grow at larger scale.
- *Training length.* All conclusions are at a fixed, short budget (1000 to 1500 steps). Learned
  positions in particular might close some of their gap with RoPE given more steps or data.
- *Seeds.* Three seeds per configuration give a rough spread, not a confidence interval. A 95%
  $t$-interval with $n = 3$ is about $plus.minus 2.5$ standard deviations wide. Where the
  differences between configurations are 5 to 25 times the seed spread (positional encoding) this
  does not matter. For the head-count comparison it means "no detectable effect", not "no effect".
- *Scaling fit.* Five points, one seed each, a fixed token budget and no irreducible-loss term
  (@sec-scaling). The exponent is a description of this sweep, not a law.
- *Datasets.* TinyShakespeare is small and stylistically unusual. The TinyStories subset is
  synthetic text (written by GPT models) and very simple. Neither represents general web text.
- *Throughput.* Training and generation speeds were measured on a shared CPU at batch size 1 for
  generation. Only ratios measured back-to-back within one process (cache vs no cache) are
  interpreted.

= Future work

- *More data per model.* Add a token-budget axis to the scaling sweep (2 to 3 budgets per size) to
  separate under-training from capacity, as in compute-optimal analyses (Hoffmann et al., 2022).
- *Longer post-LN study.* Map the stability boundary in (learning rate, warmup, depth). Measure
  per-layer gradient norms to test Xiong et al.'s prediction directly rather than through the
  global norm.
- *Inference.* Profile generation to separate Python overhead from matrix-multiply time. Add
  multi-query attention (Shazeer, 2019), which shrinks the KV cache by sharing keys and values
  across heads.
- *Length generalization.* Evaluate RoPE and learned positions beyond the training context, where
  learned positions cannot be applied at all.

= References

#set par(justify: false)
#set text(10pt)
- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450.
- Eldan, R., & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759.
- Fan, A., Lewis, M., & Dauphin, Y. (2018). Hierarchical Neural Story Generation. ACL 2018.
- Gage, P. (1994). A New Algorithm for Data Compression. The C Users Journal, 12(2).
- Haviv, A., Ram, O., Press, O., Izsak, P., & Levy, O. (2022). Transformer Language Models without Positional Encodings Still Learn Positional Information. Findings of EMNLP 2022.
- Hendrycks, D., & Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv:1606.08415.
- Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models. arXiv:2203.15556.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The Curious Case of Neural Text Degeneration. ICLR 2020.
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., & Amodei, D. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361.
- Karpathy, A. (2015). char-rnn (TinyShakespeare dataset). github.com/karpathy/char-rnn.
- Liu, L., Liu, X., Gao, J., Chen, W., & Han, J. (2020). Understanding the Difficulty of Training Transformers. EMNLP 2020.
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR 2019.
- Michel, P., Levy, O., & Neubig, G. (2019). Are Sixteen Heads Really Better than One? NeurIPS 2019.
- Pope, R., et al. (2023). Efficiently Scaling Transformer Inference. MLSys 2023.
- Press, O., & Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL 2017.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. OpenAI technical report.
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. ACL 2016.
- Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv:1911.02150.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. NeurIPS 2017.
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). On Layer Normalization in the Transformer Architecture. ICML 2020.

#set par(justify: true)
#set text(11pt)
#show: appendix

= Reproduction commands

All commands run from the repository root on Windows PowerShell. Each experiment script skips runs
whose result JSON already exists, so an interrupted sweep resumes where it stopped.

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\pip install -e . --no-deps
.venv\Scripts\python -m pytest -q                      # 46 tests
cd experiments
..\.venv\Scripts\python download_data.py               # ~20 MB of raw text into data/
..\.venv\Scripts\python prepare_data.py                # tokenizers + cached token arrays
..\.venv\Scripts\python exp_ablations.py               # 14 runs (seeds 0, 1)
..\.venv\Scripts\python exp_scaling.py                 # 5 runs
..\.venv\Scripts\python exp_phase2.py 0                # phase 2, half 0 (run both halves
..\.venv\Scripts\python exp_phase2.py 1                #   in parallel, 1 thread each)
..\.venv\Scripts\python exp_kvcache.py
..\.venv\Scripts\python sample.py                      # results/samples.md
..\.venv\Scripts\python make_figures.py                # figures + CSV summaries
cd ..
.venv\Scripts\python report\make_numbers.py            # report/numbers.typ
..\_tools\.venv\Scripts\python report\compile.py       # report + one-pager PDFs
```

Software: Python 3.12, PyTorch 2.15 (CPU), NumPy 2.5, Matplotlib 3.11, Typst (via the `typst`
Python package). Runs are deterministic for a given seed, thread count and PyTorch build. Different
thread counts can change floating-point summation order and so the exact numbers.

= Per-run results

#figure(
  table(columns: 6, align: (left, center, right, right, right, left),
    table.header([*variant*], [*seeds*], [*mean*], [*s.d.*], [*bits/byte*], [*per-seed best val loss*]),
    ..for (k, label) in (("rope", "baseline (RoPE, pre-LN, 4 heads)"), ("learned", "learned positions"),
                         ("nopos", "no positional encoding"), ("postln", "post-LN"), ("heads1", "1 head"),
                         ("heads2", "2 heads"), ("heads8", "8 heads")) {
      let a = abl.at(k)
      (label, a.n, a.mean, a.sd, a.bpb, a.seeds)
    },
  ),
  caption: [All ablation runs (`results/ablations.csv`, `results/runs/abl_*.json`).],
)

#figure(
  table(columns: 6, align: (left, right, right, center, center, left),
    table.header([*LN*], [*peak lr*], [*warmup*], [*stalled*], [*plateau steps*], [*per-seed best val loss*]),
    ..for r in sweep { (r.ln + "-LN", r.lr, r.wu, r.stalled + " / " + r.n, r.plateau, r.vals) },
  ),
  caption: [All LayerNorm-placement sweep runs (`results/ln_sweep.csv`). "Plateau steps" is the number of training steps each seed spent flat at the unigram-entropy plateau (@sec-ln-results); a run with any plateau counts as stalled.],
)

= Generated samples

The complete output of `experiments/sample.py` (`results/samples.md`), unedited. Seed 0, 200 new
tokens per sample, KV cache on.

#{
  set text(8pt)
  raw(read("../results/samples.md"), block: true)
}

= Additional figures and code

#figure(image("../results/figures/ablation_curves.png", width: 80%),
  caption: [Validation curves of every ablation variant (seed 0). The post-LN curve is the run that
  stalled for 350 steps.],
)

The hand-derived attention backward pass (`src/minigpt/manual_attention.py`), reproduced in full
because @sec-backward derives it line by line:

#{
  set text(8pt)
  raw(read("../src/minigpt/manual_attention.py"), lang: "python", block: true)
}

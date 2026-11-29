# STATUS: minigpt, end of phase 1 (2026-11-29)

Repo: https://github.com/SarthakNarang123/minigpt

## Works
- Byte-level BPE tokenizer (own implementation; fast trainer verified against a naive reference).
- GPT model from basic ops: explicit causal mask, pre/post-LN, GELU MLP, weight tying,
  RoPE / learned / no positions, preallocated KV cache, top-k and nucleus sampling.
- Hand-derived attention backward (`src/minigpt/manual_attention.py`), checked against autograd and
  finite differences; full-model finite-difference spot check.
- 46 pytest tests pass (`.venv\Scripts\python -m pytest -q`).
- Data pipeline for TinyShakespeare and TinyStories (validation file, re-split).

## Headline results (all from `experiments/`, stored in `results/`)
- Scaling, TinyStories, 5 sizes, fixed 3.1M tokens: val loss 3.41 -> 2.72 for 57k -> 2.67M non-embedding
  params; power-law fit alpha = 0.059 (s.e. 0.001, 5 points, flagged). `results/scaling.csv`, `results/figures/scaling.png`
- Ablations, TinyShakespeare, 2 seeds: RoPE 3.557 vs learned 3.810 vs no positions 3.904; heads 1/2/4/8
  within seed noise; post-LN unstable (one seed stalled, 4.59). `results/ablations.csv`, `results/figures/ablations.png`
- KV cache: identical greedy outputs; 5.5x (1M params) and 7.1x (3M params) faster at 511 generated
  tokens. `results/kvcache.json`, `results/figures/kvcache.png`
- Samples: `results/samples.md`. Loss curves: `results/figures/loss_curves.png`.

## Left for phase 2
- More seeds (3-5) on all ablations; post-LN warmup/lr sweep; LN-placement stability study.
- Longer runs for RoPE vs learned; token-budget dimension in the scaling sweep; bits-per-byte metric.
- Error bars/CIs in figures once seeds >= 3; generation profiling.
- Technical report (25-40 pages) and one-pager.

## Notes
- Checkpoints (`checkpoints/`) and data (`data/`) are gitignored; rerun scripts to regenerate.
- All timings were taken on a CPU shared with other jobs (3 torch threads).

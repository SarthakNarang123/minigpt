# STATUS: minigpt, end of phase 2 (2026-11-30)

Repo: https://github.com/SarthakNarang123/minigpt

## Deliverables
- Technical report, 27 pages: `report/minigpt-report.pdf` (source `report/report.typ`, `theory.typ`, `results.typ`).
  Every number is generated from `results/` by `report/make_numbers.py` into `report/numbers.typ`.
- One-pager with the Core math band: `onepager/minigpt-onepager.pdf` (source `onepager/onepager.typ`).
- Build: `.venv\Scripts\python experiments\make_figures.py`, `.venv\Scripts\python report\make_numbers.py`,
  `..\_tools\.venv\Scripts\python report\compile.py`.

## Works
- Byte-level BPE (fast trainer verified against a naive one), from-scratch GPT (explicit mask,
  pre/post-LN, RoPE/learned/none, weight tying, KV cache, top-k/top-p), hand-derived attention backward.
- 46 pytest tests pass.

## Headline results (files in `results/`)
- Scaling (TinyStories, 5 sizes, fixed 3.1M tokens): val loss 3.406 -> 2.720; alpha = 0.059 (5 points, flagged). `scaling.csv`
- Ablations (Shakespeare, 3 seeds): RoPE 3.548 ± 0.016, learned 3.800 ± 0.019, none 3.897 ± 0.011 nats;
  heads 1-8 within noise. Baseline 2.267 bits/byte. `ablations.csv`
- Post-LN sweep: 2/12 post-LN runs stalled on the unigram plateau (both at lr 3e-3 / warmup 50); 0/6 pre-LN.
  Warmup 300 fixes it (3.540 vs pre-LN 3.538). `ln_sweep.csv`, `figures/postln_failure.png`
- KV cache: identical output, 5.5x / 7.1x faster at 511 tokens. `kvcache.json`

## Left for phase 3 / future
- Token-budget axis for the scaling sweep; deeper post-LN and per-layer gradient norms; longer RoPE vs learned runs;
  generation profiling.
- Website content.

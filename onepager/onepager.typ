// One-pager for minigpt. Compile from the repo root (after report/make_numbers.py):
//   ..\_tools\.venv\Scripts\python report\compile.py onepager
// Every number comes from results/ through report/numbers.typ. All results are measured on real text.
#import "../../_templates/onepager.typ": *
#import "../report/numbers.typ": *

#show: onepager.with(
  name: "minigpt",
  subtitle: "A From-Scratch GPT and a Measured CPU-Scale Study",
  role: "Solo project",
  focus: ("Transformers", "Tokenization", "Backpropagation", "Scaling laws", "Training stability", "Inference"),
  tools: ("Python", "PyTorch (tensor ops only)", "NumPy", "pytest", "Matplotlib", "Typst"),
  repo: "https://github.com/SarthakNarang123/minigpt",
)

#columns(2, gutter: 14pt)[
  #op-section("Concept")[
    A decoder-only transformer language model and its tokenizer are written from basic PyTorch
    tensor operations. There is no `nn.Transformer`, no fused attention kernel and no Hugging Face.
    I then used them for a controlled study on a shared laptop CPU: how loss scales with model size,
    which architecture choices matter, why post-LN training fails, and what a KV cache buys. All
    runs use real text (TinyShakespeare and a TinyStories subset). Every number below comes from
    a script and a results file in the repo.
  ]

  #op-section("Technical approach")[
    *Tokenizer:* a byte-level BPE whose incremental trainer (inverted pair index) learns exactly the
    same merges as a naive reference. *Model:*
    - attention with an explicit causal mask;
    - pre- or post-LN, GELU MLP and weight tying;
    - RoPE, learned or no positions;
    - a preallocated KV cache, plus top-k and nucleus sampling.

    The attention backward pass is derived and implemented by hand, then checked against autograd
    ($10^(-10)$) and finite differences. #n-tests tests cover causality, cache equivalence for all
    six variants, and RoPE's relative-position property. Experiments use fixed validation
    batches, 3 seeds on key ablations and bits-per-byte conversion.
  ]

  #figure(
    {
      set text(7.2pt)
      let b(t, f: op-shade) = rect(fill: f, stroke: 0.5pt + op-accent, radius: 2pt, inset: 3.5pt, width: 100%, align(center, t))
      grid(columns: (1fr, 8pt, 1fr, 8pt, 1fr), row-gutter: 4pt, align: horizon,
        b[*BPE encode* \ bytes → merges], [→], b[*embed* \ $E_(x_t)$ (+ $P_t$)], [→],
        b(f: rgb("#dde6f5"))[*$L times$ block* \ LN · masked MHA \ (RoPE on $Q, K$) · MLP],
        [], [], [], [], [↓],
        b[*sampler* \ $tau$ · top-k · top-p], [←], b[*logits* \ LN · $E^top$ (tied)], [←],
        b[*KV cache* \ $(B, H, T, d_h)$ / layer],
      )
    },
    caption: [Pipeline. Training uses the top row; generation loops through the KV cache so each step processes one token.],
  )

  #figure(image("../results/figures/scaling.png", width: 82%),
    caption: [TinyStories, 5 sizes, the same 3.1M tokens each: $L prop N^(-#alpha-fit)$. Only 5 points and a fixed budget, so the exponent is descriptive, not a law.])

  #colbreak()

  #op-section("Measured (real text, CPU)")[
    #measured(columns: (1fr, auto), align: (left, right),
      header: ("Result", "Value"),
      [Val loss, 57k → 2.67M params], [#scale-loss-first → #scale-loss-last nats],
      [Power-law exponent $alpha$ (5 pts, flagged)], [#alpha-fit],
      [RoPE / learned / no positions (3 seeds)], [#abl.rope.mean / #abl.learned.mean / #abl.nopos.mean],
      [RoPE gain over learned positions], [#gap-learned nats (s.d. ≤ 0.02)],
      [Head count 1–8, max difference], [#heads-range nats (noise)],
      [Post-LN runs stalled (sweep)], [#post-stalled-total / #post-runs-total],
      [Pre-LN runs stalled], [#pre-stalled-total / #pre-runs-total],
      [Baseline bits per byte (Shakespeare)], [#abl.rope.bpb],
      [KV-cache speed-up at 511 tokens], [#kv-speedup-min-long–#kv-speedup-max× (same output)],
    )
  ]

  #figure(image("../results/figures/ablations.png", width: 100%),
    caption: [Ablations on TinyShakespeare: bars are means, error bars ±1 s.d., dots are seeds. Positional encoding matters a lot; the number of heads does not.])

  #figure(image("../results/figures/ln_sweep.png", width: 74%),
    caption: [Post-LN vs pre-LN across peak learning rate and warmup.])

  #op-section("Findings")[
    *RoPE* beats learned positions by #gap-learned nats, far more than the seed noise. The
    head count makes no difference. *Post-LN* with a short warmup stalled at the unigram-entropy
    plateau in 2 of 3 seeds (the seed with gradient logging escaped with a gradient spike of
    #gn-escape-max). A 300-step warmup fixed it fully (#post-wu300-mean vs pre-LN
    #pre-wu300-mean), whereas lowering the learning rate cost accuracy. Per-step overhead keeps the
    KV-cache speed-up far below the ideal of about 250×.
  ]
]

// Generated samples, read verbatim from results/samples.md (top-k 40, temperature 0.8, seed 0).
#let sample-blocks = read("../results/samples.md").replace("\r", "").split("```text\n").map(b => b.split("```").first())
// Line breaks are shown as " / " (as when quoting verse) so each sample fits in a few lines.
#let excerpt(i, n) = sample-blocks.at(i).trim().split("\n").filter(l => l != "").join(" / ").clusters().slice(0, n).join() + " …"
#block(width: 100%, breakable: false)[
  #grid(columns: (1fr, 1fr), column-gutter: 6pt,
    ..((2, "Sample, TinyShakespeare 434k params (unedited, top-k 40, T = 0.8)"), (5, "Sample, TinyStories 3.1M params (unedited, top-k 40, T = 0.8)")).map(((i, title)) =>
      rect(width: 100%, inset: (x: 5pt, y: 3pt), radius: 2pt, stroke: 0.6pt + op-accent, fill: op-shade)[
        #set par(justify: false, leading: 0.35em, spacing: 0.3em)
        #text(7.6pt, weight: "bold", fill: op-accent, title)

        #text(font: "DejaVu Sans Mono", size: 6.4pt, excerpt(i, 175))
      ]))
]
#core-math(
  widths: (1.15fr, 1.05fr, 1.2fr, 0.8fr),
  ($ O = "softmax"((Q K^top) / sqrt(d_h) + M) V, space M_(i j) = cases(0 & j <= i, -infinity & j > i) $,
   [causal scaled dot-product attention (`model.py`)]),
  ($ chevron.l R_m q, R_n k chevron.r = q^top R_(n-m) k $,
   [RoPE: rotation by $m theta_i$ per pair makes scores depend only on the offset (`model.py`)]),
  ($ (partial cal(L)) / (partial S) = P dot.o (dot(P) - "rowsum"(dot(P) dot.o P)) $,
   [hand-derived softmax-attention backward (`manual_attention.py`)]),
  ($ log L = log a - alpha log N $,
   [power-law fit by least squares (`make_figures.py`)]),
)
#v(-2pt)
#demonstrates[building a modern language model from its equations up, proving each piece
correct with tests (gradients, causality, cache equivalence), and running controlled experiments
with seeds, error bars and stated caveats, including a reproducible training failure, rather
than reporting one flattering number.]

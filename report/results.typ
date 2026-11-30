// Results. Included from report.typ. All numbers come from numbers.typ.
#import "../../_templates/report.typ": note, result-table
#import "numbers.typ": *

= Results

== Training dynamics

#figure(image("../results/figures/loss_curves.png", width: 100%),
  caption: [Training and validation loss for the Shakespeare baseline (left) and the largest
  TinyStories model (right). The training curve is the mean loss over each evaluation interval.],
) <fig-curves>

@fig-curves shows the two regimes the experiments live in. On Shakespeare the 434k-parameter
baseline (seed 0, shown) ends at a validation loss of #base-final-val nats/token, while its training
loss keeps falling to #base-final-train. Over 3 seeds its best validation loss averages
#abl.rope.mean nats/token, or #abl.rope.bpb bits/byte. The gap of about 0.3 nats means the model is
starting to memorize the 411k-token training set after about 5 passes. This is why the ablations
compare *best* validation loss. On TinyStories the largest model sees only 0.65 of an epoch, so
every batch is new data. Its train/validation gap is just #xl-train-gap nats, and its validation
loss is still falling at the end: it is limited by data and steps, not by overfitting.

== Scaling with model size <sec-scaling>

#figure(
  table(columns: 8, align: (left, right, right, right, right, right, right, right),
    table.header([*model*], [$d$], [$L$], [$H$], [*non-emb. params $N$*], [*total params*], [*val loss*], [*bits/byte*]),
    ..for r in scale-rows { (r.name, r.d, r.L, r.H, r.n, r.total, r.loss, r.bpb) },
  ),
  caption: [Scaling sweep on TinyStories (`results/scaling.csv`). Every model trains for 1500 steps
  on the same 3.07M tokens with the same hyperparameters. Loss is the final validation loss.],
) <tab-scale>

#figure(image("../results/figures/scaling.png", width: 72%),
  caption: [Validation loss against non-embedding parameters on log-log axes, with the
  least-squares power-law fit.],
) <fig-scaling>

Following Kaplan et al. (2020), model size is measured by *non-embedding* parameters $N$. Embedding
tables scale with the vocabulary rather than with the model's computation, and at these sizes they
are a large and varying fraction of the total: 63% of the smallest model and 13% of the largest.
I fit a pure power law,
$ L(N) = a N^(-alpha) quad <==> quad log L = log a - alpha log N, $
by ordinary least squares in log-log space. This gives
$ alpha = #alpha-fit quad ("standard error" #alpha-se, R^2 = #alpha-r2 "in log space"). $

The fit is very tight, but the caveats matter more than the tightness:

- *Five points, one seed each.* The standard error is computed from the residuals of a 2-parameter
  fit with 3 degrees of freedom. It measures how straight these five points are, not how reliable
  the exponent would be under re-sampling of seeds or sizes. Dropping any one point moves $alpha$
  only within [#alpha-loo-min, #alpha-loo-max], and the local slopes between consecutive sizes are
  #local-slopes. In this range there is no visible curvature.
- *No irreducible loss.* The usual form is $L = L_infinity + a N^(-alpha)$. With five points,
  fitting three parameters would be badly under-determined. Without $L_infinity$, the fitted
  $alpha$ underestimates the decay of the *reducible* part of the loss if a floor exists.
- *Fixed data, not compute-optimal.* Every model saw the same 3.07M tokens. Larger models are
  further from convergence (@fig-curves: the largest is still improving). This flattens the curve
  at the large end, so the exponent mixes a model-size effect with a training-length effect.
  Compute-optimal analyses (Hoffmann et al., 2022) scale data together with parameters.
- *Not comparable to published exponents.* Kaplan et al. report $alpha_N approx 0.076$ for models
  trained to convergence on web text, with a different tokenizer, depth/width ratios and loss
  floor. The value here is smaller, as one would expect with under-trained large models, but the
  two numbers measure different things. The agreement in order of magnitude should not be read as
  a reproduction.

What the sweep *does* establish is a clean monotone improvement with size at a fixed data budget.
Every $2.5$ to $3 times$ increase in $N$ bought about 0.15 to 0.2 nats. In bits per byte, the
loss fell from #scale-rows.first().bpb to #scale-rows.last().bpb.

== Architecture ablations <sec-ablations>

Each ablation changes exactly one field of the baseline configuration (@tab-hparams) and is trained
from 3 seeds (positional encoding, LN placement) or 2 seeds (head count). Seeds change the
initialization and batch order, but every run is scored on the same validation batches.

#figure(image("../results/figures/ablations.png", width: 100%),
  caption: [Best validation loss per variant. Bars are means, error bars are one sample standard
  deviation across seeds, and dots are individual seeds. The right axis converts to bits per byte
  using the exact byte count of the evaluation batches.],
) <fig-abl>

#figure(
  table(columns: 5, align: (left, center, right, right, right),
    table.header([*variant*], [*seeds*], [*best val loss (mean ± s.d.)*], [*bits/byte*], [*Δ vs baseline*]),
    [baseline (RoPE, pre-LN, 4 heads)], abl.rope.n, [#abl.rope.mean ± #abl.rope.sd], abl.rope.bpb, [–],
    [learned absolute positions], abl.learned.n, [#abl.learned.mean ± #abl.learned.sd], abl.learned.bpb, [+#gap-learned],
    [no positional encoding], abl.nopos.n, [#abl.nopos.mean ± #abl.nopos.sd], abl.nopos.bpb, [+#gap-nopos],
    [post-LN], abl.postln.n, [#abl.postln.mean ± #abl.postln.sd], abl.postln.bpb, [see @sec-ln-results],
    [1 head ($d_h = 96$)], abl.heads1.n, [#abl.heads1.mean ± #abl.heads1.sd], abl.heads1.bpb, [],
    [2 heads ($d_h = 48$)], abl.heads2.n, [#abl.heads2.mean ± #abl.heads2.sd], abl.heads2.bpb, [],
    [8 heads ($d_h = 12$)], abl.heads8.n, [#abl.heads8.mean ± #abl.heads8.sd], abl.heads8.bpb, [],
  ),
  caption: [Ablation summary (`results/ablations.csv`).],
) <tab-abl>

=== Positional encoding

The ordering is unambiguous: *RoPE < learned < none*. RoPE beats learned positions by #gap-learned
nats, and learned positions beat no positional encoding by #gap-nopos-learned nats. The standard
deviations across seeds are 0.01 to 0.02. The RoPE–learned gap is more than 10 times that, and the
learned–none gap about 5 times. Every individual seed preserves the ordering: the worst RoPE seed
(#abl.rope.max) beats the best learned-position seed (#abl.learned.min), and the worst learned seed
(#abl.learned.max) beats the best no-position seed (#abl.nopos.min). Two observations:

- *No positional encoding is far from useless.* The loss without any positional signal is
  #abl.nopos.mean, far below the unigram entropy of #unigram-h nats that a model ignoring context
  would reach. As predicted in @sec-rope, the causal mask by itself leaks enough order information
  for the model to use context (Haviv et al., 2022). The model also still sees *which* tokens
  preceded the current one, which carries most of the information even when their order is
  ambiguous.
- *RoPE's advantage is plausibly about sample efficiency.* Learned positions must learn 128
  separate vectors from data. Each is updated only through gradient signal routed to that
  position, and the relative-offset structure has to be discovered rather than built in. RoPE
  builds translation invariance directly into the attention scores (@eq-rope-rel), so a pattern
  learned at one offset applies at every absolute position. With only 2M training tokens this
  inductive bias is worth a lot. I did not test whether the gap closes with longer training; it is
  listed as future work.

=== Number of heads

Changing the head count from 1 to 8 at fixed width (head dimension 96 down to 12) changes the mean
best loss by at most #heads-range nats, which is within the seed spread. At this width and context
length, *how* the 96 dimensions are partitioned into heads does not matter detectably. This fits
the observation of Michel, Levy & Neubig (2019) that many heads in trained transformers are
redundant, though their setting is very different. One practical difference was not measured
cleanly: more heads mean more, smaller matrix multiplications. On a shared CPU the per-run
throughput was too noisy to quantify this.

== LayerNorm placement and the post-LN failure mode <sec-ln-results>

#figure(image("../results/figures/postln_failure.png", width: 100%),
  caption: [Original setting (peak lr $3 times 10^(-3)$, 50 warmup steps). Left: validation loss;
  stalled runs are dotted, and the dashed grey line is the unigram entropy of the training tokens.
  Right: mean pre-clipping gradient norm per 50-step interval. Only runs from phase 2 logged it.],
) <fig-postln>

*The failure.* In the original ablation setting (peak lr $3 times 10^(-3)$, 50 warmup steps),
#post-wu50-stalled of 3 post-LN seeds got stuck. Their validation loss dropped from the uniform
value $ln 1024 approx 6.93$ to about #stall-plateau nats within 50 steps, then stayed flat. That
value is the unigram entropy of the training tokens (#unigram-h nats), the loss of a model that
predicts token frequencies and ignores context. As shown in the training-objective section of
@sec-model, that predictor is a stationary point for the context-free part of the problem.
Seed 0 sat there for 350 steps and finished at #stall-final nats instead of about 3.55. Seed 2 sat
there for 50 steps and finished at 3.72. Seed 1 never stalled but still finished behind every
pre-LN seed. No pre-LN run stalled in any setting (#pre-stalled-total of #pre-runs-total).

*Classifying stalls.* A run counts as stalled if, for at least one 50-step interval, its validation
loss was within 0.15 nats of the unigram entropy at both ends and changed by less than 0.03. My
first rule was "loss still above 5.0 at step 200". It wrongly flagged all three post-LN runs with
lr $10^(-3)$ and 300 warmup steps, which were simply learning slowly (5.88, 5.53, 5.08, … over the
first evaluations) and never flat. The rule that requires a plateau separates the cases cleanly.
The number of plateau steps for every run is in `results/ln_sweep.csv`.

*What the gradient norm shows.* The seed-2 runs log the global gradient norm before clipping
(@fig-postln, right). In the interval where post-LN sat on the plateau (steps 50 to 100) the mean
norm was #gn-stall, against #gn-pre-same for the pre-LN run in the same interval. The model was in
a flat region, not diverging. In the next interval, where it escaped, the mean norm jumped to
#gn-escape and the largest single-step norm was #gn-escape-max, more than 20 times the clipping
threshold of 1.0. Escape therefore came with large, clipped gradient spikes. This is consistent
with Xiong et al.'s analysis (@sec-ln): post-LN's gradient path to early layers runs through
LayerNorm Jacobians and is badly conditioned when the learning rate is high early in training.
Only one stalled run has gradient logging, so this is an illustration rather than a measured
regularity. The per-layer breakdown needed to locate the problem is listed as future work.

*The remedy: warmup, not a lower learning rate.* The sweep (@fig-lnsweep, @tab-lnsweep)
separates the two standard fixes:

- *Longer warmup at the same peak learning rate (300 steps) removes the failure completely.* No
  post-LN seed stalled. Post-LN reached #post-wu300-mean ± 0.018, statistically indistinguishable
  from pre-LN in the same setting (#pre-wu300-mean, 1 seed) and from the pre-LN baseline
  (#abl.rope.mean). At this depth, post-LN is not worse once it is trained stably.
- *A lower peak learning rate ($10^(-3)$) also prevents stalling, but costs accuracy.* With either
  warmup, the 1000-step budget is no longer enough to train fully: post-LN reaches 3.87 to 3.91
  and pre-LN 3.72 to 3.75. In this regime pre-LN is ahead by about 0.13 to 0.19 nats. The pre-LN
  values are single runs, but the post-LN seeds vary by less than 0.01.

The conclusion matches Xiong et al. (2020) and Liu et al. (2020): post-LN's problem is sensitivity
to large updates *early* in training. Warmup addresses exactly that and leaves the peak learning
rate, and so the final quality, untouched. Pre-LN is robust without that tuning, which is why
modern models use it. The evidence comes from a 3-layer model; deeper post-LN stacks are expected
to be more fragile, and this was not tested.

#figure(image("../results/figures/ln_sweep.png", width: 78%),
  caption: [Best validation loss for pre-LN and post-LN at each (peak lr, warmup) setting. Dots
  are seeds and horizontal lines are means. Post-LN has 3 seeds per setting; pre-LN has 3 at the
  original setting and 1 elsewhere.],
) <fig-lnsweep>

#figure(
  table(columns: 6, align: (left, right, right, center, right, right),
    table.header([*LN*], [*peak lr*], [*warmup*], [*stalled / runs*], [*mean best val*], [*s.d.*]),
    ..for r in sweep { (r.ln + "-LN", r.lr, r.wu, r.stalled + " / " + r.n, r.mean, r.sd) },
  ),
  caption: [LN placement sweep (`results/ln_sweep.csv`). Per-seed values are in the appendix.],
) <tab-lnsweep>

== KV-cache generation speed <sec-kv-results>

#figure(
  table(columns: 6, align: (left, right, right, right, right, center),
    table.header([*model*], [*tokens generated*], [*cache (tok/s)*], [*no cache (tok/s)*], [*speed-up*], [*same output*]),
    ..for r in kv { (r.params, r.n, r.cache, r.nocache, r.speedup + "×", r.same) },
  ),
  caption: [Generation throughput, batch 1, greedy decoding from a 1-token prompt, median of 3
  repeats (`results/kvcache.json`). The models are randomly initialized; speed does not depend on
  the weight values. Context limit 512.],
) <tab-kv>

#figure(image("../results/figures/kvcache.png", width: 70%),
  caption: [Throughput against number of generated tokens (log-log). With the cache, throughput is
  roughly flat; without it, it falls as the context grows.],
) <fig-kv>

The cache works as the analysis in @sec-kv predicts *qualitatively*. Greedy outputs were identical
with and without it in every setting (#kv-all-identical). Cached throughput is nearly independent
of length. Uncached throughput falls steadily, because step $t$ re-processes $t$ tokens. At 511
generated tokens the speed-up is #kv-speedup-min-long$times$ for the 1.06M-parameter model and
#kv-speedup-max$times$ for the 3.06M one.

*Quantitatively*, this is far below the ideal $approx n\/2 approx 250 times$ from counting
floating-point operations. The gap is itself informative. A cached step of the 1M-parameter model
does about $2 dot.c 10^6$ multiply-adds, which takes microseconds of arithmetic, yet it runs at only
about 100 steps per second, so each step costs about 10 ms. That time is dominated by *fixed
per-step overhead*: Python dispatch for each of the dozens of small operations per layer,
allocating the logits, sampling, and `torch.cat` on the output sequence. Overhead is paid equally
with and without the cache. The uncached model is slower only by the *extra* work it does, which
becomes dominant only at long contexts. Larger models shift the balance towards arithmetic. That is
why the 3M-parameter model shows the larger speed-up (#kv-speedup-max$times$ against
#kv-speedup-min-long$times$), and why caching is decisive for real LLMs (Pope et al., 2023). Absolute
tokens/s were measured on a shared CPU and should not be compared with other systems.

== Generated samples

Samples are produced by `experiments/sample.py` with a fixed seed. The complete unedited output is
reproduced in the appendix. Two qualitative points:

- *Greedy decoding loops.* The Shakespeare model repeats "And I'll be awhile" almost verbatim, and
  the TinyStories model repeats "played with his friends". This is the well-known degeneration of
  maximum-likelihood decoding (Holtzman et al., 2020).
- *Truncated sampling (top-k 40 at $tau = 0.8$, or nucleus $p = 0.9$) removes the loops.* The text
  has the right *form* (speaker names in capitals, verse line breaks, "Once upon a time" story
  structure, plausible dialogue punctuation). It is semantically incoherent beyond a phrase or two
  for Shakespeare. For TinyStories it is locally coherent for a few sentences, consistent with its
  much lower loss (#scale-rows.last().bpb vs #abl.rope.bpb bits/byte).

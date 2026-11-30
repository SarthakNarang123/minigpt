// Background and derivations. Included from report.typ.
#import "../../_templates/report.typ": note
#import "numbers.typ": *

= Byte-level BPE tokenization <sec-bpe>

A language model predicts a distribution over a finite vocabulary, so text has to be cut into
tokens first. Two simple choices have opposite problems. Characters (or bytes) give short
vocabularies but long sequences: each prediction carries little information, and the fixed
context window covers little text. Whole words give short sequences but an unbounded vocabulary
and no way to spell a word never seen in training. Byte-Pair Encoding (BPE) sits between the two.
It was introduced as a compression algorithm by Gage (1994) and adapted to subword units for
neural machine translation by Sennrich, Haddow and Birch (2016). GPT-2 (Radford et al., 2019)
made it *byte-level*: the base alphabet is the 256 byte values of UTF-8, so every string can
be encoded and nothing is ever "unknown".

== Training

Let the training text be a byte string. Before learning anything, it is split into *chunks* by a
regular expression (words with an optional leading space, digit runs, punctuation runs and
whitespace runs). Merges never cross a chunk boundary, so no token can fuse the end of one word
with the start of the next. Training then repeats a single step $M$ times:

+ Count every adjacent pair of token ids $(a, b)$ over all chunks.
+ Take the most frequent pair $(a^*, b^*)$ and give it a new id $z = 256 + k$ at step $k$.
+ Replace every occurrence of $(a^*, b^*)$ in every chunk with $z$, scanning left to right
  without overlaps.

The vocabulary ends up with $256 + M$ entries (plus any special tokens). Each token $z$
stands for the byte string $"bytes"(a^*) || "bytes"(b^*)$, so decoding just concatenates bytes.
This makes decoding exactly lossless as long as the pre-tokenizer itself is lossless; a test
checks that `"".join(split(s)) == s` for ASCII, accented, CJK and emoji input.

*Making it fast.* A literal implementation recounts every pair after every merge, which costs
$O(M dot.c |"corpus"|)$. Two observations make it much cheaper:

- *Count unique chunks once.* Natural text has a heavy-tailed but finite set of distinct chunks
  (the word " the" appears thousands of times). Each unique chunk is stored once, with its count
  $c_w$, and pair counts are weighted by $c_w$.
- *Update only affected chunks.* An inverted index maps each pair to the set of chunks that
  contain it. When $(a^*, b^*)$ is merged, only those chunks change. For each one we subtract the
  pair counts of the old id sequence and add those of the new one.

The most frequent pair is found with a linear scan of the pair table and ties are broken by the
smaller pair, which makes training deterministic. A unit test trains both this incremental
trainer and a naive "recount everything" reference on the same text and asserts that the two
learn *identical* merge lists.

== Encoding

To encode new text, each chunk is converted to bytes. Then, repeatedly, among all adjacent pairs
present, the pair learned *earliest* (lowest merge rank) is merged, until no adjacent pair is in
the merge table. Applying merges in rank order reproduces the segmentation the trainer would have
produced. This is also tested: encoding the training text must equal the trainer's final state.
Encoded chunks are memoized, which makes encoding the 17 MB TinyStories training split a matter
of seconds.

*Special tokens.* TinyStories separates stories with the literal string `<|endoftext|>`. It is
registered as a special token: it is removed from the text before training, so merges never
learn pieces of it. During encoding the input is first split on it, and it is mapped to its own
single id.

*Pre-tokenizer.* GPT-2's pattern uses Unicode classes such as `\p{L}` (any letter), which
Python's built-in `re` module does not support. I use an ASCII version of the pattern. Non-ASCII
characters fall into the "other symbol" class. They are still encoded losslessly as bytes; they
simply cannot merge with neighbouring ASCII letters. For the two English corpora used here this
makes no practical difference.

== Compression achieved

#figure(
  table(columns: 5, align: (left, right, right, right, right),
    table.header([*corpus*], [*vocab*], [*train tokens*], [*val tokens*], [*bytes / token (val)*]),
    [TinyShakespeare], sh-vocab, sh-train-tok, sh-val-tok, sh-bpt,
    [TinyStories (subset)], ts-vocab, ts-train-tok, ts-val-tok, ts-bpt,
  ),
  caption: [Tokenizer statistics (`results/data_stats.json`). Each tokenizer is trained only on its
  corpus's training split.],
) <tab-tok>

TinyStories compresses much better (#ts-bpt vs #sh-bpt bytes/token) even though its vocabulary is
only twice as large. Its language is simple and repetitive. Shakespeare's archaic spelling,
names and line structure spread probability mass over many more distinct chunks.

= The transformer, from the equations up <sec-model>

This section derives everything the model code computes. The notation: batch size $B$,
sequence length $T$, model width $d$, number of heads $H$, head width $d_h = d \/ H$, number of
layers $L$ and vocabulary size $V$. All vectors are rows, as in the code.

== Embeddings and output

A token sequence $x_1, dots, x_T$ is mapped to vectors with an embedding matrix
$E in RR^(V times d)$: $h_t^((0)) = E_(x_t)$. With *learned absolute positions* a second table
$P in RR^(T_max times d)$ is added, $h_t^((0)) = E_(x_t) + P_t$. With RoPE or no positional
encoding nothing is added here. After $L$ blocks, a final LayerNorm and a linear map give
logits $z_t = "LN"(h_t^((L))) W_"out"$ with $W_"out" in RR^(d times V)$. The loss is the
mean cross-entropy of the next token:
$ cal(L) = -1/(B T) sum_(b, t) log "softmax"(z_(b,t))_(x_(b,t+1)). $
It is measured in *nats per token*. Dividing by $ln 2$ gives bits per token, and dividing that by
the average number of bytes per token gives *bits per byte*. That is the only form in which
losses from different tokenizers can be compared.

*Weight tying* (Press & Wolf, 2017) sets $W_"out" = E^top$. This saves $V d$ parameters (a large
fraction for small models: #abl.rope.params total parameters for the ablation model, of which
$1024 times 96 = 98,304$ are the shared embedding). It also forces input and output to share one
geometry for tokens. The code assigns the same `Parameter` object to both modules, and a test
checks that they share storage.

== Scaled dot-product attention

For one head, the input $X in RR^(T times d)$ is projected to queries, keys and values,
$Q = X W_Q$, $K = X W_K$ and $V = X W_V$, each $T times d_h$. Attention (Vaswani et al., 2017) is
$ S = (Q K^top) / sqrt(d_h), quad P = "softmax"_"row"(S + M), quad O = P V. $ <eq-attn>

*Why $sqrt(d_h)$.* If the entries of $q$ and $k$ are independent with zero mean and unit variance,
then $q dot.c k = sum_(i=1)^(d_h) q_i k_i$ has variance $d_h$. Without the scaling, wider heads
give larger logits, the softmax saturates towards one-hot, and its gradient vanishes.
Dividing by $sqrt(d_h)$ keeps the logits' variance near 1 whatever the head width.

== Causal masking

A language model may only use the past. The additive mask is
$ M_(i j) = cases(0 & j <= i, -infinity & j > i). $
Since $e^(-infinity) = 0$, row $i$ of $P$ puts zero weight on future positions, and the
probabilities over $j <= i$ still sum to one. In the code the mask is stored as a boolean
upper-triangular matrix (`True` = forbidden) and applied with `masked_fill(mask, -inf)` before
the softmax. No row is ever fully masked, because the diagonal $j = i$ is always allowed, so no
NaNs can appear. The test `test_causality` changes token 7 of an input and checks that the logits
at positions 0 to 6 are unchanged to $10^(-6)$, while later ones do change. It is run for all six
combinations of positional encoding and LN placement.

== Multi-head attention

$H$ heads run in parallel on separate $d_h$-wide slices of the projections. Their outputs are
concatenated back to width $d$ and mixed by an output matrix $W_O$:
$ "MHA"(X) = [O_1, dots, O_H] W_O. $
In code, the three projections are one `Linear(d, 3d)`. The result is reshaped to
$(B, H, T, d_h)$ so that all heads are one batched matrix multiplication. The number of
parameters does *not* depend on $H$; only how the $d$ dimensions are grouped changes. That makes
the head-count ablation a clean comparison at a fixed parameter count.

== Hand-derived backward pass of attention <sec-backward>

PyTorch differentiates @eq-attn automatically. To check that I understand what it computes, the
file `manual_attention.py` implements the backward pass by hand as a `torch.autograd.Function`.
The model can use it with `attn_impl="manual"`. Write $G = (partial cal(L)) / (partial O)$ for
the upstream gradient. All matrices below are per batch element and head.

*Through $O = P V$.* This is a matrix product, so
$ (partial cal(L)) / (partial V) = P^top G, quad (partial cal(L)) / (partial P) = G V^top. $ <eq-dv>

*Through the row softmax.* Take a single row: $p_j = e^(s_j) \/ sum_k e^(s_k)$. Its Jacobian is
$ (partial p_j) / (partial s_i) = p_j (delta_(i j) - p_i), $
because differentiating the numerator gives $delta_(i j) p_j$ and differentiating the denominator
gives $-p_j p_i$. With $g_j = partial cal(L) \/ partial p_j$ the chain rule gives
$ (partial cal(L)) / (partial s_i) = sum_j g_j p_j (delta_(i j) - p_i)
  = p_i (g_i - sum_j g_j p_j). $
In matrix form, with $dot.o$ the elementwise product and the sum taken along each row:
$ (partial cal(L)) / (partial S) = P dot.o (dot(P) - "rowsum"(dot(P) dot.o P)), quad
  dot(P) := (partial cal(L)) / (partial P). $ <eq-dsoftmax>
This costs $O(T^2)$ per row rather than materialising a $T times T$ Jacobian for every row.

*Through the mask.* Masked entries have $p_(i j) = 0$, so @eq-dsoftmax gives them exactly zero
gradient. The mask needs no special handling in the backward pass. This is correct: a constant
$-infinity$ added to a score cannot change the loss.

*Through $S = Q K^top \/ sqrt(d_h)$.*
$ (partial cal(L)) / (partial Q) = 1/sqrt(d_h) (partial cal(L)) / (partial S) K, quad
  (partial cal(L)) / (partial K) = 1/sqrt(d_h) ((partial cal(L)) / (partial S))^top Q. $ <eq-dqk>

The forward pass saves $Q, K, V$ and $P$. Saving $P$ costs $O(T^2)$ memory per head, the same as
autograd's own graph. Memory-efficient kernels avoid this by recomputing $P$ blockwise in the
backward pass; that is not needed at $T = 128$.

#note[*Verification.* Three tests, all in float64:
(1) for random $Q, K, V$, the forward output agrees with the plain implementation to $10^(-12)$ and
all three gradients agree with autograd's to $10^(-10)$;
(2) `torch.autograd.gradcheck` compares the hand-written backward with central finite differences,
using $T_q = 3 < T_k = 5$ (the shape that occurs when decoding with a KV cache);
(3) a full model using the manual attention gives the same loss and the same gradient for every
parameter as the autograd model. A final test perturbs three random entries of *every* parameter
tensor of a tiny model by $plus.minus 10^(-6)$ and checks that the finite-difference slope matches
the backpropagated gradient to $10^(-6)$.]

== Position-wise MLP and GELU

Each block also contains a two-layer MLP applied to each position independently:
$"MLP"(x) = "GELU"(x W_1 + b_1) W_2 + b_2$ with hidden width $4d$. GELU (Hendrycks & Gimpel, 2016)
is $x Phi(x)$, where $Phi$ is the standard normal CDF. It is implemented with GPT-2's tanh
approximation $1/2 x (1 + tanh(sqrt(2\/pi)(x + 0.044715 x^3)))$. The MLP holds about two thirds of
each block's parameters: $8 d^2$ in weights versus $4 d^2$ in the attention projections.

== Layer normalization and its placement <sec-ln>

LayerNorm (Ba, Kiros & Hinton, 2016) normalizes each position's vector over its $d$ features and
then applies a learned gain $gamma$ and bias $beta$:
$ "LN"(x) = gamma dot.o (x - mu) / sqrt(sigma^2 + epsilon) + beta, quad
  mu = 1/d sum_i x_i, quad sigma^2 = 1/d sum_i (x_i - mu)^2. $
There are two standard ways to put it in a residual block:
$ "post-LN:" quad & h' = "LN"(h + "Attn"(h)), quad h'' = "LN"(h' + "MLP"(h')) \
  "pre-LN:"  quad & h' = h + "Attn"("LN"(h)), quad h'' = h' + "MLP"("LN"(h')) $
The original Transformer used post-LN. GPT-2 moved to pre-LN and added one final LN before the
output layer. The difference matters for optimization. In pre-LN the residual stream is a plain
sum $h^((L)) = h^((0)) + sum_ell f_ell(dot.c)$, so
$partial h^((L)) \/ partial h^((ell))$ contains an identity term: every layer gets a direct,
unnormalized gradient path from the loss. In post-LN, every path from the loss to an early layer
passes through $L$ LayerNorm Jacobians. Xiong et al. (2020) analyse this at initialization. They
show that for post-LN the expected gradients of the parameters near the output are large, which is
why post-LN needs a learning-rate warmup to train stably, while pre-LN can train without one.
@sec-ln-results tests this prediction directly.

== Rotary position embedding (RoPE) <sec-rope>

Attention as written in @eq-attn is *permutation-equivariant*: shuffling the inputs shuffles the
outputs in the same way. Without the causal mask it could not tell word order at all. RoPE (Su et
al., 2021) injects position by *rotating* queries and keys by an angle proportional to their
position, so that their dot product depends only on the *offset* between the two positions.

*Two dimensions first.* Treat a 2-d vector as a complex number $q in CC$ and rotate it by
$m theta$ at position $m$: $tilde(q)_m = q e^(i m theta)$, and likewise $tilde(k)_n = k e^(i n theta)$.
The real dot product of two 2-d vectors is $"Re"(a overline(b))$, so
$ chevron.l tilde(q)_m, tilde(k)_n chevron.r = "Re"(q e^(i m theta) overline(k) e^(-i n theta))
  = "Re"(q overline(k) e^(i (m - n) theta)). $ <eq-rope-rel>
The result depends on $m$ and $n$ only through $m - n$. The query/key content enters through
$q overline(k)$ and relative position through the phase.

*General $d_h$.* The $d_h$ dimensions are split into $d_h\/2$ pairs. Pair $i$ is rotated with its
own frequency $theta_i = b^(-2i\/d_h)$ with base $b = 10000$. Low-$i$ pairs rotate quickly and
resolve nearby offsets; high-$i$ pairs rotate slowly and can encode long-range offsets without
wrapping around. The full map is block-diagonal with $2 times 2$ rotation blocks
$ R_m = "diag"(mat(cos m theta_i, -sin m theta_i; sin m theta_i, cos m theta_i))_(i=0)^(d_h\/2-1), quad
  tilde(q)_m = R_m q, quad tilde(k)_n = R_n k, $
and since rotations are orthogonal, $R_m^top R_n = R_(n-m)$, so
$chevron.l R_m q, R_n k chevron.r = q^top R_(n-m) k$. This is the property in @eq-rope-rel, now for
every pair at once.

*Implementation ("rotate half").* Pairing dimension $i$ with $i + d_h\/2$ instead of $2i$ with
$2i+1$ is the same rotation up to a fixed permutation of dimensions. Since $W_Q$ and $W_K$ are
learned, that permutation is absorbed into them. With $cos$ and $sin$ tables of shape
$(T_max, d_h)$, each frequency repeated twice,
$ "rope"(x) = x dot.o cos + "rot"(x) dot.o sin, quad "rot"([x_1, x_2]) = [-x_2, x_1]. $
RoPE is applied to $Q$ and $K$ only, after the projection and before the dot product; values are
not rotated. It adds no parameters. `test_rope_is_relative` checks that
$chevron.l "rope"(q, 5), "rope"(k, 2) chevron.r = chevron.l "rope"(q, 20), "rope"(k, 17) chevron.r$ and
that norms are preserved.

*No positional encoding.* With a causal mask, a model with no positional signal can still learn
something about position. For example, attending uniformly to all visible tokens averages over
$t$ items, so the variance of the result depends on $t$. Haviv et al. (2022) show that such models
remain competitive. This is why "none" is a meaningful ablation and not a broken model.

== Initialization

All linear and embedding weights start as $cal(N)(0, 0.02^2)$ and biases as zero. Following GPT-2,
the output projections of every residual branch ($W_O$ and $W_2$) are scaled down further to
$cal(N)(0, (0.02 \/ sqrt(2L))^2)$. Each of the $2L$ branches adds to the residual stream, so this
keeps the stream's variance at initialization roughly independent of depth.

== KV cache and the cost of generation <sec-kv>

Generation is sequential: to sample token $t+1$ the model needs logits at position $t$. Without
caching, step $t$ runs the full model on all $t$ tokens so far. But under a causal mask the keys
and values of positions $< t$ do not change when token $t$ is appended: row $j$ of $K$ and $V$
depends only on tokens $<= j$. They can therefore be stored and reused. With a *KV cache*, step
$t$ processes one new position. It computes $q_t, k_t, v_t$ in each layer, appends $k_t, v_t$ to
the cache and attends from $q_t$ over the $t$ cached keys.

*Cost.* Per layer, the dense parts (QKV, output projection, MLP) cost $Theta(d^2)$ per position
processed and attention costs $Theta(t d)$ for a query at position $t$. Generating $n$ tokens
therefore costs
$ "no cache:" quad sum_(t=1)^n Theta(t d^2 + t^2 d) = Theta(n^2 d^2 + n^3 d), quad
  "cache:" quad sum_(t=1)^n Theta(d^2 + t d) = Theta(n d^2 + n^2 d) $
per layer. The ideal speed-up grows linearly in $n$, roughly $n\/2$ for the dense part. At batch 1
and these tiny widths, though, each step is dominated by fixed per-call overhead (Python, kernel
launches, small-matrix inefficiency). @sec-kv-results measures how much of the ideal is realised.

*Implementation details.*
- The cache is *preallocated* as $(B, H, T_max, d_h)$ tensors per layer, with a fill pointer.
  Growing it with `torch.cat` would copy the whole cache every step, an $O(n^2)$ cost the cache is
  meant to avoid.
- With a cache, the new queries sit at absolute positions $p, dots, p + T - 1$, where $p$ is the
  number of cached positions. The mask is therefore the slice $M[p : p+T, 0 : p+T]$. RoPE uses the
  angles of absolute positions $p, dots, p+T-1$, and learned positions index $P$ at the same
  offsets.
- When the cache is full ($T_max$ positions), generation resets it and re-encodes the last
  $T_max\/2$ tokens. Positions restart at 0, which stays inside the trained context. A full
  re-encode then happens only every $T_max\/2$ steps.

`test_kv_cache_matches_full_forward` runs a 5-token prefill followed by 11 single-token steps and
checks that the logits equal those of one full forward pass to $10^(-5)$, for all six
architecture variants.

== Parameter and compute accounting <sec-params>

*Parameters.* A pre-LN block with width $d$ contains:
- the QKV projection, $3 d^2 + 3 d$;
- the attention output projection, $d^2 + d$;
- the MLP, $4 d^2 + 4 d$ and $4 d^2 + d$;
- two LayerNorms, $4 d$.

That is $12 d^2 + 13 d$ per block. Adding the final LayerNorm, the non-embedding parameter count is
$ N = L (12 d^2 + 13 d) + 2 d. $ <eq-params>
The embedding adds $V d$ (shared with the output layer when tied), plus $T_max d$ for learned
positions. RoPE adds nothing. @eq-params reproduces the count reported by the code for all five
scaling models exactly (check: #param-formula-ok, computed in `report/make_numbers.py`). At these
sizes the $13 d$ bias and LayerNorm terms are not negligible for the smallest model, so I use the
exact count, not the $12 L d^2$ approximation.

*Compute.* A forward pass costs about $2 N$ multiply-add FLOPs per token for the dense layers,
plus $2 L T d$ for attention scores and weighted sums at context $T$. The output layer adds
$2 V d$. The backward pass costs about twice the forward pass, giving the familiar estimate of
$approx 6 N$ FLOPs per training token (Kaplan et al., 2020). For the ablation baseline
($N approx 3.4 times 10^5$, $V d approx 9.8 times 10^4$, $T = 128$) the dense part dominates, but
the output layer and the attention term are each a sizable fraction. For the smallest scaling
model the vocabulary projection ($V d = 98,304$ with $V = 2048$, $d = 48$) is *larger* than
the 56,640 non-embedding parameters. This is one reason the smallest models are relatively
expensive per unit of loss, and why scaling plots use $N$ rather than total parameters.

== Training objective and its gradient

The cross-entropy of one position, with logits $z$ and target $y$, is
$ell = -z_y + log sum_j e^(z_j)$, and its gradient is
$ (partial ell) / (partial z_j) = "softmax"(z)_j - bb(1)[j = y]. $
Two consequences matter for the experiments. First, the gradient is bounded: each component lies in
$[-1, 1]$, so large gradient norms in a stalled run come from the network's Jacobians, not from the
loss. Second, a model that ignores its input and outputs the *unigram distribution* $p$ of the training
tokens at every position receives an expected logit gradient of
$bb(E)["softmax"(z) - bb(1)_y] = p - p = 0$: among context-free predictors it is a stationary
point, and only gradient signal that depends on the context can move it. Its loss is then
exactly the unigram entropy $H = -sum_v p_v log p_v$, which is #unigram-h nats for the Shakespeare
tokens. This value is a natural plateau. A model that has learned token frequencies but not yet
how to use context sits there, and @sec-ln-results shows post-LN runs doing exactly that.

== Sampling

Given the logits $z$ for the next token, the sampler divides by a temperature $tau$ ($tau -> 0$ is
greedy decoding) and then optionally truncates the distribution:
- *Top-k* (Fan, Lewis & Dauphin, 2018) keeps the $k$ largest logits.
- *Nucleus / top-p* (Holtzman et al., 2020) keeps the smallest set of most-likely tokens whose
  total probability is at least $p$. It sorts the probabilities, takes cumulative sums $c_j$, and
  removes token $j$ if $c_j - p_j >= p$ (that is, if the mass *before* it already reaches $p$).
  The most likely token is therefore always kept. The removal mask is scattered back to vocabulary
  order.

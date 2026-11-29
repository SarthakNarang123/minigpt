"""Tests for the transformer, KV cache, sampling, and the hand-written attention backward."""

import itertools
import math

import pytest
import torch

from minigpt.manual_attention import manual_attention
from minigpt.model import GPT, GPTConfig, KVCache, apply_rope, rope_tables
from minigpt.sampling import generate, sample_next, top_k_filter, top_p_filter

VARIANTS = list(itertools.product(["learned", "rope", "none"], ["pre", "post"]))


def tiny(**kw) -> GPTConfig:
    base = dict(vocab_size=50, block_size=16, n_layer=2, n_head=2, d_model=16)
    base.update(kw)
    return GPTConfig(**base)


@pytest.mark.parametrize("pos,ln", VARIANTS)
def test_causality(pos, ln):
    """Changing token t must not change the logits at positions < t."""
    torch.manual_seed(0)
    m = GPT(tiny(pos_encoding=pos, ln_placement=ln)).eval()
    x = torch.randint(0, 50, (2, 12))
    y = x.clone()
    y[:, 7] = (y[:, 7] + 1) % 50
    lx, _ = m(x)
    ly, _ = m(y)
    assert torch.allclose(lx[:, :7], ly[:, :7], atol=1e-6)
    assert not torch.allclose(lx[:, 7:], ly[:, 7:], atol=1e-6)


@pytest.mark.parametrize("pos,ln", VARIANTS)
def test_kv_cache_matches_full_forward(pos, ln):
    """Prefill + one-token-at-a-time decoding must give the same logits as one full pass."""
    torch.manual_seed(0)
    m = GPT(tiny(pos_encoding=pos, ln_placement=ln)).eval()
    x = torch.randint(0, 50, (3, 16))
    full, _ = m(x)
    cache = KVCache(m.cfg, 3)
    parts = [m(x[:, :5], cache=cache)[0]]
    for t in range(5, 16):
        parts.append(m(x[:, t : t + 1], cache=cache)[0])
    inc = torch.cat(parts, dim=1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_greedy_generation_same_with_and_without_cache():
    torch.manual_seed(0)
    m = GPT(tiny(pos_encoding="rope")).eval()
    prompt = torch.randint(0, 50, (2, 4))
    a = generate(m, prompt, 30, temperature=0.0, use_cache=False)
    b = generate(m, prompt, 30, temperature=0.0, use_cache=True)
    # The first block_size tokens are computed identically. After that the two
    # strategies use different windows (sliding vs cache rebuild), so only the
    # in-window part is required to match.
    assert torch.equal(a[:, :16], b[:, :16])
    assert b.shape == (2, 34)


def test_weight_tying_and_param_count():
    m = GPT(tiny())
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()
    total = sum(p.numel() for p in m.parameters())
    assert m.num_params(non_embedding=False) == total
    assert m.num_params() == total - 50 * 16 - 16 * 16  # minus token and position embeddings
    untied = GPT(tiny(tie_weights=False))
    assert untied.num_params(non_embedding=False) == total + 50 * 16


def test_rope_is_relative():
    """<rope(q, m), rope(k, n)> depends only on m - n."""
    torch.manual_seed(0)
    cos, sin = rope_tables(8, 32)
    q, k = torch.randn(8), torch.randn(8)

    def score(m, n):
        qm = apply_rope(q.view(1, 1, 1, 8), cos[m : m + 1], sin[m : m + 1])
        kn = apply_rope(k.view(1, 1, 1, 8), cos[n : n + 1], sin[n : n + 1])
        return (qm * kn).sum().item()

    assert math.isclose(score(5, 2), score(20, 17), rel_tol=1e-5)
    assert math.isclose(score(3, 3), score(0, 0), rel_tol=1e-5)
    # Rotation preserves norms.
    q5 = apply_rope(q.view(1, 1, 1, 8), cos[5:6], sin[5:6])
    assert torch.allclose(q5.norm(), q.norm(), atol=1e-5)


# ---------------------------------------------------------------------- #
# Hand-written attention backward
# ---------------------------------------------------------------------- #
def _qkv(T=6, S=6, D=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda n: torch.randn(2, 3, n, D, generator=g, dtype=torch.float64, requires_grad=True)
    q, k, v = mk(T), mk(S), mk(S)
    mask = torch.triu(torch.ones(T, S, dtype=torch.bool), diagonal=1 + S - T)
    return q, k, v, mask


def _reference(q, k, v, mask):
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, -1) @ v


def test_manual_attention_forward_and_backward_match_autograd():
    q, k, v, mask = _qkv()
    upstream = torch.randn(2, 3, 6, 4, dtype=torch.float64)
    out_m = manual_attention(q, k, v, mask)
    grads_m = torch.autograd.grad(out_m, (q, k, v), upstream)
    out_r = _reference(q, k, v, mask)
    grads_r = torch.autograd.grad(out_r, (q, k, v), upstream)
    assert torch.allclose(out_m, out_r, atol=1e-12)
    for gm, gr in zip(grads_m, grads_r):
        assert torch.allclose(gm, gr, atol=1e-10)


def test_manual_attention_gradcheck_finite_differences():
    """torch.autograd.gradcheck compares our backward to central finite differences."""
    q, k, v, mask = _qkv(T=3, S=5, D=2, seed=1)  # T < S: the decode-with-cache case
    assert torch.autograd.gradcheck(lambda a, b, c: manual_attention(a, b, c, mask), (q, k, v))


def test_model_with_manual_attention_matches_autograd_model():
    torch.manual_seed(0)
    m_auto = GPT(tiny(pos_encoding="rope")).double()
    m_man = GPT(tiny(pos_encoding="rope", attn_impl="manual")).double()
    m_man.load_state_dict(m_auto.state_dict())
    x = torch.randint(0, 50, (2, 10))
    _, la = m_auto(x, x)
    _, lm = m_man(x, x)
    la.backward()
    lm.backward()
    assert torch.allclose(la, lm, atol=1e-12)
    for (n, pa), (_, pm) in zip(m_auto.named_parameters(), m_man.named_parameters()):
        assert torch.allclose(pa.grad, pm.grad, atol=1e-10), n


def test_full_model_gradient_against_finite_differences():
    """Spot-check d(loss)/d(param) for a few entries of every parameter tensor."""
    torch.manual_seed(0)
    m = GPT(tiny(attn_impl="manual")).double()
    x = torch.randint(0, 50, (2, 8))
    _, loss = m(x, x)
    loss.backward()
    eps = 1e-6
    g = torch.Generator().manual_seed(0)
    for name, p in m.named_parameters():
        flat = p.data.view(-1)
        for i in torch.randint(0, flat.numel(), (3,), generator=g).tolist():
            old = flat[i].item()
            flat[i] = old + eps
            lp = m(x, x)[1].item()
            flat[i] = old - eps
            lm = m(x, x)[1].item()
            flat[i] = old
            numeric = (lp - lm) / (2 * eps)
            assert abs(numeric - p.grad.view(-1)[i].item()) < 1e-6, name


# ---------------------------------------------------------------------- #
# Sampling
# ---------------------------------------------------------------------- #
def test_top_k_filter():
    logits = torch.tensor([[1.0, 5.0, 3.0, 4.0]])
    out = top_k_filter(logits, 2)
    assert torch.isinf(out[0, [0, 2]]).all() and torch.isfinite(out[0, [1, 3]]).all()


def test_top_p_filter_keeps_smallest_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()
    kept = torch.isfinite(top_p_filter(logits, 0.75))
    assert kept.tolist() == [[True, True, False, False]]  # 0.5 + 0.3 >= 0.75
    kept = torch.isfinite(top_p_filter(logits, 0.1))
    assert kept.tolist() == [[True, False, False, False]]  # top token always kept
    # Works when the vocabulary is not already sorted.
    kept = torch.isfinite(top_p_filter(logits[:, [3, 1, 0, 2]], 0.75))
    assert kept.tolist() == [[False, True, True, False]]


def test_sample_next_greedy_and_seeded():
    logits = torch.tensor([[0.0, 2.0, 1.0]])
    assert sample_next(logits, temperature=0.0).item() == 1
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    a = [sample_next(logits, generator=g1).item() for _ in range(20)]
    b = [sample_next(logits, generator=g2).item() for _ in range(20)]
    assert a == b
    assert all(sample_next(logits, top_k=1).item() == 1 for _ in range(10))


def test_model_can_overfit_a_single_batch():
    torch.manual_seed(0)
    m = GPT(tiny(pos_encoding="rope"))
    x = torch.randint(0, 50, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for _ in range(200):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1

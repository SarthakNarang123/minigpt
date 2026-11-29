"""Next-token sampling (temperature, top-k, nucleus/top-p) and generation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minigpt.model import GPT, KVCache


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the ``k`` largest logits per row; set the rest to -inf."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]  # k-th largest value
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filtering (Holtzman et al., 2020, "The Curious Case of Neural
    Text Degeneration"): keep the smallest set of tokens whose probabilities
    sum to at least ``p``; set the rest to -inf.

    The most likely token is always kept, so the result is never empty.
    """
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = probs.cumsum(dim=-1)
    # Remove a token if the mass *before* it already reaches p.
    remove_sorted = (cum - probs) >= p
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token id per row from (B, V) logits. ``temperature == 0`` means greedy."""
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Autoregressively extend ``idx`` (B, T) by ``max_new_tokens`` tokens.

    Without cache: every step re-runs the model on the last ``block_size``
    tokens (cost grows with context length).

    With cache: the prompt is processed once ("prefill"), then each step feeds
    only the newest token. When the cache is full, it is rebuilt from the most
    recent ``block_size // 2`` tokens, so positions are re-assigned from 0;
    this keeps the amortized cost low and stays within the trained context.
    """
    model.eval()
    block = model.cfg.block_size
    if not use_cache:
        for _ in range(max_new_tokens):
            logits, _ = model(idx[:, -block:])
            nxt = sample_next(logits[:, -1], temperature, top_k, top_p, generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    cache = KVCache(model.cfg, idx.size(0), device=idx.device)
    logits, _ = model(idx[:, -block:], cache=cache)  # prefill
    for i in range(max_new_tokens):
        nxt = sample_next(logits[:, -1], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
        if i == max_new_tokens - 1:
            break
        if cache.length >= block:
            cache.reset()
            logits, _ = model(idx[:, -(block // 2):], cache=cache)
        else:
            logits, _ = model(nxt, cache=cache)
    return idx

"""Scaled dot-product attention with a hand-derived backward pass.

Forward (per batch element and head; Q is T x D, K and V are S x D):

    S = Q K^T / sqrt(D)                (T x S scores)
    S[mask] = -inf                     (causal: query i cannot see key j > i)
    P = softmax(S, along rows)         (T x S attention weights)
    O = P V                            (T x D output)

Backward, given the upstream gradient dO = dL/dO:

    dV = P^T dO                                   (from O = P V)
    dP = dO V^T                                   (from O = P V)
    dS = P * (dP - rowsum(dP * P))                (softmax Jacobian, see below)
    dQ = dS K / sqrt(D)
    dK = dS^T Q / sqrt(D)

Softmax Jacobian: for one row, p_j = exp(s_j) / sum_k exp(s_k), so
dp_j/ds_i = p_j (delta_ij - p_i). Then
dL/ds_i = sum_j dL/dp_j * p_j (delta_ij - p_i) = p_i (dp_i - sum_j dp_j p_j).
Masked entries have p = 0, so their gradient is automatically 0; no separate
masking is needed in the backward pass.

``tests/test_manual_attention.py`` checks this against PyTorch autograd and
against finite differences (``torch.autograd.gradcheck``) in float64.
"""

from __future__ import annotations

import math

import torch


class ManualAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(mask, float("-inf"))
        # Numerically stable softmax: subtract the row max before exp.
        scores = scores - scores.amax(dim=-1, keepdim=True)
        p = scores.exp()
        p = p / p.sum(dim=-1, keepdim=True)
        ctx.save_for_backward(q, k, v, p)
        ctx.scale = scale
        return p @ v

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        q, k, v, p = ctx.saved_tensors
        scale = ctx.scale
        d_v = p.transpose(-2, -1) @ d_out
        d_p = d_out @ v.transpose(-2, -1)
        d_s = p * (d_p - (d_p * p).sum(dim=-1, keepdim=True))
        d_q = (d_s @ k) * scale
        d_k = (d_s.transpose(-2, -1) @ q) * scale
        return d_q, d_k, d_v, None  # no gradient for the boolean mask


def manual_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention with our own backward. ``mask`` is True where attention is forbidden."""
    return ManualAttentionFn.apply(q, k, v, mask)

"""Decoder-only transformer (GPT-style), written from basic PyTorch ops.

No ``nn.Transformer``, ``nn.MultiheadAttention`` or
``F.scaled_dot_product_attention`` is used: attention is computed explicitly
as ``softmax(QK^T / sqrt(d) + mask) V`` so every step is visible.

Options studied in the experiments (see ``GPTConfig``):

* ``pos_encoding``: ``"learned"`` absolute embeddings (GPT-2), ``"rope"``
  rotary embeddings (Su et al., 2021, RoFormer), or ``"none"``. With a causal
  mask a model can still infer position without any encoding (Haviv et al.,
  2022, "Transformer Language Models without Positional Encodings Still Learn
  Positional Information"), so "none" is a meaningful ablation, not a bug.
* ``ln_placement``: ``"pre"`` (LayerNorm inside the residual branch, as in
  GPT-2) or ``"post"`` (after the residual add, as in the original
  Transformer, Vaswani et al., 2017).
* ``n_head``: number of attention heads at fixed model width.
* ``attn_impl``: ``"autograd"`` (plain ops, PyTorch differentiates them) or
  ``"manual"`` (our own hand-derived backward pass, ``minigpt.manual_attention``).

Generation uses a key/value cache (``KVCache``): keys and values of past
positions are stored so each new token costs one forward pass over a single
position instead of the whole context.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.manual_attention import manual_attention


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128  # maximum context length
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    mlp_ratio: int = 4  # hidden width of the MLP = mlp_ratio * d_model
    dropout: float = 0.0
    pos_encoding: str = "learned"  # "learned" | "rope" | "none"
    ln_placement: str = "pre"  # "pre" | "post"
    tie_weights: bool = True  # share token embedding and output projection
    attn_impl: str = "autograd"  # "autograd" | "manual"
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.pos_encoding not in ("learned", "rope", "none"):
            raise ValueError(f"unknown pos_encoding {self.pos_encoding!r}")
        if self.ln_placement not in ("pre", "post"):
            raise ValueError(f"unknown ln_placement {self.ln_placement!r}")
        if self.attn_impl not in ("autograd", "manual"):
            raise ValueError(f"unknown attn_impl {self.attn_impl!r}")
        if self.pos_encoding == "rope" and (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("RoPE needs an even head dimension")

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- #
# Rotary position embedding
# ---------------------------------------------------------------------- #
def rope_tables(head_dim: int, max_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (max_len, head_dim).

    Dimension pair ``(i, i + head_dim/2)`` at position ``m`` is rotated by the
    angle ``m * base^(-2i/head_dim)``. Low ``i`` rotate fast, high ``i`` slowly.
    """
    half = head_dim // 2
    inv_freq = base ** (-torch.arange(half, dtype=torch.float32) * 2 / head_dim)  # (half,)
    angles = torch.arange(max_len, dtype=torch.float32)[:, None] * inv_freq[None, :]  # (L, half)
    angles = torch.cat([angles, angles], dim=-1)  # (L, head_dim)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape (B, H, T, D) by position-dependent angles.

    Uses the "rotate half" layout (pairs are ``(i, i + D/2)``), which is
    mathematically the same rotation as RoFormer's interleaved layout up to a
    fixed permutation of dimensions. ``cos``/``sin`` have shape (T, D).

    Key property (tested): ``<rope(q, m), rope(k, n)>`` depends only on ``m - n``.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


# ---------------------------------------------------------------------- #
# KV cache
# ---------------------------------------------------------------------- #
class KVCache:
    """Preallocated per-layer key/value storage for incremental decoding.

    Shapes: ``k[l]`` and ``v[l]`` are (B, H, block_size, head_dim). ``length``
    is the number of positions already filled. Preallocating avoids the
    quadratic cost of ``torch.cat`` on every step.
    """

    def __init__(self, cfg: GPTConfig, batch_size: int, device=None, dtype=torch.float32) -> None:
        hd = cfg.d_model // cfg.n_head
        shape = (batch_size, cfg.n_head, cfg.block_size, hd)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layer)]
        self.length = 0
        self.capacity = cfg.block_size

    def reset(self) -> None:
        self.length = 0


# ---------------------------------------------------------------------- #
# Layers
# ---------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.attn_impl = cfg.attn_impl
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # Q, K, V in one matmul
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)  # output projection W_O
        self.dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Explicit causal mask: mask[i, j] = True where query i may NOT see key j (j > i).
        mask = torch.triu(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, D): each head gets its own D-dim slice.
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        past = cache.length if cache is not None else 0  # absolute position of x[:, 0]
        if rope is not None:
            cos, sin = rope[0][past : past + T], rope[1][past : past + T]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            # Write this step's keys/values, then attend over everything so far.
            cache.k[layer_idx][:, :, past : past + T] = k
            cache.v[layer_idx][:, :, past : past + T] = v
            k = cache.k[layer_idx][:, :, : past + T]
            v = cache.v[layer_idx][:, :, : past + T]

        # Query rows are absolute positions past..past+T-1, key columns 0..past+T-1.
        mask = self.mask[past : past + T, : past + T]

        if self.attn_impl == "manual":
            y = manual_attention(q, k, v, mask)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)  # (B, H, T, T_total)
            scores = scores.masked_fill(mask, float("-inf"))
            att = F.softmax(scores, dim=-1)
            att = self.dropout(att)
            y = att @ v  # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.mlp_ratio * cfg.d_model)
        self.proj = nn.Linear(cfg.mlp_ratio * cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GELU with the tanh approximation, as in GPT-2.
        return self.dropout(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.pre = cfg.ln_placement == "pre"
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, rope, cache=None, layer_idx=0):
        if self.pre:
            # Pre-LN: the residual stream x is never normalized directly, so
            # gradients flow through the identity path unchanged.
            x = x + self.attn(self.ln1(x), rope, cache, layer_idx)
            x = x + self.mlp(self.ln2(x))
        else:
            # Post-LN: normalize after each residual addition.
            x = self.ln1(x + self.attn(x, rope, cache, layer_idx))
            x = self.ln2(x + self.mlp(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos_encoding == "learned" else None
        if cfg.pos_encoding == "rope":
            cos, sin = rope_tables(cfg.d_model // cfg.n_head, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        # Post-LN blocks already end in a LayerNorm, so the final LN is only needed for pre-LN.
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.ln_placement == "pre" else nn.Identity()
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            # Weight tying (Press & Wolf, 2017): the output layer reuses the
            # embedding matrix, saving vocab_size * d_model parameters.
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # GPT-2 style: scale residual-branch output projections by 1/sqrt(2 * n_layer)
        # so the residual stream's variance does not grow with depth at init.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        """Parameter count. ``non_embedding`` excludes token and position
        embeddings (the convention of Kaplan et al., 2020, for scaling laws).
        With tied weights the output head shares the token embedding, so it is
        excluded too."""
        n = sum(p.numel() for p in self.parameters())  # parameters() de-duplicates tied weights
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
            if not self.cfg.tie_weights:
                n -= self.lm_head.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits.

        Args:
            idx: (B, T) token ids.
            targets: optional (B, T) ids; if given, the mean cross-entropy is returned.
            cache: optional KVCache; ``idx`` is then treated as positions
                ``cache.length .. cache.length + T - 1`` and the cache is advanced.

        Returns:
            (logits of shape (B, T, vocab_size), loss or None)
        """
        B, T = idx.shape
        past = cache.length if cache is not None else 0
        if past + T > self.cfg.block_size:
            raise ValueError(f"sequence length {past + T} exceeds block_size {self.cfg.block_size}")
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(past, past + T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        rope = (self.rope_cos, self.rope_sin) if self.cfg.pos_encoding == "rope" else None
        for i, block in enumerate(self.blocks):
            x = block(x, rope, cache, i)
        if cache is not None:
            cache.length += T
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

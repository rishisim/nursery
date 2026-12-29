"""Core Transformer primitives: RMSNorm, QK-Norm, 8-aligned SwiGLU, isotropic 3D-RoPE.

All rotary position embeddings apply exact pairwise 2D rotations with
``repeat_interleave(2, dim=-1)`` (avoiding the half-split/interleave mismatch
fixed in V-JEPA 2 PR #15) and use identical integer-patch spatial frequencies
along height and width (zero width-stretching) so portrait 256x144 models
transfer zero-shot to square evaluation grids.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def align_multiple_of_8(dim: int) -> int:
    """Round a hidden dimension up to the nearest multiple of 8."""
    return ((int(dim) + 7) // 8) * 8


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization evaluated in fp32 for bf16 stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class SwiGLUFFN(nn.Module):
    """8-aligned SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = align_multiple_of_8(round(dim * 8 / 3))
        else:
            hidden_dim = align_multiple_of_8(hidden_dim)
        self.hidden_dim = hidden_dim
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(gate) * val))


def _rotate_pairs(x: Tensor) -> Tensor:
    """Rotate contiguous even/odd pairs: (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply pairwise 2D rotary embeddings to ``x`` of shape ``(..., seq, head_dim)``."""
    x_f = x.float()
    out = x_f * cos.float() + _rotate_pairs(x_f) * sin.float()
    return out.to(dtype=x.dtype)


class RoPE1D(nn.Module):
    """1D rotary positional embedding with pairwise ``repeat_interleave(2, dim=-1)``."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE1D requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Compute ``(cos, sin)`` of shape ``(*positions.shape, head_dim)``."""
        angles = positions.to(dtype=torch.float32)[..., None] * self.inv_freq
        cos = torch.cos(angles).repeat_interleave(2, dim=-1)
        sin = torch.sin(angles).repeat_interleave(2, dim=-1)
        return cos, sin


class IsotropicRoPE3D(nn.Module):
    """Isotropic 3D rotary embedding over integer ``(t, h, w)`` patch coordinates.

    Splits ``head_dim`` into ``(d_t, d_h, d_w)`` with strictly equal spatial
    allocation ``d_h == d_w`` and identical base frequencies along ``h`` and ``w``.
    Because spatial coordinates are raw integer patch indices (never stretched
    to ``[0, 1]``), patch spacing is identical in portrait (16x9) and square
    (14x14) grids for zero-shot resolution/aspect transfer.
    """

    def __init__(
        self,
        head_dim: int,
        *,
        base_spatial: float = 10000.0,
        base_temporal: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0 or head_dim < 6:
            raise ValueError(f"IsotropicRoPE3D requires even head_dim >= 6, got {head_dim}")
        # Allocate 3/8 to H, 3/8 to W (strictly equal, even), and remainder to T (even).
        d_spatial = ((head_dim * 3 // 8) // 2) * 2
        d_temporal = head_dim - 2 * d_spatial
        if d_temporal < 2 or d_temporal % 2 != 0:
            d_spatial = ((head_dim // 3) // 2) * 2
            d_temporal = head_dim - 2 * d_spatial
        self.head_dim = head_dim
        self.d_t = d_temporal
        self.d_h = d_spatial
        self.d_w = d_spatial

        inv_t = 1.0 / (base_temporal ** (torch.arange(0, self.d_t, 2, dtype=torch.float32) / self.d_t))
        inv_s = 1.0 / (base_spatial ** (torch.arange(0, self.d_h, 2, dtype=torch.float32) / self.d_h))
        self.register_buffer("inv_freq_t", inv_t, persistent=False)
        self.register_buffer("inv_freq_s", inv_s, persistent=False)

    def forward(
        self,
        pos_t: Tensor,
        pos_h: Tensor,
        pos_w: Tensor,
        non_spatial_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(cos, sin)`` of shape ``(*pos_shape, head_dim)``.

        When ``non_spatial_mask`` (bool tensor broadcastable to ``pos_t.shape``)
        is provided, masked tokens receive temporal-only rotation with identity
        spatial rotation (``cos_h = cos_w = 1``, ``sin_h = sin_w = 0``), matching
        V-JEPA 2 ``ACRoPEAttention`` for action and extra-sensory tokens.
        """
        ang_t = pos_t.to(dtype=torch.float32)[..., None] * self.inv_freq_t
        ang_h = pos_h.to(dtype=torch.float32)[..., None] * self.inv_freq_s
        ang_w = pos_w.to(dtype=torch.float32)[..., None] * self.inv_freq_s

        cos_t = torch.cos(ang_t).repeat_interleave(2, dim=-1)
        sin_t = torch.sin(ang_t).repeat_interleave(2, dim=-1)
        cos_h = torch.cos(ang_h).repeat_interleave(2, dim=-1)
        sin_h = torch.sin(ang_h).repeat_interleave(2, dim=-1)
        cos_w = torch.cos(ang_w).repeat_interleave(2, dim=-1)
        sin_w = torch.sin(ang_w).repeat_interleave(2, dim=-1)

        if non_spatial_mask is not None:
            ns_mask = torch.broadcast_to(
                non_spatial_mask.to(device=pos_t.device, dtype=torch.bool),
                pos_t.shape,
            )[..., None]
            ones_s = torch.ones_like(cos_h)
            zeros_s = torch.zeros_like(sin_h)
            cos_h = torch.where(ns_mask, ones_s, cos_h)
            sin_h = torch.where(ns_mask, zeros_s, sin_h)
            cos_w = torch.where(ns_mask, ones_s, cos_w)
            sin_w = torch.where(ns_mask, zeros_s, sin_w)

        cos = torch.cat([cos_t, cos_h, cos_w], dim=-1)
        sin = torch.cat([sin_t, sin_h, sin_w], dim=-1)
        return cos, sin


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, RoPE, 8-aligned SwiGLU, and residual scaling."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        layer_id: int,
        mlp_hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if layer_id < 1:
            raise ValueError(f"layer_id must be >= 1, got {layer_id}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.layer_id = layer_id
        self.residual_scale = 1.0 / math.sqrt(2.0 * float(layer_id))

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.attn_drop = dropout

        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUFFN(dim, hidden_dim=mlp_hidden_dim, dropout=dropout)

    def forward(
        self,
        x: Tensor,
        *,
        rope: tuple[Tensor, Tensor] | None = None,
        attn_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (B, L, H, D_h)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, L, D_h)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            if cos.ndim == 2:
                # (L, D_h) -> (1, 1, L, D_h)
                cos = cos[None, None, :, :]
                sin = sin[None, None, :, :]
            elif cos.ndim == 3:
                # (B, L, D_h) -> (B, 1, L, D_h)
                cos = cos[:, None, :, :]
                sin = sin[:, None, :, :]
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        q = q.to(dtype=v.dtype)
        k = k.to(dtype=v.dtype)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=is_causal and (attn_mask is None),
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.dim)
        x = x + self.residual_scale * self.proj(attn_out)
        x = x + self.residual_scale * self.mlp(self.norm2(x))
        return x

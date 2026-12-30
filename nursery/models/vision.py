"""Causal Asymmetric K-Frame 3D-RoPE Vision Encoder (ViT-B canonical scale).

Key design invariants:
1. ZERO IMU or action inputs anywhere in the Vision Encoder (guarantees zero
   test-time distribution shift when extra sensors are unplugged).
2. Strict separation between:
   - ``encode_dense(frames)``: block-causal across the frames passed to it
     (``0 .. K-2`` for leak-free past context ``H_past`` in world carving, or
     ``K = 1`` via ``encode_image_zero_shot`` for isolated target frame ``f_K``
     with zero past-frame attention so ``Z_target`` can never copy past frames).
   - ``encode_masked(frames, visible_future_idx)``: physically omits the 90%
     masked patches of frame K-1 from the input sequence so the 10% visible
     patches of frame K-1 can never attend to masked tokens in Game ② (Visual Track).
3. Portrait ``256x144`` canonical resolution (``16x9 = 144`` patches/frame at
   ``patch_size=16``) with isotropic 3D-RoPE that transfers zero-shot to any
   square/arbitrary ``(H, W)`` multiple of ``patch_size``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from nursery.models.blocks import IsotropicRoPE3D, RMSNorm, TransformerBlock


@dataclass(frozen=True)
class VisionEncoderConfig:
    """Canonical ViT-B Vision Encoder configuration."""

    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    patch_size: int = 16
    in_channels: int = 3
    proj_dim: int = 768
    align_dim: int = 512
    dropout: float = 0.0
    grad_checkpointing: bool = False


def build_grid_coords(
    num_frames: int,
    grid_h: int,
    grid_w: int,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return flattened integer ``(pos_t, pos_h, pos_w)`` coordinates of length ``K*H_p*W_p``."""
    t = torch.arange(num_frames, device=device, dtype=torch.long)
    h = torch.arange(grid_h, device=device, dtype=torch.long)
    w = torch.arange(grid_w, device=device, dtype=torch.long)
    gt, gh, gw = torch.meshgrid(t, h, w, indexing="ij")
    return gt.reshape(-1), gh.reshape(-1), gw.reshape(-1)


def build_block_causal_mask(pos_t: Tensor) -> Tensor:
    """Return boolean attention mask ``(L, L)`` where query ``i`` attends to key ``j`` iff ``t_j <= t_i``."""
    return pos_t[:, None] >= pos_t[None, :]


def sample_future_patch_mask(
    batch_size: int,
    num_patches: int,
    *,
    visible_ratio: float = 0.10,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample per-clip disjoint ``(visible_idx, masked_idx)`` for future frame ``f_K``."""
    if not (0.0 < visible_ratio < 1.0):
        raise ValueError(f"visible_ratio must be in (0, 1), got {visible_ratio}")
    n_vis = max(1, min(num_patches - 1, round(num_patches * visible_ratio)))
    noise = torch.rand(batch_size, num_patches, device=device, generator=generator)
    perm = torch.argsort(noise, dim=-1)
    visible_idx = torch.sort(perm[:, :n_vis], dim=-1).values
    masked_idx = torch.sort(perm[:, n_vis:], dim=-1).values
    return visible_idx, masked_idx


class CausalVideoEncoder(nn.Module):
    """Causal K-Frame 3D-RoPE ViT with ``H -> Projector -> Z`` and alignment projection."""

    def __init__(self, config: VisionEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or VisionEncoderConfig()
        c = self.config
        if c.embed_dim % c.num_heads != 0:
            raise ValueError(f"embed_dim ({c.embed_dim}) must be divisible by num_heads ({c.num_heads})")

        self.patch_embed = nn.Conv2d(
            c.in_channels,
            c.embed_dim,
            kernel_size=c.patch_size,
            stride=c.patch_size,
            bias=True,
        )
        self.rope_3d = IsotropicRoPE3D(c.embed_dim // c.num_heads)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    c.embed_dim,
                    c.num_heads,
                    layer_id=idx + 1,
                    dropout=c.dropout,
                )
                for idx in range(c.depth)
            ]
        )
        self.final_norm = RMSNorm(c.embed_dim)

        # Projector H -> Z (mathematical boundary for SIGReg + SADL).
        self.projector = nn.Sequential(
            nn.Linear(c.embed_dim, c.proj_dim, bias=False),
            RMSNorm(c.proj_dim),
            nn.SiLU(),
            nn.Linear(c.proj_dim, c.proj_dim, bias=False),
        )
        # Lightweight alignment head for Causal Norton (Track 3).
        self.align_proj = nn.Linear(c.embed_dim, c.align_dim, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.patch_embed.weight, std=0.02)
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def patchify_frames(self, frames: Tensor) -> tuple[Tensor, int, int]:
        """Convert ``(B, K, C, H, W)`` into patch embeddings ``(B, K, P, D)`` plus ``(H_p, W_p)``."""
        if frames.ndim != 5:
            raise ValueError(f"Expected 5D frames (B, K, C, H, W), got {tuple(frames.shape)}")
        bsz, num_frames, ch, height, width = frames.shape
        if num_frames < 1:
            raise ValueError(f"Expected K >= 1 frames, got {num_frames}")
        ps = self.config.patch_size
        if height % ps != 0 or width % ps != 0:
            raise ValueError(f"Frame size ({height}x{width}) must be divisible by patch_size={ps}")
        x = frames.reshape(bsz * num_frames, ch, height, width)
        x = self.patch_embed(x)  # (B*K, D, H_p, W_p)
        grid_h, grid_w = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # (B*K, P, D)
        return x.reshape(bsz, num_frames, grid_h * grid_w, self.config.embed_dim), grid_h, grid_w

    def _run_blocks(
        self,
        tokens: Tensor,
        pos_t: Tensor,
        pos_h: Tensor,
        pos_w: Tensor,
        attn_mask: Tensor | None,
        *,
        layer: int = -1,
    ) -> Tensor:
        n_blocks = len(self.blocks)
        if layer < -1 or layer >= n_blocks:
            raise ValueError(f"layer must be -1 or in [0, {n_blocks - 1}], got {layer}")
        target_idx = n_blocks - 1 if layer < 0 else layer
        rope = self.rope_3d(pos_t, pos_h, pos_w)
        x = tokens
        use_ckpt = self.training and self.config.grad_checkpointing and x.requires_grad
        for idx, blk in enumerate(self.blocks):
            if use_ckpt:
                x = grad_checkpoint(
                    lambda inp, b=blk: b(inp, rope=rope, attn_mask=attn_mask),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(x, rope=rope, attn_mask=attn_mask)
            if idx == target_idx:
                break
        return self.final_norm(x) if layer < 0 else x

    def encode_dense(self, frames: Tensor, *, layer: int = -1) -> dict[str, Tensor]:
        """Run leak-free dense block-causal pass over all ``K`` frames.

        Returns:
            ``h``: ``(B, K, P, D_v)`` encoder features (``h[:, :K-1]`` has zero future leak)
            ``z``: ``(B, K, P, D_z)`` projector features
            ``clip_embed``: ``(B, D_align)`` L2-normalized pooled clip embedding
            ``grid_hw``: ``(2,)`` tensor ``[H_p, W_p]``
        """
        patches, grid_h, grid_w = self.patchify_frames(frames)
        bsz, num_frames, num_patches, dim = patches.shape
        tokens = patches.reshape(bsz, num_frames * num_patches, dim)

        pos_t, pos_h, pos_w = build_grid_coords(num_frames, grid_h, grid_w, device=frames.device)
        attn_mask = None if num_frames == 1 else build_block_causal_mask(pos_t)

        h_flat = self._run_blocks(tokens, pos_t, pos_h, pos_w, attn_mask, layer=layer)
        h = h_flat.reshape(bsz, num_frames, num_patches, dim)
        z = self.projector(h)
        pooled = h.mean(dim=(1, 2))
        clip_embed = F.normalize(self.align_proj(pooled).float(), dim=-1)

        return {
            "h": h,
            "z": z,
            "clip_embed": clip_embed,
            "grid_hw": torch.tensor([grid_h, grid_w], device=frames.device, dtype=torch.long),
        }

    def encode_masked(
        self,
        frames: Tensor,
        visible_future_idx: Tensor,
    ) -> dict[str, Tensor]:
        """Run physically masked pass for Game ② (Visual Track).

        Only past frames ``0 .. K-2`` (100% visible) and the selected visible
        patches ``visible_future_idx`` (e.g. 10%) of frame ``K-1`` enter the
        Vision Encoder. The remaining 90% masked tokens of frame ``K-1`` are
        physically omitted from the sequence so zero attention leakage is possible.
        """
        patches, grid_h, grid_w = self.patchify_frames(frames)
        bsz, num_frames, num_patches, dim = patches.shape
        if num_frames < 2:
            raise ValueError("encode_masked requires at least K >= 2 frames")
        if visible_future_idx.shape[0] != bsz:
            raise ValueError("visible_future_idx batch size must match frames")

        n_vis = visible_future_idx.shape[1]
        past_tokens = patches[:, : num_frames - 1].reshape(bsz, (num_frames - 1) * num_patches, dim)

        idx_expand = visible_future_idx.unsqueeze(-1).expand(bsz, n_vis, dim)
        vis_future_tokens = torch.gather(patches[:, num_frames - 1], dim=1, index=idx_expand)
        tokens = torch.cat([past_tokens, vis_future_tokens], dim=1)

        # Build per-sample 3D coordinates (t, h, w) for past + visible future patches.
        past_t, past_h, past_w = build_grid_coords(num_frames - 1, grid_h, grid_w, device=frames.device)
        past_t_b = past_t.unsqueeze(0).expand(bsz, -1)
        past_h_b = past_h.unsqueeze(0).expand(bsz, -1)
        past_w_b = past_w.unsqueeze(0).expand(bsz, -1)

        fut_t_b = torch.full((bsz, n_vis), num_frames - 1, device=frames.device, dtype=torch.long)
        fut_h_b = torch.div(visible_future_idx, grid_w, rounding_mode="floor")
        fut_w_b = visible_future_idx % grid_w

        pos_t = torch.cat([past_t_b, fut_t_b], dim=1)  # (B, L_vis)
        pos_h = torch.cat([past_h_b, fut_h_b], dim=1)
        pos_w = torch.cat([past_w_b, fut_w_b], dim=1)

        # Block-causal temporal mask is identical across all batch items because
        # every item has (K-1)*P past tokens followed by n_vis tokens at t=K-1.
        attn_mask = build_block_causal_mask(pos_t[0])
        h_vis = self._run_blocks(tokens, pos_t, pos_h, pos_w, attn_mask)

        return {
            "h_vis": h_vis,
            "pos_t": pos_t,
            "pos_h": pos_h,
            "pos_w": pos_w,
            "grid_hw": torch.tensor([grid_h, grid_w], device=frames.device, dtype=torch.long),
        }

    def encode_image_zero_shot(self, images: Tensor, *, layer: int = -1) -> dict[str, Tensor]:
        """Unplugged single-image encoding (``(B, 3, H, W)`` -> ``K=1``) for square/portrait evals."""
        if images.ndim != 4:
            raise ValueError(f"Expected 4D images (B, C, H, W), got {tuple(images.shape)}")
        out = self.encode_dense(images.unsqueeze(1), layer=layer)
        return {
            "h": out["h"][:, 0],
            "z": out["z"][:, 0],
            "clip_embed": out["clip_embed"],
            "grid_hw": out["grid_hw"],
        }

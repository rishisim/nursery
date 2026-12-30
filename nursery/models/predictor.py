"""Shallow 4-layer Action-Conditioned World Predictor (deleted at test time).

Supports:
- Game ① (Forward): past ``H_dense[:, :K-1]`` + continuous ``Δa`` tokens ->
  predict all ``P`` masked tokens of ``f_K`` in projector space ``Z``.
- Game ② (Visual Track — BabyZWM mode): physically masked ``H_vis`` (past + 10%
  of ``f_K``) + learned null action tokens -> predict the 90% masked tokens of ``f_K``.
- Optional Pilot Check 1: throwaway lightweight Pixel-Patch Anchor head.
- Optional Pilot Check 2: throwaway Game ③ Inverse head predicting per-transition
  action statistics from unmasked ``H_dense`` with ``Δa`` hidden.
- Clean ``None`` hook for optional extra sensory latents (``v2`` Audio / ``Regime B`` Tactile).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from nursery.models.blocks import IsotropicRoPE3D, RMSNorm, TransformerBlock


@dataclass(frozen=True)
class PredictorConfig:
    """Configuration for the 4-layer World Predictor."""

    vision_dim: int = 768
    proj_dim: int = 768
    pred_dim: int = 384
    depth: int = 4
    num_heads: int = 6
    patch_size: int = 16
    in_channels: int = 3
    action_channels: int = 9
    dropout: float = 0.0
    use_pixel_anchor: bool = False
    use_inverse_head: bool = False
    use_audio_prediction: bool = False
    audio_proj_dim: int = 384


def patchify_rgb_targets(frames_k: Tensor, patch_size: int) -> Tensor:
    """Convert target frame ``(B, C, H, W)`` into per-patch normalized targets ``(B, P, C*ps*ps)``."""
    bsz, ch, height, width = frames_k.shape
    grid_h = height // patch_size
    grid_w = width // patch_size
    x = frames_k.reshape(bsz, ch, grid_h, patch_size, grid_w, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(bsz, grid_h * grid_w, ch * patch_size * patch_size)
    # Per-patch zero-mean/unit-std normalization (MAE/BabyZWM style) for sharp local edges.
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / torch.sqrt(var + 1e-6)


def compute_transition_action_targets(action: Tensor, num_transitions: int) -> Tensor:
    """Summarize ``(B, C_a, L_a)`` into ``(B, K-1, 2*C_a)`` per-transition mean & std targets."""
    _, _, length = action.shape
    if num_transitions <= 0:
        raise ValueError("num_transitions must be positive")
    edges = torch.linspace(0, length, num_transitions + 1, device=action.device)
    targets = []
    for i in range(num_transitions):
        lo = int(edges[i].item())
        hi = max(lo + 1, int(edges[i + 1].item()))
        seg = action[:, :, lo:hi].float()
        seg_mean = seg.mean(dim=-1)
        seg_std = seg.std(dim=-1, unbiased=False)
        targets.append(torch.cat([seg_mean, seg_std], dim=-1))
    return torch.stack(targets, dim=1)  # (B, K-1, 2*C_a)


class WorldPredictor(nn.Module):
    """4-layer Transformer World Predictor over visual context, Δa tokens, and masked queries."""

    def __init__(self, config: PredictorConfig | None = None) -> None:
        super().__init__()
        self.config = config or PredictorConfig()
        c = self.config
        if c.pred_dim % c.num_heads != 0:
            raise ValueError(f"pred_dim ({c.pred_dim}) must be divisible by num_heads ({c.num_heads})")

        self.ctx_in = nn.Linear(c.vision_dim, c.pred_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.action_type_embed = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
        nn.init.trunc_normal_(self.action_type_embed, std=0.02)
        self.extra_sensory_type_embed = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
        nn.init.trunc_normal_(self.extra_sensory_type_embed, std=0.02)

        self.rope_3d = IsotropicRoPE3D(c.pred_dim // c.num_heads)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    c.pred_dim,
                    c.num_heads,
                    layer_id=idx + 1,
                    dropout=c.dropout,
                )
                for idx in range(c.depth)
            ]
        )
        self.final_norm = RMSNorm(c.pred_dim)
        self.out_proj = nn.Linear(c.pred_dim, c.proj_dim, bias=False)

        self.pixel_anchor_head: nn.Module | None = None
        if c.use_pixel_anchor:
            self.pixel_anchor_head = nn.Linear(
                c.pred_dim,
                c.in_channels * c.patch_size * c.patch_size,
                bias=True,
            )

        self.inverse_head: nn.Module | None = None
        if c.use_inverse_head:
            self.inverse_head = nn.Sequential(
                nn.Linear(2 * c.vision_dim, c.pred_dim, bias=False),
                RMSNorm(c.pred_dim),
                nn.SiLU(),
                nn.Linear(c.pred_dim, 2 * c.action_channels, bias=True),
            )

        self.a2v_mask_token: nn.Parameter | None = None
        self.a2v_out_proj: nn.Linear | None = None
        self.audio_mask_token: nn.Parameter | None = None
        self.audio_out_proj: nn.Linear | None = None
        if c.use_audio_prediction:
            self.a2v_mask_token = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
            nn.init.trunc_normal_(self.a2v_mask_token, std=0.02)
            self.a2v_out_proj = nn.Linear(c.pred_dim, c.proj_dim, bias=False)
            self.audio_mask_token = nn.Parameter(torch.zeros(1, 1, c.pred_dim))
            nn.init.trunc_normal_(self.audio_mask_token, std=0.02)
            self.audio_out_proj = nn.Linear(c.pred_dim, c.audio_proj_dim, bias=False)

    def build_rope_coords(
        self,
        *,
        ctx_pos_t: Tensor,
        ctx_pos_h: Tensor,
        ctx_pos_w: Tensor,
        n_act: int,
        target_pos_t: Tensor,
        target_pos_h: Tensor,
        target_pos_w: Tensor,
        n_ext: int = 0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Build 3D coordinates and ``non_spatial_mask`` for the predictor sequence.

        Action and extra-sensory tokens span ``[0.0, float(max_t)]`` cleanly via
        ``torch.linspace`` (never overflowing ``K - 1``) and are flagged in
        ``non_spatial_mask`` so they receive identity spatial rotation.
        """
        bsz = ctx_pos_t.shape[0]
        device = ctx_pos_t.device
        if target_pos_t.shape[1] == 0:
            raise ValueError("target_pos_t must contain at least one target token")
        ctx_t_f = ctx_pos_t.to(dtype=torch.float32)
        tgt_t_f = target_pos_t.to(dtype=torch.float32)
        if ctx_t_f.shape[1] > 0:
            max_t = torch.maximum(ctx_t_f.amax(dim=1, keepdim=True), tgt_t_f.amax(dim=1, keepdim=True))
        else:
            max_t = tgt_t_f.amax(dim=1, keepdim=True)

        act_t = torch.linspace(0.0, 1.0, n_act, device=device, dtype=torch.float32).unsqueeze(0) * max_t
        act_hw = torch.zeros((bsz, n_act), device=device, dtype=torch.long)

        pos_t_parts = [ctx_t_f, act_t]
        pos_h_parts = [ctx_pos_h, act_hw]
        pos_w_parts = [ctx_pos_w, act_hw]
        non_spatial_parts = [
            torch.zeros((bsz, ctx_pos_t.shape[1]), device=device, dtype=torch.bool),
            torch.ones((bsz, n_act), device=device, dtype=torch.bool),
        ]

        if n_ext > 0:
            ext_t = torch.linspace(0.0, 1.0, n_ext, device=device, dtype=torch.float32).unsqueeze(0) * max_t
            ext_hw = torch.zeros((bsz, n_ext), device=device, dtype=torch.long)
            pos_t_parts.append(ext_t)
            pos_h_parts.append(ext_hw)
            pos_w_parts.append(ext_hw)
            non_spatial_parts.append(torch.ones((bsz, n_ext), device=device, dtype=torch.bool))

        pos_t_parts.append(tgt_t_f)
        pos_h_parts.append(target_pos_h)
        pos_w_parts.append(target_pos_w)
        non_spatial_parts.append(torch.zeros((bsz, target_pos_t.shape[1]), device=device, dtype=torch.bool))

        return (
            torch.cat(pos_t_parts, dim=1),
            torch.cat(pos_h_parts, dim=1),
            torch.cat(pos_w_parts, dim=1),
            torch.cat(non_spatial_parts, dim=1),
        )

    def forward(
        self,
        *,
        ctx_h: Tensor,
        ctx_pos_t: Tensor,
        ctx_pos_h: Tensor,
        ctx_pos_w: Tensor,
        action_tokens: Tensor,
        target_pos_t: Tensor,
        target_pos_h: Tensor,
        target_pos_w: Tensor,
        extra_sensory_tokens: Tensor | None = None,
        return_pixel_pred: bool = True,
    ) -> dict[str, Tensor]:
        """Predict masked target patch latents ``z_pred`` of shape ``(B, N_target, D_z)``.

        Args:
            ctx_h: ``(B, L_ctx, D_v)`` visible visual encoder tokens.
            ctx_pos_t/h/w: ``(B, L_ctx)`` integer 3D coordinates for context tokens.
            action_tokens: ``(B, T_act, D_pred)`` continuous Δa (Game ①) or null tokens (Game ②).
            target_pos_t/h/w: ``(B, N_target)`` integer 3D coordinates for masked target queries.
            extra_sensory_tokens: Optional ``(B, T_ext, D_pred)`` hook for v2 Audio / Regime B Tactile.
        """
        bsz = ctx_h.shape[0]
        n_act = action_tokens.shape[1]
        n_target = target_pos_t.shape[1]
        if n_target == 0:
            raise ValueError("WorldPredictor.forward requires at least one target token")

        ctx_tok = self.ctx_in(ctx_h)
        act_tok = action_tokens + self.action_type_embed
        mask_queries = self.mask_token.expand(bsz, n_target, -1)

        parts = [ctx_tok, act_tok]
        n_ext = 0
        if extra_sensory_tokens is not None:
            n_ext = extra_sensory_tokens.shape[1]
            parts.append(extra_sensory_tokens + self.extra_sensory_type_embed)
        else:
            # Keep extra_sensory_type_embed in the autograd graph with exact zero gradient
            # so DDP (find_unused_parameters=False) completes reduction cleanly in v1.
            mask_queries = mask_queries + 0.0 * self.extra_sensory_type_embed
        parts.append(mask_queries)

        seq = torch.cat(parts, dim=1)
        pos_t, pos_h, pos_w, non_spatial_mask = self.build_rope_coords(
            ctx_pos_t=ctx_pos_t,
            ctx_pos_h=ctx_pos_h,
            ctx_pos_w=ctx_pos_w,
            n_act=n_act,
            target_pos_t=target_pos_t,
            target_pos_h=target_pos_h,
            target_pos_w=target_pos_w,
            n_ext=n_ext,
        )

        rope = self.rope_3d(pos_t, pos_h, pos_w, non_spatial_mask=non_spatial_mask)
        x = seq
        for blk in self.blocks:
            x = blk(x, rope=rope, attn_mask=None)
        x = self.final_norm(x)

        h_pred = x[:, -n_target:]
        z_pred = self.out_proj(h_pred)
        out: dict[str, Tensor] = {"z_pred": z_pred, "h_pred": h_pred}
        if return_pixel_pred and self.pixel_anchor_head is not None:
            out["pixel_pred"] = self.pixel_anchor_head(h_pred)
        return out

    def predict_inverse_action(self, h_dense: Tensor) -> Tensor:
        """Game ③ Inverse head: predict ``(B, K-1, 2*C_a)`` from unmasked ``H_dense``."""
        if self.inverse_head is None:
            raise RuntimeError("Inverse head is disabled (use_inverse_head=False)")
        # Frame-pooled adjacent pairs: (B, K-1, 2*D_v), strictly hiding Δa from input.
        frame_pool = h_dense.mean(dim=2)  # (B, K, D_v)
        pairs = torch.cat([frame_pool[:, :-1], frame_pool[:, 1:]], dim=-1)
        return self.inverse_head(pairs)

    def predict_video_from_audio(
        self,
        *,
        audio_tokens: Tensor,
        target_pos_t: Tensor,
        target_pos_h: Tensor,
        target_pos_w: Tensor,
    ) -> dict[str, Tensor]:
        """Game ④ (Audio -> Video): predict future visual patch latents from audio alone (zero visual input).

        Uses dedicated ``a2v_mask_token`` and ``a2v_out_proj`` so zero-vision unconditional
        queries never pollute Game ①/②'s visual ``mask_token`` or ``out_proj``.
        """
        if self.a2v_mask_token is None or self.a2v_out_proj is None:
            raise RuntimeError("Audio prediction head is disabled (use_audio_prediction=False)")
        n_target = int(target_pos_t.shape[1])
        if n_target <= 0:
            raise ValueError("predict_video_from_audio requires at least one target token")

        bsz, n_aud, _ = audio_tokens.shape
        device = audio_tokens.device

        aud_tok = audio_tokens + self.extra_sensory_type_embed
        vid_queries = self.a2v_mask_token.expand(bsz, n_target, -1)
        vid_queries = vid_queries + 0.0 * self.action_type_embed + 0.0 * self.mask_token

        tgt_t_f = target_pos_t.to(dtype=torch.float32)
        max_t = tgt_t_f.amax(dim=1, keepdim=True)
        aud_t = torch.linspace(0.0, 1.0, n_aud, device=device, dtype=torch.float32).unsqueeze(0) * max_t
        aud_hw = torch.zeros((bsz, n_aud), device=device, dtype=torch.long)

        pos_t = torch.cat([aud_t, tgt_t_f], dim=1)
        pos_h = torch.cat([aud_hw, target_pos_h], dim=1)
        pos_w = torch.cat([aud_hw, target_pos_w], dim=1)
        non_spatial_mask = torch.cat(
            [
                torch.ones((bsz, n_aud), device=device, dtype=torch.bool),
                torch.zeros((bsz, n_target), device=device, dtype=torch.bool),
            ],
            dim=1,
        )

        rope = self.rope_3d(pos_t, pos_h, pos_w, non_spatial_mask=non_spatial_mask)
        x = torch.cat([aud_tok, vid_queries], dim=1)
        for blk in self.blocks:
            x = blk(x, rope=rope, attn_mask=None)
        x = self.final_norm(x)

        h_vid_pred = x[:, -n_target:]
        z_vid_pred = self.a2v_out_proj(h_vid_pred)
        return {"z_video_pred": z_vid_pred, "h_video_pred": h_vid_pred}

    def predict_audio_from_video(
        self,
        *,
        ctx_h: Tensor,
        ctx_pos_t: Tensor,
        ctx_pos_h: Tensor,
        ctx_pos_w: Tensor,
        action_tokens: Tensor,
        num_audio_tokens: int,
    ) -> dict[str, Tensor]:
        """Game ④ (Video -> Audio): predict masked audio latents with audio hidden from input."""
        if self.audio_mask_token is None or self.audio_out_proj is None:
            raise RuntimeError("Audio prediction head is disabled (use_audio_prediction=False)")
        if num_audio_tokens <= 0:
            raise ValueError(f"num_audio_tokens must be > 0, got {num_audio_tokens}")

        bsz = ctx_h.shape[0]
        device = ctx_h.device
        n_act = action_tokens.shape[1]

        ctx_tok = self.ctx_in(ctx_h)
        act_tok = action_tokens + self.action_type_embed
        aud_queries = self.audio_mask_token.expand(bsz, num_audio_tokens, -1)
        aud_queries = aud_queries + 0.0 * self.extra_sensory_type_embed + 0.0 * self.mask_token

        ctx_t_f = ctx_pos_t.to(dtype=torch.float32)
        max_t = (
            ctx_t_f.amax(dim=1, keepdim=True)
            if ctx_t_f.shape[1] > 0
            else torch.ones((bsz, 1), device=device, dtype=torch.float32)
        )
        act_t = torch.linspace(0.0, 1.0, n_act, device=device, dtype=torch.float32).unsqueeze(0) * max_t
        aud_t = (
            torch.linspace(0.0, 1.0, num_audio_tokens, device=device, dtype=torch.float32).unsqueeze(0) * max_t
        )
        act_hw = torch.zeros((bsz, n_act), device=device, dtype=torch.long)
        aud_hw = torch.zeros((bsz, num_audio_tokens), device=device, dtype=torch.long)

        pos_t = torch.cat([ctx_t_f, act_t, aud_t], dim=1)
        pos_h = torch.cat([ctx_pos_h, act_hw, aud_hw], dim=1)
        pos_w = torch.cat([ctx_pos_w, act_hw, aud_hw], dim=1)
        non_spatial_mask = torch.cat(
            [
                torch.zeros((bsz, ctx_pos_t.shape[1]), device=device, dtype=torch.bool),
                torch.ones((bsz, n_act + num_audio_tokens), device=device, dtype=torch.bool),
            ],
            dim=1,
        )

        rope = self.rope_3d(pos_t, pos_h, pos_w, non_spatial_mask=non_spatial_mask)
        x = torch.cat([ctx_tok, act_tok, aud_queries], dim=1)
        for blk in self.blocks:
            x = blk(x, rope=rope, attn_mask=None)
        x = self.final_norm(x)

        h_aud_pred = x[:, -num_audio_tokens:]
        z_aud_pred = self.audio_out_proj(h_aud_pred)
        return {"z_audio_pred": z_aud_pred, "h_audio_pred": h_aud_pred}

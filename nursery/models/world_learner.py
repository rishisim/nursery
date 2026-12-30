"""Factorized Predictive Embodied World Learner (Core v1 + clean v2/Regime B hooks).

Composes:
- ``vision``: Causal K-Frame 3D-RoPE ViT (zero IMU inputs -> zero unplugged shift)
- ``action_encoder``: Predictor-only continuous 1D-Conv over 200 Hz Δa (matched FLOPs across 5 arms)
- ``predictor``: 4-layer World Predictor for Game ① (Forward), Game ② (Visual Track),
  optional Pilot Check 1 (Pixel-Patch Anchor), and optional Pilot Check 2 (Game ③ Inverse)
- ``language``: Optional Pure Causal LM (``None`` in Stage 1 World Carving, active in Stage 2 Joint)
- Clean ``None`` hooks for future extensions with zero redesign:
  - ``audio_encoder`` (v2 Raw Audio)
  - ``tactile_encoder`` (Regime B Tactile/Force)
  - ``caption_decoder`` (optional Norton-gated cross-attention caption decoder)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nursery.models.action_encoder import ActionEncoder, ActionEncoderConfig
from nursery.models.audio_encoder import AudioEncoder, AudioEncoderConfig
from nursery.models.language import CausalLanguageEncoder, LanguageEncoderConfig
from nursery.models.predictor import (
    PredictorConfig,
    WorldPredictor,
    compute_transition_action_targets,
    patchify_rgb_targets,
)
from nursery.models.vision import (
    CausalVideoEncoder,
    VisionEncoderConfig,
    build_grid_coords,
    sample_future_patch_mask,
)


@dataclass(frozen=True)
class WorldLearnerConfig:
    """Top-level Factorized Predictive architecture config."""

    vision: VisionEncoderConfig = field(default_factory=VisionEncoderConfig)
    action: ActionEncoderConfig = field(default_factory=ActionEncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    language: LanguageEncoderConfig | None = None
    audio: AudioEncoderConfig | None = None
    game2_visible_ratio: float = 0.10
    detach_pred_target: bool = False
    detach_a2v_target: bool = True
    detach_audio_target: bool = False


class EmbodiedWorldLearner(nn.Module):
    """Canonical Core v1 / v2 Factorized Predictive Learner."""

    def __init__(
        self,
        config: WorldLearnerConfig | None = None,
        *,
        audio_encoder: nn.Module | None = None,
        tactile_encoder: nn.Module | None = None,
        caption_decoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config or WorldLearnerConfig()
        c = self.config

        self.vision = CausalVideoEncoder(c.vision)
        self.action_encoder = ActionEncoder(c.action)
        self.predictor = WorldPredictor(c.predictor)
        self.language: CausalLanguageEncoder | None = (
            CausalLanguageEncoder(c.language) if c.language is not None else None
        )

        # Dedicated sensory encoders & Norton-gated captioning extension hooks.
        self.audio_encoder: nn.Module | None = (
            audio_encoder
            if audio_encoder is not None
            else (AudioEncoder(c.audio) if c.audio is not None else None)
        )
        self.tactile_encoder: nn.Module | None = tactile_encoder
        self.caption_decoder: nn.Module | None = caption_decoder

    def extract_prediction_target(self, frames: Tensor) -> dict[str, Tensor]:
        """Encode target frame ``f_K`` from ``f_K``'s pixels alone (zero past-frame attention).

        Accepts ``frames`` of shape ``(N_clips, K, 3, H, W)`` (extracting ``frames[:, -1]``)
        or single target images ``(N_clips, 3, H, W)``. Passing *only* ``f_K`` into
        ``vision.encode_image_zero_shot`` keeps past frames ``f_1 .. f_{K-1}`` physically
        outside the target computation graph, eliminating past-copy target shortcuts.
        """
        if frames.ndim == 5:
            if frames.shape[1] < 1:
                raise ValueError(f"Expected K >= 1 frames, got {frames.shape[1]}")
            target_img = frames[:, -1]
        elif frames.ndim == 4:
            target_img = frames
        else:
            raise ValueError(f"Expected 4D or 5D frames, got {tuple(frames.shape)}")
        return self.vision.encode_image_zero_shot(target_img)

    def forward_world_carving(
        self,
        frames: Tensor,
        action: Tensor,
        *,
        extra_sensory_tokens: Tensor | None = None,
        audio_tokens: Tensor | None = None,
        audio_targets: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Run Track 1 (Games ①–②, optional Pilot Checks 1–2, and Game ④ Video <-> Audio).

        Args:
            frames: ``(N_clips, K, 3, H, W)`` float tensor.
            action: ``(N_clips, 9, L_a)`` continuous action/control tensor.
        """
        n_clips, num_frames, _, _, _ = frames.shape
        if num_frames < 2:
            raise ValueError(f"World carving requires K >= 2 frames, got {num_frames}")

        # Pass 1a: Block-causal context pass strictly over past frames 0 .. K-2 (zero future access).
        past = self.vision.encode_dense(frames[:, : num_frames - 1])
        h_past = past["h"]  # (N, K-1, P, D_v)
        z_past = past["z"]  # (N, K-1, P, D_z)
        grid_h = int(past["grid_hw"][0].item())
        grid_w = int(past["grid_hw"][1].item())
        num_patches = grid_h * grid_w

        # Pass 1b: Isolated 2D target pass on future frame K-1 ONLY (zero past-frame attention).
        target = self.extract_prediction_target(frames)
        h_target = target["h"]  # (N, P, D_v)
        z_target_raw = target["z"]  # (N, P, D_z)

        h_dense = torch.cat([h_past, h_target.unsqueeze(1)], dim=1)  # (N, K, P, D_v)
        z_dense = torch.cat([z_past, z_target_raw.unsqueeze(1)], dim=1)  # (N, K, P, D_z)
        clip_embed = F.normalize(self.vision.align_proj(h_dense.mean(dim=(1, 2))).float(), dim=-1)

        z_target_full = z_target_raw.detach() if self.config.detach_pred_target else z_target_raw

        # Coordinates for past (0..K-2) and full future frame (K-1).
        past_t, past_h, past_w = build_grid_coords(num_frames - 1, grid_h, grid_w, device=frames.device)
        past_t_b = past_t.unsqueeze(0).expand(n_clips, -1)
        past_h_b = past_h.unsqueeze(0).expand(n_clips, -1)
        past_w_b = past_w.unsqueeze(0).expand(n_clips, -1)

        _, fut_h_1, fut_w_1 = build_grid_coords(1, grid_h, grid_w, device=frames.device)
        fut_t_b = torch.full((n_clips, num_patches), num_frames - 1, device=frames.device, dtype=torch.long)
        fut_h_b = fut_h_1.unsqueeze(0).expand(n_clips, -1)
        fut_w_b = fut_w_1.unsqueeze(0).expand(n_clips, -1)

        if audio_tokens is not None and extra_sensory_tokens is not None:
            game1_extra: Tensor | None = torch.cat([audio_tokens, extra_sensory_tokens], dim=1)
        elif audio_tokens is not None:
            game1_extra = audio_tokens
        else:
            game1_extra = extra_sensory_tokens

        # Game ① (Forward): past 100% visible + Δa (+ optional extra sensory) -> predict 100% masked f_K.
        action_tokens = self.action_encoder(action)
        ctx_game1 = h_past.reshape(n_clips, (num_frames - 1) * num_patches, -1)
        pred_game1 = self.predictor(
            ctx_h=ctx_game1,
            ctx_pos_t=past_t_b,
            ctx_pos_h=past_h_b,
            ctx_pos_w=past_w_b,
            action_tokens=action_tokens,
            target_pos_t=fut_t_b,
            target_pos_h=fut_h_b,
            target_pos_w=fut_w_b,
            extra_sensory_tokens=game1_extra,
            return_pixel_pred=False,
        )
        loss_game1 = F.mse_loss(pred_game1["z_pred"].float(), z_target_full.float())

        # Pass 2 — Game ② (Visual Track): physically mask 90% of f_K, hide Δa & audio (null tokens).
        vis_idx, mask_idx = sample_future_patch_mask(
            n_clips,
            num_patches,
            visible_ratio=self.config.game2_visible_ratio,
            device=frames.device,
            generator=generator,
        )
        masked = self.vision.encode_masked(frames, vis_idx)
        null_action_tokens = self.action_encoder.get_null_tokens(n_clips)

        mask_t_b = torch.full(
            (n_clips, mask_idx.shape[1]), num_frames - 1, device=frames.device, dtype=torch.long
        )
        mask_h_b = torch.div(mask_idx, grid_w, rounding_mode="floor")
        mask_w_b = mask_idx % grid_w

        pred_game2 = self.predictor(
            ctx_h=masked["h_vis"],
            ctx_pos_t=masked["pos_t"],
            ctx_pos_h=masked["pos_h"],
            ctx_pos_w=masked["pos_w"],
            action_tokens=null_action_tokens,
            target_pos_t=mask_t_b,
            target_pos_h=mask_h_b,
            target_pos_w=mask_w_b,
            extra_sensory_tokens=None,
        )
        mask_idx_z = mask_idx.unsqueeze(-1).expand(-1, -1, z_target_full.shape[-1])
        z_target_masked = torch.gather(z_target_full, dim=1, index=mask_idx_z)
        loss_game2 = F.mse_loss(pred_game2["z_pred"].float(), z_target_masked.float())

        out: dict[str, Tensor] = {
            "h_dense": h_dense,
            "z_dense": z_dense,
            "z_target": z_target_raw,
            "clip_embed": clip_embed,
            "loss_game1": loss_game1,
            "loss_game2": loss_game2,
            "z_pred_game1": pred_game1["z_pred"],
            "z_pred_game2": pred_game2["z_pred"],
        }

        # Pilot Check 1: Optional lightweight Pixel-Patch Anchor on Game ② masked patches.
        if "pixel_pred" in pred_game2:
            rgb_patches = patchify_rgb_targets(frames[:, num_frames - 1], self.config.vision.patch_size)
            mask_idx_p = mask_idx.unsqueeze(-1).expand(-1, -1, rgb_patches.shape[-1])
            rgb_masked = torch.gather(rgb_patches, dim=1, index=mask_idx_p)
            out["loss_pixel_anchor"] = F.mse_loss(pred_game2["pixel_pred"].float(), rgb_masked.float())

        # Pilot Check 2: Optional Game ③ Inverse head predicting Δa from unmasked transitions.
        if self.predictor.inverse_head is not None:
            inv_pred = self.predictor.predict_inverse_action(h_dense)
            inv_target = compute_transition_action_targets(action, num_frames - 1)
            out["loss_inverse"] = F.mse_loss(inv_pred.float(), inv_target.float())

        # Game ④: Bidirectional Video <-> Audio latent cross-prediction (no peeking in either direction).
        # Audio -> Video detaches visual targets by default (detach_a2v_target=True) and uses a dedicated
        # query/output head so 1D mono audio (or placebo/time-shift controls) trains AudioEncoder without
        # shrinking VisionEncoder's 2D spatial patch representations or polluting Game ①/②'s visual head.
        if audio_tokens is not None and self.predictor.a2v_out_proj is not None:
            out["h_audio"] = audio_tokens
            z_a2v_target = z_target_raw.detach() if self.config.detach_a2v_target else z_target_full
            pred_a2v = self.predictor.predict_video_from_audio(
                audio_tokens=audio_tokens,
                target_pos_t=fut_t_b,
                target_pos_h=fut_h_b,
                target_pos_w=fut_w_b,
            )
            out["z_pred_audio_to_video"] = pred_a2v["z_video_pred"]
            out["loss_audio_to_video"] = F.mse_loss(
                pred_a2v["z_video_pred"].float(), z_a2v_target.float()
            )
        elif audio_tokens is not None:
            out["h_audio"] = audio_tokens

        if audio_targets is not None and self.predictor.audio_out_proj is not None:
            out["z_audio"] = audio_targets
            z_aud_target = audio_targets.detach() if self.config.detach_audio_target else audio_targets
            full_t, full_h, full_w = build_grid_coords(num_frames, grid_h, grid_w, device=frames.device)
            pred_v2a = self.predictor.predict_audio_from_video(
                ctx_h=h_dense.reshape(n_clips, num_frames * num_patches, -1),
                ctx_pos_t=full_t.unsqueeze(0).expand(n_clips, -1),
                ctx_pos_h=full_h.unsqueeze(0).expand(n_clips, -1),
                ctx_pos_w=full_w.unsqueeze(0).expand(n_clips, -1),
                action_tokens=action_tokens,
                num_audio_tokens=int(audio_targets.shape[1]),
            )
            out["z_pred_video_to_audio"] = pred_v2a["z_audio_pred"]
            out["loss_video_to_audio"] = F.mse_loss(
                pred_v2a["z_audio_pred"].float(), z_aud_target.float()
            )
        elif self.predictor.audio_mask_token is not None and self.predictor.audio_out_proj is not None:
            # Keep optional audio head parameters in autograd graph with exact zero gradient if audio is omitted.
            zero_aud = 0.0 * (
                self.predictor.audio_mask_token.float().sum()
                + sum(p.float().sum() for p in self.predictor.audio_out_proj.parameters())
            )
            if self.predictor.a2v_mask_token is not None and self.predictor.a2v_out_proj is not None:
                zero_aud = zero_aud + 0.0 * (
                    self.predictor.a2v_mask_token.float().sum()
                    + sum(p.float().sum() for p in self.predictor.a2v_out_proj.parameters())
                )
            if self.audio_encoder is not None:
                zero_aud = zero_aud + 0.0 * sum(p.float().sum() for p in self.audio_encoder.parameters())
            out["loss_game1"] = out["loss_game1"] + zero_aud

        return out

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Run unified stretch forward pass (Stage 1 world carving or Stage 2 joint).

        Expects stretch-shaped batch tensors:
        - ``frames``: ``(B, M, K, 3, H, W)``
        - ``action``: ``(B, M, 9, L_a)``
        - Optional ``audio``: ``(B, M, C_aud, L_aud)``
        - Optional ``utt_tokens``: ``(B, U, L_tok)`` and ``utt_valid``: ``(B, U)``
        """
        frames = batch["frames"]
        action = batch["action"]
        bsz, m_clips, k_frames, ch, height, width = frames.shape
        frames_flat = frames.reshape(bsz * m_clips, k_frames, ch, height, width)
        action_flat = action.reshape(bsz * m_clips, action.shape[2], action.shape[3])

        audio_tokens: Tensor | None = None
        audio_targets: Tensor | None = None
        if self.audio_encoder is not None and "audio" in batch:
            audio = batch["audio"]
            if audio.ndim >= 3 and audio.shape[:2] == (bsz, m_clips):
                audio = audio.reshape(bsz * m_clips, *audio.shape[2:])
            if hasattr(self.audio_encoder, "encode"):
                aud_enc = self.audio_encoder.encode(audio)  # type: ignore[operator]
                audio_tokens = aud_enc["h"]
                audio_targets = aud_enc["z"]
            else:
                audio_tokens = self.audio_encoder(audio)

        extra_parts: list[Tensor] = []
        if self.tactile_encoder is not None and "tactile" in batch:
            tactile = batch["tactile"]
            if tactile.ndim >= 3 and tactile.shape[:2] == (bsz, m_clips):
                tactile = tactile.reshape(bsz * m_clips, *tactile.shape[2:])
            extra_parts.append(self.tactile_encoder(tactile))
        extra_tokens: Tensor | None = (
            None
            if not extra_parts
            else (extra_parts[0] if len(extra_parts) == 1 else torch.cat(extra_parts, dim=1))
        )

        out: dict[str, Any] = self.forward_world_carving(
            frames_flat,
            action_flat,
            extra_sensory_tokens=extra_tokens,
            audio_tokens=audio_tokens,
            audio_targets=audio_targets,
            generator=generator,
        )
        out["clip_embed_stretch"] = out["clip_embed"].reshape(bsz, m_clips, -1)

        if self.language is not None and "utt_tokens" in batch:
            lang_out = self.language(
                batch["utt_tokens"],
                valid_mask=batch.get("utt_valid"),
                compute_lm_loss=True,
            )
            out["lm_loss"] = lang_out["lm_loss"]
            out["token_align"] = lang_out["token_align"]
            out["lang_logits"] = lang_out["logits"]

        return out

    def unplugged_vision_encoder(self) -> CausalVideoEncoder:
        """Return the standalone Vision Encoder for cue-unplugged evaluation."""
        return self.vision

"""Held-out BabyView validation losses, action sensitivity, and representation health.

Evaluates a full ``EmbodiedWorldLearner`` checkpoint on held-out child-disjoint
BabyView validation stretches:
1. Deterministic world-prediction losses (Game ① Forward, Game ② Visual Track,
   SIGReg, SADL, plus optional Pixel Anchor, Inverse head, and Stage 2 LM loss).
2. Counterfactual action sensitivity on Game ① (matched action vs. zero action
   vs. cross-stretch shuffled action) — verifies whether a sensor-trained model
   genuinely uses self-motion to predict visual change.
3. Target pixel sensitivity (``target_swap_cos``, ``target_black_cos``) — guards
   against past-frame copy or constant-offset shortcuts.
4. Representation geometry health (per-dimension std, dead-dimension fraction,
   Roy–Vetterli effective rank, spatial patch diversity, temporal change).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from nursery.eval.checkpoints import LoadedCheckpoint
from nursery.losses.causal_norton import CausalNortonLoss
from nursery.losses.sadl import SADLLoss
from nursery.losses.sigreg import SIGRegLoss
from nursery.models.vision import build_grid_coords


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for held-out BabyView validation."""

    max_batches: int = 32
    val_batch_size: int | None = None
    max_geometry_patches: int = 4096
    seed: int = 0
    use_bf16: bool = True


def compute_effective_rank(features: Tensor) -> tuple[float, float]:
    """Compute Roy & Vetterli (2007) effective rank ``exp(H(sigma))`` and normalized ratio.

    Args:
        features: 2D tensor ``(N, D)`` of representation vectors.

    Returns:
        ``(effective_rank, ratio)`` where ``ratio = effective_rank / min(N, D)`` in ``(0, 1]``.
    """
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features (N, D), got {tuple(features.shape)}")
    n_samples, dim = features.shape
    max_rank = min(n_samples, dim)
    if max_rank == 0:
        return 0.0, 0.0
    if max_rank == 1:
        return 1.0, 1.0

    x = features.to(dtype=torch.float64)
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s_sum = float(s.sum().item())
    if not math.isfinite(s_sum) or s_sum <= 1e-12:
        return 0.0, 0.0
    p = s / s_sum
    p = p[p > 1e-12]
    entropy = float(-(p * torch.log(p)).sum().item())
    eff_rank = math.exp(entropy)
    return eff_rank, eff_rank / float(max_rank)


def compute_representation_health(
    h_patches: Tensor,
    z_patches: Tensor,
    *,
    spatial_cos_values: list[float],
    temporal_cos_values: list[float],
) -> dict[str, float]:
    """Summarize per-dimension spread, dead dims, effective rank, and patch diversity."""
    h_f = h_patches.float()
    z_f = z_patches.float()

    h_std = h_f.std(dim=0, unbiased=False) if h_f.shape[0] >= 2 else torch.zeros(h_f.shape[-1])
    z_std = z_f.std(dim=0, unbiased=False) if z_f.shape[0] >= 2 else torch.zeros(z_f.shape[-1])

    h_eff_rank, h_eff_ratio = compute_effective_rank(h_f)
    z_eff_rank, z_eff_ratio = compute_effective_rank(z_f)

    out: dict[str, float] = {
        "h_std_mean": float(h_std.mean().item()),
        "z_std_mean": float(z_std.mean().item()),
        "h_dead_dim_frac": float((h_std < 1e-3).float().mean().item()),
        "z_dead_dim_frac": float((z_std < 1e-3).float().mean().item()),
        "h_effective_rank": float(h_eff_rank),
        "h_effective_rank_ratio": float(h_eff_ratio),
        "z_effective_rank": float(z_eff_rank),
        "z_effective_rank_ratio": float(z_eff_ratio),
    }
    if spatial_cos_values:
        out["h_spatial_patch_cos"] = float(sum(spatial_cos_values) / len(spatial_cos_values))
    if temporal_cos_values:
        out["h_temporal_adj_cos"] = float(sum(temporal_cos_values) / len(temporal_cos_values))
    return out


def _spatial_and_temporal_cosine(h_dense: Tensor) -> tuple[float, float | None]:
    """Compute within-frame off-diagonal patch cosine and causal past adjacent-frame cosine.

    ``h_temporal_adj_cos`` is computed strictly over consecutive causal past frames
    ``h_dense[:, :-1]`` (``0 .. K-2``) so multi-frame causal features are never mixed
    with the isolated single-frame ``encode_image_zero_shot`` target at index ``K-1``.
    """
    n_clips, _, num_patches, _ = h_dense.shape
    h_norm = F.normalize(h_dense.float(), dim=-1, eps=1e-8)

    # Within-frame off-diagonal patch similarity (subsampled up to 16 clips for speed).
    sub = h_norm[: min(n_clips, 16)]
    if num_patches >= 2:
        gram = torch.matmul(sub, sub.transpose(-1, -2))  # (n, K, P, P)
        off_diag_sum = gram.sum(dim=(-1, -2)) - gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        spatial_cos = float((off_diag_sum / float(num_patches * (num_patches - 1))).mean().item())
    else:
        spatial_cos = 1.0

    # Strictly causal consecutive past frames 0 .. K-2 (excluding isolated target K-1).
    h_past_norm = h_norm[:, :-1]
    if h_past_norm.shape[1] >= 2:
        adj_cos = (h_past_norm[:, :-1] * h_past_norm[:, 1:]).sum(dim=-1).mean()
        temporal_cos: float | None = float(adj_cos.item())
    else:
        temporal_cos = None

    return spatial_cos, temporal_cos


@torch.no_grad()
def _measure_action_counterfactuals(
    loaded: LoadedCheckpoint,
    *,
    h_past: Tensor,
    z_target: Tensor,
    action_flat: Tensor,
    bsz: int,
    m_clips: int,
    grid_h: int,
    grid_w: int,
    amp_enabled: bool,
    extra_sensory_tokens: Tensor | None = None,
    prev_action_flat: Tensor | None = None,
) -> dict[str, float]:
    """Compare Game ① forward MSE under matched, zero, and cross-stretch shuffled actions."""
    learner = loaded.learner
    assert learner is not None
    device = loaded.device
    n_clips, past_k, num_patches, _ = h_past.shape

    past_t, past_h, past_w = build_grid_coords(past_k, grid_h, grid_w, device=device)
    past_t_b = past_t.unsqueeze(0).expand(n_clips, -1)
    past_h_b = past_h.unsqueeze(0).expand(n_clips, -1)
    past_w_b = past_w.unsqueeze(0).expand(n_clips, -1)

    _, fut_h_1, fut_w_1 = build_grid_coords(1, grid_h, grid_w, device=device)
    fut_t_b = torch.full((n_clips, num_patches), past_k, device=device, dtype=torch.long)
    fut_h_b = fut_h_1.unsqueeze(0).expand(n_clips, -1)
    fut_w_b = fut_w_1.unsqueeze(0).expand(n_clips, -1)
    ctx_h = h_past.reshape(n_clips, past_k * num_patches, -1)

    # Shift by m_clips when B >= 2 so every clip receives an action from a different stretch;
    # on a B == 1 tail batch, prefer cached actions from the preceding stretch when available.
    if bsz >= 2:
        action_shuffled = torch.roll(action_flat, shifts=m_clips, dims=0)
    elif prev_action_flat is not None and prev_action_flat.shape == action_flat.shape:
        action_shuffled = prev_action_flat
    elif n_clips >= 2:
        action_shuffled = torch.roll(action_flat, shifts=1, dims=0)
    else:
        action_shuffled = -action_flat
    action_zero = torch.zeros_like(action_flat)

    def _run_mse(act: Tensor) -> float:
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            act_tok = learner.action_encoder(act)
            pred = learner.predictor(
                ctx_h=ctx_h,
                ctx_pos_t=past_t_b,
                ctx_pos_h=past_h_b,
                ctx_pos_w=past_w_b,
                action_tokens=act_tok,
                target_pos_t=fut_t_b,
                target_pos_h=fut_h_b,
                target_pos_w=fut_w_b,
                extra_sensory_tokens=extra_sensory_tokens,
                return_pixel_pred=False,
            )
        return float(F.mse_loss(pred["z_pred"].float(), z_target.float()).item())

    mse_matched = _run_mse(action_flat)
    mse_zero = _run_mse(action_zero)
    mse_shuffled = _run_mse(action_shuffled)
    gain_shuffled = mse_shuffled - mse_matched
    rel_gain_shuffled = gain_shuffled / max(mse_shuffled, 1e-8)

    return {
        "action_mse_matched": mse_matched,
        "action_mse_zero": mse_zero,
        "action_mse_shuffled": mse_shuffled,
        "action_gain_vs_shuffled": gain_shuffled,
        "action_rel_gain_vs_shuffled": rel_gain_shuffled,
        "action_gain_vs_zero": mse_zero - mse_matched,
    }


@torch.no_grad()
def _measure_target_pixel_sensitivity(
    loaded: LoadedCheckpoint,
    frames: Tensor,
    *,
    amp_enabled: bool,
) -> tuple[dict[str, float], int]:
    """Run deterministic counterfactual target-frame swap and pitch-black probes."""
    learner = loaded.learner
    assert learner is not None
    device = loaded.device
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    bsz, m_clips, k_frames, ch, height, width = frames.shape
    probe = frames[:, 0] if bsz >= 2 else frames.reshape(bsz * m_clips, k_frames, ch, height, width)[:8]

    swapped = probe.clone()
    if probe.shape[0] >= 2:
        swapped[:, -1] = torch.roll(probe[:, -1], shifts=1, dims=0)
    else:
        swapped[:, -1] = -probe[:, -1]

    black = probe.clone()
    black[:, -1] = -1.0

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        z_orig = learner.extract_prediction_target(probe)["z"].float()
        z_swap = learner.extract_prediction_target(swapped)["z"].float()
        z_blk = learner.extract_prediction_target(black)["z"].float()

    metrics = {
        "target_swap_cos": float(F.cosine_similarity(z_orig, z_swap, dim=-1, eps=1e-8).mean().item()),
        "target_black_cos": float(F.cosine_similarity(z_orig, z_blk, dim=-1, eps=1e-8).mean().item()),
    }
    return metrics, int(probe.shape[0])


def _count_valid_lm_tokens(
    input_ids: Tensor,
    valid_mask: Tensor | None,
    *,
    pad_token_id: int,
) -> int:
    """Count exact non-padded shifted target tokens contributing to ``lm_loss``."""
    seq_len = int(input_ids.shape[-1])
    if seq_len < 2 or input_ids.numel() == 0:
        return 0
    flat_ids = input_ids.reshape(-1, seq_len)
    shift_targets = flat_ids[:, 1:]
    non_pad = shift_targets != pad_token_id
    if valid_mask is not None:
        flat_valid = valid_mask.reshape(-1).to(dtype=torch.bool, device=shift_targets.device)
        non_pad = non_pad & flat_valid[:, None]
    return int(non_pad.sum().item())


@torch.no_grad()
def evaluate_babyview_validation(
    loaded: LoadedCheckpoint,
    batches: Iterable[dict[str, Any]],
    *,
    config: ValidationConfig | None = None,
) -> dict[str, Any]:
    """Evaluate held-out BabyView world prediction, action sensitivity, and representation health.

    Requires ``loaded.learner is not None`` (load checkpoint with ``vision_only=False``).
    """
    if loaded.learner is None:
        raise ValueError(
            "evaluate_babyview_validation requires full learner weights; "
            "call load_checkpoint(..., vision_only=False)."
        )

    cfg = config or ValidationConfig()
    learner = loaded.learner
    learner.eval()
    device = loaded.device
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = cfg.use_bf16 and device.type == "cuda"

    lc = loaded.config.loss
    sigreg = SIGRegLoss(
        num_slices=lc.sigreg_num_slices,
        t_max=lc.sigreg_t_max,
        n_points=lc.sigreg_n_points,
        chunk_slots=lc.sigreg_chunk_slots,
    ).to(device)
    sadl = SADLLoss(
        mode=lc.sadl_mode,
        output_weight=lc.sadl_output_weight,
        bridge_weight=lc.sadl_bridge_weight,
        ridge=lc.sadl_ridge,
        snr=lc.sadl_snr,
        demand_alpha=lc.sadl_demand_alpha,
    ).to(device)

    norton: CausalNortonLoss | None = None
    if loaded.config.train.stage == "developmental_joint" and learner.language is not None:
        norton = CausalNortonLoss(
            align_fraction=lc.norton_align_fraction,
            max_lookback_sec=lc.norton_max_lookback_sec,
            lse_temp=lc.norton_lse_temp,
            sinkhorn_eps=lc.norton_sinkhorn_eps,
            sinkhorn_iters=lc.norton_sinkhorn_iters,
            use_dustbin=lc.norton_use_dustbin,
        ).to(device)
        if loaded.norton_log_scale is not None:
            with torch.no_grad():
                norton.log_scale.fill_(float(loaded.norton_log_scale))
        norton.eval()

    weighted_sums: dict[str, float] = {}
    weight_totals: dict[str, float] = {}
    total_lm_nll = 0.0
    total_lm_tokens = 0
    total_norton_utts = 0
    h_samples: list[Tensor] = []
    z_samples: list[Tensor] = []
    collected_patches = 0
    total_stretches = 0
    total_clips = 0
    n_batches = 0
    observed_batch_size: int | None = None
    prev_action_flat: Tensor | None = None

    def _add_weighted(key: str, val: float, weight: float) -> None:
        if math.isfinite(val) and weight > 0.0:
            weighted_sums[key] = weighted_sums.get(key, 0.0) + val * weight
            weight_totals[key] = weight_totals.get(key, 0.0) + weight

    for batch_idx, raw_batch in enumerate(batches):
        if cfg.max_batches > 0 and batch_idx >= cfg.max_batches:
            break
        batch = {
            k: v.to(device=device, non_blocking=True) if isinstance(v, Tensor) else v
            for k, v in raw_batch.items()
        }
        frames = batch["frames"]
        action = batch["action"]
        bsz, m_clips, _, _, height, width = frames.shape
        if observed_batch_size is None:
            observed_batch_size = int(bsz)
        batch_clips = int(bsz * m_clips)
        total_stretches += int(bsz)
        total_clips += batch_clips
        n_batches += 1

        mask_gen = torch.Generator(device=device).manual_seed(cfg.seed + batch_idx * 1009 + 17)
        sig_gen = torch.Generator(device=device).manual_seed(cfg.seed + batch_idx * 1009 + 31)
        sadl_gen = torch.Generator(device=device).manual_seed(cfg.seed + batch_idx * 1009 + 47)

        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = learner(batch, generator=mask_gen)

        loss_g1 = float(out["loss_game1"].float().item())
        loss_g2 = float(out["loss_game2"].float().item())
        sigreg_scale = float(max(1.0, loaded.config.train.target_stretches_per_step / float(max(1, bsz))))
        loss_sig = sigreg(out["z_dense"], generator=sig_gen, batch_scale=sigreg_scale)
        sadl_out = sadl(
            out["h_dense"],
            out["z_dense"],
            output_loss=loss_sig,
            collapse_ref=sigreg.collapse_reference(out["z_dense"], batch_scale=sigreg_scale),
            generator=sadl_gen,
        )

        clip_w = float(batch_clips)
        _add_weighted("loss_game1", loss_g1, clip_w)
        _add_weighted("loss_game2", loss_g2, clip_w)
        _add_weighted("loss_sigreg", float(loss_sig.float().item()), clip_w)
        _add_weighted("loss_sadl", float(sadl_out["loss"].float().item()), clip_w)
        _add_weighted("sadl_supply_h", float(sadl_out["supply_h"].float().item()), clip_w)
        if "loss_pixel_anchor" in out:
            _add_weighted("loss_pixel_anchor", float(out["loss_pixel_anchor"].float().item()), clip_w)
        if "loss_inverse" in out:
            _add_weighted("loss_inverse", float(out["loss_inverse"].float().item()), clip_w)
        if "loss_audio_to_video" in out:
            _add_weighted("loss_audio_to_video", float(out["loss_audio_to_video"].float().item()), clip_w)
        if "loss_video_to_audio" in out:
            _add_weighted("loss_video_to_audio", float(out["loss_video_to_audio"].float().item()), clip_w)
        if "z_audio" in out:
            z_aud = out["z_audio"]
            aud_sig_gen = torch.Generator(device=device).manual_seed(cfg.seed + batch_idx * 1009 + 61)
            loss_aud_sig = sigreg(z_aud, generator=aud_sig_gen, batch_scale=sigreg_scale)
            _add_weighted("loss_audio_sigreg", float(loss_aud_sig.float().item()), clip_w)
            if "h_audio" in out:
                aud_sadl_gen = torch.Generator(device=device).manual_seed(cfg.seed + batch_idx * 1009 + 73)
                aud_sadl = sadl(
                    out["h_audio"],
                    z_aud,
                    output_loss=loss_aud_sig,
                    collapse_ref=sigreg.collapse_reference(z_aud, batch_scale=sigreg_scale),
                    generator=aud_sadl_gen,
                )
                _add_weighted("loss_audio_sadl", float(aud_sadl["loss"].float().item()), clip_w)
                _add_weighted("audio_sadl_supply_h", float(aud_sadl["supply_h"].float().item()), clip_w)
            if z_aud.shape[0] >= 2:
                aud_std = float(z_aud.detach().float().std(dim=0, unbiased=False).mean().item())
                _add_weighted("audio_z_std", aud_std, clip_w)
        if "lm_loss" in out and learner.language is not None and "utt_tokens" in batch:
            n_lm_tok = _count_valid_lm_tokens(
                batch["utt_tokens"],
                batch.get("utt_valid"),
                pad_token_id=learner.language.config.pad_token_id,
            )
            lm_val = float(out["lm_loss"].float().item())
            if n_lm_tok > 0 and math.isfinite(lm_val):
                total_lm_nll += lm_val * float(n_lm_tok)
                total_lm_tokens += n_lm_tok
        if (
            norton is not None
            and "token_align" in out
            and all(k in batch for k in ("utt_tokens", "utt_valid", "clip_end_sec", "utt_onset_sec"))
        ):
            norton_out = norton(
                clip_embed=out["clip_embed_stretch"],
                token_align=out["token_align"],
                utt_tokens=batch["utt_tokens"],
                clip_end_sec=batch["clip_end_sec"],
                utt_onset_sec=batch["utt_onset_sec"],
                utt_valid=batch["utt_valid"],
                utt_freq_bucket=batch.get("utt_freq_bucket"),
            )
            n_valid_u = int(norton_out["n_valid_utts"].item())
            if n_valid_u > 0:
                utt_w = float(n_valid_u)
                total_norton_utts += n_valid_u
                _add_weighted("loss_norton", float(norton_out["loss"].float().item()), utt_w)
                _add_weighted("norton_align_mass", float(norton_out["mean_align_mass"].float().item()), utt_w)
                _add_weighted(
                    "pilot3_reject_overall",
                    float(norton_out["dustbin_reject_rate_overall"].float().item()),
                    utt_w,
                )
                for b_key, out_key, cnt_key in (
                    ("pilot3_reject_frequent", "dustbin_reject_rate_frequent", "n_valid_utts_frequent"),
                    ("pilot3_reject_medium", "dustbin_reject_rate_medium", "n_valid_utts_medium"),
                    ("pilot3_reject_rare", "dustbin_reject_rate_rare", "n_valid_utts_rare"),
                ):
                    b_cnt = (
                        float(norton_out[cnt_key].item())
                        if cnt_key in norton_out
                        else utt_w
                    )
                    _add_weighted(b_key, float(norton_out[out_key].float().item()), b_cnt)

        # Action counterfactual check (reusing h_past and z_target).
        ps = loaded.config.model.patch_size
        grid_h, grid_w = height // ps, width // ps
        action_flat = action.reshape(batch_clips, action.shape[2], action.shape[3])
        h_past = out["h_dense"][:, :-1]
        z_target = out["z_target"]
        act_metrics = _measure_action_counterfactuals(
            loaded,
            h_past=h_past,
            z_target=z_target,
            action_flat=action_flat,
            bsz=bsz,
            m_clips=m_clips,
            grid_h=grid_h,
            grid_w=grid_w,
            amp_enabled=amp_enabled,
            extra_sensory_tokens=out.get("h_audio"),
            prev_action_flat=prev_action_flat,
        )
        prev_action_flat = action_flat.detach()[:m_clips].clone()
        for k in ("action_mse_matched", "action_mse_zero", "action_mse_shuffled"):
            _add_weighted(k, act_metrics[k], clip_w)

        probe_metrics, n_probe = _measure_target_pixel_sensitivity(loaded, frames, amp_enabled=amp_enabled)
        for k, v in probe_metrics.items():
            _add_weighted(k, v, float(n_probe))

        h_dense_f = out["h_dense"].float()
        z_dense_f = out["z_dense"].float()
        sp_cos, tm_cos = _spatial_and_temporal_cosine(h_dense_f)
        _add_weighted("h_spatial_patch_cos", sp_cos, float(min(batch_clips, 16)))
        if tm_cos is not None:
            _add_weighted("h_temporal_adj_cos", tm_cos, clip_w)

        if collected_patches < cfg.max_geometry_patches:
            remaining = cfg.max_geometry_patches - collected_patches
            # Sample from target-frame patches to keep memory bounded and IID across clips.
            h_flat = h_dense_f[:, -1].reshape(-1, h_dense_f.shape[-1])
            z_flat = z_dense_f[:, -1].reshape(-1, z_dense_f.shape[-1])
            take = min(remaining, h_flat.shape[0])
            if take < h_flat.shape[0]:
                perm = torch.randperm(
                    h_flat.shape[0],
                    generator=torch.Generator().manual_seed(cfg.seed + batch_idx),
                )[:take]
                h_flat = h_flat.cpu()[perm]
                z_flat = z_flat.cpu()[perm]
            else:
                h_flat = h_flat.cpu()
                z_flat = z_flat.cpu()
            h_samples.append(h_flat)
            z_samples.append(z_flat)
            collected_patches += int(h_flat.shape[0])

    if n_batches == 0:
        raise RuntimeError("Validation iterable yielded 0 batches.")

    result: dict[str, Any] = {
        "benchmark": "babyview_validation",
        **loaded.metadata_fields(),
        "val_batch_size": int(cfg.val_batch_size if cfg.val_batch_size is not None else (observed_batch_size or 0)),
        "n_batches": n_batches,
        "n_stretches": total_stretches,
        "n_clips": total_clips,
    }
    means: dict[str, float] = {
        k: weighted_sums[k] / weight_totals[k] for k in sorted(weighted_sums.keys())
    }
    if all(k in means for k in ("action_mse_matched", "action_mse_zero", "action_mse_shuffled")):
        gain_shuf = means["action_mse_shuffled"] - means["action_mse_matched"]
        means["action_gain_vs_shuffled"] = gain_shuf
        means["action_rel_gain_vs_shuffled"] = gain_shuf / max(means["action_mse_shuffled"], 1e-8)
        means["action_gain_vs_zero"] = means["action_mse_zero"] - means["action_mse_matched"]

    if total_lm_tokens > 0:
        mean_lm = total_lm_nll / float(total_lm_tokens)
        means["loss_lm"] = mean_lm
        means["lm_perplexity"] = math.exp(min(mean_lm, 20.0))
        result["n_lm_tokens"] = total_lm_tokens
    if total_norton_utts > 0:
        result["n_norton_utts"] = total_norton_utts

    for k, v in sorted(means.items()):
        result[k] = round(v, 6)

    if h_samples and z_samples:
        health = compute_representation_health(
            torch.cat(h_samples, dim=0),
            torch.cat(z_samples, dim=0),
            spatial_cos_values=[],
            temporal_cos_values=[],
        )
        for k, v in sorted(health.items()):
            result[k] = round(v, 6)

    return result

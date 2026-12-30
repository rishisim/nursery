"""Tests for held-out BabyView validation, action counterfactuals, and representation health."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from nursery.eval.checkpoints import load_checkpoint
from nursery.eval.validation import (
    ValidationConfig,
    _spatial_and_temporal_cosine,
    compute_effective_rank,
    evaluate_babyview_validation,
)
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)
from nursery.training.trainer import Trainer


def _tiny_config(
    *,
    language_enabled: bool = False,
    use_pixel_anchor: bool = False,
    use_inverse_head: bool = False,
) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(
            control_arm="real_imu",
            clips_per_stretch=2,
            frames_per_clip=4,
            height=48,
            width=32,
        ),
        model=ModelConfig(
            vision_dim=48,
            vision_depth=1,
            vision_heads=4,
            patch_size=16,
            proj_dim=48,
            align_dim=32,
            action_channels=9,
            action_conv_dim=16,
            action_tokens=4,
            pred_dim=32,
            pred_depth=1,
            pred_heads=4,
            use_pixel_anchor=use_pixel_anchor,
            use_inverse_head=use_inverse_head,
            language_enabled=language_enabled,
            vocab_size=64,
            lang_dim=48,
            lang_depth=1,
            lang_heads=4,
            lang_max_seq_len=16,
        ),
        loss=LossConfig(
            sigreg_num_slices=16,
            sigreg_chunk_slots=8,
            pixel_anchor_weight=0.1 if use_pixel_anchor else 0.0,
            inverse_weight=0.1 if use_inverse_head else 0.0,
        ),
        optim=OptimConfig(precision="fp32", max_steps=10),
        train=TrainConfig(
            stage="developmental_joint" if language_enabled else "world_carving",
            seed=3,
            target_stretches_per_step=2,
            micro_stretches_per_gpu=2,
        ),
    )


def _synthetic_batches(n_batches: int, *, bsz: int = 2, m_clips: int = 2, k: int = 4) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(42)
    batches = []
    for _ in range(n_batches):
        utt_tokens = torch.randint(3, 50, (bsz, 3, 8), generator=gen)
        utt_tokens[:, :, 0] = 1
        utt_tokens[:, :, -1] = 2
        batches.append(
            {
                "frames": torch.rand((bsz, m_clips, k, 3, 48, 32), generator=gen) * 2.0 - 1.0,
                "action": torch.randn((bsz, m_clips, 9, 32), generator=gen),
                "clip_start_sec": torch.tensor([[0.0, 20.0]] * bsz),
                "clip_end_sec": torch.tensor([[2.0, 22.0]] * bsz),
                "utt_tokens": utt_tokens,
                "utt_valid": torch.ones((bsz, 3), dtype=torch.bool),
                "utt_onset_sec": torch.tensor([[5.0, 15.0, 25.0]] * bsz),
            }
        )
    return batches


def test_effective_rank_mathematical_invariants() -> None:
    # Constant features -> effective rank 0.
    const = torch.ones(32, 8) * 3.0
    rank_c, ratio_c = compute_effective_rank(const)
    assert rank_c == 0.0 and ratio_c == 0.0

    # Rank-1 variation -> effective rank 1.0.
    u = torch.arange(32, dtype=torch.float32)[:, None]
    v = torch.randn(1, 10)
    rank_1, ratio_1 = compute_effective_rank(u @ v)
    assert rank_1 == pytest.approx(1.0, abs=1e-4)
    assert ratio_1 == pytest.approx(1.0 / 10.0, abs=1e-4)

    # Full-rank isotropic orthonormal columns (centered) -> effective rank == D.
    eye_centered = torch.cat([torch.eye(8), -torch.eye(8)], dim=0)
    rank_full, ratio_full = compute_effective_rank(eye_centered)
    assert rank_full == pytest.approx(8.0, abs=1e-4)
    assert ratio_full == pytest.approx(1.0, abs=1e-4)


def test_babyview_validation_stage1_determinism_and_metrics(tmp_path: Path) -> None:
    cfg = _tiny_config(use_pixel_anchor=True, use_inverse_head=True)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.step = 4
    ckpt = trainer.save_checkpoint(tmp_path / "run_s1")

    # Reject vision_only checkpoint cleanly.
    loaded_v = load_checkpoint(ckpt, device="cpu", vision_only=True)
    with pytest.raises(ValueError, match="vision_only=False"):
        evaluate_babyview_validation(loaded_v, _synthetic_batches(1))

    loaded = load_checkpoint(ckpt, device="cpu", vision_only=False)
    batches = _synthetic_batches(2, bsz=2)
    val_cfg = ValidationConfig(max_batches=2, seed=11, use_bf16=False)

    res1 = evaluate_babyview_validation(loaded, batches, config=val_cfg)
    res2 = evaluate_babyview_validation(loaded, batches, config=val_cfg)
    assert res1 == res2

    assert res1["benchmark"] == "babyview_validation"
    assert res1["step"] == 4
    assert res1["frame_views_seen"] == 4 * 2 * 2 * 4
    assert res1["prefix_tier"] == "10%"
    assert res1["seed"] == 3
    assert res1["val_batch_size"] == 2
    assert res1["n_batches"] == 2
    assert res1["n_stretches"] == 4
    assert res1["loss_game1"] == pytest.approx(res1["action_mse_matched"], abs=1e-5)
    assert "loss_pixel_anchor" in res1
    assert "loss_inverse" in res1
    assert "action_gain_vs_shuffled" in res1
    assert "target_swap_cos" in res1
    assert "target_black_cos" in res1
    assert 0.0 < res1["h_effective_rank_ratio"] <= 1.0
    assert -1.0 <= res1["h_spatial_patch_cos"] <= 1.0
    assert -1.0 <= res1["h_temporal_adj_cos"] <= 1.0


def test_babyview_validation_stage2_bsz1_and_empty_error(tmp_path: Path) -> None:
    cfg = _tiny_config(language_enabled=True)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    ckpt = trainer.save_checkpoint(tmp_path / "run_s2")
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=False)

    res = evaluate_babyview_validation(
        loaded,
        _synthetic_batches(1, bsz=1),
        config=ValidationConfig(max_batches=1, use_bf16=False),
    )
    assert "loss_lm" in res and res["loss_lm"] > 0.0
    assert "lm_perplexity" in res and res["lm_perplexity"] >= 1.0

    with pytest.raises(RuntimeError, match="0 batches"):
        evaluate_babyview_validation(loaded, [])


def test_babyview_validation_sadl_determinism_silent_lm_and_clip_weighting(tmp_path: Path) -> None:
    # Configure geometry so SADL subsamples patches (patches_per_clip < n_slots),
    # exercising SADL's randperm path just like real ViT-B checkpoints.
    cfg = ExperimentConfig(
        data=DataConfig(control_arm="real_imu", clips_per_stretch=4, frames_per_clip=4, height=64, width=64),
        model=ModelConfig(
            vision_dim=32,
            vision_depth=1,
            vision_heads=4,
            patch_size=16,
            proj_dim=32,
            align_dim=16,
            action_conv_dim=16,
            action_tokens=4,
            pred_dim=32,
            pred_depth=1,
            pred_heads=4,
            language_enabled=True,
            vocab_size=64,
            lang_dim=32,
            lang_depth=1,
            lang_heads=4,
            lang_max_seq_len=16,
        ),
        loss=LossConfig(sigreg_num_slices=16, sigreg_chunk_slots=8),
        optim=OptimConfig(precision="fp32"),
        train=TrainConfig(stage="developmental_joint", seed=0),
    )
    trainer = Trainer(cfg, device=torch.device("cpu"))
    ckpt = trainer.save_checkpoint(tmp_path / "run_det")
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=False)

    gen = torch.Generator().manual_seed(99)
    b_speech = {
        "frames": torch.rand((2, 4, 4, 3, 64, 64), generator=gen) * 2.0 - 1.0,
        "action": torch.randn((2, 4, 9, 32), generator=gen),
        "utt_tokens": torch.randint(3, 50, (2, 3, 8), generator=gen),
        "utt_valid": torch.ones((2, 3), dtype=torch.bool),
    }
    b_silent = {
        "frames": torch.rand((1, 4, 4, 3, 64, 64), generator=gen) * 2.0 - 1.0,
        "action": torch.randn((1, 4, 9, 32), generator=gen),
        "utt_tokens": torch.zeros((1, 3, 8), dtype=torch.long),
        "utt_valid": torch.zeros((1, 3), dtype=torch.bool),
    }

    # Determinism even when global RNG state changes between calls.
    torch.manual_seed(111)
    r1 = evaluate_babyview_validation(loaded, [b_speech], config=ValidationConfig(max_batches=2, seed=7, use_bf16=False))
    torch.manual_seed(222)
    r2 = evaluate_babyview_validation(loaded, [b_speech], config=ValidationConfig(max_batches=2, seed=7, use_bf16=False))
    assert r1 == r2

    # Silent batch must not dilute loss_lm or break lm_perplexity == exp(loss_lm).
    r_silent_only = evaluate_babyview_validation(
        loaded, [b_silent], config=ValidationConfig(max_batches=2, seed=7, use_bf16=False)
    )
    assert "loss_lm" not in r_silent_only

    r_mixed = evaluate_babyview_validation(
        loaded, [b_speech, b_silent], config=ValidationConfig(max_batches=2, seed=7, use_bf16=False)
    )
    assert r_mixed["loss_lm"] == pytest.approx(r1["loss_lm"], abs=1e-6)
    assert r_mixed["lm_perplexity"] == pytest.approx(float(torch.exp(torch.tensor(r_mixed["loss_lm"])).item()), rel=1e-5)

    # Clip-weighted aggregation across uneven batch sizes (2 stretches vs 1 stretch -> 2:1 weight).
    expected_g1 = (2.0 * r1["loss_game1"] + 1.0 * r_silent_only["loss_game1"]) / 3.0
    assert r_mixed["loss_game1"] == pytest.approx(expected_g1, abs=1e-5)
    expected_tm = (2.0 * r1["h_temporal_adj_cos"] + 1.0 * r_silent_only["h_temporal_adj_cos"]) / 3.0
    assert r_mixed["h_temporal_adj_cos"] == pytest.approx(expected_tm, abs=1e-5)
    expected_rel = (r_mixed["action_mse_shuffled"] - r_mixed["action_mse_matched"]) / max(
        r_mixed["action_mse_shuffled"], 1e-8
    )
    assert r_mixed["action_rel_gain_vs_shuffled"] == pytest.approx(expected_rel, abs=1e-5)


def test_temporal_adj_cos_uses_only_causal_past_frames() -> None:
    # Build (N=2, K=4, P=6, D=8) where causal past frames 0, 1, 2 are identical
    # and isolated target frame K-1 (=3) is negated.
    torch.manual_seed(0)
    base = torch.randn(2, 1, 6, 8)
    h_dense = torch.cat([base, base, base, -base], dim=1)
    _, tm_cos = _spatial_and_temporal_cosine(h_dense)
    # Must be +1.0 (strictly over frames 0..2), NOT (1 + 1 - 1)/3 = 0.333.
    assert tm_cos == pytest.approx(1.0, abs=1e-5)

    # K = 2 has only 1 past frame (0) -> temporal_cos must be None (omitted).
    h_k2 = torch.cat([base, -base], dim=1)
    _, tm_cos_k2 = _spatial_and_temporal_cosine(h_k2)
    assert tm_cos_k2 is None


def test_validation_stage2_norton_metrics_and_bsz1_cross_stretch_actions(tmp_path: Path) -> None:
    cfg = _tiny_config(language_enabled=True)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    assert trainer.norton is not None
    with torch.no_grad():
        trainer.norton.log_scale.fill_(1.75)
    ckpt = trainer.save_checkpoint(tmp_path / "run_s2_norton")
    (ckpt / "trainer_state.pt").unlink(missing_ok=True)

    loaded = load_checkpoint(ckpt, device="cpu", vision_only=False)
    assert loaded.norton_log_scale == pytest.approx(1.75, abs=1e-6)

    # Two distinct bsz=1 batches verify cross-batch prev_action_flat and Stage 2 Norton loss reporting.
    b0, b1 = _synthetic_batches(2, bsz=1)
    res = evaluate_babyview_validation(
        loaded,
        [b0, b1],
        config=ValidationConfig(max_batches=2, use_bf16=False),
    )
    assert "loss_norton" in res and math.isfinite(res["loss_norton"])
    assert "norton_align_mass" in res and 0.0 <= res["norton_align_mass"] <= 1.0
    assert "pilot3_reject_overall" in res

    # Regression test: Pilot Check 3 per-bucket dustbin rejection rates MUST be weighted by
    # per-bucket valid utterance counts (not total batch utterance count n_valid_u!).
    b_mix, b_rare_only = _synthetic_batches(2, bsz=1)
    # Batch 0: 2 frequent (0) + 1 rare (2) -> total 3 utterances, only 1 rare!
    b_mix["utt_freq_bucket"] = torch.tensor([[0, 0, 2]], dtype=torch.long)
    # Batch 1: 3 rare (2), 0 frequent -> total 3 utterances, all 3 rare!
    b_rare_only["utt_freq_bucket"] = torch.tensor([[2, 2, 2]], dtype=torch.long)

    r_b0 = evaluate_babyview_validation(loaded, [b_mix], config=ValidationConfig(max_batches=1, use_bf16=False))
    r_b1 = evaluate_babyview_validation(loaded, [b_rare_only], config=ValidationConfig(max_batches=1, use_bf16=False))
    r_both = evaluate_babyview_validation(
        loaded, [b_mix, b_rare_only], config=ValidationConfig(max_batches=2, use_bf16=False)
    )
    assert "pilot3_reject_frequent" not in r_b1
    assert r_both["pilot3_reject_frequent"] == pytest.approx(r_b0["pilot3_reject_frequent"], abs=1e-5)
    expected_rare = (1.0 * r_b0["pilot3_reject_rare"] + 3.0 * r_b1["pilot3_reject_rare"]) / 4.0
    assert r_both["pilot3_reject_rare"] == pytest.approx(expected_rare, abs=1e-5)

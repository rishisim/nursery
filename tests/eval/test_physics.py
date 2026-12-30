"""Tests for sensor-unplugged Game 2 Intuitive Physics evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nursery.eval.checkpoints import load_checkpoint
from nursery.eval.physics import (
    PHYSICS_CATEGORIES,
    IntuitivePhysicsConfig,
    evaluate_intuitive_physics,
    load_intuitive_physics_dataset,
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


def _tiny_physics_ckpt(tmp_path: Path, *, use_pixel_anchor: bool = False) -> Path:
    cfg = ExperimentConfig(
        data=DataConfig(frames_per_clip=4, height=64, width=64),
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
            use_pixel_anchor=use_pixel_anchor,
        ),
        loss=LossConfig(
            sigreg_num_slices=16,
            sigreg_chunk_slots=8,
            pixel_anchor_weight=0.1 if use_pixel_anchor else 0.0,
        ),
        optim=OptimConfig(precision="fp32"),
        train=TrainConfig(seed=0),
    )
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.step = 8
    return trainer.save_checkpoint(tmp_path / f"run_phys_{int(use_pixel_anchor)}")


def _make_synthetic_physics_dir(root: Path) -> Path:
    phys_dir = root / "intuitive_physics"
    phys_dir.mkdir(parents=True)
    rng = np.random.default_rng(12)
    rows: list[dict[str, str]] = []

    for idx, cat in enumerate(PHYSICS_CATEGORIES):
        vid = f"vid_{idx:02d}"
        kf_dir = phys_dir / "keyframes" / cat / vid
        sm_dir = phys_dir / "segment_masks" / cat / vid
        kf_dir.mkdir(parents=True)
        sm_dir.mkdir(parents=True)

        f2 = rng.integers(20, 120, size=(64, 64, 3), dtype=np.uint8)
        f3 = f2.copy()
        # Move object region significantly in frame_03 so target != context.
        f3[16:48, 16:48] = 245
        Image.fromarray(f2).save(kf_dir / "frame_02.png")
        Image.fromarray(f3).save(kf_dir / "frame_03.png")

        m_f2 = np.zeros((64, 64), dtype=np.uint8)
        m_f2[16:48, 16:48] = 1
        m_f3 = np.zeros((64, 64), dtype=np.uint8)
        m_f3[16:48, 20:52] = 1
        np.save(sm_dir / "frame2_primary_mask.npy", m_f2)
        np.save(sm_dir / "frame3_primary_mask.npy", m_f3)

        if cat != "1.cohesion":
            s_f2 = np.zeros((64, 64), dtype=np.uint8)
            s_f2[16:48, 0:24] = 1
            s_f3 = np.zeros((64, 64), dtype=np.uint8)
            s_f3[16:48, 4:28] = 1
            np.save(sm_dir / "frame2_secondary_mask.npy", s_f2)
            np.save(sm_dir / "frame3_secondary_mask.npy", s_f3)
            np.save(sm_dir / "frame2_overall_mask.npy", np.maximum(m_f2, s_f2))
            np.save(sm_dir / "frame3_overall_mask.npy", np.maximum(m_f3, s_f3))
        else:
            np.save(sm_dir / "frame2_overall_mask.npy", m_f2)
            np.save(sm_dir / "frame3_overall_mask.npy", m_f3)

        rows.append(
            {
                "category": cat,
                "video_id": vid,
                "factual_x": "256",
                "factual_y": "256",
            }
        )

    with (phys_dir / "annotations.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["category", "video_id", "factual_x", "factual_y"])
        writer.writeheader()
        writer.writerows(rows)
    return phys_dir


def test_intuitive_physics_unplugged_null_actions_categories_and_pixel_anchor(tmp_path: Path, monkeypatch) -> None:
    phys_dir = _make_synthetic_physics_dir(tmp_path)
    items = load_intuitive_physics_dataset(phys_dir)
    assert len(items) == 5
    assert [it.category for it in items] == list(PHYSICS_CATEGORIES)
    assert items[0].frame2_masks["secondary"] is None  # 1.cohesion has primary object only
    assert items[1].frame2_masks["secondary"] is not None

    ckpt_no_pix = _tiny_physics_ckpt(tmp_path, use_pixel_anchor=False)
    # Reject vision_only=True cleanly with clear instructions.
    loaded_vis = load_checkpoint(ckpt_no_pix, device="cpu", vision_only=True)
    with pytest.raises(ValueError, match="vision_only=False"):
        evaluate_intuitive_physics(loaded_vis, items)

    loaded_full = load_checkpoint(ckpt_no_pix, device="cpu", vision_only=False)
    assert loaded_full.learner is not None

    # Spy on predictor forward to prove ONLY null_action_tokens (and NEVER action_encoder) are used!
    def _forbidden_action_encoder(*_args, **_kwargs):
        raise AssertionError("ActionEncoder must NEVER be called during sensor-unplugged Intuitive Physics!")

    monkeypatch.setattr(loaded_full.learner.action_encoder, "forward", _forbidden_action_encoder)
    orig_pred = loaded_full.learner.predictor.forward
    seen_actions: list[torch.Tensor] = []

    def _spy_pred(*args, **kwargs):
        act = kwargs.get("action_tokens")
        assert act is not None
        seen_actions.append(act.detach().clone())
        return orig_pred(*args, **kwargs)

    monkeypatch.setattr(loaded_full.learner.predictor, "forward", _spy_pred)

    res = evaluate_intuitive_physics(
        loaded_full,
        items,
        config=IntuitivePhysicsConfig(
            height=64,
            width=64,
            seeds=(0, 1),
            bootstrap_resamples=100,
            use_bf16=False,
        ),
    )
    assert len(seen_actions) == 10  # 5 items x 2 seeds
    expected_null = loaded_full.learner.action_encoder.get_null_tokens(1)
    assert all(torch.allclose(a, expected_null, atol=1e-6) for a in seen_actions)

    assert res["benchmark"] == "intuitive_physics"
    assert res["n_items"] == 5
    assert res["n_trials"] == 10
    assert res["n_seeds"] == 2
    for key in (
        "primary_acc",
        "secondary_acc",
        "overall_acc",
        "whole_acc",
        "cosine_primary_acc",
        "cosine_secondary_acc",
        "cosine_overall_acc",
        "cosine_whole_acc",
    ):
        assert 0.0 <= res[key] <= 1.0
    assert res["primary_acc_ci95_lo"] <= res["primary_acc"] + 1e-6 <= res["primary_acc_ci95_hi"] + 2e-6
    assert (
        res["cosine_primary_acc_ci95_lo"]
        <= res["cosine_primary_acc"] + 1e-6
        <= res["cosine_primary_acc_ci95_hi"] + 2e-6
    )
    assert res["mean_z_pred_energy"] >= 0.0
    assert res["mean_z_ctx_energy"] >= 0.0
    assert res["mean_z_tgt_energy"] >= 0.0
    assert "pixel_primary_acc" not in res
    for slug in ("cohesion", "support_top", "support_bottom", "force_transfer", "force_separation"):
        assert f"cat_{slug}_primary_acc" in res
        assert f"cat_{slug}_cosine_primary_acc" in res

    # Pilot Check 1 pixel anchor head also produces pixel-space physics accuracy.
    ckpt_pix = _tiny_physics_ckpt(tmp_path, use_pixel_anchor=True)
    loaded_pix = load_checkpoint(ckpt_pix, device="cpu", vision_only=False)
    res_pix = evaluate_intuitive_physics(
        loaded_pix,
        items,
        config=IntuitivePhysicsConfig(height=64, width=64, seeds=(0, 1), bootstrap_resamples=50, use_bf16=False),
    )
    assert "pixel_primary_acc" in res_pix and 0.0 <= res_pix["pixel_primary_acc"] <= 1.0

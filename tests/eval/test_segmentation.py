"""Tests for zero-shot SpelkeBench Feature-NN point-prompted segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py")

from nursery.eval.checkpoints import load_checkpoint, wrap_vision_backbone
from nursery.eval.segmentation import (
    SpelkeBenchConfig,
    SpelkeBenchSample,
    evaluate_spelke_segmentation,
    load_spelke_bench_dataset,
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


class _ColorPatchBackbone(torch.nn.Module):
    """Deterministic patch encoder returning average RGB per 16x16 patch (exact color segmentation oracle)."""

    def __init__(self, patch_size: int = 16) -> None:
        super().__init__()
        self.patch_size = patch_size

    def encode_image_zero_shot(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        ps = self.patch_size
        b, c, hh, ww = images.shape
        gh, gw = hh // ps, ww // ps
        pooled = images.reshape(b, c, gh, ps, gw, ps).mean(dim=(3, 5))  # (B, 3, gh, gw)
        h = pooled.permute(0, 2, 3, 1).reshape(b, gh * gw, c)
        return {"h": h, "z": h, "grid_hw": torch.tensor([gh, gw], dtype=torch.long)}

    def encode_dense(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        b, k, c, hh, ww = frames.shape
        out = self.encode_image_zero_shot(frames.reshape(b * k, c, hh, ww))
        return {"h": out["h"].reshape(b, k, -1, c), "z": out["z"].reshape(b, k, -1, c), "grid_hw": out["grid_hw"]}


def _make_two_object_sample(name: str, *, out_res: int = 64) -> SpelkeBenchSample:
    """Create a 2-object image with pure-red top-left rectangle and pure-blue bottom-right rectangle."""
    rgb = np.full((out_res, out_res, 3), 30, dtype=np.uint8)
    seg0 = np.zeros((out_res, out_res), dtype=bool)
    seg1 = np.zeros((out_res, out_res), dtype=bool)

    # Object 0: top-left quadrant (rows 0..32, cols 0..32) pure red.
    seg0[: out_res // 2, : out_res // 2] = True
    rgb[seg0] = [240, 20, 20]

    # Object 1: bottom-right quadrant (rows 32..64, cols 32..64) pure blue.
    seg1[out_res // 2 :, out_res // 2 :] = True
    rgb[seg1] = [20, 20, 240]

    # Centroids in [x, y] order! Put Object 1 asymmetric in (x=48, y=40) to test (x, y) vs (y, x) bug.
    centroids_xy = np.array(
        [
            [out_res * 0.25, out_res * 0.25],
            [out_res * 0.75, out_res * 0.625],
        ],
        dtype=np.float32,
    )
    return SpelkeBenchSample(
        name=name,
        rgb=rgb,
        segments=np.stack([seg0, seg1], axis=0),
        centroids_xy=centroids_xy,
    )


def test_load_spelke_bench_h5_and_npz_centroid_xy_order(tmp_path: Path) -> None:
    # Build an asymmetric horizontal strip at y in [8, 24), x in [96, 224) in a 256x256 image.
    # Its centroid has x ~ 160, y ~ 16. Swapping [x, y] <-> [y, x] would miss the mask completely!
    rgb = np.zeros((128, 256, 3), dtype=np.uint8)  # non-square source RGB to test resize/centroid scaling
    seg = np.zeros((1, 128, 256), dtype=np.uint8)
    seg[0, 4:12, 96:224] = 1
    rgb[4:12, 96:224] = [250, 10, 10]

    h5_path = tmp_path / "spelke_bench.h5"
    with h5py.File(h5_path, "w") as hf:
        grp = hf.create_group("spelke0001")
        grp.create_dataset("rgb", data=rgb)
        grp.create_dataset("segment", data=seg)
        # Omit centroid in H5 to test automatic [x, y] centroid computation AND explicit centroid roundtrip.
        grp2 = hf.create_group("entityseg0002")
        grp2.create_dataset("rgb", data=rgb)
        grp2.create_dataset("segment", data=seg)
        grp2.create_dataset("centroid", data=np.array([[160.0, 8.0]], dtype=np.float32))

    samples = load_spelke_bench_dataset(h5_path, out_res=64)
    assert len(samples) == 2
    # Source (H=128, W=256) scaled to out_res=64 -> x=160*(64/256)=40, y=8*(64/128)=4.
    for s in samples:
        assert s.segments.shape == (1, 64, 64)
        cx, cy = float(s.centroids_xy[0, 0]), float(s.centroids_xy[0, 1])
        assert cx == pytest.approx(40.0, abs=1.0)
        assert cy == pytest.approx(4.0, abs=1.0)
        # Centroid (x, y) -> mask[int(cy), int(cx)] MUST lie inside the true rescaled mask!
        assert bool(s.segments[0, int(cy), int(cx)]) is True

    # Also test directory of .npz files and max_images limit.
    npz_dir = tmp_path / "spelke_npz"
    npz_dir.mkdir()
    np.savez(npz_dir / "img_b.npz", rgb=rgb, segment=seg)
    np.savez(npz_dir / "img_a.npz", rgb=rgb, segment=seg)
    s_npz = load_spelke_bench_dataset(npz_dir, out_res=64, max_images=1)
    assert len(s_npz) == 1 and s_npz[0].name == "img_a"


def test_evaluate_spelke_segmentation_exact_recovery_and_single_forward_pass(tmp_path: Path) -> None:
    calls = {"n": 0}
    oracle = _ColorPatchBackbone(patch_size=16)
    orig_encode = oracle.encode_image_zero_shot

    def _counted_encode(images: torch.Tensor) -> dict[str, torch.Tensor]:
        calls["n"] += int(images.shape[0])
        return orig_encode(images)

    oracle.encode_image_zero_shot = _counted_encode  # type: ignore[method-assign]
    wrapped = wrap_vision_backbone(oracle, control_arm="color_oracle", patch_size=16, step=100)

    samples = [
        _make_two_object_sample("spelke_a", out_res=64),
        _make_two_object_sample("entityseg_b", out_res=64),
    ]
    res = evaluate_spelke_segmentation(
        wrapped,
        samples,
        config=SpelkeBenchConfig(
            feat_res=64,
            out_res=64,
            feature_norm="layernorm",
            bipartition_taus=(0.1, 0.3, 0.5, 0.7),
            primary_tau=0.3,
            batch_size=2,
            bootstrap_resamples=100,
            use_bf16=False,
        ),
    )
    # 4 thresholds swept in EXACTLY 1 forward pass per image (2 images total, not 8!).
    assert calls["n"] == 2
    assert res["benchmark"] == "spelke_segmentation"
    assert res["n_images"] == 2
    assert res["n_segments"] == 4
    assert res["miou"] > 0.95
    assert res["ap"] > 0.95
    assert res["ar"] > 0.95
    assert res["best_miou"] >= res["miou"]
    assert res["centered_best_miou"] > 0.95
    assert res["miou_ci95_lo"] <= res["miou"] + 1e-6 <= res["miou_ci95_hi"] + 2e-6
    assert (
        res["centered_best_miou_ci95_lo"]
        <= res["centered_best_miou"] + 1e-6
        <= res["centered_best_miou_ci95_hi"] + 2e-6
    )
    assert -1.0 <= res["mean_patch_cos"] <= 1.0
    assert -1.0 <= res["centered_mean_patch_cos"] <= 1.0
    assert "bucket_spelke_best_miou" in res and "bucket_entityseg_best_miou" in res

    # Common-mode offset invariance check: adding a massive per-image constant bias (+20.0) drives
    # uncentered patch cosines -> ~1.0 (collapsing tau<=0.7 to whole-image blob ~0.25), whereas
    # centered_best_miou removes the scene offset and recovers > 0.95 segmentation!
    class _BiasedOracle(_ColorPatchBackbone):
        def encode_image_zero_shot(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
            out = super().encode_image_zero_shot(images)
            return {**out, "h": out["h"] + 20.0, "z": out["z"] + 20.0}

    biased_wrapped = wrap_vision_backbone(_BiasedOracle(patch_size=16), control_arm="biased_oracle", patch_size=16)
    res_biased = evaluate_spelke_segmentation(
        biased_wrapped,
        samples,
        config=SpelkeBenchConfig(
            feat_res=64,
            out_res=64,
            feature_norm="none",
            bipartition_taus=(0.2, 0.4, 0.6, 0.7),
            primary_tau=0.2,
            bootstrap_resamples=0,
            use_bf16=False,
        ),
    )
    assert res_biased["best_miou"] < 0.30
    assert res_biased["centered_best_miou"] > 0.95
    assert res_biased["mean_patch_cos"] > 0.99
    assert res_biased["centered_mean_patch_cos"] < 0.25

    # End-to-end check on a real CausalVideoEncoder checkpoint.
    exp_cfg = ExperimentConfig(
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
        ),
        loss=LossConfig(sigreg_num_slices=16, sigreg_chunk_slots=8),
        optim=OptimConfig(precision="fp32"),
        train=TrainConfig(seed=0),
    )
    ckpt = Trainer(exp_cfg, device=torch.device("cpu")).save_checkpoint(tmp_path / "ckpt_seg")
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)
    res_ckpt = evaluate_spelke_segmentation(
        loaded,
        samples,
        config=SpelkeBenchConfig(feat_res=64, out_res=64, bootstrap_resamples=50, use_bf16=False),
    )
    assert 0.0 <= res_ckpt["miou"] <= 1.0
    assert 0.0 <= res_ckpt["ar"] <= 1.0


def test_safe_central_point_nonconvex_mask_without_cv2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-convex C-ring centroid fallback lands inside the mask even when cv2 is absent."""
    import sys

    from nursery.eval.segmentation import safe_central_point_xy

    # Build a hollow 32x32 ring: mean (15.5, 15.5) sits in the empty center hole!
    ring = np.zeros((32, 32), dtype=np.uint8)
    ring[4:28, 4:28] = 1
    ring[10:22, 10:22] = 0
    assert ring[16, 16] == 0

    monkeypatch.setitem(sys.modules, "cv2", None)
    cx, cy = safe_central_point_xy(ring)
    assert ring[int(cy), int(cx)] == 1

"""Tests for dense monocular depth (NYUv2) and pairwise relative depth (UniQA-3D) probes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nursery.eval.checkpoints import load_checkpoint
from nursery.eval.depth import (
    DenseDepthConfig,
    DenseDepthSample,
    RelativeDepthConfig,
    RelativeDepthSample,
    evaluate_dense_depth_probe,
    evaluate_relative_depth_probe,
    load_dense_depth_manifest,
    load_relative_depth_manifest,
)
from nursery.eval.probes import RidgeAccumulator, spearman_rank_correlation
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)
from nursery.training.trainer import Trainer


def _tiny_vision_ckpt(tmp_path: Path) -> Path:
    cfg = ExperimentConfig(
        data=DataConfig(frames_per_clip=4, height=48, width=64),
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
        train=TrainConfig(seed=5),
    )
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.step = 20
    return trainer.save_checkpoint(tmp_path / "run_depth")


def test_spearman_rank_correlation_ties_and_extremes() -> None:
    assert spearman_rank_correlation(np.array([1, 2, 3, 4]), np.array([10, 20, 30, 40])) == pytest.approx(1.0)
    assert spearman_rank_correlation(np.array([1, 2, 3, 4]), np.array([40, 30, 20, 10])) == pytest.approx(-1.0)
    assert spearman_rank_correlation(np.array([5, 5, 5, 5]), np.array([1, 2, 3, 4])) == 0.0

    # Known tie example: a=[1,2,2,4] -> ranks [0, 1.5, 1.5, 3]; b=[1,3,2,4] -> ranks [0, 2, 1, 3].
    # Centered: ra=[-1.5, 0, 0, 1.5], rb=[-1.5, 0.5, -0.5, 1.5].
    # dot = 4.5, ||ra||^2 = 4.5, ||rb||^2 = 5.0 -> rho = 4.5 / sqrt(22.5) = sqrt(0.9).
    rho = spearman_rank_correlation(np.array([1, 2, 2, 4]), np.array([1, 3, 2, 4]))
    assert rho == pytest.approx(np.sqrt(0.9), abs=1e-6)


def test_ridge_accumulator_exact_solution_and_merge() -> None:
    torch.manual_seed(0)
    x = torch.randn(200, 6)
    w_true = torch.tensor([1.5, -2.0, 0.5, 3.0, -0.25, 0.75])
    b_true = -1.2
    y = x @ w_true + b_true

    acc1 = RidgeAccumulator(6)
    acc2 = RidgeAccumulator(6)
    acc1.update(x[:80], y[:80])
    acc2.update(x[80:], y[80:])
    merged = acc1.merge(acc2)

    w_hat, b_hat = merged.solve(lam=1e-9, fit_intercept=True)
    assert torch.allclose(w_hat, w_true, atol=1e-4)
    assert b_hat == pytest.approx(b_true, abs=1e-4)


def _make_gradient_depth_samples(n: int, split: str, seed: int) -> list[DenseDepthSample]:
    rng = np.random.default_rng(seed)
    samples = []
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 48), np.linspace(0.0, 1.0, 64), indexing="ij")
    for i in range(n):
        # Depth smoothly correlates with brightness gradient so any sensible visual encoder learns it.
        slope_x = float(rng.uniform(0.3, 1.0))
        slope_y = float(rng.uniform(0.2, 0.8))
        base = float(rng.uniform(1.0, 2.5))
        depth = (base + 2.0 * slope_x * xx + 1.5 * slope_y * yy).astype(np.float32)
        # Inject invalid zero border pixels (like NYUv2 Kinect margins).
        depth[:4, :] = 0.0
        norm_img = np.clip((depth - 0.5) / 5.5, 0.0, 1.0)
        rgb = np.stack([norm_img, 1.0 - 0.5 * norm_img, 0.5 * norm_img], axis=-1)
        rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        samples.append(
            DenseDepthSample(
                name=f"{split}_{i}",
                rgb=rgb_u8,
                depth=depth,
                split=split,
                scene_id=f"{split}_scene_{i // 2}",
            )
        )
    return samples


def test_dense_depth_probe_learns_signal_and_manifest_formats(tmp_path: Path) -> None:
    ckpt = _tiny_vision_ckpt(tmp_path)
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)

    train_s = _make_gradient_depth_samples(10, "train", seed=1)
    test_s = _make_gradient_depth_samples(4, "test", seed=2)

    res = evaluate_dense_depth_probe(
        loaded,
        train_s,
        test_s,
        config=DenseDepthConfig(
            height=48,
            width=64,
            pairwise_samples_per_image=50,
            use_bf16=False,
        ),
    )
    assert res["benchmark"] == "dense_depth"
    assert res["step"] == 20
    assert res["frame_views_seen"] == 20 * 32 * 8 * 4
    assert res["prefix_tier"] == "10%"
    assert res["seed"] == 5
    assert res["n_train_images"] == 10
    assert res["n_test_images"] == 4
    assert res["n_test_clusters"] == 2
    assert res["abs_rel"] < res["constant_baseline_abs_rel"]
    assert res["delta_1"] > res["constant_baseline_delta_1"]
    assert res["spearman_rho"] > 0.5
    assert res["pairwise_rel_acc"] > 0.7
    assert res["abs_rel_ci95_lo"] <= res["abs_rel"] + 1e-6 <= res["abs_rel_ci95_hi"] + 2e-6
    assert res["delta_1_ci95_lo"] <= res["delta_1"] + 1e-6 <= res["delta_1_ci95_hi"] + 2e-6

    # Also test manifest loading with both .npy and 16-bit PNG millimeter depth.
    data_dir = tmp_path / "depth_data"
    data_dir.mkdir()
    records = []
    for idx, sample in enumerate(train_s[:2] + test_s[:2]):
        rgb_name = f"rgb_{idx}.png"
        Image.fromarray(sample.rgb).save(data_dir / rgb_name)
        if idx % 2 == 0:
            depth_name = f"depth_{idx}.npy"
            np.save(data_dir / depth_name, sample.depth)
        else:
            depth_name = f"depth_{idx}.png"
            mm_u16 = np.clip(np.round(sample.depth * 1000.0), 0, 65535).astype(np.uint16)
            Image.fromarray(mm_u16).save(data_dir / depth_name)
        records.append(
            {
                "rgb": rgb_name,
                "depth": depth_name,
                "split": sample.split,
                "name": sample.name,
                "scene_id": sample.scene_id,
            }
        )

    manifest = data_dir / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    tr_loaded, te_loaded = load_dense_depth_manifest(manifest, depth_scale=1000.0)
    assert len(tr_loaded) == 2 and len(te_loaded) == 2
    assert tr_loaded[0].scene_id == train_s[0].scene_id
    assert np.allclose(tr_loaded[1].depth, train_s[1].depth, atol=2e-3)


def test_relative_depth_probe_antisymmetry_and_pixel_manifest(tmp_path: Path) -> None:
    ckpt = _tiny_vision_ckpt(tmp_path)
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)

    train_d = _make_gradient_depth_samples(10, "train", seed=10)
    test_d = _make_gradient_depth_samples(4, "test", seed=20)

    def _to_rel_samples(samples: list[DenseDepthSample], *, flip_order: bool = False) -> list[RelativeDepthSample]:
        rng = np.random.default_rng(77)
        out = []
        for s in samples:
            h, w = s.depth.shape
            pairs = []
            closer = []
            for _ in range(12):
                x1, x2 = float(rng.uniform(0.1, 0.45)), float(rng.uniform(0.55, 0.9))
                y1, y2 = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))
                d1 = s.depth[int(y1 * h), int(x1 * w)]
                d2 = s.depth[int(y2 * h), int(x2 * w)]
                if d1 <= 0.1 or d2 <= 0.1 or abs(d1 - d2) < 0.05:
                    continue
                c = 0 if d1 < d2 else 1
                if flip_order:
                    pairs.append([x2, y2, x1, y1])
                    closer.append(1 - c)
                else:
                    pairs.append([x1, y1, x2, y2])
                    closer.append(c)
            out.append(
                RelativeDepthSample(
                    name=s.name,
                    rgb=s.rgb,
                    pairs=np.asarray(pairs, dtype=np.float32),
                    closer=np.asarray(closer, dtype=np.int64),
                    split=s.split,
                    scene_id=s.scene_id,
                )
            )
        return out

    rel_train = _to_rel_samples(train_d, flip_order=False)
    rel_test = _to_rel_samples(test_d, flip_order=False)
    rel_test_swapped = _to_rel_samples(test_d, flip_order=True)

    cfg = RelativeDepthConfig(height=48, width=64, use_bf16=False)
    res_orig = evaluate_relative_depth_probe(loaded, rel_train, rel_test, config=cfg)
    res_swap = evaluate_relative_depth_probe(loaded, rel_train, rel_test_swapped, config=cfg)

    assert res_orig["benchmark"] == "relative_depth"
    assert res_orig["frame_views_seen"] == 20 * 32 * 8 * 4
    assert res_orig["n_test_clusters"] == 2
    assert res_orig["rel_depth_acc"] > 0.7
    assert res_orig["rel_depth_acc_ci95_lo"] <= res_orig["rel_depth_acc"] + 1e-6
    assert res_orig["rel_depth_acc"] <= res_orig["rel_depth_acc_ci95_hi"] + 1e-6
    # Exact antisymmetry: swapping (A, B) <-> (B, A) and flipping labels yields identical accuracy.
    assert res_orig["rel_depth_acc"] == pytest.approx(res_swap["rel_depth_acc"], abs=1e-6)

    # Pixel-coordinate JSONL manifest auto-normalization.
    rel_dir = tmp_path / "rel_data"
    rel_dir.mkdir()
    Image.fromarray(test_d[0].rgb).save(rel_dir / "img0.png")
    manifest = rel_dir / "rel.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "rgb": "img0.png",
                        "split": "test",
                        "pairs": [[16.0, 24.0, 48.0, 24.0, 0]],
                    }
                ),
                json.dumps(
                    {
                        "rgb": "img0.png",
                        "split": "test",
                        "pairs": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _, loaded_rel = load_relative_depth_manifest(manifest)
    assert len(loaded_rel) == 2
    assert np.allclose(loaded_rel[0].pairs[0], [16.0 / 64.0, 24.0 / 48.0, 48.0 / 64.0, 24.0 / 48.0], atol=1e-5)
    assert loaded_rel[1].pairs.shape == (0, 4) and loaded_rel[1].closer.shape == (0,)

    # Mismatched points_a / closer length rejected cleanly at load time.
    bad_manifest = rel_dir / "bad.jsonl"
    bad_manifest.write_text(
        json.dumps(
            {
                "rgb": "img0.png",
                "split": "test",
                "points_a": [[0.1, 0.2], [0.3, 0.4]],
                "points_b": [[0.5, 0.6], [0.7, 0.8]],
                "closer": [0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="closer length"):
        load_relative_depth_manifest(bad_manifest)

    # Fractional closer labels must be rejected instead of silently truncated to int.
    frac_manifest = rel_dir / "frac.jsonl"
    frac_manifest.write_text(
        json.dumps({"rgb": "img0.png", "split": "test", "pairs": [[0.2, 0.3, 0.7, 0.6, 0.5]]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="closer labels must be 0 or 1"):
        load_relative_depth_manifest(frac_manifest)

    with pytest.raises(ValueError, match="max_train"):
        load_relative_depth_manifest(manifest, max_train=0)

    with pytest.raises(ValueError, match="positive floats"):
        evaluate_relative_depth_probe(
            loaded, rel_train, rel_test, config=RelativeDepthConfig(height=48, width=64, ridge_lambdas=(0.0,))
        )


def test_depth_probes_sparse_val_fallback_to_default_lambda(tmp_path: Path) -> None:
    ckpt = _tiny_vision_ckpt(tmp_path)
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)
    rng = np.random.default_rng(3)

    # Put valid data only in the single index that falls into val_idx under seed=0,
    # verifying both dense and relative depth fall back cleanly without crashing or picking lam[0].
    perm = np.random.default_rng(0).permutation(10).tolist()
    val_only = perm[0]
    default_lam = DenseDepthConfig().ridge_lambdas[len(DenseDepthConfig().ridge_lambdas) // 2]

    tr_dense = [
        DenseDepthSample(
            name=f"tr_{i}",
            rgb=rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
            depth=np.full((48, 64), 2.0, dtype=np.float32) if i == val_only else np.zeros((48, 64), dtype=np.float32),
            split="train",
        )
        for i in range(10)
    ]
    te_dense = [
        DenseDepthSample(
            name="te_0",
            rgb=rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
            depth=np.full((48, 64), 2.0, dtype=np.float32),
            split="test",
        )
    ]
    res_d = evaluate_dense_depth_probe(
        loaded, tr_dense, te_dense, config=DenseDepthConfig(height=48, width=64, seed=0, use_bf16=False)
    )
    assert res_d["selected_ridge_lambda"] == default_lam

    tr_rel = [
        RelativeDepthSample(
            name=f"tr_{i}",
            rgb=rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
            pairs=np.array([[0.2, 0.3, 0.8, 0.7]], dtype=np.float32) if i == val_only else np.zeros((0, 4), dtype=np.float32),
            closer=np.array([0], dtype=np.int64) if i == val_only else np.zeros((0,), dtype=np.int64),
            split="train",
        )
        for i in range(10)
    ]
    te_rel = [
        RelativeDepthSample(
            name="te_0",
            rgb=rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
            pairs=np.array([[0.2, 0.3, 0.8, 0.7]], dtype=np.float32),
            closer=np.array([0], dtype=np.int64),
            split="test",
        )
    ]
    res_r = evaluate_relative_depth_probe(
        loaded, tr_rel, te_rel, config=RelativeDepthConfig(height=48, width=64, seed=0, use_bf16=False)
    )
    assert res_r["selected_ridge_lambda"] == default_lam


def test_stereo_depth_disparity_ordering_zoom_and_tie(tmp_path: Path) -> None:
    from nursery.eval.checkpoints import wrap_vision_backbone
    from nursery.eval.depth import (
        StereoDepthConfig,
        evaluate_stereo_depth,
        load_stereo_depth_dataset,
    )

    class _ColorIdentityViT(torch.nn.Module):
        def __init__(self, patch_size: int = 16) -> None:
            super().__init__()
            self.patch_size = patch_size

        def encode_image_zero_shot(self, images: torch.Tensor, *, layer: int = -1) -> dict[str, torch.Tensor]:
            _ = layer
            ps = self.patch_size
            b, c, hh, ww = images.shape
            gh, gw = hh // ps, ww // ps
            h = images.reshape(b, c, gh, ps, gw, ps).mean(dim=(3, 5)).permute(0, 2, 3, 1).reshape(b, gh * gw, c)
            return {"h": h, "z": h, "grid_hw": torch.tensor([gh, gw], dtype=torch.long)}

        def encode_dense(self, frames: torch.Tensor, *, layer: int = -1) -> dict[str, torch.Tensor]:
            b, k, c, hh, ww = frames.shape
            out = self.encode_image_zero_shot(frames.reshape(b * k, c, hh, ww), layer=layer)
            return {"h": out["h"].reshape(b, k, -1, c), "z": out["z"].reshape(b, k, -1, c), "grid_hw": out["grid_hw"]}

    # Build a synthetic stereo pair (128x128):
    # - Point 0 (red block, CLOSER): shifts horizontally by 32 px (from x=32..48 to x=64..80 -> disparity 0.25)
    # - Point 1 (blue block, FARTHER): shifts horizontally by 0 px (stays at x=96..112 -> disparity 0.0)
    st_dir = tmp_path / "stereo_depth"
    frames_dir = st_dir / "frames"
    frames_dir.mkdir(parents=True)

    q_img = np.full((128, 128, 3), 40, dtype=np.uint8)
    t_img = np.full((128, 128, 3), 40, dtype=np.uint8)
    # Red closer object in top half: shifts from col [32,48) -> [64,80)
    q_img[16:32, 32:48] = [250, 10, 10]
    t_img[16:32, 64:80] = [250, 10, 10]
    # Blue farther object in bottom half: stays at col [96,112)
    q_img[80:96, 96:112] = [10, 10, 250]
    t_img[80:96, 96:112] = [10, 10, 250]

    Image.fromarray(q_img).save(frames_dir / "q0.png")
    Image.fromarray(t_img).save(frames_dir / "t0.png")

    entries = [
        {
            "uid": "000,000,kitti_1000_0001_point0",
            "dataset_name": "kitti_1000",
            "query_frame_file": "q0.png",
            "target_frame_file": "t0.png",
            "query_x_raster": 40.0 / 128.0,
            "query_y_raster": 24.0 / 128.0,
            "depth": 5.0,
        },
        {
            "uid": "000,000,kitti_1000_0001_point1",
            "dataset_name": "kitti_1000",
            "query_frame_file": "q0.png",
            "target_frame_file": "t0.png",
            "query_x_raster": 104.0 / 128.0,
            "query_y_raster": 88.0 / 128.0,
            "depth": 20.0,
        },
        {
            "uid": "001,001,kitti_500_flipud_0002_point0",
            "dataset_name": "kitti_500_flipud",
            "query_frame_file": "q0.png",
            "target_frame_file": "t0.png",
            "query_x_raster": 104.0 / 128.0,
            "query_y_raster": 88.0 / 128.0,
            "depth": 20.0,
        },
        {
            "uid": "001,001,kitti_500_flipud_0002_point1",
            "dataset_name": "kitti_500_flipud",
            "query_frame_file": "q0.png",
            "target_frame_file": "t0.png",
            "query_x_raster": 40.0 / 128.0,
            "query_y_raster": 24.0 / 128.0,
            "depth": 5.0,
        },
    ]
    (st_dir / "dataset.json").write_text(json.dumps(entries), encoding="utf-8")

    pairs = load_stereo_depth_dataset(st_dir)
    assert len(pairs) == 2
    assert pairs[0].depth0 < pairs[0].depth1 and pairs[1].depth1 < pairs[1].depth0

    wrapped = wrap_vision_backbone(_ColorIdentityViT(patch_size=16), control_arm="color_id", patch_size=16, step=10)
    for zoom_iters in (0, 2):
        res = evaluate_stereo_depth(
            wrapped,
            pairs,
            config=StereoDepthConfig(
                height=128,
                width=128,
                encoding_mode="pair_in_context",
                readout="argmax",
                zoom_iters=zoom_iters,
                bootstrap_resamples=50,
                use_bf16=False,
            ),
        )
        assert res["benchmark"] == "stereo_depth"
        assert res["n_pairs"] == 2
        assert res["stereo_depth_acc"] == pytest.approx(1.0, abs=1e-6)
        assert res["kitti_1000_acc"] == pytest.approx(1.0, abs=1e-6)
        assert res["kitti_500_flipud_acc"] == pytest.approx(1.0, abs=1e-6)
        assert 0.0 <= res["stereo_ratio_mean"] <= 1.0

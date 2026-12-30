"""Tests for zero-shot TAP-Vid dense correspondence & point tracking evaluation."""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nursery.eval.checkpoints import load_checkpoint
from nursery.eval.point_tracking import (
    PointTrackingConfig,
    PointTrackingVideo,
    compute_tracking_metrics,
    evaluate_point_tracking,
    load_tapvid_dataset,
    match_query_to_frame,
    sample_feature_grid,
    track_video_from_features,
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


def _tiny_vision_ckpt(tmp_path: Path) -> Path:
    cfg = ExperimentConfig(
        data=DataConfig(frames_per_clip=4, height=48, width=64),
        model=ModelConfig(
            vision_dim=48,
            vision_depth=1,
            vision_heads=4,
            patch_size=16,
            proj_dim=48,
            align_dim=32,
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
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.step = 12
    return trainer.save_checkpoint(tmp_path / "run_track")


def _encode_jpeg_bytes(arr_hwc: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_hwc).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_sample_and_match_exact_patch_recovery_including_borders() -> None:
    # Build orthonormal unique feature vector at every (r, c) patch cell.
    h_p, w_p = 4, 6
    dim = h_p * w_p
    eye = torch.eye(dim, dtype=torch.float32).reshape(h_p, w_p, dim)

    # Query centers including corners (0, 0) and (h_p-1, w_p-1).
    test_cells = [(0, 0), (0, w_p - 1), (h_p - 1, 0), (h_p - 1, w_p - 1), (2, 3)]
    coords = torch.tensor(
        [[(c + 0.5) / w_p, (r + 0.5) / h_p] for r, c in test_cells],
        dtype=torch.float32,
    )
    sampled = sample_feature_grid(eye, coords)

    for readout in ("argmax", "soft_argmax_local"):
        pred = match_query_to_frame(sampled, eye, readout=readout, temperature=0.01)  # type: ignore[arg-type]
        assert torch.allclose(pred, coords, atol=1e-4)


def test_track_video_moving_feature_beats_zero_motion_and_handles_occlusion() -> None:
    # Feature map where a unique target token moves horizontally from col 1 -> col 4 -> col 5.
    t_len, h_p, w_p, dim = 4, 4, 8, 32
    torch.manual_seed(0)
    bg = torch.randn(1, 1, 1, dim)
    bg = bg / bg.norm(dim=-1, keepdim=True)
    # Orthogonal marker vector for the tracked object.
    marker = torch.randn(dim)
    marker = marker - (marker @ bg.view(-1)) * bg.view(-1)
    marker = marker / marker.norm()

    feats = bg.expand(t_len, h_p, w_p, dim).clone()
    # Point 0 moves across frames 0..3; Point 1 is occluded at t=0, visible at t=1,3; Point 2 always occluded.
    cols = [1, 3, 5, 6]
    row = 2
    for t, c in enumerate(cols):
        feats[t, row, c] = marker

    points = np.zeros((3, t_len, 2), dtype=np.float32)
    for t, c in enumerate(cols):
        points[0, t] = [(c + 0.5) / w_p, (row + 0.5) / h_p]
        points[1, t] = [(c + 0.5) / w_p, (row + 0.5) / h_p]
    occluded = np.array(
        [
            [False, False, False, False],
            [True, False, True, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )

    pred, gt, zero = track_video_from_features(
        feats, points, occluded, query_mode="first", readout="argmax"
    )
    # Point 0 has 3 targets (t=1,2,3); Point 1 has 1 target (t=3); Point 2 has 0.
    assert pred.shape == (4, 2)
    m_model = compute_tracking_metrics(pred, gt)
    m_zero = compute_tracking_metrics(zero, gt)
    assert m_model["average_pts_within_thresh"] == pytest.approx(1.0, abs=1e-6)
    assert m_model["mean_l2_px_256"] == pytest.approx(0.0, abs=1e-4)
    assert m_zero["average_pts_within_thresh"] < 0.2

    pred_adj, gt_adj, _ = track_video_from_features(
        feats, points, occluded, query_mode="adjacent", readout="argmax"
    )
    # Adjacent visible pairs: Point 0 has (0,1), (1,2), (2,3); Point 1 has none.
    assert pred_adj.shape == (3, 2)
    assert compute_tracking_metrics(pred_adj, gt_adj)["average_pts_within_thresh"] == pytest.approx(1.0)

    # Non-finite coordinates are masked cleanly as occluded instead of producing NaN.
    pts_nan = points.copy()
    pts_nan[0, 2] = [np.nan, np.nan]
    pred_n, gt_n, _ = track_video_from_features(
        feats, pts_nan, occluded, query_mode="first", readout="argmax"
    )
    assert pred_n.shape == (3, 2)
    assert torch.isfinite(pred_n).all() and torch.isfinite(gt_n).all()


def test_load_tapvid_pkl_jpeg_and_npz_dir(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 256, size=(5, 48, 64, 3), dtype=np.uint8)
    points = rng.uniform(0.1, 0.9, size=(4, 5, 2)).astype(np.float32)
    occluded = np.zeros((4, 5), dtype=bool)

    # Official DeepMind JPEG-bytes dict pickle format.
    pkl_path = tmp_path / "tapvid_davis.pkl"
    payload = {
        "bear": {
            "video": [_encode_jpeg_bytes(f) for f in frames],
            "points": points,
            "occluded": occluded,
        }
    }
    with pkl_path.open("wb") as fh:
        pickle.dump(payload, fh)

    loaded_pkl = load_tapvid_dataset(pkl_path)
    assert len(loaded_pkl) == 1
    assert loaded_pkl[0].name == "bear"
    assert loaded_pkl[0].frames.shape == (5, 48, 64, 3)

    # Directory of .npz files.
    npz_dir = tmp_path / "npz_vids"
    npz_dir.mkdir()
    np.savez(npz_dir / "seq_a.npz", video=frames, points=points, occluded=occluded)
    loaded_npz = load_tapvid_dataset(npz_dir)
    assert len(loaded_npz) == 1
    assert loaded_npz[0].name == "seq_a"

    # Float [0, 1] video array scales cleanly to uint8 [0, 255] instead of truncating to 0.
    float_npz = tmp_path / "float_seq.npz"
    np.savez(float_npz, video=np.full((3, 32, 48, 3), 0.5, dtype=np.float32), points=points[:, :3], occluded=occluded[:, :3])
    loaded_float = load_tapvid_dataset(float_npz)
    assert int(loaded_float[0].frames.min()) >= 127 and int(loaded_float[0].frames.max()) <= 128

    # Dict pickle ordering is deterministically sorted by key when max_videos is applied.
    pkl_multi = tmp_path / "multi.pkl"
    with pkl_multi.open("wb") as fh:
        pickle.dump(
            {
                "zebra": {"video": frames, "points": points, "occluded": occluded},
                "alpha": {"video": frames, "points": points, "occluded": occluded},
            },
            fh,
        )
    loaded_one = load_tapvid_dataset(pkl_multi, max_videos=1)
    assert [v.name for v in loaded_one] == ["alpha"]


def test_evaluate_point_tracking_multi_and_single_frame_end_to_end(tmp_path: Path) -> None:
    ckpt = _tiny_vision_ckpt(tmp_path)
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)

    rng = np.random.default_rng(9)
    videos = [
        PointTrackingVideo(
            name=f"synthetic_seq_{i}",
            frames=rng.integers(0, 256, size=(6, 64, 96, 3), dtype=np.uint8),
            points=rng.uniform(0.05, 0.95, size=(5, 6, 2)).astype(np.float32),
            occluded=np.zeros((5, 6), dtype=bool),
        )
        for i in range(3)
    ]

    for enc_mode in ("multi_frame", "single_frame"):
        for q_mode in ("first", "adjacent"):
            res = evaluate_point_tracking(
                loaded,
                videos,
                config=PointTrackingConfig(
                    height=48,
                    width=64,
                    encoding_mode=enc_mode,  # type: ignore[arg-type]
                    query_mode=q_mode,  # type: ignore[arg-type]
                    bootstrap_resamples=200,
                    use_bf16=False,
                ),
            )
            assert res["benchmark"] == "point_tracking"
            assert res["step"] == 12
            assert res["frame_views_seen"] == 12 * 32 * 8 * 4
            assert res["prefix_tier"] == "10%"
            assert res["seed"] == 0
            assert res["encoding_mode"] == enc_mode
            assert res["query_mode"] == q_mode
            assert res["n_videos"] == 3
            assert res["n_pairs"] > 0
            assert 0.0 <= res["average_pts_within_thresh"] <= 1.0
            assert res["average_pts_within_thresh_ci95_lo"] <= res["average_pts_within_thresh"] + 1e-6
            assert res["average_pts_within_thresh"] <= res["average_pts_within_thresh_ci95_hi"] + 1e-6
            assert res["delta_over_zero_motion_ci95_lo"] <= res["delta_over_zero_motion"] + 1e-6
            assert res["delta_over_zero_motion"] <= res["delta_over_zero_motion_ci95_hi"] + 1e-6
            assert res["delta_1"] <= res["delta_2"] <= res["delta_4"] <= res["delta_8"] <= res["delta_16"]

    # Short video (T < clip_len) + all-occluded video skipped cleanly without skewing averages.
    v_short = PointTrackingVideo(
        name="short_seq",
        frames=rng.integers(0, 256, size=(2, 48, 64, 3), dtype=np.uint8),
        points=rng.uniform(0.1, 0.9, size=(3, 2, 2)).astype(np.float32),
        occluded=np.zeros((3, 2), dtype=bool),
    )
    v_occ = PointTrackingVideo(
        name="all_occluded",
        frames=rng.integers(0, 256, size=(4, 48, 64, 3), dtype=np.uint8),
        points=rng.uniform(0.1, 0.9, size=(3, 4, 2)).astype(np.float32),
        occluded=np.ones((3, 4), dtype=bool),
    )
    cfg_t = PointTrackingConfig(height=48, width=64, clip_len=6, use_bf16=False)
    r_short = evaluate_point_tracking(loaded, [v_short], config=cfg_t)
    r_mix = evaluate_point_tracking(loaded, [v_short, v_occ], config=cfg_t)
    assert r_short == r_mix and r_mix["n_videos"] == 1

    # Pixel-scale coordinates are rejected instead of silently clamped to 1.0.
    v_pix = PointTrackingVideo(
        name="pixel_coords",
        frames=v_short.frames,
        points=rng.uniform(10.0, 40.0, size=(3, 2, 2)).astype(np.float32),
        occluded=np.zeros((3, 2), dtype=bool),
    )
    with pytest.raises(ValueError, match="normalized point coordinates"):
        evaluate_point_tracking(loaded, [v_pix], config=cfg_t)


def test_point_tracking_pair_in_context_and_aj_oa_metrics(tmp_path: Path) -> None:
    ckpt = _tiny_vision_ckpt(tmp_path)
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)
    rng = np.random.default_rng(21)
    occ = np.zeros((4, 5), dtype=bool)
    occ[0, 3] = True
    occ[1, 2] = True
    videos = [
        PointTrackingVideo(
            name=f"pair_ctx_seq_{i}",
            frames=rng.integers(0, 256, size=(5, 48, 64, 3), dtype=np.uint8),
            points=rng.uniform(0.1, 0.9, size=(4, 5, 2)).astype(np.float32),
            occluded=occ.copy(),
        )
        for i in range(2)
    ]
    res = evaluate_point_tracking(
        loaded,
        videos,
        config=PointTrackingConfig(
            height=48,
            width=64,
            encoding_mode="pair_in_context",
            feature_norm="layernorm",
            occ_thresh=0.05,
            bootstrap_resamples=50,
            use_bf16=False,
        ),
    )
    assert res["encoding_mode"] == "pair_in_context"
    assert 0.0 <= res["average_jaccard"] <= 1.0
    assert 0.0 <= res["occlusion_accuracy"] <= 1.0

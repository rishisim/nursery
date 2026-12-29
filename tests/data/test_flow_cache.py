"""Unit tests for 15 Hz 9-channel optical flow summary and train-only stats."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nursery.data.flow_cache import (
    FLOW_NUM_CHANNELS,
    compute_flow_channel_stats,
    summarize_flow_field,
)


def test_summarize_flow_field_pan_divergence_curl_and_lower_half():
    h, w = 64, 36
    # 1. Pure rightward pan: dx = +3.6 px/s -> normalized +0.10 frame-widths/s.
    pan = np.zeros((h, w, 2), dtype=np.float32)
    pan[..., 0] = 3.6
    vec_pan = summarize_flow_field(pan, dt_sec=1.0)
    assert vec_pan.shape == (FLOW_NUM_CHANNELS,)
    assert np.isclose(vec_pan[0], 0.10, atol=1e-5)  # mean_dx
    assert np.isclose(vec_pan[1], 0.0, atol=1e-5)   # mean_dy
    assert np.isclose(vec_pan[3], 0.0, atol=1e-5)   # std_dx
    assert np.isclose(vec_pan[5], 0.0, atol=1e-5)   # divergence
    assert np.isclose(vec_pan[6], 0.0, atol=1e-5)   # curl

    # 2. Pure radial expansion -> positive divergence, ~0 curl.
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    expand = np.stack([xx * w, yy * h], axis=-1).astype(np.float32)
    vec_exp = summarize_flow_field(expand, dt_sec=1.0)
    assert vec_exp[5] > 0.5
    assert abs(vec_exp[6]) < 1e-5

    # 3. Pure counter-clockwise rotation -> positive curl, ~0 divergence.
    rot = np.stack([-yy * w, xx * h], axis=-1).astype(np.float32)
    vec_rot = summarize_flow_field(rot, dt_sec=1.0)
    assert vec_rot[6] > 0.5
    assert abs(vec_rot[5]) < 1e-5

    # 4. Lower-half-only motion (hands/held toy at bottom of portrait frame).
    lower = np.zeros((h, w, 2), dtype=np.float32)
    lower[h // 2 :, :, 0] = 10.0
    vec_low = summarize_flow_field(lower, dt_sec=1.0)
    assert vec_low[7] == 0.0       # top_half_mag
    assert vec_low[8] > 0.2        # bottom_half_mag


def test_compute_flow_channel_stats_handles_empty_and_valid(tmp_path: Path):
    empty = compute_flow_channel_stats([])
    assert empty["num_samples"] == 0
    assert empty["std"] == [1.0] * FLOW_NUM_CHANNELS

    p = tmp_path / "f1.npy"
    arr = np.linspace(-1.0, 1.0, 90, dtype=np.float16).reshape(10, FLOW_NUM_CHANNELS)
    np.save(p, arr)
    stats = compute_flow_channel_stats([p])
    assert stats["num_files"] == 1
    assert stats["num_samples"] == 10
    assert all(s >= 1e-4 for s in stats["std"])

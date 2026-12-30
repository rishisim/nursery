"""Unit tests for signal streams, non-wrapping linear lag curves, and talking-face audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nursery.analysis.signal_lag_audit import (
    aggregate_lag_curves_clustered,
    compute_talking_face_audit,
    extract_non_wrapping_windows,
    plot_signal_lag_audit,
)
from nursery.analysis.signal_streams import compute_leftover_visual_motion
from nursery.data.babyview_transcripts import classify_utterances


def test_non_wrapping_linear_lag_never_wraps_edges():
    hz = 10.0
    sig = np.zeros(600, dtype=np.float64)
    sig[-20:] = 999.0
    sig[:15] = 777.0

    lags, win = extract_non_wrapping_windows(sig, np.array([1.0]), hz=hz, max_lag_sec=5.0)
    assert lags[0] == -5.0 and lags[-1] == 5.0 and lags.size == 101
    pre_oob = lags < -1.0 - 1e-9
    assert np.all(np.isnan(win[0, pre_oob]))
    assert not np.any(win[0] == 999.0)

    _, win_end = extract_non_wrapping_windows(sig, np.array([59.0]), hz=hz, max_lag_sec=5.0)
    post_oob = lags > 1.0 + 1e-9
    assert np.all(np.isnan(win_end[0, post_oob]))
    assert not np.any(win_end[0] == 777.0)

    _, win_shift = extract_non_wrapping_windows(
        sig, np.array([40.0]), hz=hz, max_lag_sec=5.0, linear_shift_sec=30.0
    )
    assert np.all(np.isnan(win_shift[0]))


def test_leftover_visual_motion_isolates_world_motion():
    rng = np.random.default_rng(7)
    n = 600
    gyro = rng.uniform(0.0, 2.0, size=n)
    flow = 1.5 + 4.0 * gyro
    gyro[200:220] = 0.05
    flow[200:220] = 1.5 + 4.0 * 0.05 + 12.0

    out = compute_leftover_visual_motion(flow, gyro)
    assert abs(out["slope"] - 4.0) < 0.05
    assert abs(out["intercept"] - 1.5) < 0.05
    assert np.nanmean(out["leftover"][200:220]) > 11.5
    assert np.nanmean(out["leftover"][:150]) < 0.1


def test_talking_face_audit_survives_noisy_relu_leftover():
    """Regression test: ReLU max(0, signed) noise must NOT collapse low_world_thresh to 0.0."""
    rng = np.random.default_rng(42)
    n = 1200
    gyro = rng.uniform(0.5, 2.0, size=n)
    world = rng.uniform(1.0, 4.0, size=n)
    flow = 1.0 + 3.0 * gyro + world + rng.normal(0.0, 0.2, size=n)

    naming_t = np.array([15.0, 35.0, 55.0])
    non_naming_t = np.array([75.0, 95.0, 110.0])
    for t in naming_t:
        c = int(t * 10)
        gyro[c - 20 : c + 10] = 0.05
        flow[c - 20 : c + 10] = 1.0 + 3.0 * 0.05 + 8.0 + rng.normal(0.0, 0.2, size=30)
    for t in non_naming_t:
        c = int(t * 10)
        gyro[c - 20 : c + 10] = 0.05
        flow[c - 20 : c + 10] = 1.0 + 3.0 * 0.05 + rng.normal(0.0, 0.2, size=30)

    res = compute_leftover_visual_motion(flow, gyro)
    assert np.mean(res["leftover"] == 0.0) > 0.1
    audit = compute_talking_face_audit(gyro, res["leftover"], naming_t, non_naming_t, hz=10.0)
    assert audit["valid"] is True
    assert audit["low_world_motion_threshold"] > 0.0
    assert audit["naming"]["still_head_utterances"] == 3
    assert audit["naming"]["active_world_given_still_rate"] == 1.0
    assert audit["non_naming"]["still_head_utterances"] == 3
    assert audit["non_naming"]["talking_face_given_still_rate"] == 1.0


def test_utterance_classification_talking_face_audit_and_plot(tmp_path: Path):
    utts = [
        {"onset_sec": 10.0, "text": "Look at the red ball!", "speaker": "FEM"},
        {"onset_sec": 25.0, "text": "Oh good job sweetie!", "speaker": "FEM"},
        {"onset_sec": 35.0, "text": "ball ball", "speaker": "KCHI"},
    ]
    naming, non_naming = classify_utterances(utts)
    assert naming.tolist() == [10.0]
    assert non_naming.tolist() == [25.0]

    n = 600
    gyro = np.full(n, 1.5)
    leftover = np.full(n, 2.0)
    gyro[80:115] = 0.05
    leftover[80:115] = 8.0
    gyro[230:265] = 0.05
    leftover[230:265] = 0.05

    audit = compute_talking_face_audit(gyro, leftover, naming, non_naming, hz=10.0)
    assert audit["valid"] is True
    assert audit["naming"]["still_head_utterances"] == 1
    assert audit["naming"]["talking_face_given_still_rate"] == 0.0
    assert audit["naming"]["active_world_given_still_rate"] == 1.0
    assert audit["non_naming"]["still_head_utterances"] == 1
    assert audit["non_naming"]["talking_face_given_still_rate"] == 1.0

    lags, w1 = extract_non_wrapping_windows(gyro, naming, hz=10.0, max_lag_sec=5.0)
    _, w2 = extract_non_wrapping_windows(gyro, non_naming, hz=10.0, max_lag_sec=5.0)
    agg_nam = aggregate_lag_curves_clustered([w1, w1 * 1.1], n_boot=50, seed=0)
    agg_non = aggregate_lag_curves_clustered([w2, w2 * 0.9], n_boot=50, seed=0)
    assert agg_nam["n_recordings"] == 2
    assert len(agg_nam["mean"]) == lags.size

    summary = {
        "lags_sec": lags.tolist(),
        "lag_curves": {
            "head_gyro": {"naming": agg_nam, "non_naming": agg_non},
            "leftover_visual_motion": {"naming": agg_nam, "non_naming": agg_non},
            "raw_audio_db": {"naming": agg_nam, "non_naming": agg_non},
        },
        "talking_face_audit": {
            "naming": audit["naming"],
            "non_naming": audit["non_naming"],
        },
    }
    import pytest

    pytest.importorskip("matplotlib")
    png = plot_signal_lag_audit(summary, tmp_path / "signal_lag_audit.png")
    assert png.exists() and png.stat().st_size > 10_000

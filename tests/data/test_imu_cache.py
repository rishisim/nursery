"""Unit tests for 200 Hz 9-channel IMU cache extraction and train-only stats."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np

from nursery.data.imu_cache import (
    IMU_NUM_CHANNELS,
    compute_channel_stats,
    extract_imu_array_from_zip,
    parse_gpmf_meta_stream,
    write_imu_cache_file,
)


def _make_gpmf_meta(tag: str, unit: str, blocks: list[tuple[float, float, list[tuple[float, float, float]]]]) -> bytes:
    lines = ["VIDEO FRAMERATE:", "  59.940 with 240 frames"]
    for t0, t1, vals in blocks:
        lines.append("PAYLOAD TIME:")
        lines.append(f"  {t0:.3f} to {t1:.3f} seconds")
        lines.append("SCALED DATA:")
        for x, y, z in vals:
            lines.append(f"  {tag} {x:.3f}{unit}, {y:.3f}{unit}, {z:.3f}{unit}, ")
    lines.append("COMPUTED SAMPLING RATES:")
    lines.append(f"  {tag} sampling rate = 200.000000Hz (time 0.000000 to 2.000000),")
    return ("\n".join(lines) + "\n").encode("latin-1")


def _make_combined_csv(rows: list[dict[str, float]]) -> bytes:
    buf = io.StringIO()
    cols = [
        "Timestamp (s)",
        "ACCL_X (m/s²)", "ACCL_Y (m/s²)", "ACCL_Z (m/s²)",
        "GYRO_X (rad/s)", "GYRO_Y (rad/s)", "GYRO_Z (rad/s)",
        "GRAV_X (m/s²)", "GRAV_Y (m/s²)", "GRAV_Z (m/s²)",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def test_parse_gpmf_meta_stream_latin1_and_footer_skip():
    # Block 0 has 199 samples, Block 1 has 200 samples -> exact per-payload timestamps.
    b0 = [(float(i), -9.8, 0.5) for i in range(199)]
    b1 = [(1000.0 + float(i), -9.8, 0.5) for i in range(200)]
    raw = _make_gpmf_meta("ACCL", "m/s²", [(0.0, 1.0, b0), (1.0, 2.0, b1)]).decode("latin-1")
    times, vals = parse_gpmf_meta_stream(raw, "ACCL")
    assert times.shape == (399,)
    assert vals.shape == (399, 3)
    assert np.isclose(times[0], 0.0)
    assert np.isclose(times[199], 1.0)
    assert vals[199, 0] == 1000.0


def test_extract_imu_prefers_raw_200hz_and_combined_aligned_grav(tmp_path: Path):
    zp = tmp_path / "sample_imu.zip"
    # Raw ACCL/GYRO at ~200 Hz over 2.0 s with a sharp spike at t=1.0 s.
    accl_b0 = [(0.0, -9.8, 0.0)] * 200
    accl_b1 = [(5.0, -9.8, 1.0)] * 200
    gyro_b0 = [(0.1, 0.2, 0.3)] * 200
    gyro_b1 = [(1.5, -0.5, 0.0)] * 200

    comb_rows = []
    for i in range(120):
        t = i / 60.0
        comb_rows.append({
            "Timestamp (s)": t,
            "ACCL_X (m/s²)": 99.0, "ACCL_Y (m/s²)": 99.0, "ACCL_Z (m/s²)": 99.0,
            "GYRO_X (rad/s)": 99.0, "GYRO_Y (rad/s)": 99.0, "GYRO_Z (rad/s)": 99.0,
            "GRAV_X (m/s²)": 0.0, "GRAV_Y (m/s²)": -0.98, "GRAV_Z (m/s²)": -0.199,
        })

    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("ACCL_meta.txt", _make_gpmf_meta("ACCL", "m/s²", [(0.0, 1.0, accl_b0), (1.0, 2.0, accl_b1)]))
        zf.writestr("GYRO_meta.txt", _make_gpmf_meta("GYRO", "rad/s", [(0.0, 1.0, gyro_b0), (1.0, 2.0, gyro_b1)]))
        zf.writestr("imu_combined.csv", _make_combined_csv(comb_rows))

    arr, meta = extract_imu_array_from_zip(zp, duration_sec=2.0, hz=200.0)
    assert arr.shape == (400, IMU_NUM_CHANNELS)
    assert meta["accl_source"] == "raw_meta"
    assert meta["gyro_source"] == "raw_meta"
    assert meta["grav_source"] == "imu_combined"
    # Confirm raw_meta was used (not imu_combined's dummy 99.0).
    assert np.allclose(arr[:190, 0], 0.0, atol=1e-3)
    assert np.allclose(arr[210:, 0], 5.0, atol=1e-3)
    assert np.allclose(arr[210:, 3], 1.5, atol=1e-3)
    # Confirm unit-normalized GRAV vector.
    g_norms = np.linalg.norm(arr[:, 6:9], axis=1)
    assert np.allclose(g_norms, 1.0, atol=1e-4)


def test_grav_meta_fallback_swaps_xy_and_atomic_write_stats(tmp_path: Path):
    zp = tmp_path / "raw_only.zip"
    accl_b0 = [(0.0, -9.8, 0.0)] * 200
    gyro_b0 = [(0.0, 0.0, 0.0)] * 200
    # Raw GRAV_meta has X/Y swapped: (-0.981, -0.010, -0.196) -> aligned (-0.010, -0.981, -0.196).
    grav_b0 = [(-0.981, -0.010, -0.196)] * 60
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("ACCL_meta.txt", _make_gpmf_meta("ACCL", "m/s²", [(0.0, 1.0, accl_b0)]))
        zf.writestr("GYRO_meta.txt", _make_gpmf_meta("GYRO", "rad/s", [(0.0, 1.0, gyro_b0)]))
        zf.writestr("GRAV_meta.txt", _make_gpmf_meta("GRAV", "", [(0.0, 1.0, grav_b0)]))

    out_npy = tmp_path / "cache" / "rec1.npy"
    meta = write_imu_cache_file(zp, out_npy, duration_sec=1.0, hz=200.0)
    assert meta["grav_source"] == "raw_meta_xy_swapped"
    assert not meta["reused"]
    loaded = np.load(out_npy)
    assert loaded.dtype == np.float16
    assert loaded.shape == (200, IMU_NUM_CHANNELS)
    # Verify X and Y were un-swapped cleanly.
    assert abs(float(loaded[50, 6]) - (-0.010)) < 0.01
    assert abs(float(loaded[50, 7]) - (-0.981)) < 0.01

    # Re-running without overwrite reuses existing cache.
    meta2 = write_imu_cache_file(zp, out_npy, duration_sec=1.0, hz=200.0)
    assert meta2["reused"]

    stats = compute_channel_stats([out_npy])
    assert stats["num_files"] == 1
    assert stats["num_samples"] == 200
    assert len(stats["mean"]) == IMU_NUM_CHANNELS
    assert all(s >= 1e-4 for s in stats["std"])

"""Offline 200 Hz 9-channel IMU cache extraction from Redivis BabyView zips.

Parses raw ~200 Hz GoPro GPMF ``ACCL_meta.txt`` and ``GYRO_meta.txt`` payloads
using each block's exact ``PAYLOAD TIME: t0 to t1 seconds`` brackets (avoiding
mid-recording linear-stretch drift observed in downsampled ``imu_combined.csv``)
and combines them with axis-aligned unit-vector ``GRAV`` from ``imu_combined.csv``
(falling back to X/Y-corrected ``GRAV_meta.txt`` if needed).

Channel order (9 channels, float16, uniform 200 Hz grid):
    [ACCL_x, ACCL_y, ACCL_z, GYRO_x, GYRO_y, GYRO_z, GRAV_x, GRAV_y, GRAV_z]
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

IMU_CHANNELS: tuple[str, ...] = (
    "ACCL_x",
    "ACCL_y",
    "ACCL_z",
    "GYRO_x",
    "GYRO_y",
    "GYRO_z",
    "GRAV_x",
    "GRAV_y",
    "GRAV_z",
)
IMU_NUM_CHANNELS = len(IMU_CHANNELS)
DEFAULT_IMU_HZ = 200.0

_PAYLOAD_TIME_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s+to\s+([0-9]+(?:\.[0-9]+)?)\s+seconds\b")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")


def parse_gpmf_meta_stream(text: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a raw GoPro GPMF ``*_meta.txt`` stream into ``(times_sec, xyz)``.

    Stops cleanly at the ``COMPUTED SAMPLING RATES:`` footer and assigns each
    sample inside a payload block linearly across ``[t0, t1)`` so timestamps
    remain locked to the MP4 container clock across long recordings.
    """
    t_blocks: list[np.ndarray] = []
    v_blocks: list[np.ndarray] = []
    cur_t0: float | None = None
    cur_t1: float | None = None
    cur_vals: list[tuple[float, float, float]] = []
    tag_upper = tag.upper()
    tag_len = len(tag_upper)

    def _flush() -> None:
        if cur_t0 is None or cur_t1 is None or not cur_vals:
            return
        if cur_t1 <= cur_t0:
            return
        n = len(cur_vals)
        t_blocks.append(np.linspace(cur_t0, cur_t1, n, endpoint=False, dtype=np.float64))
        v_blocks.append(np.asarray(cur_vals, dtype=np.float64))

    for line in text.splitlines():
        if "COMPUTED SAMPLING RATES" in line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        match = _PAYLOAD_TIME_RE.match(stripped)
        if match:
            _flush()
            cur_t0 = float(match.group(1))
            cur_t1 = float(match.group(2))
            cur_vals = []
            continue
        if cur_t0 is not None and stripped.upper().startswith(tag_upper):
            nums = _FLOAT_RE.findall(stripped[tag_len:])
            if len(nums) >= 3:
                cur_vals.append((float(nums[0]), float(nums[1]), float(nums[2])))

    _flush()
    if not t_blocks:
        return np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    times = np.concatenate(t_blocks, axis=0)
    vals = np.vstack(v_blocks)
    # Guard against occasional non-monotonic payload boundaries.
    order = np.argsort(times, kind="mergesort")
    return times[order], vals[order]


def _parse_imu_combined_csv(raw_bytes: bytes) -> dict[str, np.ndarray]:
    """Parse ``imu_combined.csv`` into timestamp, accl, gyro, and grav arrays."""
    reader = csv.DictReader(io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8-sig", newline=""))
    cols = list(reader.fieldnames or [])
    if not cols:
        raise ValueError("Empty imu_combined.csv header")

    t_col = next((c for c in cols if "time" in c.lower() or c.lower() in ("t", "cts")), cols[0])
    acols = [c for c in cols if "accl" in c.lower() or "accel" in c.lower()][:3]
    gcols = [c for c in cols if "gyro" in c.lower()][:3]
    vcols = [c for c in cols if "grav" in c.lower()][:3]

    ts: list[float] = []
    accl: list[list[float]] = []
    gyro: list[list[float]] = []
    grav: list[list[float]] = []

    for row in reader:
        try:
            t_val = float(row[t_col])
        except (KeyError, TypeError, ValueError):
            continue
        ts.append(t_val)
        if len(acols) == 3:
            try:
                accl.append([float(row[c]) for c in acols])
            except (TypeError, ValueError):
                accl.append([np.nan, np.nan, np.nan])
        if len(gcols) == 3:
            try:
                gyro.append([float(row[c]) for c in gcols])
            except (TypeError, ValueError):
                gyro.append([np.nan, np.nan, np.nan])
        if len(vcols) == 3:
            try:
                grav.append([float(row[c]) for c in vcols])
            except (TypeError, ValueError):
                grav.append([np.nan, np.nan, np.nan])

    t_arr = np.asarray(ts, dtype=np.float64)
    if t_arr.size >= 2 and (t_col.lower() == "cts" or "ms" in t_col.lower()):
        t_arr = t_arr / 1000.0
    if t_arr.size >= 1 and t_arr[0] > 5.0:
        t_arr = t_arr - t_arr[0]

    result: dict[str, np.ndarray] = {"time": t_arr}
    if accl:
        result["accl"] = np.asarray(accl, dtype=np.float64)
    if gyro:
        result["gyro"] = np.asarray(gyro, dtype=np.float64)
    if grav:
        result["grav"] = np.asarray(grav, dtype=np.float64)
    return result


def _interp_3axis(
    src_t: np.ndarray,
    src_xyz: np.ndarray,
    grid_t: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a 3-axis series onto ``grid_t``, ignoring NaN rows."""
    out = np.zeros((grid_t.size, 3), dtype=np.float64)
    if src_t.size == 0 or src_xyz.shape[0] == 0:
        return out
    finite = np.isfinite(src_t) & np.all(np.isfinite(src_xyz), axis=1)
    t_v = src_t[finite]
    v_v = src_xyz[finite]
    if t_v.size == 0:
        return out
    if t_v.size == 1:
        out[:] = v_v[0]
        return out
    order = np.argsort(t_v, kind="mergesort")
    t_v = t_v[order]
    v_v = v_v[order]
    for axis in range(3):
        out[:, axis] = np.interp(grid_t, t_v, v_v[:, axis])
    return out


def extract_imu_array_from_zip(
    imu_zip_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_IMU_HZ,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a uniform ``hz`` 9-channel ``float32`` array ``(T, 9)`` from an IMU zip.

    Priority:
    - ``ACCL`` & ``GYRO``: raw ~200 Hz ``ACCL_meta.txt`` / ``GYRO_meta.txt`` with
      exact payload timestamps; falls back to ``imu_combined.csv`` if missing.
    - ``GRAV``: axis-aligned unit vector from ``imu_combined.csv``; falls back to
      ``GRAV_meta.txt`` with GoPro X/Y axis swap corrected (``[y, x, z]``).
    """
    with zipfile.ZipFile(imu_zip_path, "r") as zf:
        names = zf.namelist()
        comb_name = next((m for m in names if m.lower().endswith("imu_combined.csv")), None)
        accl_name = next((m for m in names if "accl_meta" in m.lower()), None)
        gyro_name = next((m for m in names if "gyro_meta" in m.lower()), None)
        grav_name = next((m for m in names if "grav_meta" in m.lower()), None)

        combined = _parse_imu_combined_csv(zf.read(comb_name)) if comb_name else {}

        t_accl, v_accl = (
            parse_gpmf_meta_stream(zf.read(accl_name).decode("latin-1", errors="replace"), "ACCL")
            if accl_name
            else (np.empty(0), np.empty((0, 3)))
        )
        t_gyro, v_gyro = (
            parse_gpmf_meta_stream(zf.read(gyro_name).decode("latin-1", errors="replace"), "GYRO")
            if gyro_name
            else (np.empty(0), np.empty((0, 3)))
        )

        accl_source = "raw_meta"
        if t_accl.size < 2 and "accl" in combined:
            t_accl, v_accl = combined["time"], combined["accl"]
            accl_source = "imu_combined"

        gyro_source = "raw_meta"
        if t_gyro.size < 2 and "gyro" in combined:
            t_gyro, v_gyro = combined["time"], combined["gyro"]
            gyro_source = "imu_combined"

        grav_source = "imu_combined"
        if "grav" in combined and combined["time"].size >= 2:
            t_grav, v_grav = combined["time"], combined["grav"]
        elif grav_name:
            t_grav, v_grav_raw = parse_gpmf_meta_stream(
                zf.read(grav_name).decode("latin-1", errors="replace"), "GRAV"
            )
            # Raw GoPro GRAV_meta.txt swaps X and Y relative to ACCL/GYRO.
            v_grav = v_grav_raw[:, [1, 0, 2]] if v_grav_raw.shape[0] > 0 else v_grav_raw
            grav_source = "raw_meta_xy_swapped"
        else:
            t_grav, v_grav = np.empty(0), np.empty((0, 3))
            grav_source = "missing"

    if t_accl.size == 0 and t_gyro.size == 0:
        raise ValueError(f"No usable ACCL or GYRO data found in {imu_zip_path}")

    if duration_sec is None or duration_sec <= 0:
        ends = [arr[-1] for arr in (t_accl, t_gyro, t_grav) if arr.size > 0]
        duration_sec = float(max(ends)) if ends else 0.0
    if duration_sec <= 0:
        raise ValueError(f"Non-positive IMU duration in {imu_zip_path}")

    n_samples = max(1, round(duration_sec * hz))
    grid_t = np.arange(n_samples, dtype=np.float64) / hz

    accl_grid = _interp_3axis(t_accl, v_accl, grid_t)
    gyro_grid = _interp_3axis(t_gyro, v_gyro, grid_t)
    grav_grid = _interp_3axis(t_grav, v_grav, grid_t)

    # Re-normalize interpolated unit gravity vectors where non-zero.
    g_norm = np.linalg.norm(grav_grid, axis=1, keepdims=True)
    valid_g = g_norm > 1e-6
    grav_grid = np.where(valid_g, grav_grid / np.maximum(g_norm, 1e-6), 0.0)

    arr = np.concatenate([accl_grid, gyro_grid, grav_grid], axis=1).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    meta = {
        "hz": hz,
        "num_samples": n_samples,
        "duration_sec": round(duration_sec, 4),
        "accl_source": accl_source,
        "gyro_source": gyro_source,
        "grav_source": grav_source,
    }
    return arr, meta


def write_imu_cache_file(
    imu_zip_path: Path,
    out_npy_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_IMU_HZ,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and atomically write a ``float16`` ``(T, 9)`` ``.npy`` IMU cache."""
    if out_npy_path.exists() and not overwrite:
        arr = np.load(out_npy_path, mmap_mode="r")
        return {"reused": True, "shape": list(arr.shape), "hz": hz}

    arr, meta = extract_imu_array_from_zip(imu_zip_path, duration_sec=duration_sec, hz=hz)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npy_path.with_name(out_npy_path.name + ".partial")
    with tmp.open("wb") as handle:
        np.save(handle, np.clip(arr, -65000.0, 65000.0).astype(np.float16))
    os.replace(tmp, out_npy_path)
    meta["reused"] = False
    meta["shape"] = list(arr.shape)
    return meta


def compute_channel_stats(
    npy_paths: list[Path],
    *,
    min_std: float = 1e-4,
) -> dict[str, Any]:
    """Compute exact per-channel mean and std across train-split ``.npy`` caches."""
    total_count = 0
    used_files = 0
    sum_c = np.zeros(IMU_NUM_CHANNELS, dtype=np.float64)
    sq_sum_c = np.zeros(IMU_NUM_CHANNELS, dtype=np.float64)

    for path in npy_paths:
        if not path.exists():
            continue
        arr = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != IMU_NUM_CHANNELS or arr.shape[0] == 0:
            continue
        finite = np.all(np.isfinite(arr), axis=1)
        arr = arr[finite]
        if arr.shape[0] == 0:
            continue
        used_files += 1
        total_count += arr.shape[0]
        sum_c += arr.sum(axis=0)
        sq_sum_c += (arr * arr).sum(axis=0)

    if total_count == 0:
        return {
            "channels": list(IMU_CHANNELS),
            "num_files": 0,
            "num_samples": 0,
            "mean": [0.0] * IMU_NUM_CHANNELS,
            "std": [1.0] * IMU_NUM_CHANNELS,
        }

    mean = sum_c / total_count
    var = np.maximum(sq_sum_c / total_count - mean * mean, min_std * min_std)
    std = np.sqrt(var)
    return {
        "channels": list(IMU_CHANNELS),
        "num_files": used_files,
        "num_samples": int(total_count),
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }


def save_stats_json(path: Path, stats: dict[str, Any]) -> Path:
    """Atomically write owner-private ``0o600`` channel statistics JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path

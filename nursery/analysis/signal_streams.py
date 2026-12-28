"""Uniform-grid signal extraction from BabyView video, audio, and Redivis IMU zips.

Extracts three time-aligned 10 Hz streams per recording:
1. Head turning speed ||omega(t)|| from ~200 Hz GoPro gyroscope telemetry.
2. Mean dense optical flow speed (pixels/sec) using exact frame presentation timestamps.
3. Raw audio loudness envelope (RMS dB) and leftover visual motion after subtracting
   head-rotation flow predicted from IMU via Huber-robust regression.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any
import zipfile

import numpy as np


def _find_imu_columns(fieldnames: list[str]) -> tuple[str, list[str], list[str]]:
    lower_map = {c.lower(): c for c in fieldnames}
    time_col = None
    for cand in ("timestamp_s", "time_s", "time", "timestamp", "cts", "t", "seconds"):
        if cand in lower_map:
            time_col = lower_map[cand]
            break
    if time_col is None:
        for c in fieldnames:
            if "time" in c.lower() or "ts" in c.lower():
                time_col = c
                break
    if time_col is None:
        raise KeyError(f"No timestamp column found in IMU CSV: {fieldnames}")

    gyro_cols = [c for c in fieldnames if "gyro" in c.lower() and any(ax in c.lower() for ax in ("x", "y", "z"))]
    accl_cols = [
        c
        for c in fieldnames
        if ("accl" in c.lower() or "accel" in c.lower()) and any(ax in c.lower() for ax in ("x", "y", "z"))
    ]
    if len(gyro_cols) < 3:
        gyro_cols = [c for c in fieldnames if c.lower() in ("gx", "gy", "gz", "wx", "wy", "wz")]
    if len(accl_cols) < 3:
        accl_cols = [c for c in fieldnames if c.lower() in ("ax", "ay", "az")]
    if len(gyro_cols) < 3:
        raise KeyError(f"Could not find 3 gyroscope axes in IMU CSV: {fieldnames}")
    return time_col, gyro_cols[:3], accl_cols[:3]


def _is_millisecond_time_col(t_col: str, t_arr: np.ndarray, duration_sec: float) -> bool:
    col_l = t_col.lower()
    if col_l == "cts" or col_l.endswith("_ms") or "msec" in col_l or "millis" in col_l:
        return True
    if t_arr.size >= 2 and duration_sec > 0 and (t_arr[-1] - t_arr[0]) > duration_sec * 100.0:
        return True
    return False


def resample_to_grid(
    times_sec: np.ndarray,
    values: np.ndarray,
    *,
    duration_sec: float,
    hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin-average an irregular time series onto a uniform grid [0, duration_sec)."""
    n_bins = max(1, int(np.floor(duration_sec * hz)))
    grid_t = (np.arange(n_bins, dtype=np.float64) + 0.5) / hz
    out = np.full(n_bins, np.nan, dtype=np.float64)
    if times_sec.size == 0 or values.size == 0:
        return grid_t, out
    valid = np.isfinite(times_sec) & np.isfinite(values)
    t_v = times_sec[valid]
    y_v = values[valid]
    if t_v.size == 0:
        return grid_t, out
    idx = np.floor(t_v * hz).astype(np.int64)
    in_bounds = (idx >= 0) & (idx < n_bins)
    idx = idx[in_bounds]
    y_v = y_v[in_bounds]
    if idx.size == 0:
        return grid_t, out
    sums = np.bincount(idx, weights=y_v, minlength=n_bins)
    counts = np.bincount(idx, minlength=n_bins)
    has_data = counts > 0
    out[has_data] = sums[has_data] / counts[has_data]
    return grid_t, out


def load_imu_gyro_series(
    imu_zip_path: Path,
    *,
    duration_sec: float,
    hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ~200 Hz gyro speed ||omega(t)|| from a Redivis IMU zip onto a uniform grid."""
    with zipfile.ZipFile(imu_zip_path, "r") as zf:
        member = next((m for m in zf.namelist() if m.lower().endswith("imu_combined.csv")), None)
        if member is None:
            raise FileNotFoundError(f"imu_combined.csv not found inside {imu_zip_path}")
        with zf.open(member, "r") as raw_fp:
            reader = csv.DictReader(io.TextIOWrapper(raw_fp, encoding="utf-8-sig", newline=""))
            fieldnames = list(reader.fieldnames or [])
            t_col, gyro_cols, _ = _find_imu_columns(fieldnames)
            ts: list[float] = []
            speeds: list[float] = []
            for row in reader:
                try:
                    t = float(row[t_col])
                    gx = float(row[gyro_cols[0]])
                    gy = float(row[gyro_cols[1]])
                    gz = float(row[gyro_cols[2]])
                except (TypeError, ValueError):
                    continue
                ts.append(t)
                speeds.append(float(np.sqrt(gx * gx + gy * gy + gz * gz)))
    t_arr = np.asarray(ts, dtype=np.float64)
    s_arr = np.asarray(speeds, dtype=np.float64)
    if _is_millisecond_time_col(t_col, t_arr, duration_sec):
        t_arr = t_arr / 1000.0
    if t_arr.size >= 1 and t_arr[0] > 5.0:
        t_arr = t_arr - t_arr[0]
    return resample_to_grid(t_arr, s_arr, duration_sec=duration_sec, hz=hz)


def extract_optical_flow_series(
    video_path: Path,
    *,
    duration_sec: float,
    hz: float = 10.0,
    width: int = 160,
    height: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract dense Farneback mean optical flow speed (pixels/sec) using exact frame PTS.

    Uses spatial mean magnitude (NOT median) so moving hands/objects occupying a small
    fraction of a still-head frame remain clearly visible.
    """
    import cv2  # type: ignore

    n_bins = max(1, int(np.floor(duration_sec * hz)))
    grid_t = (np.arange(n_bins, dtype=np.float64) + 0.5) / hz
    flow_vals = np.full(n_bins, np.nan, dtype=np.float64)
    min_dt = (1.0 / hz) * 0.85

    times: list[float] = []
    mags: list[float] = []

    try:
        import av  # type: ignore

        with av.open(str(video_path)) as container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                return grid_t, flow_vals
            stream = vstreams[0]
            # Keep per-decoder thread count bounded for multi-worker HPC jobs.
            stream.thread_count = 1
            cv2.setNumThreads(1)
            tb = float(stream.time_base) if stream.time_base is not None else 1.0
            start_pts = stream.start_time if stream.start_time is not None else 0
            avg_fps = float(stream.average_rate) if stream.average_rate else 30.0

            prev_gray = None
            prev_t: float | None = None
            frame_idx = 0
            for frame in container.decode(stream):
                if frame.pts is not None:
                    t_sec = (frame.pts - start_pts) * tb
                else:
                    t_sec = frame_idx / avg_fps
                frame_idx += 1

                if prev_t is not None and (t_sec - prev_t) < min_dt:
                    continue

                gray_raw = frame.to_ndarray(format="gray")
                gray = cv2.resize(gray_raw, (width, height), interpolation=cv2.INTER_AREA)
                if prev_gray is not None and prev_t is not None and t_sec > prev_t:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
                    )
                    mag = np.hypot(flow[..., 0], flow[..., 1])
                    mags.append(float(np.mean(mag)) / (t_sec - prev_t))
                    times.append(0.5 * (t_sec + prev_t))
                prev_gray = gray
                prev_t = t_sec
    except ImportError:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Could not open video for optical flow: {video_path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step_frames = max(1, int(round(fps / hz)))
            prev_gray = None
            prev_t = None
            frame_idx = 0
            while True:
                if frame_idx % step_frames != 0:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t_sec = (pos_ms / 1000.0) if (pos_ms and pos_ms > 0) else (frame_idx / fps)
                gray = cv2.cvtColor(cv2.resize(frame, (width, height)), cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and prev_t is not None and t_sec > prev_t:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
                    )
                    mag = np.hypot(flow[..., 0], flow[..., 1])
                    mags.append(float(np.mean(mag)) / (t_sec - prev_t))
                    times.append(0.5 * (t_sec + prev_t))
                prev_gray = gray
                prev_t = t_sec
                frame_idx += 1
        finally:
            cap.release()

    if times:
        _, flow_vals = resample_to_grid(
            np.asarray(times, dtype=np.float64),
            np.asarray(mags, dtype=np.float64),
            duration_sec=duration_sec,
            hz=hz,
        )
    return grid_t, flow_vals


def extract_audio_energy_series(
    video_path: Path,
    *,
    duration_sec: float,
    hz: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw audio RMS energy (dB) on a uniform grid via PyAV."""
    import av  # type: ignore

    n_bins = max(1, int(np.floor(duration_sec * hz)))
    grid_t = (np.arange(n_bins, dtype=np.float64) + 0.5) / hz
    sq_sum = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    with av.open(str(video_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return grid_t, np.full(n_bins, np.nan, dtype=np.float64)
        stream = audio_streams[0]
        start_sec = (
            float(stream.start_time * stream.time_base)
            if (stream.start_time is not None and stream.time_base is not None)
            else 0.0
        )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        sample_cursor = 0

        def _accumulate(rframes: list[Any]) -> None:
            nonlocal sample_cursor
            for rframe in rframes:
                arr = rframe.to_ndarray().reshape(-1).astype(np.float64)
                if arr.size == 0:
                    continue
                if rframe.pts is not None and rframe.time_base is not None:
                    t0 = float(rframe.pts * rframe.time_base) - start_sec
                else:
                    t0 = sample_cursor / 16000.0
                sample_cursor += arr.size
                t_samples = t0 + np.arange(arr.size, dtype=np.float64) / 16000.0
                bins = np.floor(t_samples * hz).astype(np.int64)
                mask = (bins >= 0) & (bins < n_bins)
                if np.any(mask):
                    b_v = bins[mask]
                    sq_sum[:] += np.bincount(b_v, weights=arr[mask] ** 2, minlength=n_bins)
                    counts[:] += np.bincount(b_v, minlength=n_bins)

        for frame in container.decode(stream):
            _accumulate(resampler.resample(frame))
        _accumulate(resampler.resample(None))

    out = np.full(n_bins, np.nan, dtype=np.float64)
    has_audio = counts > 0
    rms = np.sqrt(sq_sum[has_audio] / counts[has_audio])
    out[has_audio] = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return grid_t, out


def compute_leftover_visual_motion(
    flow_series: np.ndarray,
    gyro_series: np.ndarray,
) -> dict[str, Any]:
    """Subtract camera head-rotation flow predicted from IMU gyro speed.

    Fits flow_hat(t) = a + b * gyro(t) with b >= 0 via Huber-robust IRLS on finite
    paired samples, then returns both clipped non-negative leftover motion
    max(0, flow - flow_hat) and signed residual flow - flow_hat.
    """
    flow = np.asarray(flow_series, dtype=np.float64)
    gyro = np.asarray(gyro_series, dtype=np.float64)
    if flow.shape != gyro.shape:
        raise ValueError(f"flow and gyro shapes must match: {flow.shape} vs {gyro.shape}")

    valid = np.isfinite(flow) & np.isfinite(gyro)
    n_valid = int(np.sum(valid))
    if n_valid < 5:
        nan_arr = np.full_like(flow, np.nan)
        return {
            "leftover": nan_arr,
            "signed_residual": nan_arr.copy(),
            "predicted_self_flow": nan_arr.copy(),
            "intercept": float("nan"),
            "slope": float("nan"),
            "r2": float("nan"),
        }

    x = gyro[valid]
    y = flow[valid]
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    var_x = float(np.sum((x - x_mean) ** 2))
    slope = max(0.0, float(np.sum((x - x_mean) * (y - y_mean)) / var_x)) if var_x > 1e-12 else 0.0
    intercept = y_mean - slope * x_mean

    if var_x > 1e-12 and n_valid >= 10:
        for _ in range(10):
            resid = y - (intercept + slope * x)
            mad = float(np.median(np.abs(resid - np.median(resid))))
            scale = max(1.4826 * mad, 1e-6)
            delta = 1.345 * scale
            abs_r = np.abs(resid)
            weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-12:
                break
            wx = float(np.sum(weights * x) / w_sum)
            wy = float(np.sum(weights * y) / w_sum)
            w_var_x = float(np.sum(weights * (x - wx) ** 2))
            if w_var_x <= 1e-12:
                break
            new_slope = max(0.0, float(np.sum(weights * (x - wx) * (y - wy)) / w_var_x))
            new_intercept = wy - new_slope * wx
            if abs(new_slope - slope) < 1e-6 and abs(new_intercept - intercept) < 1e-6:
                slope, intercept = new_slope, new_intercept
                break
            slope, intercept = new_slope, new_intercept

    pred = intercept + slope * gyro
    signed = flow - pred
    leftover = np.where(np.isfinite(signed), np.maximum(0.0, signed), np.nan)

    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_res = float(np.sum((y - (intercept + slope * x)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return {
        "leftover": leftover,
        "signed_residual": signed,
        "predicted_self_flow": pred,
        "intercept": intercept,
        "slope": slope,
        "r2": r2,
    }

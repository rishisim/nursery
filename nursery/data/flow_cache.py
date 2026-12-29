"""Offline 15 Hz 9-channel Farneback optical flow summary cache.

Provides a matched-channel (9-ch) visual motion control stream extracted offline
so the ``optical_flow`` control arm runs at identical GPU throughput and active
FLOPs/token as the ``real_imu`` arm.

Channel order (9 channels, float16, uniform 15 Hz grid, normalized by frame size):
    0: mean_dx         (horizontal pan proxy)
    1: mean_dy         (vertical tilt proxy)
    2: mean_mag        (global motion magnitude)
    3: std_dx          (horizontal spatial parallax/dispersion)
    4: std_dy          (vertical spatial parallax/dispersion)
    5: divergence      (radial expansion/contraction proxy)
    6: curl            (in-plane roll proxy)
    7: top_half_mag    (upper-frame motion magnitude)
    8: bottom_half_mag (lower-frame hands/toys motion magnitude)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

FLOW_CHANNELS: tuple[str, ...] = (
    "mean_dx",
    "mean_dy",
    "mean_mag",
    "std_dx",
    "std_dy",
    "divergence",
    "curl",
    "top_half_mag",
    "bottom_half_mag",
)
FLOW_NUM_CHANNELS = len(FLOW_CHANNELS)
DEFAULT_FLOW_HZ = 15.0


def summarize_flow_field(flow_hw2: np.ndarray, *, dt_sec: float = 1.0) -> np.ndarray:
    """Summarize a dense ``(H, W, 2)`` flow field into a 9-channel motion vector.

    Flow displacements are divided by ``(W, H) * dt_sec`` so values are expressed
    in scale-invariant frame-widths/sec and frame-heights/sec.
    """
    if flow_hw2.ndim != 3 or flow_hw2.shape[2] != 2:
        raise ValueError(f"Expected (H, W, 2) flow field, got {flow_hw2.shape}")
    h, w, _ = flow_hw2.shape
    dt = max(float(dt_sec), 1e-4)

    dx = flow_hw2[..., 0].astype(np.float64) / (max(w, 1) * dt)
    dy = flow_hw2[..., 1].astype(np.float64) / (max(h, 1) * dt)
    mag = np.hypot(dx, dy)

    # Centered normalized coordinates in [-1, 1] for divergence & curl proxies.
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float64),
        np.linspace(-1.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )
    div = float(np.mean(xx * dx + yy * dy))
    curl = float(np.mean(xx * dy - yy * dx))

    mid = max(1, h // 2)
    top_mag = float(np.mean(mag[:mid]))
    bot_mag = float(np.mean(mag[mid:]))

    vec = np.array(
        [
            float(np.mean(dx)),
            float(np.mean(dy)),
            float(np.mean(mag)),
            float(np.std(dx)),
            float(np.std(dy)),
            div,
            curl,
            top_mag,
            bot_mag,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_flow_summary_array(
    video_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_FLOW_HZ,
    width: int = 72,
    height: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract a uniform ``hz`` 9-channel Farneback flow summary ``(T, 9)``."""
    import av  # type: ignore
    import cv2  # type: ignore

    cv2.setNumThreads(1)
    min_dt = (1.0 / hz) * 0.70

    times: list[float] = []
    feats: list[np.ndarray] = []
    last_t = 0.0

    with av.open(str(video_path)) as container:
        vstreams = [s for s in container.streams if s.type == "video"]
        if not vstreams:
            raise ValueError(f"No video stream in {video_path}")
        stream = vstreams[0]
        stream.thread_count = 1
        tb = float(stream.time_base) if stream.time_base is not None else 1.0
        start_pts = stream.start_time if stream.start_time is not None else 0
        avg_fps = float(stream.average_rate) if stream.average_rate else hz

        prev_gray: np.ndarray | None = None
        prev_t: float | None = None
        frame_idx = 0

        for frame in container.decode(stream):
            if frame.pts is not None:
                t_sec = (frame.pts - start_pts) * tb
            else:
                t_sec = frame_idx / avg_fps
            frame_idx += 1
            last_t = max(last_t, t_sec)

            if prev_t is not None and (t_sec - prev_t) < min_dt:
                continue

            gray_raw = frame.to_ndarray(format="gray")
            gray = cv2.resize(gray_raw, (width, height), interpolation=cv2.INTER_AREA)
            if prev_gray is not None and prev_t is not None and t_sec > prev_t:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 2, 9, 2, 5, 1.1, 0
                )
                feats.append(summarize_flow_field(flow, dt_sec=t_sec - prev_t))
                times.append(0.5 * (t_sec + prev_t))
            prev_gray = gray
            prev_t = t_sec

    dur = float(duration_sec) if (duration_sec is not None and duration_sec > 0) else last_t
    if dur <= 0:
        raise ValueError(f"Non-positive video duration in {video_path}")

    n_samples = max(1, round(dur * hz))
    grid_t = np.arange(n_samples, dtype=np.float64) / hz
    out = np.zeros((n_samples, FLOW_NUM_CHANNELS), dtype=np.float32)

    if times:
        t_arr = np.asarray(times, dtype=np.float64)
        f_arr = np.vstack(feats).astype(np.float64)
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        f_arr = f_arr[order]
        for ch in range(FLOW_NUM_CHANNELS):
            out[:, ch] = np.interp(grid_t, t_arr, f_arr[:, ch]).astype(np.float32)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    meta = {
        "hz": hz,
        "num_samples": n_samples,
        "duration_sec": round(dur, 4),
        "num_flow_pairs": len(times),
        "grid_wh": [width, height],
    }
    return out, meta


def write_flow_cache_file(
    video_path: Path,
    out_npy_path: Path,
    *,
    duration_sec: float | None = None,
    hz: float = DEFAULT_FLOW_HZ,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract and atomically write a ``float16`` ``(T, 9)`` ``.npy`` flow cache."""
    if out_npy_path.exists() and not overwrite:
        arr = np.load(out_npy_path, mmap_mode="r")
        return {"reused": True, "shape": list(arr.shape), "hz": hz}

    arr, meta = extract_flow_summary_array(video_path, duration_sec=duration_sec, hz=hz)
    out_npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npy_path.with_name(out_npy_path.name + ".partial")
    with tmp.open("wb") as handle:
        np.save(handle, np.clip(arr, -65000.0, 65000.0).astype(np.float16))
    os.replace(tmp, out_npy_path)
    meta["reused"] = False
    meta["shape"] = list(arr.shape)
    return meta


def compute_flow_channel_stats(
    npy_paths: list[Path],
    *,
    min_std: float = 1e-4,
) -> dict[str, Any]:
    """Compute train-split-only per-channel mean and std over flow ``.npy`` caches."""
    total_count = 0
    used_files = 0
    sum_c = np.zeros(FLOW_NUM_CHANNELS, dtype=np.float64)
    sq_sum_c = np.zeros(FLOW_NUM_CHANNELS, dtype=np.float64)

    for path in npy_paths:
        if not path.exists():
            continue
        arr = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != FLOW_NUM_CHANNELS or arr.shape[0] == 0:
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
            "channels": list(FLOW_CHANNELS),
            "num_files": 0,
            "num_samples": 0,
            "mean": [0.0] * FLOW_NUM_CHANNELS,
            "std": [1.0] * FLOW_NUM_CHANNELS,
        }

    mean = sum_c / total_count
    var = np.maximum(sq_sum_c / total_count - mean * mean, min_std * min_std)
    std = np.sqrt(var)
    return {
        "channels": list(FLOW_CHANNELS),
        "num_files": used_files,
        "num_samples": int(total_count),
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
    }

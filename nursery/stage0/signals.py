"""Stage 0 raw data signal checks: -5s..+5s non-wrapping linear lag curves & audits.

Zero model training. Computes:
1. Head stillness / angular speed from ~200 Hz GoPro IMU (resampled to uniform 10 Hz).
2. Leftover visual motion = Optical Flow (mean speed) - predicted head-rotation flow (from IMU).
3. Raw audio energy (RMS dB envelope) from the video's audio stream.
4. Naming vs. non-naming utterance lag curves (-5s to +5s) using strictly
   non-wrapping linear indexing (edges padded with NaN, NEVER circularly wrapped),
   plus a non-wrapping linear time-shift null baseline and recording-clustered
   bootstrap 95% confidence intervals.
5. The "mom's talking face" audit: how often head stillness + speech occurs with
   low leftover world motion (purely social talk vs. object-directed motion),
   using window-matched rolling-mean quantiles to avoid ReLU-zero threshold collapse.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np

# Transparent, early-vocabulary concrete object noun list (MacArthur-Bates CDI /
# Wordbank core concrete objects, body parts, foods, animals, and household items).
CONCRETE_OBJECT_NOUNS: frozenset[str] = frozenset(
    {
        "apple", "apples", "arm", "arms", "baby", "bag", "ball", "balls", "balloon",
        "banana", "bananas", "bath", "bear", "bed", "bell", "belly", "berry", "berries",
        "bib", "bike", "bird", "birds", "blanket", "block", "blocks", "boat", "book",
        "books", "boot", "boots", "bottle", "bottles", "bowl", "box", "bread", "broom",
        "brush", "bubble", "bubbles", "bucket", "bug", "bunny", "bus", "butter",
        "button", "cake", "camera", "can", "candle", "candy", "car", "cars", "carrot",
        "cat", "cats", "cereal", "chair", "cheese", "chicken", "clock", "coat", "coffee",
        "comb", "cookie", "cookies", "couch", "cow", "cracker", "crackers", "crayon",
        "crib", "cup", "cups", "diaper", "dish", "dog", "doggy", "dogs", "doll", "door",
        "drawer", "dress", "drum", "duck", "ear", "ears", "egg", "eggs", "elephant",
        "eye", "eyes", "face", "fan", "finger", "fingers", "fish", "floor", "flower",
        "flowers", "food", "foot", "feet", "fork", "frog", "fruit", "giraffe", "glass",
        "glasses", "glove", "grape", "grapes", "grass", "hair", "hammer", "hand", "hands",
        "hat", "head", "horse", "house", "ice", "jacket", "jar", "juice", "key", "keys",
        "kitchen", "kitty", "knee", "knife", "lamp", "leaf", "leaves", "leg", "legs",
        "light", "lion", "lip", "lips", "mat", "meat", "milk", "mirror", "mitten",
        "monkey", "moon", "mouse", "mouth", "mug", "napkin", "neck", "noodle", "noodles",
        "nose", "orange", "owl", "pajamas", "pan", "pants", "paper", "pasta", "pea",
        "peas", "peach", "pear", "pen", "pencil", "penny", "phone", "piano", "picture",
        "pie", "pig", "pillow", "pizza", "plane", "plant", "plate", "pocket", "pot",
        "potato", "puddle", "puppy", "puzzle", "rabbit", "radio", "rain", "rattle",
        "rice", "ring", "rock", "rug", "sandwich", "scarf", "scissors", "seat", "sheep",
        "shirt", "shoe", "shoes", "shovel", "sink", "slide", "snack", "snow", "soap",
        "sock", "socks", "sofa", "soup", "spoon", "squirrel", "stairs", "star", "stick",
        "sticker", "stomach", "stove", "strawberry", "stroller", "sun", "sweater",
        "swing", "table", "tape", "tea", "teddy", "teeth", "tiger", "tissue", "toast",
        "toe", "toes", "toilet", "tomato", "tongue", "tooth", "toothbrush", "towel",
        "toy", "toys", "train", "trash", "tree", "trees", "truck", "trucks", "tub",
        "tummy", "turtle", "tv", "umbrella", "van", "wagon", "wall", "watch", "water",
        "wheel", "wheels", "window", "yogurt", "zebra", "zipper",
    }
)

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def is_naming_utterance(text: str, noun_lexicon: frozenset[str] = CONCRETE_OBJECT_NOUNS) -> bool:
    """Return True if an utterance mentions at least one concrete object noun."""
    tokens = WORD_RE.findall((text or "").lower())
    return any(tok in noun_lexicon for tok in tokens)


def classify_utterances(
    utterances: list[dict[str, Any]],
    *,
    exclude_speakers: frozenset[str] = frozenset({"KCHI", "CHI"}),
    min_confidence: float | None = 0.5,
    noun_lexicon: frozenset[str] = CONCRETE_OBJECT_NOUNS,
) -> tuple[np.ndarray, np.ndarray]:
    """Split caregiver utterance onset timestamps (sec) into naming vs. non-naming."""
    naming: list[float] = []
    non_naming: list[float] = []
    for utt in utterances:
        spk = str(utt.get("speaker") or "").strip().upper()
        if spk and spk in exclude_speakers:
            continue
        conf = utt.get("mean_confidence")
        if min_confidence is not None and conf is not None:
            try:
                if float(conf) < min_confidence:
                    continue
            except (TypeError, ValueError):
                pass
        t = utt.get("onset_sec")
        if t is None:
            continue
        try:
            t_val = float(t)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(t_val):
            continue
        if is_naming_utterance(str(utt.get("text") or ""), noun_lexicon=noun_lexicon):
            naming.append(t_val)
        else:
            non_naming.append(t_val)
    return np.asarray(naming, dtype=np.float64), np.asarray(non_naming, dtype=np.float64)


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
    accl_cols = [c for c in fieldnames if ("accl" in c.lower() or "accel" in c.lower()) and any(ax in c.lower() for ax in ("x", "y", "z"))]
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
        # Align monotonic epoch-like timestamps relative to recording start.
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

    Uses spatial mean magnitude (NOT median) so moving hands/objects occupying a
    small fraction (2-30%) of a still-head frame remain clearly visible instead of
    being zeroed out by a static background median.
    Uses PyAV presentation timestamps (PTS) to stay aligned on variable-frame-rate
    GoPro MP4s, falling back to OpenCV if PyAV is unavailable.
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
            # Keep per-decoder thread count bounded so multi-worker Slurm jobs never
            # hit HPC per-user thread limits (EAGAIN / Resource temporarily unavailable).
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
                    # Mean speed (pixels/sec) captures both global head turns AND local moving objects.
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
        # Flush buffered samples from resampler at EOF.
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
    if var_x > 1e-12:
        slope = max(0.0, float(np.sum((x - x_mean) * (y - y_mean)) / var_x))
    else:
        slope = 0.0
    intercept = y_mean - slope * x_mean

    # Robust Huber IRLS so independent world-motion bursts during still-head
    # moments do not pull down the camera-rotation slope estimate.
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


def extract_non_wrapping_windows(
    signal: np.ndarray,
    event_times_sec: np.ndarray,
    *,
    hz: float = 10.0,
    max_lag_sec: float = 5.0,
    linear_shift_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract [-max_lag_sec, +max_lag_sec] windows via strict non-wrapping indexing.

    Any sample falling before index 0 or at/after len(signal) is set to NaN.
    When linear_shift_sec != 0, event times are shifted linearly (no wraparound)
    to create a Harris (2021)-safe null control.
    """
    sig = np.asarray(signal, dtype=np.float64)
    n = sig.size
    half = int(round(max_lag_sec * hz))
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    lags_sec = offsets / hz
    events = np.asarray(event_times_sec, dtype=np.float64)
    if events.size == 0 or n == 0:
        return lags_sec, np.empty((0, offsets.size), dtype=np.float64)

    shifted = events + linear_shift_sec
    centers = np.floor(shifted * hz).astype(np.int64)
    windows = np.full((centers.size, offsets.size), np.nan, dtype=np.float64)
    for row_i, c in enumerate(centers):
        idxs = c + offsets
        valid = (idxs >= 0) & (idxs < n)
        if np.any(valid):
            windows[row_i, valid] = sig[idxs[valid]]
    return lags_sec, windows


def aggregate_lag_curves_clustered(
    recording_windows: list[np.ndarray],
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute mean curve + recording-clustered bootstrap 95% CI across recordings.

    Each element of recording_windows has shape (n_events_in_rec, n_lags).
    Cluster resampling draws recordings with replacement so within-recording
    autocorrelation never produces artificially narrow error bars.
    """
    non_empty = [w for w in recording_windows if w.ndim == 2 and w.shape[0] > 0]
    if not non_empty:
        return {
            "n_recordings": 0,
            "n_events": 0,
            "mean": [],
            "ci_low": [],
            "ci_high": [],
        }

    n_lags = non_empty[0].shape[1]
    rec_sums = np.vstack([np.nansum(w, axis=0) for w in non_empty])
    rec_cnts = np.vstack([np.sum(np.isfinite(w), axis=0) for w in non_empty])

    tot_cnt = np.sum(rec_cnts, axis=0)
    mean = np.where(tot_cnt > 0, np.sum(rec_sums, axis=0) / np.maximum(tot_cnt, 1), np.nan)

    n_rec = len(non_empty)
    if n_rec == 1:
        ci_low = mean.copy()
        ci_high = mean.copy()
    else:
        rng = np.random.default_rng(seed)
        boots = np.full((n_boot, n_lags), np.nan, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, n_rec, size=n_rec)
            b_cnt = np.sum(rec_cnts[pick], axis=0)
            b_sum = np.sum(rec_sums[pick], axis=0)
            boots[b] = np.where(b_cnt > 0, b_sum / np.maximum(b_cnt, 1), np.nan)
        ci_low = np.nanpercentile(boots, 2.5, axis=0)
        ci_high = np.nanpercentile(boots, 97.5, axis=0)

    return {
        "n_recordings": n_rec,
        "n_events": int(sum(w.shape[0] for w in non_empty)),
        "mean": [None if not np.isfinite(v) else round(float(v), 5) for v in mean],
        "ci_low": [None if not np.isfinite(v) else round(float(v), 5) for v in ci_low],
        "ci_high": [None if not np.isfinite(v) else round(float(v), 5) for v in ci_high],
    }


def _rolling_window_means(series: np.ndarray, win_len: int) -> np.ndarray:
    """Compute NaN-aware sliding window mean of width win_len across a 1D array."""
    arr = np.asarray(series, dtype=np.float64)
    n = arr.size
    if win_len <= 0 or n < win_len:
        return np.empty(0, dtype=np.float64)
    finite = np.isfinite(arr)
    vals = np.where(finite, arr, 0.0)
    cs_val = np.concatenate([[0.0], np.cumsum(vals)])
    cs_cnt = np.concatenate([[0], np.cumsum(finite.astype(np.int64))])
    win_sums = cs_val[win_len:] - cs_val[:-win_len]
    win_cnts = cs_cnt[win_len:] - cs_cnt[:-win_len]
    out = np.full(win_sums.shape, np.nan, dtype=np.float64)
    ok = win_cnts > 0
    out[ok] = win_sums[ok] / win_cnts[ok]
    return out


def compute_talking_face_audit(
    gyro_series: np.ndarray,
    leftover_flow_series: np.ndarray,
    naming_times_sec: np.ndarray,
    non_naming_times_sec: np.ndarray,
    *,
    hz: float = 10.0,
    window_pre_sec: float = 1.5,
    window_post_sec: float = 0.5,
    stillness_quantile: float = 0.35,
    low_world_motion_quantile: float = 0.35,
) -> dict[str, Any]:
    """Audit the "mom's talking face" mode: still head + speech with low world motion.

    Thresholds are computed on rolling windows of the EXACT same duration
    (window_pre_sec + window_post_sec) as the utterance windows so:
    1. ReLU clipping (`max(0, signed)`) on single bins never collapses the
       low-world-motion threshold to 0.0 on noisy video, and
    2. Window means are compared against window-mean quantiles (matching variance).
    """
    gyro = np.asarray(gyro_series, dtype=np.float64)
    leftover = np.asarray(leftover_flow_series, dtype=np.float64)
    pre_bins = int(round(window_pre_sec * hz))
    post_bins = int(round(window_post_sec * hz))
    win_len = pre_bins + post_bins + 1
    n = gyro.size

    g_roll = _rolling_window_means(gyro, win_len)
    l_roll = _rolling_window_means(leftover, win_len)
    valid_g = g_roll[np.isfinite(g_roll)]
    valid_l = l_roll[np.isfinite(l_roll)]
    if valid_g.size < 10 or valid_l.size < 10:
        return {"valid": False}

    still_thresh = float(np.quantile(valid_g, stillness_quantile))
    low_world_thresh = float(np.quantile(valid_l, low_world_motion_quantile))

    def _audit_group(times: np.ndarray) -> dict[str, Any]:
        total = 0
        still_count = 0
        talking_face_count = 0
        still_active_world_count = 0
        still_leftover_vals: list[float] = []
        for t in times:
            c = int(np.floor(t * hz))
            lo = c - pre_bins
            hi = c + post_bins + 1
            if lo < 0 or hi > n:
                continue
            g_win = gyro[lo:hi]
            l_win = leftover[lo:hi]
            if not (np.any(np.isfinite(g_win)) and np.any(np.isfinite(l_win))):
                continue
            total += 1
            g_mean = float(np.nanmean(g_win))
            l_mean = float(np.nanmean(l_win))
            if g_mean <= still_thresh + 1e-12:
                still_count += 1
                still_leftover_vals.append(l_mean)
                if l_mean <= low_world_thresh + 1e-12:
                    talking_face_count += 1
                else:
                    still_active_world_count += 1
        return {
            "total_utterances": total,
            "still_head_utterances": still_count,
            "still_head_rate": round(still_count / total, 4) if total else 0.0,
            "talking_face_utterances": talking_face_count,
            "talking_face_given_still_rate": round(talking_face_count / still_count, 4) if still_count else 0.0,
            "active_world_given_still_rate": round(still_active_world_count / still_count, 4) if still_count else 0.0,
            "mean_leftover_motion_when_still": round(float(np.mean(still_leftover_vals)), 5)
            if still_leftover_vals
            else None,
        }

    return {
        "valid": True,
        "stillness_threshold_gyro": round(still_thresh, 5),
        "low_world_motion_threshold": round(low_world_thresh, 5),
        "naming": _audit_group(naming_times_sec),
        "non_naming": _audit_group(non_naming_times_sec),
    }


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        val = float(raw)
        return val if np.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def load_transcripts_by_video(
    transcript_csv: Path,
    *,
    return_quality_stats: bool = False,
) -> dict[str, list[dict[str, Any]]] | tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load BabyView transcript CSV grouped by unique_video_id (private scratch only).

    Automatically detects token-level BabyView CSVs (one row per word with repeated
    `utterance` / `utterance_id`) and collapses them into one entry per utterance so
    an N-word sentence is never counted N times.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    speaker_counts: Counter[str] = Counter()
    conf_sum_by_speaker: dict[str, float] = {}
    conf_cnt_by_speaker: Counter[str] = Counter()
    low_conf_utterances = 0
    total_raw_rows = 0

    with transcript_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = list(reader.fieldnames or [])
        lower = {c.lower(): c for c in cols}
        vid_col = next(
            (lower[k] for k in ("unique_video_id", "video_id", "superseded_gcp_name_feb25", "file_name") if k in lower),
            None,
        )
        onset_col = next(
            (lower[k] for k in ("utterance_start", "start_time", "onset", "start", "start_sec", "timestamp_start") if k in lower),
            None,
        )
        end_col = next(
            (lower[k] for k in ("utterance_end", "end_time", "offset", "end", "end_sec", "timestamp_end") if k in lower),
            None,
        )
        text_col = next(
            (lower[k] for k in ("utterance", "text", "transcript", "utterance_text") if k in lower),
            None,
        )
        token_col = next((lower[k] for k in ("token", "word") if k in lower), None)
        utt_id_col = next((lower[k] for k in ("utterance_id", "segment_id", "utt_id", "utterance_num") if k in lower), None)
        spk_col = next((lower[k] for k in ("speaker", "speaker_id", "vtc_speaker", "tier") if k in lower), None)
        conf_col = next((lower[k] for k in ("confidence", "score", "word_confidence", "avg_confidence") if k in lower), None)

        if not (vid_col and onset_col and (text_col or token_col)):
            raise KeyError(f"Unrecognized transcript CSV schema: {cols}")

        is_token_level = token_col is not None
        rec_re = re.compile(r"rec[A-Za-z0-9]{10,}")

        # Track active utterance being assembled per video for token-level CSVs.
        active: dict[str, dict[str, Any]] = {}

        def _flush_utt(uvid_key: str) -> None:
            nonlocal low_conf_utterances
            cur = active.pop(uvid_key, None)
            if cur is None:
                return
            confs = cur["confs"]
            mean_conf = float(np.mean(confs)) if confs else None
            spk_label = cur["speaker"] or "UNKNOWN"
            speaker_counts[spk_label] += 1
            if mean_conf is not None:
                conf_sum_by_speaker[spk_label] = conf_sum_by_speaker.get(spk_label, 0.0) + mean_conf
                conf_cnt_by_speaker[spk_label] += 1
                if mean_conf < 0.5:
                    low_conf_utterances += 1
            text_final = cur["utterance_text"] or " ".join(cur["tokens"])
            grouped.setdefault(uvid_key, []).append(
                {
                    "onset_sec": cur["onset_sec"],
                    "offset_sec": cur["offset_sec"],
                    "text": text_final,
                    "speaker": cur["speaker"],
                    "mean_confidence": mean_conf,
                }
            )

        for row in reader:
            total_raw_rows += 1
            raw_vid = (row.get(vid_col) or "").strip()
            m = rec_re.search(raw_vid)
            uvid = m.group(0) if m else raw_vid
            if not uvid:
                continue
            onset = _parse_optional_float(row.get(onset_col))
            if onset is None:
                continue
            offset = _parse_optional_float(row.get(end_col)) if end_col else None
            conf = _parse_optional_float(row.get(conf_col)) if conf_col else None
            spk = (row.get(spk_col) or "").strip() if spk_col else ""
            utt_text = (row.get(text_col) or "").strip() if text_col else ""
            tok_text = (row.get(token_col) or "").strip() if token_col else ""
            utt_id = (row.get(utt_id_col) or "").strip() if utt_id_col else None

            if not is_token_level:
                spk_label = spk or "UNKNOWN"
                speaker_counts[spk_label] += 1
                if conf is not None:
                    conf_sum_by_speaker[spk_label] = conf_sum_by_speaker.get(spk_label, 0.0) + conf
                    conf_cnt_by_speaker[spk_label] += 1
                    if conf < 0.5:
                        low_conf_utterances += 1
                grouped.setdefault(uvid, []).append(
                    {
                        "onset_sec": onset,
                        "offset_sec": offset,
                        "text": utt_text,
                        "speaker": spk,
                        "mean_confidence": conf,
                    }
                )
                continue

            cur = active.get(uvid)
            same_utt = False
            if cur is not None:
                if utt_id is not None and cur["utt_id"] is not None:
                    same_utt = utt_id == cur["utt_id"]
                elif utt_text and cur["utterance_text"]:
                    prev_t = cur["offset_sec"] if cur["offset_sec"] is not None else cur["last_onset_sec"]
                    gap = onset - prev_t
                    same_utt = (
                        utt_text == cur["utterance_text"]
                        and spk == cur["speaker"]
                        and -0.25 <= gap <= 2.5
                    )
                else:
                    prev_t = cur["offset_sec"] if cur["offset_sec"] is not None else cur["last_onset_sec"]
                    gap = onset - prev_t
                    same_utt = (spk == cur["speaker"]) and (-0.25 <= gap <= 0.75)

            if same_utt and cur is not None:
                cur["onset_sec"] = min(cur["onset_sec"], onset)
                cur["last_onset_sec"] = max(cur["last_onset_sec"], onset)
                if offset is not None:
                    cur["offset_sec"] = max(cur["offset_sec"], offset) if cur["offset_sec"] is not None else offset
                if tok_text:
                    cur["tokens"].append(tok_text)
                if conf is not None:
                    cur["confs"].append(conf)
            else:
                if cur is not None:
                    _flush_utt(uvid)
                active[uvid] = {
                    "utt_id": utt_id,
                    "utterance_text": utt_text,
                    "speaker": spk,
                    "onset_sec": onset,
                    "last_onset_sec": onset,
                    "offset_sec": offset,
                    "tokens": [tok_text] if tok_text else [],
                    "confs": [conf] if conf is not None else [],
                }

        for uvid_key in list(active.keys()):
            _flush_utt(uvid_key)

    total_utts = sum(speaker_counts.values())
    total_conf_utts = sum(conf_cnt_by_speaker.values())
    quality_stats = {
        "detected_schema": "token_level_grouped" if is_token_level else "utterance_level",
        "total_raw_rows": total_raw_rows,
        "total_grouped_utterances": total_utts,
        "videos_with_transcripts": len(grouped),
        "speaker_utterance_counts": dict(sorted(speaker_counts.items())),
        "kchi_utterance_share": round(
            (speaker_counts.get("KCHI", 0) + speaker_counts.get("CHI", 0)) / total_utts, 4
        )
        if total_utts
        else 0.0,
        "low_confidence_below_0_5_share": round(low_conf_utterances / total_conf_utts, 4)
        if total_conf_utts
        else None,
        "mean_confidence_by_speaker": {
            spk: round(conf_sum_by_speaker[spk] / cnt, 4)
            for spk, cnt in sorted(conf_cnt_by_speaker.items())
            if cnt > 0
        },
    }
    if return_quality_stats:
        return grouped, quality_stats
    return grouped


def plot_stage0_summary(summary: dict[str, Any], out_png: Path) -> Path:
    """Render plain-English 4-panel aggregate Stage 0 signal figure (zero PII)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lags = np.asarray(summary["lags_sec"], dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=200)
    fig.suptitle(
        "Stage 0 Raw Data Check — Physical & Sound Signals Around Caregiver Speech (-5s to +5s)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    panel_specs = [
        (axes[0, 0], "head_gyro", "A. Head Motion Around Speech (Lower = Stiller Head)", "Head turning speed (IMU)"),
        (axes[0, 1], "leftover_visual_motion", "B. Leftover Visual Motion (Optical Flow Minus Head Motion)", "World motion residual (px/s)"),
        (axes[1, 0], "raw_audio_db", "C. Raw Audio Energy Around Speech", "Audio level (dB RMS)"),
    ]
    colors = {"naming": "#1b6ca8", "non_naming": "#d95f02", "linear_shift_null": "#6e6e6e"}
    labels = {
        "naming": "Concrete naming speech",
        "non_naming": "Non-naming / social speech",
        "linear_shift_null": "Linear time-shift null (+30s, no wrap)",
    }

    for ax, key, title, ylabel in panel_specs:
        block = summary["lag_curves"].get(key, {})
        for arm in ("naming", "non_naming", "linear_shift_null"):
            curve = block.get(arm)
            if not curve or not curve.get("mean"):
                continue
            y = np.asarray([np.nan if v is None else v for v in curve["mean"]], dtype=np.float64)
            lo = np.asarray([np.nan if v is None else v for v in curve["ci_low"]], dtype=np.float64)
            hi = np.asarray([np.nan if v is None else v for v in curve["ci_high"]], dtype=np.float64)
            style = "--" if arm == "linear_shift_null" else "-"
            ax.plot(lags, y, linestyle=style, color=colors[arm], linewidth=2.0, label=f"{labels[arm]} (n={curve['n_events']})")
            ax.fill_between(lags, lo, hi, color=colors[arm], alpha=0.15)
        ax.axvline(0.0, color="#222222", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time relative to speech start (seconds)")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

    # Panel D: Mom's talking face audit
    ax_d = axes[1, 1]
    audit = summary.get("talking_face_audit", {})
    groups = ["naming", "non_naming"]
    x_pos = np.arange(len(groups))
    tf_rates = [audit.get(g, {}).get("talking_face_given_still_rate", 0.0) * 100.0 for g in groups]
    aw_rates = [audit.get(g, {}).get("active_world_given_still_rate", 0.0) * 100.0 for g in groups]
    ax_d.bar(x_pos, tf_rates, width=0.5, color="#e07a5f", label="Still head + low world motion ('talking face')")
    ax_d.bar(x_pos, aw_rates, width=0.5, bottom=tf_rates, color="#3d9970", label="Still head + active world motion (objects moving)")
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(["Concrete naming\n(when head is still)", "Non-naming / social\n(when head is still)"])
    ax_d.set_ylim(0, 105)
    ax_d.set_ylabel("Share of still-head utterances (%)")
    ax_d.set_title("D. 'Mom's Talking Face' Audit (Head Still During Speech)", fontsize=10.5, fontweight="bold")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(axis="y", alpha=0.25)
    ax_d.legend(fontsize=8, frameon=False, loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def _process_single_recording(task: dict[str, Any]) -> dict[str, Any]:
    """Worker-safe per-recording Stage 0 signal extraction."""
    imu_path = Path(task["imu_path"])
    vid_path = Path(task["vid_path"])
    dur = float(task["duration_sec"])
    hz = float(task["hz"])
    max_lag_sec = float(task["max_lag_sec"])
    shift_sec = float(task["shift_sec"])
    min_confidence = task["min_confidence"]
    utts = task["utterances"]

    _, gyro = load_imu_gyro_series(imu_path, duration_sec=dur, hz=hz)
    _, flow = extract_optical_flow_series(vid_path, duration_sec=dur, hz=hz)
    _, audio_db = extract_audio_energy_series(vid_path, duration_sec=dur, hz=hz)
    res = compute_leftover_visual_motion(flow, gyro)

    naming_t, non_naming_t = classify_utterances(utts, min_confidence=min_confidence)
    all_t = np.concatenate([naming_t, non_naming_t]) if (naming_t.size or non_naming_t.size) else np.empty(0)
    signals_map = {
        "head_gyro": gyro,
        "leftover_visual_motion": res["leftover"],
        "raw_audio_db": audio_db,
    }
    windows_out: dict[str, dict[str, np.ndarray]] = {}
    lags_sec_out: np.ndarray | None = None
    for sig_name, sig_arr in signals_map.items():
        lags, w_nam = extract_non_wrapping_windows(sig_arr, naming_t, hz=hz, max_lag_sec=max_lag_sec)
        _, w_non = extract_non_wrapping_windows(sig_arr, non_naming_t, hz=hz, max_lag_sec=max_lag_sec)
        _, w_nul = extract_non_wrapping_windows(
            sig_arr, all_t, hz=hz, max_lag_sec=max_lag_sec, linear_shift_sec=shift_sec
        )
        lags_sec_out = lags
        windows_out[sig_name] = {"naming": w_nam, "non_naming": w_non, "linear_shift_null": w_nul}

    aud = compute_talking_face_audit(gyro, res["leftover"], naming_t, non_naming_t, hz=hz)
    return {
        "r2": float(res["r2"]) if np.isfinite(res["r2"]) else None,
        "lags_sec": lags_sec_out,
        "windows": windows_out,
        "audit": aud,
    }


def run_stage0_signal_check(
    manifest_path: Path,
    staging_root: Path,
    transcript_csv: Path,
    *,
    out_summary_json: Path,
    out_plot_png: Path,
    hz: float = 10.0,
    max_lag_sec: float = 5.0,
    shift_sec: float = 30.0,
    min_confidence: float | None = 0.5,
    workers: int = 1,
    max_recordings: int | None = None,
) -> dict[str, Any]:
    """Run full Stage 0 signal extraction and non-wrapping lag audit over staged videos."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = manifest["recordings"]
    if max_recordings is not None:
        recs = recs[:max_recordings]

    transcripts_map, transcript_quality = load_transcripts_by_video(transcript_csv, return_quality_stats=True)
    imu_dir = staging_root / "imu_zips"
    vid_dir = staging_root / "videos"
    compact_dir = staging_root / "videos_compact"

    tasks: list[dict[str, Any]] = []
    skipped_missing_media = 0
    skipped_missing_transcript = 0
    for rec in recs:
        uvid = rec["unique_video_id"]
        imu_path = imu_dir / rec["imu_file_name"]
        vid_path = compact_dir / f"{uvid}.mp4"
        if not vid_path.exists():
            vid_path = vid_dir / f"{uvid}.mp4"
        if not (imu_path.exists() and vid_path.exists()):
            skipped_missing_media += 1
            continue
        utts = transcripts_map.get(uvid, [])
        if not utts:
            skipped_missing_transcript += 1
            continue
        tasks.append(
            {
                "imu_path": str(imu_path),
                "vid_path": str(vid_path),
                "duration_sec": float(rec["duration_sec"]),
                "hz": hz,
                "max_lag_sec": max_lag_sec,
                "shift_sec": shift_sec,
                "min_confidence": min_confidence,
                "utterances": utts,
            }
        )

    buckets: dict[str, dict[str, list[np.ndarray]]] = {
        sig: {"naming": [], "non_naming": [], "linear_shift_null": []}
        for sig in ("head_gyro", "leftover_visual_motion", "raw_audio_db")
    }
    audit_totals = {
        g: {"total": 0, "still": 0, "talking_face": 0, "active_world": 0}
        for g in ("naming", "non_naming")
    }
    flow_r2_vals: list[float] = []
    processed = 0
    skipped_errors = 0
    lags_sec_out: np.ndarray | None = None

    def _consume(item: dict[str, Any]) -> None:
        nonlocal processed, lags_sec_out
        if item["r2"] is not None:
            flow_r2_vals.append(item["r2"])
        if item["lags_sec"] is not None:
            lags_sec_out = item["lags_sec"]
        for sig_name, arm_dict in item["windows"].items():
            for arm_name, arr in arm_dict.items():
                buckets[sig_name][arm_name].append(arr)
        aud = item["audit"]
        if aud.get("valid"):
            for g in ("naming", "non_naming"):
                audit_totals[g]["total"] += aud[g]["total_utterances"]
                audit_totals[g]["still"] += aud[g]["still_head_utterances"]
                audit_totals[g]["talking_face"] += aud[g]["talking_face_utterances"]
                audit_totals[g]["active_world"] += (
                    aud[g]["still_head_utterances"] - aud[g]["talking_face_utterances"]
                )
        processed += 1

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process_single_recording, t) for t in tasks]
            for fut in futures:
                try:
                    _consume(fut.result())
                except Exception:
                    skipped_errors += 1
    else:
        for t in tasks:
            try:
                _consume(_process_single_recording(t))
            except Exception:
                skipped_errors += 1

    if lags_sec_out is None:
        half = int(round(max_lag_sec * hz))
        lags_sec_out = np.arange(-half, half + 1, dtype=np.float64) / hz

    lag_summary = {
        sig_name: {
            arm: aggregate_lag_curves_clustered(win_list)
            for arm, win_list in arm_dict.items()
        }
        for sig_name, arm_dict in buckets.items()
    }
    audit_summary = {}
    for g, cnts in audit_totals.items():
        s = cnts["still"]
        t_cnt = cnts["total"]
        audit_summary[g] = {
            "total_utterances": t_cnt,
            "still_head_utterances": s,
            "still_head_rate": round(s / t_cnt, 4) if t_cnt else 0.0,
            "talking_face_utterances": cnts["talking_face"],
            "talking_face_given_still_rate": round(cnts["talking_face"] / s, 4) if s else 0.0,
            "active_world_given_still_rate": round(cnts["active_world"] / s, 4) if s else 0.0,
        }

    summary = {
        "schema_version": 2,
        "processed_recordings": processed,
        "skipped_missing_media": skipped_missing_media,
        "skipped_missing_transcript": skipped_missing_transcript,
        "skipped_recording_errors": skipped_errors,
        "hz": hz,
        "max_lag_sec": max_lag_sec,
        "linear_shift_null_sec": shift_sec,
        "min_transcript_confidence": min_confidence,
        "median_flow_explained_by_imu_r2": round(float(np.median(flow_r2_vals)), 4) if flow_r2_vals else None,
        "transcript_quality": transcript_quality,
        "lags_sec": [round(float(x), 3) for x in lags_sec_out],
        "lag_curves": lag_summary,
        "talking_face_audit": audit_summary,
    }
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if processed > 0:
        plot_stage0_summary(summary, out_plot_png)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 0 -5s..+5s non-wrapping lag signal check.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    parser.add_argument("--out-plot", type=Path, required=True)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--max-lag-sec", type=float, default=5.0)
    parser.add_argument("--shift-sec", type=float, default=30.0)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-recordings", type=int, default=None)
    args = parser.parse_args(argv)

    summary = run_stage0_signal_check(
        args.manifest,
        args.staging_root,
        args.transcripts,
        out_summary_json=args.out_summary,
        out_plot_png=args.out_plot,
        hz=args.hz,
        max_lag_sec=args.max_lag_sec,
        shift_sec=args.shift_sec,
        min_confidence=args.min_confidence,
        workers=args.workers,
        max_recordings=args.max_recordings,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "lag_curves"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

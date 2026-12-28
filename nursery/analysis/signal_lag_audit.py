"""Non-wrapping linear lag curves, talking-face audit, and 4-panel signal plots.

Zero model training. Evaluates whether physical signals (head stillness, leftover
visual motion, raw audio energy) peak causally around caregiver naming speech
compared to off-topic speech and a non-wrapping linear time-shift null.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np

from nursery.analysis.signal_streams import (
    compute_leftover_visual_motion,
    extract_audio_energy_series,
    extract_optical_flow_series,
    load_imu_gyro_series,
)
from nursery.data.babyview_transcripts import classify_utterances, load_transcripts_by_video


def extract_non_wrapping_windows(
    signal: np.ndarray,
    event_times_sec: np.ndarray,
    *,
    hz: float = 10.0,
    max_lag_sec: float = 5.0,
    linear_shift_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract [-max_lag_sec, +max_lag_sec] windows via strict non-wrapping indexing."""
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
    """Compute mean curve + recording-clustered bootstrap 95% CI across recordings."""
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
        valid_cols = np.any(np.isfinite(boots), axis=0)
        ci_low = np.full(n_lags, np.nan, dtype=np.float64)
        ci_high = np.full(n_lags, np.nan, dtype=np.float64)
        if np.any(valid_cols):
            ci_low[valid_cols] = np.nanpercentile(boots[:, valid_cols], 2.5, axis=0)
            ci_high[valid_cols] = np.nanpercentile(boots[:, valid_cols], 97.5, axis=0)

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

    Thresholds are computed on rolling windows matching the exact utterance window
    duration so single-bin ReLU clipping never collapses the world-motion threshold.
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


def plot_signal_lag_audit(summary: dict[str, Any], out_png: Path) -> Path:
    """Render plain-English 4-panel aggregate signal lag & talking-face audit figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lags = np.asarray(summary["lags_sec"], dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=200)
    fig.suptitle(
        "BabyView Raw Data Check — Physical & Sound Signals Around Caregiver Speech (-5s to +5s)",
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
    """Worker-safe per-recording signal extraction and lag windowing."""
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


def run_signal_lag_audit(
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
    """Run full signal extraction and non-wrapping lag audit over staged videos."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = manifest["recordings"]
    if max_recordings is not None:
        recs = recs[:max_recordings]

    target_uvids = {rec["unique_video_id"] for rec in recs}
    transcripts_map, transcript_quality = load_transcripts_by_video(
        transcript_csv,
        allowed_video_ids=target_uvids,
        return_quality_stats=True,
    )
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
        plot_signal_lag_audit(summary, out_plot_png)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BabyView -5s..+5s non-wrapping lag signal audit.")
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

    summary = run_signal_lag_audit(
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

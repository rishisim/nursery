"""Offline cache builder for Regime A: 200 Hz IMU, 15 Hz flow, 16 kHz audio, train-only BPE.

Strict DMSP #15815 compliance:
- Reads manifests/media strictly from private staging roots outside Git.
- Fits standardization stats, BPE vocabulary, and Pilot Check 3 word-frequency
  buckets strictly on ``split == "train"`` recordings (zero val/test leakage).
- Emits aggregate counts only (zero participant IDs or filenames).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from nursery.data.audio_cache import (
    DEFAULT_AUDIO_HZ,
    compute_audio_channel_stats,
    write_audio_cache_file,
)
from nursery.data.babyview_transcripts import load_transcripts_by_video
from nursery.data.flow_cache import (
    DEFAULT_FLOW_HZ,
    compute_flow_channel_stats,
    write_flow_cache_file,
)
from nursery.data.imu_cache import (
    DEFAULT_IMU_HZ,
    compute_channel_stats,
    save_stats_json,
    write_imu_cache_file,
)
from nursery.data.stretch_dataset import (
    allowed_prefix_tiers,
    configure_worker_threads,
    prefix_tier_slug,
    resolve_tier_cache_paths,
)
from nursery.data.tokenizer import (
    DEFAULT_VOCAB_SIZE,
    build_word_frequency_buckets,
    filter_caregiver_utterances,
    save_frequency_buckets,
    train_byte_level_bpe,
)

_PATH_RE = re.compile(r"[^\s'\",;()]*[/\\][^\s'\",;()]*")
_FILE_RE = re.compile(r"\b[A-Za-z0-9._-]+\.(?:mp4|zip|npy|csv|json|txt|pt|safetensors)\b", re.IGNORECASE)
_ID_RE = re.compile(r"\b(?:rec[A-Z0-9][A-Za-z0-9_-]{2,}|(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{6,})\b")


def _sanitize_error_summary(exc: Exception) -> str:
    """Return non-identifying exception class and sanitized message type (DMSP #15815)."""
    cls_name = type(exc).__name__
    raw_msg = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
    msg = _PATH_RE.sub("<path>", raw_msg)
    msg = _FILE_RE.sub("<file>", msg)
    msg = _ID_RE.sub("<id>", msg)
    msg = " ".join(msg.split()).strip()
    if not msg:
        return cls_name
    if len(msg) > 120:
        msg = msg[:117] + "..."
    return f"{cls_name}: {msg}"


def _imu_worker(args: tuple[Path, Path, float | None, float, bool]) -> tuple[str, dict[str, Any]]:
    zip_path, out_path, dur, hz, overwrite = args
    try:
        meta = write_imu_cache_file(zip_path, out_path, duration_sec=dur, hz=hz, overwrite=overwrite)
        return ("reused" if meta.get("reused") else "built"), meta
    except Exception as exc:  # noqa: BLE001
        return "error", {"error": _sanitize_error_summary(exc)}


def _flow_worker(args: tuple[Path, Path, float | None, float, bool]) -> tuple[str, dict[str, Any]]:
    vid_path, out_path, dur, hz, overwrite = args
    try:
        meta = write_flow_cache_file(vid_path, out_path, duration_sec=dur, hz=hz, overwrite=overwrite)
        return ("reused" if meta.get("reused") else "built"), meta
    except Exception as exc:  # noqa: BLE001
        return "error", {"error": _sanitize_error_summary(exc)}


def _audio_worker(args: tuple[Path, Path, float | None, float, bool]) -> tuple[str, dict[str, Any]]:
    vid_path, out_path, dur, hz, overwrite = args
    try:
        meta = write_audio_cache_file(vid_path, out_path, duration_sec=dur, hz=hz, overwrite=overwrite)
        return ("reused" if meta.get("reused") else "built"), meta
    except Exception as exc:  # noqa: BLE001
        return "error", {"error": _sanitize_error_summary(exc)}


def _run_worker_tasks(
    worker_fn: Callable[[tuple[Path, Path, float | None, float, bool]], tuple[str, dict[str, Any]]],
    tasks: list[tuple[Path, Path, float | None, float, bool]],
    workers: int,
    *,
    max_error_samples: int = 5,
) -> dict[str, Any]:
    """Execute per-video extraction tasks sequentially (workers<=1) or via spawn pool."""
    counts: dict[str, Any] = {"built": 0, "reused": 0, "error": 0}
    errors_sample: list[str] = []
    seen_errors: set[str] = set()

    def _record(status: str, meta: dict[str, Any]) -> None:
        counts[status] = int(counts.get(status, 0)) + 1
        if status == "error":
            err_msg = str(meta.get("error") or "UnknownError")
            if err_msg not in seen_errors and len(errors_sample) < max_error_samples:
                seen_errors.add(err_msg)
                errors_sample.append(err_msg)

    if not tasks:
        counts["errors_sample"] = errors_sample
        return counts
    if workers <= 1:
        for task in tasks:
            status, meta = worker_fn(task)
            _record(status, meta)
        counts["errors_sample"] = errors_sample
        return counts
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=configure_worker_threads,
    ) as pool:
        futs = [pool.submit(worker_fn, t) for t in tasks]
        for fut in as_completed(futs):
            status, meta = fut.result()
            _record(status, meta)
    counts["errors_sample"] = errors_sample
    return counts


def _index_imu_zips(imu_zip_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not imu_zip_dir.is_dir():
        return mapping
    for zp in imu_zip_dir.glob("*.zip"):
        mapping[zp.name] = zp
    return mapping


def main(argv: list[str] | None = None) -> int:
    configure_worker_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument(
        "--prefix-tier",
        type=str,
        default="25%",
        help="Cumulative tier: 10%%, 25%%, 50%%, 100%%, or all",
    )
    parser.add_argument("--transcripts", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--build-imu", action="store_true")
    parser.add_argument("--build-flow", action="store_true")
    parser.add_argument("--build-audio", action="store_true", help="Build 16 kHz log-mel audio caches only (unless combined)")
    parser.add_argument("--with-audio", action="store_true", help="Include 16 kHz log-mel audio caches alongside default pass")
    parser.add_argument("--build-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    run_all = not (args.build_imu or args.build_flow or args.build_audio or args.build_tokenizer)
    do_imu = args.build_imu or run_all
    do_flow = args.build_flow or run_all
    do_audio = args.build_audio or (run_all and args.with_audio)
    do_tok = args.build_tokenizer or run_all

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tiers = allowed_prefix_tiers(args.prefix_tier)
    recs = [
        r
        for r in manifest.get("recordings", [])
        if tiers is None or r.get("prefix_tier") in tiers
    ]

    staging = args.staging_root
    video_dir = staging / "videos_compact"
    if not video_dir.is_dir():
        video_dir = staging / "videos"
    imu_zip_dir = staging / "imu_zips"
    imu_cache_dir = staging / "caches" / "imu_200hz"
    flow_cache_dir = staging / "caches" / "flow_15hz"
    audio_cache_dir = staging / "caches" / "audio_16khz"
    tier_paths = resolve_tier_cache_paths(staging, args.prefix_tier)

    summary: dict[str, Any] = {
        "prefix_tier": args.prefix_tier,
        "tier_slug": prefix_tier_slug(args.prefix_tier),
        "manifest_recordings_in_tier": len(recs),
    }
    had_catastrophic_failure = False
    all_errors_sample: list[str] = []

    if do_imu:
        zip_by_name = _index_imu_zips(imu_zip_dir)
        tasks = []
        train_npys: list[Path] = []
        for rec in recs:
            uvid = str(rec["unique_video_id"])
            zname = rec.get("imu_file_name")
            zp = zip_by_name.get(zname) if zname else None
            if zp is None:
                continue
            out_npy = imu_cache_dir / f"{uvid}.npy"
            tasks.append((zp, out_npy, float(rec.get("duration_sec") or 0.0) or None, DEFAULT_IMU_HZ, args.overwrite))
            if rec.get("split") == "train":
                train_npys.append(out_npy)

        counts = _run_worker_tasks(_imu_worker, tasks, args.workers)
        if tasks and (counts["built"] + counts["reused"] == 0):
            had_catastrophic_failure = True
        for err in counts.get("errors_sample", []):
            if err not in all_errors_sample:
                all_errors_sample.append(err)

        stats = compute_channel_stats(train_npys)
        save_stats_json(tier_paths["imu_stats_json"], stats)
        summary["imu_cache"] = {**counts, "train_stats_files": stats["num_files"]}

    if do_flow:
        tasks = []
        train_npys = []
        for rec in recs:
            uvid = str(rec["unique_video_id"])
            vp = video_dir / f"{uvid}.mp4"
            if not vp.is_file():
                continue
            out_npy = flow_cache_dir / f"{uvid}.npy"
            tasks.append((vp, out_npy, float(rec.get("duration_sec") or 0.0) or None, DEFAULT_FLOW_HZ, args.overwrite))
            if rec.get("split") == "train":
                train_npys.append(out_npy)

        counts = _run_worker_tasks(_flow_worker, tasks, args.workers)
        if tasks and (counts["built"] + counts["reused"] == 0):
            had_catastrophic_failure = True
        for err in counts.get("errors_sample", []):
            if err not in all_errors_sample:
                all_errors_sample.append(err)

        stats = compute_flow_channel_stats(train_npys)
        save_stats_json(tier_paths["flow_stats_json"], stats)
        summary["flow_cache"] = {**counts, "train_stats_files": stats["num_files"]}

    if do_audio:
        tasks = []
        train_npys = []
        for rec in recs:
            uvid = str(rec["unique_video_id"])
            vp = video_dir / f"{uvid}.mp4"
            if not vp.is_file():
                continue
            out_npy = audio_cache_dir / f"{uvid}.npy"
            tasks.append((vp, out_npy, float(rec.get("duration_sec") or 0.0) or None, DEFAULT_AUDIO_HZ, args.overwrite))
            if rec.get("split") == "train":
                train_npys.append(out_npy)

        counts = _run_worker_tasks(_audio_worker, tasks, args.workers)
        if tasks and (counts["built"] + counts["reused"] == 0):
            had_catastrophic_failure = True
        for err in counts.get("errors_sample", []):
            if err not in all_errors_sample:
                all_errors_sample.append(err)

        stats = compute_audio_channel_stats(train_npys)
        save_stats_json(tier_paths["audio_stats_json"], stats)
        summary["audio_cache"] = {**counts, "train_stats_files": stats["num_files"]}

    if do_tok:
        tr_csv = args.transcripts or (staging / "transcripts" / "babyview-transcripts-2025.2.csv")
        if not tr_csv.is_file():
            raise FileNotFoundError(f"Transcript CSV not found at {tr_csv}")
        train_ids = {str(r["unique_video_id"]) for r in recs if r.get("split") == "train"}
        grouped = load_transcripts_by_video(tr_csv, allowed_video_ids=train_ids)
        train_texts: list[str] = []
        for uvid in sorted(grouped.keys()):
            for utt in filter_caregiver_utterances(grouped[uvid], min_confidence=0.5):
                train_texts.append(utt["text"])

        tok = train_byte_level_bpe(
            train_texts,
            tier_paths["tokenizer_json"],
            vocab_size=args.vocab_size,
        )
        buckets = build_word_frequency_buckets(train_texts)
        save_frequency_buckets(tier_paths["freq_buckets_json"], buckets)
        summary["tokenizer"] = {
            "train_videos_with_transcripts": len(grouped),
            "train_caregiver_utterances": len(train_texts),
            "vocab_size": tok.get_vocab_size(),
            "total_word_types": buckets["total_word_types"],
        }

    if all_errors_sample:
        summary["errors_sample"] = all_errors_sample[:5]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if had_catastrophic_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())

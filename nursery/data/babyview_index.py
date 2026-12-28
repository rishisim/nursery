"""Join Redivis BabyView IMU v1.0 with Databrary Vol. 1882 and build balanced slices.

Strict DMSP boundary:
- Detailed per-recording manifests (containing subject IDs, file IDs, or Databrary
  URLs) must only be written outside the Git repository in owner-private (0700/0600)
  storage.
- Public / shared summaries contain aggregate counts, durations, and byte totals only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import re
import statistics
from typing import Any

from nursery.common import REPO

REC_ID_RE = re.compile(r"rec[A-Za-z0-9]{10,}")

# Typical GoPro BabyView MP4 bitrate (~8-12 Mbps -> ~4.5 GB/hour raw) vs compact
# 360p/15fps H.264 (~0.7 Mbps -> ~0.32 GB/hour). Used only for storage planning.
EST_RAW_GB_PER_HOUR = 4.5
EST_COMPACT_GB_PER_HOUR = 0.35


def parse_percent_english(raw: str | None) -> float | None:
    """Parse percent_english formatted as '100%', '83', '0.83', or empty."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    had_pct = text.endswith("%")
    if had_pct:
        text = text[:-1].strip()
    try:
        val = float(text)
    except ValueError:
        return None
    if not had_pct and 0.0 < val <= 1.0:
        val *= 100.0
    if val < 0.0 or val > 100.0:
        return None
    return val


def require_outside_repo(path: Path) -> Path:
    """Refuse writing controlled manifests inside the Git repository tree."""
    resolved = path.expanduser().resolve()
    repo_resolved = REPO.resolve()
    try:
        resolved.relative_to(repo_resolved)
    except ValueError:
        return resolved
    raise ValueError(
        f"Refusing to write controlled manifest inside repository tree: {resolved}"
    )


def write_private_json(path: Path, payload: dict[str, Any], *, allow_in_repo: bool = False) -> Path:
    """Atomically write JSON with owner-only (0600) permissions."""
    target = path.expanduser().resolve() if allow_in_repo else require_outside_repo(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    tmp = target.with_suffix(target.suffix + ".partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, target)
    os.chmod(target, 0o600)
    return target


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def join_redivis_and_databrary(
    redivis_recordings_csv: Path,
    redivis_imu_files_csv: Path,
    databrary_volume_csv: Path,
    babyview_metadata_csv: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]], dict[str, Any]]:
    """Join Redivis v1.0 recordings + IMU file index with Databrary Vol. 1882.

    Returns:
        joined_records: per-recording private dicts (never emit to public outputs).
        auxiliary_csv_assets: Databrary CSV assets (e.g. transcripts, metadata).
        aggregate_summary: strictly aggregate, non-identifying coverage counts/hours.
    """
    recordings = _load_csv_rows(redivis_recordings_csv)
    imu_files = _load_csv_rows(redivis_imu_files_csv)
    db_rows = _load_csv_rows(databrary_volume_csv)
    meta_by_uvid: dict[str, dict[str, str]] = {}
    if babyview_metadata_csv is not None and babyview_metadata_csv.exists():
        for row in _load_csv_rows(babyview_metadata_csv):
            uvid = (row.get("unique_video_id") or "").strip()
            if uvid:
                meta_by_uvid[uvid] = row

    imu_by_name = {row["file_name"].strip(): row for row in imu_files if row.get("file_name")}

    db_by_uvid: dict[str, dict[str, str]] = {}
    aux_csvs: dict[str, dict[str, str]] = {}
    for row in db_rows:
        fname = (row.get("file_name") or "").strip()
        if fname.lower().endswith(".csv"):
            aux_csvs[fname] = {
                "file_name": fname,
                "file_id": (row.get("file_id") or "").strip(),
                "source_link": (row.get("source_link") or "").strip(),
            }
            continue
        if not fname.lower().endswith((".mp4", ".mov", ".m4v", ".avi", ".mkv")):
            continue
        match = REC_ID_RE.search(fname)
        if match:
            db_by_uvid[match.group(0)] = row

    joined: list[dict[str, Any]] = []
    cam_imu_counts: Counter[tuple[str, bool]] = Counter()
    ds_imu_counts: Counter[tuple[str, bool]] = Counter()
    ds_imu_hours: defaultdict[str, float] = defaultdict(float)
    eng_bucket_hours: defaultdict[str, float] = defaultdict(float)

    total_hours = 0.0
    imu_hours = 0.0
    imu_bytes_total = 0
    matched_databrary_all = 0
    matched_databrary_imu = 0
    matched_imu_file_index = 0
    all_subjects: set[str] = set()
    imu_subjects: set[str] = set()
    bv_main_eng50_imu_subjects: set[str] = set()
    bv_main_eng50_imu_count = 0
    bv_main_eng50_imu_hours = 0.0
    bv_main_eng80_imu_subjects: set[str] = set()
    bv_main_eng80_imu_count = 0
    bv_main_eng80_imu_hours = 0.0

    for rec in recordings:
        uvid = (rec.get("unique_video_id") or "").strip()
        subj = (rec.get("subject_id") or "").strip()
        cam = (rec.get("camera") or "unknown").strip()
        dur_sec = float(rec.get("duration_sec") or 0.0)
        dur_hrs = dur_sec / 3600.0
        has_imu = (rec.get("imu_available") or "").strip().lower() == "true"
        imu_fname = (rec.get("imu_file_name") or "").strip()
        imu_size = int(rec.get("imu_size_bytes") or 0) if has_imu else 0
        imu_md5_hex = (rec.get("imu_md5") or "").strip()
        imu_entry = imu_by_name.get(imu_fname) if has_imu else None

        db_entry = db_by_uvid.get(uvid)
        meta_entry = meta_by_uvid.get(uvid, {})
        dataset = (meta_entry.get("dataset") or "unknown").strip()
        pct_eng = parse_percent_english(meta_entry.get("percent_english"))

        all_subjects.add(subj)
        total_hours += dur_hrs
        cam_imu_counts[(cam, has_imu)] += 1
        ds_imu_counts[(dataset, has_imu)] += 1

        if db_entry is not None:
            matched_databrary_all += 1

        if has_imu:
            imu_subjects.add(subj)
            imu_hours += dur_hrs
            imu_bytes_total += imu_size
            ds_imu_hours[dataset] += dur_hrs
            if imu_entry is not None:
                matched_imu_file_index += 1
            if db_entry is not None:
                matched_databrary_imu += 1
            if dataset == "BV-main":
                if pct_eng is None:
                    eng_bucket_hours["unknown"] += dur_hrs
                elif pct_eng >= 80.0:
                    eng_bucket_hours[">=80%"] += dur_hrs
                elif pct_eng >= 50.0:
                    eng_bucket_hours["50-79%"] += dur_hrs
                else:
                    eng_bucket_hours["<50%"] += dur_hrs
                if pct_eng is not None and pct_eng >= 50.0:
                    bv_main_eng50_imu_count += 1
                    bv_main_eng50_imu_hours += dur_hrs
                    bv_main_eng50_imu_subjects.add(subj)
                if pct_eng is not None and pct_eng >= 80.0:
                    bv_main_eng80_imu_count += 1
                    bv_main_eng80_imu_hours += dur_hrs
                    bv_main_eng80_imu_subjects.add(subj)

        joined.append(
            {
                "unique_video_id": uvid,
                "subject_id": subj,
                "recording_date": (rec.get("recording_date") or "").strip(),
                "camera": cam,
                "dataset": dataset,
                "duration_sec": dur_sec,
                "percent_english": pct_eng,
                "imu_available": has_imu,
                "imu_file_name": imu_fname if has_imu else None,
                "imu_file_id": imu_entry["file_id"].strip() if imu_entry else None,
                "imu_size_bytes": imu_size,
                "imu_md5_hex": imu_md5_hex if has_imu else None,
                "imu_md5_base64": imu_entry["md5_hash"].strip() if imu_entry else None,
                "databrary_matched": db_entry is not None,
                "databrary_file_id": (db_entry.get("file_id") or "").strip() if db_entry else None,
                "databrary_file_name": (db_entry.get("file_name") or "").strip() if db_entry else None,
                "databrary_source_link": (db_entry.get("source_link") or "").strip() if db_entry else None,
            }
        )

    n_rec = len(recordings)
    n_imu = sum(1 for r in joined if r["imu_available"])
    summary = {
        "schema_version": 1,
        "redivis_v1_recordings_count": n_rec,
        "redivis_v1_imu_files_count": len(imu_files),
        "redivis_v1_imu_available_count": n_imu,
        "redivis_v1_imu_file_index_matches": matched_imu_file_index,
        "unique_subjects_total": len(all_subjects),
        "unique_subjects_with_imu": len(imu_subjects),
        "total_hours": round(total_hours, 2),
        "imu_hours": round(imu_hours, 2),
        "imu_hours_pct": round((imu_hours / total_hours * 100.0) if total_hours else 0.0, 2),
        "imu_total_gb": round(imu_bytes_total / 1e9, 2),
        "databrary_joined_all_count": matched_databrary_all,
        "databrary_joined_all_pct": round((matched_databrary_all / n_rec * 100.0) if n_rec else 0.0, 2),
        "databrary_joined_imu_count": matched_databrary_imu,
        "databrary_joined_imu_pct": round((matched_databrary_imu / n_imu * 100.0) if n_imu else 0.0, 2),
        "camera_x_imu_counts": {f"{cam}|imu={str(flag).lower()}": cnt for (cam, flag), cnt in sorted(cam_imu_counts.items())},
        "dataset_x_imu_counts": {f"{ds}|imu={str(flag).lower()}": cnt for (ds, flag), cnt in sorted(ds_imu_counts.items())},
        "dataset_imu_hours": {ds: round(hrs, 2) for ds, hrs in sorted(ds_imu_hours.items())},
        "bv_main_imu_english_bucket_hours": {k: round(v, 2) for k, v in sorted(eng_bucket_hours.items())},
        "bv_main_eng50_imu": {
            "count": bv_main_eng50_imu_count,
            "hours": round(bv_main_eng50_imu_hours, 2),
            "unique_subjects": len(bv_main_eng50_imu_subjects),
        },
        "bv_main_eng80_imu": {
            "count": bv_main_eng80_imu_count,
            "hours": round(bv_main_eng80_imu_hours, 2),
            "unique_subjects": len(bv_main_eng80_imu_subjects),
        },
        "databrary_auxiliary_csv_names": sorted(aux_csvs.keys()),
    }
    return joined, aux_csvs, summary


def select_balanced_slice(
    joined_records: list[dict[str, Any]],
    *,
    target_hours: float = 75.0,
    min_percent_english: float = 80.0,
    min_duration_sec: float = 60.0,
    max_duration_sec: float = 1800.0,
    seed: int = 0,
    dataset: str = "BV-main",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a deterministic, child-stratified slice of target_hours.

    Round-robins across eligible children so no single household dominates the slice.
    """
    if target_hours <= 0:
        raise ValueError("target_hours must be positive")

    eligible = [
        r
        for r in joined_records
        if r["imu_available"]
        and r["imu_file_id"]
        and r["databrary_matched"]
        and r["databrary_source_link"]
        and (not dataset or r["dataset"] == dataset)
        and (r["percent_english"] is not None and r["percent_english"] >= min_percent_english)
        and min_duration_sec <= r["duration_sec"] <= max_duration_sec
    ]

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in eligible:
        by_subject[rec["subject_id"]].append(rec)

    rng = random.Random(seed)
    subject_ids = sorted(by_subject.keys())
    for sid in subject_ids:
        by_subject[sid].sort(key=lambda r: (r["recording_date"], r["unique_video_id"]))
        rng.shuffle(by_subject[sid])
    rng.shuffle(subject_ids)

    selected: list[dict[str, Any]] = []
    accum_sec = 0.0
    target_sec = target_hours * 3600.0
    cursors = {sid: 0 for sid in subject_ids}

    made_progress = True
    while accum_sec < target_sec and made_progress:
        made_progress = False
        for sid in subject_ids:
            idx = cursors[sid]
            pool = by_subject[sid]
            if idx >= len(pool):
                continue
            rec = pool[idx]
            cursors[sid] = idx + 1
            selected.append(rec)
            accum_sec += rec["duration_sec"]
            made_progress = True
            if accum_sec >= target_sec:
                break

    hours_per_subj = defaultdict(float)
    for rec in selected:
        hours_per_subj[rec["subject_id"]] += rec["duration_sec"] / 3600.0
    subj_hrs_vals = sorted(hours_per_subj.values())
    sel_hours = accum_sec / 3600.0
    sel_imu_gb = sum(r["imu_size_bytes"] for r in selected) / 1e9

    slice_summary = {
        "target_hours": target_hours,
        "selected_count": len(selected),
        "selected_hours": round(sel_hours, 2),
        "eligible_pool_count": len(eligible),
        "eligible_pool_hours": round(sum(r["duration_sec"] for r in eligible) / 3600.0, 2),
        "selected_unique_subjects": len(hours_per_subj),
        "hours_per_subject_min": round(subj_hrs_vals[0], 2) if subj_hrs_vals else 0.0,
        "hours_per_subject_median": round(statistics.median(subj_hrs_vals), 2) if subj_hrs_vals else 0.0,
        "hours_per_subject_max": round(subj_hrs_vals[-1], 2) if subj_hrs_vals else 0.0,
        "selected_imu_zip_gb": round(sel_imu_gb, 3),
        "estimated_raw_video_gb": round(sel_hours * EST_RAW_GB_PER_HOUR, 1),
        "estimated_compact_video_gb": round(sel_hours * EST_COMPACT_GB_PER_HOUR, 1),
        "filters": {
            "dataset": dataset,
            "min_percent_english": min_percent_english,
            "min_duration_sec": min_duration_sec,
            "max_duration_sec": max_duration_sec,
            "seed": seed,
        },
    }
    return selected, slice_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Join Redivis v1.0 & Databrary Vol. 1882 and select a balanced slice.")
    parser.add_argument("--redivis-recordings", type=Path, required=True)
    parser.add_argument("--redivis-imu-files", type=Path, required=True)
    parser.add_argument("--databrary-volume", type=Path, required=True)
    parser.add_argument("--babyview-metadata", type=Path, default=None)
    parser.add_argument("--target-hours", type=float, default=75.0)
    parser.add_argument("--min-percent-english", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-private-manifest", type=Path, required=True)
    parser.add_argument("--out-aggregate-summary", type=Path, required=True)
    args = parser.parse_args(argv)

    joined, aux_csvs, agg = join_redivis_and_databrary(
        args.redivis_recordings,
        args.redivis_imu_files,
        args.databrary_volume,
        args.babyview_metadata,
    )
    selected, slice_summary = select_balanced_slice(
        joined,
        target_hours=args.target_hours,
        min_percent_english=args.min_percent_english,
        seed=args.seed,
    )
    agg["selected_slice"] = slice_summary

    private_payload = {
        "schema_version": 1,
        "warning": "RESTRICTED DATABRARY/BABYVIEW MANIFEST — OWNER-PRIVATE STORAGE ONLY",
        "slice_summary": slice_summary,
        "transcript_asset": aux_csvs.get("babyview-transcripts-2025.2.csv"),
        "auxiliary_csv_assets": aux_csvs,
        "recordings": selected,
    }
    write_private_json(args.out_private_manifest, private_payload)

    args.out_aggregate_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_aggregate_summary.write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(agg, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

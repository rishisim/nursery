"""Unit and edge-case tests for Regime A Stage 0 raw data check pipeline."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import zipfile

import numpy as np
import pytest

from nursery.common import REPO
from nursery.stage0.download import (
    _normalize_cookie_text,
    _normalize_token_text,
    parse_databrary_link_endpoint,
    read_secret_from_env_or_file,
    verify_md5,
)
from nursery.stage0.join_and_slice import (
    join_redivis_and_databrary,
    parse_percent_english,
    require_outside_repo,
    select_stage0_slice,
    write_private_json,
)
from nursery.stage0.probe import _detect_gpmf_in_streams, _parse_ffmpeg_stream_tags, probe_imu_zip
from nursery.stage0.signals import (
    aggregate_lag_curves_clustered,
    classify_utterances,
    compute_leftover_visual_motion,
    compute_talking_face_audit,
    extract_non_wrapping_windows,
    is_naming_utterance,
    load_imu_gyro_series,
    load_transcripts_by_video,
    plot_stage0_summary,
)


def test_parse_percent_english_variants():
    assert parse_percent_english("100%") == 100.0
    assert parse_percent_english("0%") == 0.0
    assert parse_percent_english(" 83% ") == 83.0
    assert parse_percent_english("0.85") == 85.0
    assert parse_percent_english("50") == 50.0
    assert parse_percent_english("") is None
    assert parse_percent_english(None) is None
    assert parse_percent_english("n/a") is None
    assert parse_percent_english("-10%") is None
    assert parse_percent_english("120%") is None


def test_require_outside_repo_blocks_repo_paths(tmp_path: Path):
    with pytest.raises(ValueError, match="Refusing to write controlled manifest"):
        require_outside_repo(REPO / "outputs" / "private_manifest.json")

    target = tmp_path / "private" / "manifest.json"
    written = write_private_json(target, {"ok": True})
    assert written == target.resolve()
    mode = stat.S_IMODE(written.stat().st_mode)
    assert mode == 0o600


def test_join_and_stratified_stage0_slice(tmp_path: Path):
    rec_csv = tmp_path / "recordings.csv"
    imu_csv = tmp_path / "imu_files.csv"
    db_csv = tmp_path / "databrary.csv"
    meta_csv = tmp_path / "meta.csv"

    rec_rows = [
        # Child A (100% English, bones, IMU)
        {"unique_video_id": "recAAAAAAAAAA1", "subject_id": "S001", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S001_recAAAAAAAAAA1_metadata_imu.zip", "imu_size_bytes": "4000000", "imu_md5": "abc"},
        {"unique_video_id": "recAAAAAAAAAA2", "subject_id": "S001", "recording_date": "2024-01-02", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S001_recAAAAAAAAAA2_metadata_imu.zip", "imu_size_bytes": "4000000", "imu_md5": "def"},
        # Child B (90% English, bones, IMU)
        {"unique_video_id": "recBBBBBBBBBB1", "subject_id": "S002", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1800", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S002_recBBBBBBBBBB1_metadata_imu.zip", "imu_size_bytes": "5000000", "imu_md5": "ghi"},
        # Child C (0% English, bones, IMU — must be excluded by English >= 80%)
        {"unique_video_id": "recCCCCCCCCCC1", "subject_id": "S003", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S003_recCCCCCCCCCC1_metadata_imu.zip", "imu_size_bytes": "3000000", "imu_md5": "jkl"},
        # Child D (headlight, no IMU)
        {"unique_video_id": "recDDDDDDDDDD1", "subject_id": "S004", "recording_date": "2024-01-01", "camera": "headlight", "duration_sec": "600", "releases": "2025.1", "imu_available": "false", "imu_file_name": "", "imu_size_bytes": "", "imu_md5": ""},
    ]
    imu_rows = [
        {"file_id": f"fid_{i}", "file_name": r["imu_file_name"], "size": r["imu_size_bytes"], "added_at": "2026-01-01", "md5_hash": "b64=="}
        for i, r in enumerate(rec_rows)
        if r["imu_available"] == "true"
    ]
    db_rows = [
        {"file_name": f"001_{r['unique_video_id']}.mp4", "file_id": str(100 + i), "source_link": f"https://databrary.org/volume/1882/session/10/file/{100 + i}"}
        for i, r in enumerate(rec_rows)
    ] + [
        # Non-video sidecar matching a rec ID must NOT overwrite the .mp4 entry
        {"file_name": "001_recAAAAAAAAAA1.json", "file_id": "888", "source_link": "https://databrary.org/volume/1882/session/10/file/888"},
        # Auxiliary CSV lives in /folder/, not /session/
        {"file_name": "babyview-transcripts-2025.2.csv", "file_id": "999", "source_link": "https://databrary.org/volume/1882/folder/1/file/999"},
    ]
    meta_rows = [
        {"unique_video_id": "recAAAAAAAAAA1", "dataset": "BV-main", "percent_english": "100%"},
        {"unique_video_id": "recAAAAAAAAAA2", "dataset": "BV-main", "percent_english": "100%"},
        {"unique_video_id": "recBBBBBBBBBB1", "dataset": "BV-main", "percent_english": "90%"},
        {"unique_video_id": "recCCCCCCCCCC1", "dataset": "BV-main", "percent_english": "0%"},
        {"unique_video_id": "recDDDDDDDDDD1", "dataset": "Ego-SingleChild", "percent_english": "100%"},
    ]

    for path, rows in [(rec_csv, rec_rows), (imu_csv, imu_rows), (db_csv, db_rows), (meta_csv, meta_rows)]:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    joined, aux_csvs, summary = join_redivis_and_databrary(rec_csv, imu_csv, db_csv, meta_csv)
    assert summary["redivis_v1_recordings_count"] == 5
    assert summary["redivis_v1_imu_available_count"] == 4
    assert summary["databrary_joined_all_pct"] == 100.0
    assert summary["bv_main_eng80_imu"]["count"] == 3
    assert summary["bv_main_eng80_imu"]["unique_subjects"] == 2
    assert "babyview-transcripts-2025.2.csv" in aux_csvs
    rec_a1 = next(r for r in joined if r["unique_video_id"] == "recAAAAAAAAAA1")
    assert rec_a1["databrary_file_name"].endswith(".mp4")

    # Aggregate summary must never leak subject IDs or Databrary URLs.
    summary_text = json.dumps(summary)
    assert "S001" not in summary_text
    assert "recAAAAAAAAAA1" not in summary_text
    assert "databrary.org" not in summary_text

    # Target 0.80 hours: round-robin picks 1 video from S001 (0.333h) and 1 from S002 (0.5h)
    sel, sl_sum = select_stage0_slice(joined, target_hours=0.80, min_percent_english=80.0, seed=0)
    assert len(sel) == 2
    assert {r["subject_id"] for r in sel} == {"S001", "S002"}
    assert sl_sum["selected_unique_subjects"] == 2
    # True median of [0.3333, 0.5] is 0.42 (not upper element 0.50)
    assert abs(sl_sum["hours_per_subject_median"] - 0.42) <= 0.01

    with pytest.raises(ValueError):
        select_stage0_slice(joined, target_hours=0.0)


def test_download_databrary2_endpoints_tokens_and_md5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Databrary 2.0 session and folder endpoints
    assert (
        parse_databrary_link_endpoint("https://databrary.org/volume/1882/session/77721/file/574439")
        == "https://api.databrary.org/volumes/1882/sessions/77721/files/574439/download-link/"
    )
    assert (
        parse_databrary_link_endpoint("https://databrary.org/volume/1882/folder/42/file/999")
        == "https://api.databrary.org/volumes/1882/folders/42/files/999/download-link/"
    )
    assert parse_databrary_link_endpoint("https://example.com/nope") is None

    # Token normalization strips quotes and optional Bearer prefix
    assert _normalize_token_text(' "Bearer eyJhbGciOi..." ') == "eyJhbGciOi..."
    monkeypatch.setenv("DATABRARY_ACCESS_TOKEN", "Bearer tok_from_env")
    assert read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", None) == "tok_from_env"
    tok_file = tmp_path / ".token"
    tok_file.write_text("'Bearer tok_from_file'\n", encoding="utf-8")
    assert read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", tok_file) == "tok_from_file"

    # Cookie normalization helper still works consistently for both env and file
    assert _normalize_cookie_text("Cookie: connect.sid=xyz123") == "connect.sid=xyz123"
    netscape = (
        "# Netscape HTTP Cookie File\n"
        ".example.com\tTRUE\t/\tTRUE\t0\tignored\t1\n"
        ".databrary.org\tTRUE\t/\tTRUE\t0\tconnect.sid\tabc999\n"
    )
    assert _normalize_cookie_text(netscape) == "connect.sid=abc999"

    blob = b"hello babyview imu zip"
    p = tmp_path / "sample.zip"
    p.write_bytes(blob)
    h = hashlib.md5(blob)
    assert verify_md5(p, expected_hex=h.hexdigest(), expected_base64=base64.b64encode(h.digest()).decode())
    assert not verify_md5(p, expected_hex="0" * 32)


def test_probe_gpmf_ffmpeg_parser_and_imu_zip(tmp_path: Path):
    assert _detect_gpmf_in_streams([{"codec_type": "data", "codec_tag_string": "gpmd"}]) is True
    assert _detect_gpmf_in_streams([{"codec_type": "data", "handler_name": "GoPro MET"}]) is True
    assert _detect_gpmf_in_streams([{"codec_type": "video", "codec_name": "h264"}]) is False

    # Verify ffmpeg -i stderr tag parser catches DataStream fourcc tags (even if PyAV codec_context is None)
    stderr_sample = (
        "  Stream #0:0[0x1](eng): Video: h264 (High) (avc1 / 0x31637661), yuv420p\n"
        "  Stream #0:1[0x2](eng): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo\n"
        "  Stream #0:2[0x3](eng): Data: bin_data (gpmd / 0x646D7067), 44 kb/s\n"
    )
    tags = _parse_ffmpeg_stream_tags(stderr_sample)
    assert tags[2]["codec_type"] == "data"
    assert tags[2]["codec_tag_string"] == "gpmd"
    assert _detect_gpmf_in_streams([tags[2]]) is True

    # Build a synthetic ~200 Hz Redivis IMU zip with millisecond timestamps
    zpath = tmp_path / "S001_recTEST1234567_metadata_imu.zip"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp_ms", "gyro_x", "gyro_y", "gyro_z", "accl_x", "accl_y", "accl_z"])
    for i in range(2001):  # 10.0 s at 200 Hz
        t_ms = i * 5.0
        w.writerow([t_ms, 0.1, 0.2, 0.0, 0.0, 0.0, 9.81])
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("imu_combined.csv", buf.getvalue())
        zf.writestr("ACCL.csv", "t,x,y,z\n")
        zf.writestr("GYRO.csv", "t,x,y,z\n")

    # Works both with AND without expected_duration_sec (column-name ms detection)
    info = probe_imu_zip(zpath, expected_duration_sec=10.0)
    assert info["has_imu_combined"] is True
    assert info["time_unit"] == "ms_converted_to_s"
    assert abs(info["estimated_hz"] - 200.0) < 0.5
    assert abs(info["duration_diff_sec"]) < 0.01
    assert info["non_monotonic_steps"] == 0

    info_no_dur = probe_imu_zip(zpath, expected_duration_sec=None)
    assert info_no_dur["time_unit"] == "ms_converted_to_s"
    assert abs(info_no_dur["estimated_hz"] - 200.0) < 0.5

    grid_t, gyro = load_imu_gyro_series(zpath, duration_sec=10.0, hz=10.0)
    assert grid_t.size == 100
    assert np.allclose(gyro, np.sqrt(0.1**2 + 0.2**2), atol=1e-6)


def test_non_wrapping_linear_lag_never_wraps_edges():
    hz = 10.0
    sig = np.zeros(600, dtype=np.float64)  # 60.0 s at 10 Hz
    sig[-20:] = 999.0  # huge spike in last 2s (58..60s)
    sig[:15] = 777.0   # huge spike in first 1.5s (0..1.5s)

    # Event at t=1.0s: lags [-5.0s .. -1.1s] are before t=0 -> MUST be NaN, never 999.0!
    lags, win = extract_non_wrapping_windows(sig, np.array([1.0]), hz=hz, max_lag_sec=5.0)
    assert lags[0] == -5.0 and lags[-1] == 5.0 and lags.size == 101
    pre_oob = lags < -1.0 - 1e-9
    assert np.all(np.isnan(win[0, pre_oob]))
    assert not np.any(win[0] == 999.0)

    # Event at t=59.0s: lags [+1.0s .. +5.0s] are past t=60 -> MUST be NaN, never 777.0!
    _, win_end = extract_non_wrapping_windows(sig, np.array([59.0]), hz=hz, max_lag_sec=5.0)
    post_oob = lags > 1.0 + 1e-9
    assert np.all(np.isnan(win_end[0, post_oob]))
    assert not np.any(win_end[0] == 777.0)

    # Linear shift (+30s) on an event at t=40.0s pushes it to t=70s (out of bounds -> all NaN)
    _, win_shift = extract_non_wrapping_windows(
        sig, np.array([40.0]), hz=hz, max_lag_sec=5.0, linear_shift_sec=30.0
    )
    assert np.all(np.isnan(win_shift[0]))


def test_leftover_visual_motion_isolates_world_motion():
    rng = np.random.default_rng(7)
    n = 600
    gyro = rng.uniform(0.0, 2.0, size=n)
    flow = 1.5 + 4.0 * gyro
    # Inject independent world motion while head is still at bins 200..220
    gyro[200:220] = 0.05
    flow[200:220] = 1.5 + 4.0 * 0.05 + 12.0

    out = compute_leftover_visual_motion(flow, gyro)
    assert abs(out["slope"] - 4.0) < 0.05
    assert abs(out["intercept"] - 1.5) < 0.05
    assert np.nanmean(out["leftover"][200:220]) > 11.5
    assert np.nanmean(out["leftover"][:150]) < 0.1


def test_token_level_transcripts_grouped_and_confidence_filtered(tmp_path: Path):
    tcsv = tmp_path / "babyview_transcripts.csv"
    with tcsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "token", "utterance", "start", "end", "confidence", "speaker"])
        # Utterance 1: 8-word naming utterance (FEM, high conf) -> must collapse to 1 event at t=10.0!
        utt1 = "Look at the big red ball right there"
        for i, tok in enumerate(utt1.split()):
            w.writerow(["recAAAAAAAAAA1", tok, utt1, 10.0 + i * 0.2, 10.15 + i * 0.2, 0.9, "FEM"])
        # Utterance 2: 3-word social utterance (FEM, high conf) -> 1 event at t=25.0
        utt2 = "Good job sweetie"
        for i, tok in enumerate(utt2.split()):
            w.writerow(["recAAAAAAAAAA1", tok, utt2, 25.0 + i * 0.2, 25.15 + i * 0.2, 0.85, "FEM"])
        # Utterance 3: low-confidence WhisperX hallucination (0.2) -> filtered out by min_confidence=0.5
        w.writerow(["recAAAAAAAAAA1", "ball", "ball", 30.0, 30.2, 0.2, "FEM"])
        # Utterance 4: key child speech (KCHI) -> excluded by classify_utterances
        w.writerow(["recAAAAAAAAAA1", "cup", "cup", 35.0, 35.3, 0.8, "KCHI"])

    grouped, qstats = load_transcripts_by_video(tcsv, return_quality_stats=True)
    assert qstats["detected_schema"] == "token_level_grouped"
    assert qstats["total_raw_rows"] == 13
    assert qstats["total_grouped_utterances"] == 4
    assert qstats["speaker_utterance_counts"] == {"FEM": 3, "KCHI": 1}
    assert qstats["kchi_utterance_share"] == 0.25
    assert qstats["low_confidence_below_0_5_share"] == 0.25

    utts = grouped["recAAAAAAAAAA1"]
    assert len(utts) == 4
    assert utts[0]["onset_sec"] == 10.0
    naming, non_naming = classify_utterances(utts, min_confidence=0.5)
    assert naming.tolist() == [10.0]
    assert non_naming.tolist() == [25.0]


def test_talking_face_audit_survives_noisy_relu_leftover():
    """Regression test: ReLU max(0, signed) noise must NOT collapse low_world_thresh to 0.0."""
    rng = np.random.default_rng(42)
    n = 1200  # 120s at 10 Hz
    gyro = rng.uniform(0.5, 2.0, size=n)
    # Background has moderate world motion + small noise so active moments > talking-face moments
    world = rng.uniform(1.0, 4.0, size=n)
    flow = 1.0 + 3.0 * gyro + world + rng.normal(0.0, 0.2, size=n)

    naming_t = np.array([15.0, 35.0, 55.0])
    non_naming_t = np.array([75.0, 95.0, 110.0])
    # Naming moments: still head + active moving object (high leftover flow)
    for t in naming_t:
        c = int(t * 10)
        gyro[c - 20 : c + 10] = 0.05
        flow[c - 20 : c + 10] = 1.0 + 3.0 * 0.05 + 8.0 + rng.normal(0.0, 0.2, size=30)
    # Non-naming moments: still head + ZERO world motion ("mom's talking face" + tiny Gaussian noise)
    for t in non_naming_t:
        c = int(t * 10)
        gyro[c - 20 : c + 10] = 0.05
        flow[c - 20 : c + 10] = 1.0 + 3.0 * 0.05 + rng.normal(0.0, 0.2, size=30)

    res = compute_leftover_visual_motion(flow, gyro)
    # Verify single-bin ReLU leftover has lots of zeros, yet rolling-window threshold stays > 0!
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
        {"onset_sec": 35.0, "text": "ball ball", "speaker": "KCHI"},  # excluded key child
    ]
    assert is_naming_utterance("Look at the red ball!") is True
    assert is_naming_utterance("Oh good job sweetie!") is False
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
    png = plot_stage0_summary(summary, tmp_path / "stage0_plot.png")
    assert png.exists() and png.stat().st_size > 10_000

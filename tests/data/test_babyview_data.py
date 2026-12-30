"""Unit tests for BabyView data indexing, download auth, media probing, and transcripts."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest

from nursery.analysis.signal_streams import load_imu_gyro_series
from nursery.common import REPO
from nursery.data.babyview_download import (
    _normalize_cookie_text,
    _normalize_token_text,
    parse_databrary_link_endpoint,
    read_secret_from_env_or_file,
    verify_md5,
)
from nursery.data.babyview_index import (
    build_nested_prefix_manifest,
    join_redivis_and_databrary,
    parse_percent_english,
    require_outside_repo,
    select_balanced_slice,
    write_private_json,
)
from nursery.data.babyview_transcripts import (
    classify_utterances,
    is_naming_utterance,
    load_transcripts_by_video,
)
from nursery.data.media_probe import (
    _detect_gpmf_in_streams,
    _parse_ffmpeg_stream_tags,
    probe_imu_zip,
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


def test_join_and_stratified_balanced_slice(tmp_path: Path):
    rec_csv = tmp_path / "recordings.csv"
    imu_csv = tmp_path / "imu_files.csv"
    db_csv = tmp_path / "databrary.csv"
    meta_csv = tmp_path / "meta.csv"

    rec_rows = [
        {"unique_video_id": "recAAAAAAAAAA1", "subject_id": "S001", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S001_recAAAAAAAAAA1_metadata_imu.zip", "imu_size_bytes": "4000000", "imu_md5": "abc"},
        {"unique_video_id": "recAAAAAAAAAA2", "subject_id": "S001", "recording_date": "2024-01-02", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S001_recAAAAAAAAAA2_metadata_imu.zip", "imu_size_bytes": "4000000", "imu_md5": "def"},
        {"unique_video_id": "recBBBBBBBBBB1", "subject_id": "S002", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1800", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S002_recBBBBBBBBBB1_metadata_imu.zip", "imu_size_bytes": "5000000", "imu_md5": "ghi"},
        {"unique_video_id": "recCCCCCCCCCC1", "subject_id": "S003", "recording_date": "2024-01-01", "camera": "bones", "duration_sec": "1200", "releases": "2025.1", "imu_available": "true", "imu_file_name": "S003_recCCCCCCCCCC1_metadata_imu.zip", "imu_size_bytes": "3000000", "imu_md5": "jkl"},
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
        {"file_name": "001_recAAAAAAAAAA1.json", "file_id": "888", "source_link": "https://databrary.org/volume/1882/session/10/file/888"},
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

    summary_text = json.dumps(summary)
    assert "S001" not in summary_text
    assert "recAAAAAAAAAA1" not in summary_text
    assert "databrary.org" not in summary_text

    sel, sl_sum = select_balanced_slice(joined, target_hours=0.80, min_percent_english=80.0, seed=0)
    assert len(sel) == 2
    assert {r["subject_id"] for r in sel} == {"S001", "S002"}
    assert sl_sum["selected_unique_subjects"] == 2
    assert abs(sl_sum["hours_per_subject_median"] - 0.42) <= 0.01

    with pytest.raises(ValueError):
        select_balanced_slice(joined, target_hours=0.0)

    nested, n_sum = build_nested_prefix_manifest(
        joined,
        primary_min_percent_english=80.0,
        include_extra_bv_main=True,
        seed=0,
        val_subjects=0,
        test_subjects=1,
    )
    # 3 primary (>=80% English) recordings come before the 1 extra (<80% English) BV-main recording
    assert len(nested) == 4
    assert [r["prefix_tier"] for r in nested][-1] == "extra_bv_main"
    assert n_sum["primary_recordings"] == 3
    assert n_sum["split_subject_counts"]["test"] == 1
    assert n_sum["split_subject_counts"]["train"] == 1
    # Verify opening order matches select_balanced_slice(seed=0) so Stage 0 downloads are reused
    assert [r["unique_video_id"] for r in nested[:2]] == [r["unique_video_id"] for r in sel]


def test_download_databrary2_endpoints_tokens_and_md5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert (
        parse_databrary_link_endpoint("https://databrary.org/volume/1882/session/77721/file/574439")
        == "https://api.databrary.org/volumes/1882/sessions/77721/files/574439/download-link/"
    )
    assert (
        parse_databrary_link_endpoint("https://databrary.org/volume/1882/folder/42/file/999")
        == "https://api.databrary.org/volumes/1882/folders/42/files/999/download-link/"
    )
    assert parse_databrary_link_endpoint("https://example.com/nope") is None

    assert _normalize_token_text(' "Bearer eyJhbGciOi..." ') == "eyJhbGciOi..."
    monkeypatch.setenv("DATABRARY_ACCESS_TOKEN", "Bearer tok_from_env")
    assert read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", None) == "tok_from_env"
    tok_file = tmp_path / ".token"
    tok_file.write_text("'Bearer tok_from_file'\n", encoding="utf-8")
    assert read_secret_from_env_or_file("DATABRARY_ACCESS_TOKEN", tok_file) == "tok_from_file"
    # Missing optional token file returns None rather than raising
    assert read_secret_from_env_or_file("DATABRARY_REFRESH_TOKEN", tmp_path / "missing_token") is None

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

    stderr_sample = (
        "  Stream #0:0[0x1](eng): Video: h264 (High) (avc1 / 0x31637661), yuv420p\n"
        "  Stream #0:1[0x2](eng): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo\n"
        "  Stream #0:2[0x3](eng): Data: bin_data (gpmd / 0x646D7067), 44 kb/s\n"
    )
    tags = _parse_ffmpeg_stream_tags(stderr_sample)
    assert tags[2]["codec_type"] == "data"
    assert tags[2]["codec_tag_string"] == "gpmd"
    assert _detect_gpmf_in_streams([tags[2]]) is True

    zpath = tmp_path / "S001_recTEST1234567_metadata_imu.zip"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["timestamp_ms", "gyro_x", "gyro_y", "gyro_z", "accl_x", "accl_y", "accl_z"])
    for i in range(2001):
        w.writerow([i * 5.0, 0.1, 0.2, 0.0, 0.0, 0.0, 9.81])
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("imu_combined.csv", buf.getvalue())
        zf.writestr("ACCL.csv", "t,x,y,z\n")
        zf.writestr("GYRO.csv", "t,x,y,z\n")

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


def test_token_level_transcripts_grouped_and_confidence_filtered(tmp_path: Path):
    tcsv = tmp_path / "babyview_transcripts.csv"
    with tcsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "video_id",
                "token_id",
                "utterance_id",
                "utterance",
                "token_num",
                "token",
                "token_start_time",
                "token_end_time",
                "speaker",
                "score",
            ]
        )
        utt1 = "Look at the big red ball right there"
        for i, tok in enumerate(utt1.split()):
            w.writerow(["recAAAAAAAAAA1", i, "u1", utt1, i, tok, 10.0 + i * 0.2, 10.15 + i * 0.2, "FEM", 0.9])
        utt2 = "Good job sweetie"
        for i, tok in enumerate(utt2.split()):
            w.writerow(["recAAAAAAAAAA1", i, "u2", utt2, i, tok, 25.0 + i * 0.2, 25.15 + i * 0.2, "FEM", 0.85])
        w.writerow(["recAAAAAAAAAA1", 0, "u3", "ball", 0, "ball", 30.0, 30.2, "FEM", 0.2])
        w.writerow(["recAAAAAAAAAA1", 0, "u4", "cup", 0, "cup", 35.0, 35.3, "KCHI", 0.8])
        # Unrelated video row should be filtered out by allowed_video_ids
        w.writerow(["recZZZZZZZZZZ9", 0, "u9", "dog", 0, "dog", 5.0, 5.2, "FEM", 0.95])

    grouped, qstats = load_transcripts_by_video(
        tcsv,
        allowed_video_ids={"recAAAAAAAAAA1"},
        return_quality_stats=True,
    )
    assert qstats["detected_schema"] == "token_level_grouped"
    assert qstats["total_raw_rows"] == 13
    assert qstats["total_grouped_utterances"] == 4
    assert qstats["speaker_utterance_counts"] == {"FEM": 3, "KCHI": 1}
    assert qstats["kchi_utterance_share"] == 0.25
    assert qstats["low_confidence_below_0_5_share"] == 0.25

    utts = grouped["recAAAAAAAAAA1"]
    assert len(utts) == 4
    assert utts[0]["onset_sec"] == 10.0
    assert is_naming_utterance("Look at the red ball!") is True
    assert is_naming_utterance("Oh good job sweetie!") is False
    naming, non_naming = classify_utterances(utts, min_confidence=0.5)
    assert naming.tolist() == [10.0]
    assert non_naming.tolist() == [25.0]


def test_databrary_jwt_expiry_and_dmsp_safe_tier_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from urllib.error import HTTPError

    from nursery.data.babyview_download import (
        classify_download_exception,
        inspect_jwt_expiry_seconds,
        probe_databrary_tier_one,
    )

    header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
    payload = (
        base64.urlsafe_b64encode(json.dumps({"sub": "SECRET_USER_999", "exp": 2000.0}).encode("utf-8"))
        .decode("ascii")
        .rstrip("=")
    )
    fake_jwt = f"{header}.{payload}.SECRET_SIGNATURE"

    exp_live = inspect_jwt_expiry_seconds(fake_jwt, now_epoch=1500.0)
    assert exp_live == {"is_jwt": True, "has_exp": True, "expired": False, "remaining_sec": 500.0}
    assert "SECRET" not in json.dumps(exp_live)

    exp_dead = inspect_jwt_expiry_seconds(fake_jwt, now_epoch=2500.0)
    assert exp_dead["expired"] is True and exp_dead["remaining_sec"] == -500.0

    http_403 = HTTPError("https://api.databrary.org/secret/url", 403, "Forbidden", hdrs=None, fp=None)  # type: ignore[arg-type]
    code_str = classify_download_exception(http_403, stage="resolve_link")
    assert code_str == "HTTP_403@resolve_link"
    assert "secret" not in code_str

    def _raise_403(_link: str, _tok: str, *, timeout: int = 30) -> str:
        raise HTTPError(f"https://api.databrary.org/secret/{timeout}", 403, "Forbidden", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr("nursery.data.babyview_download.resolve_databrary_presigned_url", _raise_403)
    recs = [
        {
            "unique_video_id": "recSUPERSECRET77",
            "prefix_tier": "50%",
            "databrary_source_link": "https://databrary.org/volume/1882/session/99999/file/88888",
        }
    ]
    report = probe_databrary_tier_one(
        recordings=recs,
        staging_root=tmp_path,
        probe_tier="50%",
        access_token=fake_jwt,
        refresh_token=None,
        download_one=False,
    )
    serialized = json.dumps(report)
    assert report["status"] == "failed_resolve_HTTP_403"
    assert report["stages"]["resolve_link"] == "HTTP_403"
    assert "recSUPERSECRET77" not in serialized
    assert "SECRET_USER_999" not in serialized
    assert "SECRET_SIGNATURE" not in serialized
    assert "99999" not in serialized


def test_databrary_proactive_token_box_refresh_and_nonzero_exit_on_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from nursery.data import babyview_download as bdl

    def _make_jwt(exp_epoch: float, tag: str) -> str:
        hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode("ascii").rstrip("=")
        pld = (
            base64.urlsafe_b64encode(json.dumps({"exp": exp_epoch, "tag": tag}).encode("utf-8"))
            .decode("ascii")
            .rstrip("=")
        )
        return f"{hdr}.{pld}.sig"

    import time

    expiring = _make_jwt(time.time() + 30.0, "old")
    fresh = _make_jwt(time.time() + 28800.0, "fresh")
    acc_file = tmp_path / "databrary_token"
    ref_file = tmp_path / "databrary_refresh_token"
    acc_file.write_text(expiring + "\n", encoding="utf-8")
    ref_file.write_text("refresh_v1\n", encoding="utf-8")

    refresh_calls = 0

    def _fake_refresh(rtok: str, **_kwargs):
        nonlocal refresh_calls
        refresh_calls += 1
        assert rtok == "refresh_v1"
        return fresh, "refresh_v2"

    monkeypatch.setattr(bdl, "refresh_databrary_access_token", _fake_refresh)
    box = bdl._DatabraryTokenBox(
        expiring,
        "refresh_v1",
        access_token_file=acc_file,
        refresh_token_file=ref_file,
    )
    assert box.get() == fresh
    assert refresh_calls == 1
    assert acc_file.read_text(encoding="utf-8").strip() == fresh
    assert ref_file.read_text(encoding="utf-8").strip() == "refresh_v2"
    # Second call uses cached fresh JWT without hitting refresh endpoint again.
    assert box.get() == fresh
    assert refresh_calls == 1

    # Verify main() returns non-zero on video download failures unless --allow-partial is passed!
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "recordings": [
                    {
                        "unique_video_id": "recFAIL001",
                        "prefix_tier": "50%",
                        "databrary_source_link": "https://databrary.org/volume/1882/session/1/file/2",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    def _fail_resolve(_link: str, _tok: str, *, timeout: int = 30) -> str:
        raise OSError(f"simulated failure {timeout}")

    monkeypatch.setattr(bdl, "resolve_databrary_presigned_url", _fail_resolve)
    monkeypatch.setattr(bdl.time, "sleep", lambda _s: None)

    rc_strict = bdl.main(
        [
            "--manifest",
            str(manifest_p),
            "--staging-root",
            str(tmp_path / "staging"),
            "--skip-redivis",
            "--databrary-token-file",
            str(acc_file),
        ]
    )
    assert rc_strict == 1

    rc_partial = bdl.main(
        [
            "--manifest",
            str(manifest_p),
            "--staging-root",
            str(tmp_path / "staging"),
            "--skip-redivis",
            "--databrary-token-file",
            str(acc_file),
            "--allow-partial",
        ]
    )
    assert rc_partial == 0

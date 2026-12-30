"""Unit tests for BabyViewStretchDataset across all 5 control arms and edge cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from nursery.data.flow_cache import FLOW_NUM_CHANNELS
from nursery.data.imu_cache import IMU_NUM_CHANNELS
from nursery.data.stretch_dataset import (
    VALID_CONTROL_ARMS,
    BabyViewStretchDataset,
    StretchDatasetConfig,
    allowed_prefix_tiers,
    compute_non_wrapping_shift_start,
    prefix_tier_slug,
    resolve_tier_cache_paths,
)
from nursery.data.tokenizer import train_byte_level_bpe


def _fake_decoder(_video_path: Path, timestamps_sec: np.ndarray, height: int, width: int) -> np.ndarray:
    n = timestamps_sec.size
    out = np.zeros((n, 3, height, width), dtype=np.float32)
    for i, t in enumerate(timestamps_sec):
        out[i] = float(t) / 100.0
    return out


def _build_synthetic_fixture(tmp_path: Path) -> dict[str, Path]:
    video_dir = tmp_path / "videos"
    imu_dir = tmp_path / "imu"
    flow_dir = tmp_path / "flow"
    video_dir.mkdir()
    imu_dir.mkdir()
    flow_dir.mkdir()

    # Recording 1: short video (64.6 s < 120 s) WITH transcripts
    # Recording 2: long video (300.0 s >= 120 s) WITH NO transcripts (transcript-free edge case)
    # Recording 3: val split video (should be excluded when split='train')
    recs = [
        {"unique_video_id": "recSHORT000001", "duration_sec": 64.6, "prefix_tier": "10%", "split": "train"},
        {"unique_video_id": "recLONG0000002", "duration_sec": 300.0, "prefix_tier": "25%", "split": "train"},
        {"unique_video_id": "recVAL00000003", "duration_sec": 200.0, "prefix_tier": "10%", "split": "val"},
    ]

    for idx, rec in enumerate(recs):
        uvid = rec["unique_video_id"]
        dur = rec["duration_sec"]
        (video_dir / f"{uvid}.mp4").write_bytes(b"fake")
        # Distinct per-video IMU patterns so yoked cross-video fallback is detectable.
        t_imu = round(dur * 200.0)
        imu_arr = np.full((t_imu, IMU_NUM_CHANNELS), float(idx + 1), dtype=np.float16)
        # Add linear time ramp on channel 0 to detect linear time shift.
        imu_arr[:, 0] = np.linspace(0.0, dur, t_imu, dtype=np.float32).astype(np.float16)
        np.save(imu_dir / f"{uvid}.npy", imu_arr)

        t_flow = round(dur * 15.0)
        flow_arr = np.full((t_flow, FLOW_NUM_CHANNELS), float(10 + idx), dtype=np.float16)
        np.save(flow_dir / f"{uvid}.npy", flow_arr)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"recordings": recs}), encoding="utf-8")

    tr_csv = tmp_path / "transcripts.csv"
    with tr_csv.open("w", newline="", encoding="utf-8") as fh:
        cols = ["unique_video_id", "utterance_start", "utterance_end", "utterance", "speaker", "confidence"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow(
            {
                "unique_video_id": "recSHORT000001",
                "utterance_start": "10.0",
                "utterance_end": "11.5",
                "utterance": "look at the ball",
                "speaker": "FEM",
                "confidence": "0.95",
            }
        )
        w.writerow(
            {
                "unique_video_id": "recSHORT000001",
                "utterance_start": "25.0",
                "utterance_end": "26.5",
                "utterance": "roll the truck",
                "speaker": "MAL",
                "confidence": "0.85",
            }
        )
        w.writerow(
            {
                "unique_video_id": "recSHORT000001",
                "utterance_start": "30.0",
                "utterance_end": "31.0",
                "utterance": "babble",
                "speaker": "KCHI",
                "confidence": "0.95",
            }
        )

    tok_path = tmp_path / "bpe.json"
    train_byte_level_bpe(["look at the ball", "roll the truck"] * 10, tok_path, vocab_size=300)

    return {
        "manifest": manifest_path,
        "video_dir": video_dir,
        "imu_dir": imu_dir,
        "flow_dir": flow_dir,
        "transcripts": tr_csv,
        "tokenizer": tok_path,
    }


def test_allowed_prefix_tiers_cumulative():
    assert allowed_prefix_tiers("10%") == {"10%"}
    assert allowed_prefix_tiers("25%") == {"10%", "25%"}
    assert allowed_prefix_tiers("100%") == {"10%", "25%", "50%", "100%"}
    assert allowed_prefix_tiers("all") is None
    with pytest.raises(ValueError):
        allowed_prefix_tiers("75%")

    assert prefix_tier_slug("10%") == "10pct"
    assert prefix_tier_slug("25%") == "25pct"
    assert prefix_tier_slug("50%") == "50pct"
    assert prefix_tier_slug("100%") == "100pct"
    assert prefix_tier_slug("all") == "all"
    assert prefix_tier_slug(None) == "all"
    with pytest.raises(ValueError):
        prefix_tier_slug("75%")


def test_tier_scoped_caches_10pct_and_25pct_do_not_collide(tmp_path: Path):
    import zipfile

    from scripts.build_caches import main as build_caches_main

    staging = tmp_path / "staging"
    video_dir = staging / "videos_compact"
    imu_zip_dir = staging / "imu_zips"
    flow_cache_dir = staging / "caches" / "flow_15hz"
    tr_dir = staging / "transcripts"
    for d in (video_dir, imu_zip_dir, flow_cache_dir, tr_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _write_imu_zip(zip_path: Path, accl_val: float) -> None:
        lines = [
            "PAYLOAD TIME:",
            "  0.000 to 1.000 seconds",
            "SCALED DATA:",
        ] + [f"  ACCL {accl_val:.3f}m/s², -9.800m/s², 0.000m/s², "] * 200
        accl_txt = ("\n".join(lines) + "\n").encode("latin-1")
        gyro_lines = [
            "PAYLOAD TIME:",
            "  0.000 to 1.000 seconds",
            "SCALED DATA:",
        ] + ["  GYRO 0.100rad/s, 0.200rad/s, 0.300rad/s, "] * 200
        gyro_txt = ("\n".join(gyro_lines) + "\n").encode("latin-1")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("ACCL_meta.txt", accl_txt)
            zf.writestr("GYRO_meta.txt", gyro_txt)

    recs = [
        {
            "unique_video_id": "rec10pct00001",
            "imu_file_name": "rec10pct00001.zip",
            "duration_sec": 1.0,
            "prefix_tier": "10%",
            "split": "train",
        },
        {
            "unique_video_id": "rec25pct00002",
            "imu_file_name": "rec25pct00002.zip",
            "duration_sec": 1.0,
            "prefix_tier": "25%",
            "split": "train",
        },
        {
            "unique_video_id": "recVal0000003",
            "imu_file_name": "recVal0000003.zip",
            "duration_sec": 1.0,
            "prefix_tier": "10%",
            "split": "val",
        },
    ]
    _write_imu_zip(imu_zip_dir / "rec10pct00001.zip", 1.0)
    _write_imu_zip(imu_zip_dir / "rec25pct00002.zip", 9.0)
    _write_imu_zip(imu_zip_dir / "recVal0000003.zip", 99.0)

    # Pre-seed shared per-video flow .npy caches so flow stats test needs no video decoder.
    for idx, rec in enumerate(recs):
        uvid = rec["unique_video_id"]
        (video_dir / f"{uvid}.mp4").write_bytes(b"fake")
        flow_val = [1.0, 9.0, 99.0][idx]
        np.save(
            flow_cache_dir / f"{uvid}.npy",
            np.full((15, FLOW_NUM_CHANNELS), flow_val, dtype=np.float16),
        )

    manifest_path = staging / "manifest.json"
    manifest_path.write_text(json.dumps({"recordings": recs}), encoding="utf-8")

    tr_csv = tr_dir / "babyview-transcripts-2025.2.csv"
    with tr_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["unique_video_id", "utterance_start", "utterance_end", "utterance", "speaker", "confidence"],
        )
        w.writeheader()
        for _ in range(5):
            w.writerow(
                {
                    "unique_video_id": "rec10pct00001",
                    "utterance_start": "0.5",
                    "utterance_end": "0.8",
                    "utterance": "red ball bounce",
                    "speaker": "FEM",
                    "confidence": "0.95",
                }
            )
            w.writerow(
                {
                    "unique_video_id": "rec25pct00002",
                    "utterance_start": "0.5",
                    "utterance_end": "0.8",
                    "utterance": "giraffe xylophone tractor",
                    "speaker": "MAL",
                    "confidence": "0.95",
                }
            )
            w.writerow(
                {
                    "unique_video_id": "recVal0000003",
                    "utterance_start": "0.5",
                    "utterance_end": "0.8",
                    "utterance": "secretvalword",
                    "speaker": "FEM",
                    "confidence": "0.95",
                }
            )

    # Build 10% tier sequentially, then 25% tier with spawn worker pool (--workers 2):
    # shared .npy caches stay in caches/imu_200hz & caches/flow_15hz, while train-only
    # stats/tokenizer/buckets stay isolated under caches/tiers/{10pct,25pct}/.
    common_args = [
        "--manifest",
        str(manifest_path),
        "--staging-root",
        str(staging),
        "--vocab-size",
        "300",
    ]
    assert build_caches_main([*common_args, "--workers", "1", "--prefix-tier", "10%"]) == 0
    assert build_caches_main([*common_args, "--workers", "2", "--prefix-tier", "25%"]) == 0

    # Shared per-video .npy caches exist in shared dirs (not duplicated per tier).
    assert (staging / "caches" / "imu_200hz" / "rec10pct00001.npy").is_file()
    assert (staging / "caches" / "imu_200hz" / "rec25pct00002.npy").is_file()
    assert not (staging / "caches" / "imu_200hz" / "imu_stats.json").exists()
    assert not (staging / "caches" / "flow_15hz" / "flow_stats.json").exists()
    assert not (staging / "caches" / "tokenizer").exists()

    p10 = resolve_tier_cache_paths(staging, "10%")
    p25 = resolve_tier_cache_paths(staging, "25%")
    assert p10["tier_dir"] != p25["tier_dir"]
    for key in ("imu_stats_json", "flow_stats_json", "tokenizer_json", "freq_buckets_json"):
        assert p10[key].is_file()
        assert p25[key].is_file()
        assert p10[key] != p25[key]

    imu10 = json.loads(p10["imu_stats_json"].read_text(encoding="utf-8"))
    imu25 = json.loads(p25["imu_stats_json"].read_text(encoding="utf-8"))
    assert imu10["num_files"] == 1
    assert imu25["num_files"] == 2
    assert np.isclose(imu10["mean"][0], 1.0, atol=1e-2)  # Zero leakage from 25% or val!
    assert np.isclose(imu25["mean"][0], 5.0, atol=1e-2)  # Mean of 1.0 and 9.0 (zero val leakage!)

    flow10 = json.loads(p10["flow_stats_json"].read_text(encoding="utf-8"))
    flow25 = json.loads(p25["flow_stats_json"].read_text(encoding="utf-8"))
    assert flow10["num_files"] == 1 and np.isclose(flow10["mean"][0], 1.0, atol=1e-2)
    assert flow25["num_files"] == 2 and np.isclose(flow25["mean"][0], 5.0, atol=1e-2)

    # Missing .npy paths must not inflate num_files in channel stats.
    from nursery.data.flow_cache import compute_flow_channel_stats
    from nursery.data.imu_cache import compute_channel_stats

    imu_with_missing = compute_channel_stats(
        [staging / "caches" / "imu_200hz" / "rec10pct00001.npy", staging / "missing.npy"]
    )
    flow_with_missing = compute_flow_channel_stats(
        [staging / "caches" / "flow_15hz" / "rec10pct00001.npy", staging / "missing.npy"]
    )
    assert imu_with_missing["num_files"] == 1
    assert flow_with_missing["num_files"] == 1

    fb10 = json.loads(p10["freq_buckets_json"].read_text(encoding="utf-8"))
    fb25 = json.loads(p25["freq_buckets_json"].read_text(encoding="utf-8"))
    words10 = set(fb10["frequent_words"] + fb10["medium_words"])
    words25 = set(fb25["frequent_words"] + fb25["medium_words"])
    assert "ball" in words10 and "giraffe" not in words10 and "secretvalword" not in words10
    assert "ball" in words25 and "giraffe" in words25 and "secretvalword" not in words25


def test_non_wrapping_shift_respects_short_video_and_min_gap():
    rng = np.random.default_rng(0)
    # Short 64.6 s video must return None -> triggers yoked cross-video fallback.
    assert compute_non_wrapping_shift_start(
        clip_start_sec=10.0, clip_duration_sec=2.5, video_duration_sec=64.6, min_shift_sec=30.0, rng=rng
    ) is None

    # Long 300 s video must stay inside [0, 297.5] and at least 30 s from clip_start_sec.
    for clip_t0 in (5.0, 150.0, 290.0):
        shifted = compute_non_wrapping_shift_start(
            clip_start_sec=clip_t0, clip_duration_sec=2.5, video_duration_sec=300.0, min_shift_sec=30.0, rng=rng
        )
        assert shifted is not None
        assert 0.0 <= shifted <= 297.5
        assert abs(shifted - clip_t0) >= 30.0 - 1e-6


def test_all_five_control_arms_identical_shapes_and_semantics(tmp_path: Path):
    fx = _build_synthetic_fixture(tmp_path)
    expected_action_shape = None
    expected_frames_shape = None

    for arm in VALID_CONTROL_ARMS:
        cfg = StretchDatasetConfig(
            control_arm=arm,
            clips_per_stretch=4,
            frames_per_clip=4,
            height=64,
            width=36,
            max_utterances=8,
            max_utt_tokens=16,
            seed=7,
        )
        ds = BabyViewStretchDataset(
            manifest_path=fx["manifest"],
            video_dir=fx["video_dir"],
            imu_cache_dir=fx["imu_dir"],
            flow_cache_dir=fx["flow_dir"],
            transcript_csv=fx["transcripts"],
            tokenizer_json=fx["tokenizer"],
            split="train",
            prefix_tier="25%",
            config=cfg,
            video_decoder=_fake_decoder,
        )
        # Train split has recSHORT (1 stretch) + recLONG (5 stretches) = 6 stretches; val excluded.
        assert len(ds) == 6
        sample_short = ds[0]  # recSHORT000001 (64.6 s, has 2 caregiver utts)
        sample_silent = ds[2]  # recLONG0000002 (300 s, transcript-free!)

        if expected_frames_shape is None:
            expected_frames_shape = sample_short["frames"].shape
            expected_action_shape = sample_short["action"].shape
        assert sample_short["frames"].shape == expected_frames_shape == (4, 4, 3, 64, 36)
        assert sample_short["action"].shape == expected_action_shape
        assert sample_short["action"].shape[1] == 9

        # Caregiver filtering (KCHI excluded -> 2 valid utts on short video, 0 on silent video).
        assert int(sample_short["utt_valid"].sum()) == 2
        assert int(sample_silent["utt_valid"].sum()) == 0

        if arm == "video_only":
            assert np.all(sample_short["action"] == 0.0)
        elif arm == "placebo_noise":
            assert np.std(sample_short["action"]) > 0.5
        elif arm == "optical_flow":
            # recSHORT had constant 10.0 in flow cache -> clipped at 10.0.
            assert np.allclose(sample_short["action"], 10.0, atol=1e-2)
        elif arm == "real_imu":
            # Channel 1 for recSHORT is 1.0.
            assert np.allclose(sample_short["action"][:, 1, :], 1.0, atol=1e-2)
        elif arm == "time_shift":
            # Short video (<120 s) must fall back to yoked cross-video (recLONG has ch1 == 2.0!).
            assert np.allclose(sample_short["action"][:, 1, :], 2.0, atol=1e-2)
            # Long video (>=120 s) shifts within itself (ch1 == 2.0).
            assert np.allclose(sample_silent["action"][:, 1, :], 2.0, atol=1e-2)


def test_build_caches_fails_nonzero_with_sanitized_errors_when_all_tasks_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    from scripts.build_caches import _sanitize_error_summary
    from scripts.build_caches import main as build_caches_main

    sanitized = _sanitize_error_summary(
        ValueError("Bad stream in /private/staging/recSECRET999.mp4 for recSECRET999")
    )
    assert "/private/staging" not in sanitized
    assert "recSECRET999" not in sanitized
    assert "<path>" in sanitized and "<id>" in sanitized

    staging = tmp_path / "staging"
    imu_zip_dir = staging / "imu_zips"
    imu_zip_dir.mkdir(parents=True)
    (imu_zip_dir / "recSECRET123456.zip").write_bytes(b"not-a-valid-zip")

    manifest_path = staging / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "recordings": [
                    {
                        "unique_video_id": "recSECRET123456",
                        "imu_file_name": "recSECRET123456.zip",
                        "duration_sec": 1.0,
                        "prefix_tier": "10%",
                        "split": "train",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    rc = build_caches_main(
        [
            "--manifest",
            str(manifest_path),
            "--staging-root",
            str(staging),
            "--prefix-tier",
            "10%",
            "--workers",
            "1",
            "--build-imu",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "recSECRET123456" not in captured.out
    assert str(staging) not in captured.out
    summary = json.loads(captured.out)
    assert summary["imu_cache"]["error"] == 1
    assert summary["imu_cache"]["built"] == 0
    assert summary["imu_cache"]["reused"] == 0
    assert summary["errors_sample"]
    assert "recSECRET123456" not in summary["errors_sample"][0]
    assert str(staging) not in summary["errors_sample"][0]


def test_stretch_dataset_set_epoch_propagates_to_spawned_persistent_workers(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    fx = _build_synthetic_fixture(tmp_path)
    cfg = StretchDatasetConfig(
        control_arm="placebo_noise",
        clips_per_stretch=2,
        frames_per_clip=3,
        height=32,
        width=32,
        max_utterances=4,
        max_utt_tokens=8,
        seed=13,
    )
    ds = BabyViewStretchDataset(
        manifest_path=fx["manifest"],
        video_dir=fx["video_dir"],
        imu_cache_dir=fx["imu_dir"],
        flow_cache_dir=fx["flow_dir"],
        transcript_csv=fx["transcripts"],
        tokenizer_json=fx["tokenizer"],
        split="train",
        prefix_tier="25%",
        config=cfg,
        video_decoder=_fake_decoder,
    )

    loader = DataLoader(
        ds,
        batch_size=len(ds),
        shuffle=False,
        num_workers=1,
        persistent_workers=True,
        multiprocessing_context="spawn",
    )
    try:
        ds.set_epoch(0)
        batch_e0 = next(iter(loader))
        ds.set_epoch(1)
        batch_e1 = next(iter(loader))
    finally:
        if getattr(loader, "_iterator", None) is not None:
            loader._iterator._shutdown_workers()

    assert not torch.allclose(batch_e0["action"], batch_e1["action"])
    assert not torch.allclose(batch_e0["frames"], batch_e1["frames"])


def test_window_jitter_invariance_common_cache_eligibility_and_audio_arms(tmp_path: Path):
    from nursery.data.audio_cache import AUDIO_NUM_CHANNELS
    from nursery.data.stretch_dataset import VALID_AUDIO_ARMS

    fx = _build_synthetic_fixture(tmp_path)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()

    # Add corresponding 50 Hz 64-channel audio caches for the existing fixture recordings.
    recs = json.loads(fx["manifest"].read_text(encoding="utf-8"))["recordings"]
    for idx, rec in enumerate(recs):
        dur = float(rec["duration_sec"])
        t_aud = round(dur * 50.0)
        aud_arr = np.full((t_aud, AUDIO_NUM_CHANNELS), float(idx + 1), dtype=np.float16)
        aud_arr[:, 0] = np.linspace(-5.0, 5.0, t_aud, dtype=np.float32).astype(np.float16)
        np.save(audio_dir / f"{rec['unique_video_id']}.npy", aud_arr)

    # Add two partial train recordings (one missing flow.npy, one missing imu.npy):
    # uniform cache eligibility MUST exclude both across ALL 5 control arms!
    for partial_id, has_imu, has_flow in (
        ("recMISSFLOW004", True, False),
        ("recMISSIMU0005", False, True),
    ):
        (fx["video_dir"] / f"{partial_id}.mp4").write_bytes(b"fake")
        if has_imu:
            np.save(fx["imu_dir"] / f"{partial_id}.npy", np.ones((24000, IMU_NUM_CHANNELS), dtype=np.float16))
        if has_flow:
            np.save(fx["flow_dir"] / f"{partial_id}.npy", np.ones((1800, FLOW_NUM_CHANNELS), dtype=np.float16))
        np.save(audio_dir / f"{partial_id}.npy", np.ones((6000, AUDIO_NUM_CHANNELS), dtype=np.float16))
        recs.append(
            {"unique_video_id": partial_id, "duration_sec": 120.0, "prefix_tier": "10%", "split": "train"}
        )
    fx["manifest"].write_text(json.dumps({"recordings": recs}), encoding="utf-8")

    ref_rec_ids: list[str] | None = None
    ref_samples: list[dict[str, np.ndarray]] | None = None

    for arm in VALID_CONTROL_ARMS:
        for aud_arm in VALID_AUDIO_ARMS:
            cfg = StretchDatasetConfig(
                control_arm=arm,
                audio_arm=aud_arm,
                clips_per_stretch=4,
                frames_per_clip=4,
                height=32,
                width=32,
                max_utterances=8,
                max_utt_tokens=16,
                seed=99,
            )
            ds = BabyViewStretchDataset(
                manifest_path=fx["manifest"],
                video_dir=fx["video_dir"],
                imu_cache_dir=fx["imu_dir"],
                flow_cache_dir=fx["flow_dir"],
                audio_cache_dir=audio_dir,
                transcript_csv=fx["transcripts"],
                tokenizer_json=fx["tokenizer"],
                split="train",
                prefix_tier="25%",
                config=cfg,
                video_decoder=_fake_decoder,
            )
            ds.set_epoch(3)
            rec_ids = [r["unique_video_id"] for r in ds.recordings]
            assert "recMISSFLOW004" not in rec_ids
            assert "recMISSIMU0005" not in rec_ids
            if ref_rec_ids is None:
                ref_rec_ids = rec_ids
                ref_samples = [ds[i] for i in range(len(ds))]
            else:
                assert rec_ids == ref_rec_ids
                assert ref_samples is not None
                for i in range(len(ds)):
                    cur = ds[i]
                    # Exact bit-identical video frames and caregiver utterances across every arm!
                    assert np.array_equal(cur["frames"], ref_samples[i]["frames"])
                    assert np.array_equal(cur["utt_tokens"], ref_samples[i]["utt_tokens"])
                    assert np.array_equal(cur["utt_onset_sec"], ref_samples[i]["utt_onset_sec"])
                    assert np.array_equal(cur["utt_valid"], ref_samples[i]["utt_valid"])

            sample0 = ds[0]  # recSHORT000001 (64.6 s < 120 s)
            if aud_arm == "none":
                assert "audio" not in sample0
            elif aud_arm == "placebo_noise":
                assert sample0["audio"].shape[1] == AUDIO_NUM_CHANNELS
                assert float(np.std(sample0["audio"])) > 0.5
            elif aud_arm == "real_audio":
                assert np.allclose(sample0["audio"][:, 1, :], 1.0, atol=1e-2)
            elif aud_arm == "time_shift":
                # Short video (<120 s) falls back to yoked recLONG0000002 (ch 1 == 2.0)
                assert np.allclose(sample0["audio"][:, 1, :], 2.0, atol=1e-2)
                sample_long = ds[2]  # recLONG0000002 (300 s >= 120 s)
                real_cfg = StretchDatasetConfig(
                    control_arm=arm,
                    audio_arm="real_audio",
                    clips_per_stretch=4,
                    frames_per_clip=4,
                    height=32,
                    width=32,
                    seed=99,
                )
                ds_real = BabyViewStretchDataset(
                    manifest_path=fx["manifest"],
                    video_dir=fx["video_dir"],
                    imu_cache_dir=fx["imu_dir"],
                    flow_cache_dir=fx["flow_dir"],
                    audio_cache_dir=audio_dir,
                    split="train",
                    prefix_tier="25%",
                    config=real_cfg,
                    video_decoder=_fake_decoder,
                )
                ds_real.set_epoch(3)
                assert not np.allclose(sample_long["audio"][:, 0, :], ds_real[2]["audio"][:, 0, :])

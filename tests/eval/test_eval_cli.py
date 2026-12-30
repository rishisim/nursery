"""End-to-end tests for scripts/eval_vision.py, runner orchestration, parity, and DMSP hygiene."""

from __future__ import annotations

import csv
import importlib.util
import json
import stat
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nursery.eval import runner as eval_runner
from nursery.eval.config import load_eval_config
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)
from nursery.training.trainer import Trainer


def _load_eval_cli_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_vision.py"
    spec = importlib.util.spec_from_file_location("eval_vision_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_exp_config(*, control_arm: str = "real_imu", height: int = 48, width: int = 64) -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(
            control_arm=control_arm,  # type: ignore[arg-type]
            clips_per_stretch=2,
            frames_per_clip=4,
            height=height,
            width=width,
        ),
        model=ModelConfig(
            vision_dim=32,
            vision_depth=1,
            vision_heads=4,
            patch_size=16,
            proj_dim=32,
            align_dim=16,
            action_conv_dim=16,
            action_tokens=4,
            pred_dim=32,
            pred_depth=1,
            pred_heads=4,
        ),
        loss=LossConfig(sigreg_num_slices=16, sigreg_chunk_slots=8),
        optim=OptimConfig(precision="fp32"),
        train=TrainConfig(seed=0, target_stretches_per_step=2, micro_stretches_per_gpu=2),
    )


def _make_synthetic_external_benchmarks(root: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(0)
    tap_dir = root / "tapvid"
    tap_dir.mkdir()
    np.savez(
        tap_dir / "seq0.npz",
        video=rng.integers(0, 256, size=(5, 48, 64, 3), dtype=np.uint8),
        points=rng.uniform(0.1, 0.9, size=(3, 5, 2)).astype(np.float32),
        occluded=np.zeros((3, 5), dtype=bool),
    )

    depth_dir = root / "depth"
    depth_dir.mkdir()
    dense_recs, rel_recs = [], []
    for idx in range(6):
        split = "train" if idx < 4 else "test"
        rgb = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        depth = rng.uniform(0.5, 5.0, size=(48, 64)).astype(np.float32)
        Image.fromarray(rgb).save(depth_dir / f"rgb_{idx}.png")
        np.save(depth_dir / f"depth_{idx}.npy", depth)
        dense_recs.append({"rgb": f"rgb_{idx}.png", "depth": f"depth_{idx}.npy", "split": split})
        rel_recs.append(
            {
                "rgb": f"rgb_{idx}.png",
                "split": split,
                "pairs": [[0.2, 0.3, 0.7, 0.6, 0], [0.8, 0.2, 0.3, 0.8, 1]],
            }
        )
    dense_manifest = depth_dir / "dense.jsonl"
    dense_manifest.write_text("\n".join(json.dumps(r) for r in dense_recs) + "\n", encoding="utf-8")
    rel_manifest = depth_dir / "rel.jsonl"
    rel_manifest.write_text("\n".join(json.dumps(r) for r in rel_recs) + "\n", encoding="utf-8")
    return tap_dir, dense_manifest, rel_manifest


def test_eval_vision_cli_yaml_random_baseline_and_permissions(tmp_path: Path) -> None:
    trainer = Trainer(_tiny_exp_config(control_arm="real_imu"), device=torch.device("cpu"))
    run_dir = tmp_path / "arm_real_imu"
    trainer.step = 2
    trainer.save_checkpoint(run_dir)
    trainer.step = 4
    trainer.save_checkpoint(run_dir)

    tap_dir, dense_manifest, rel_manifest = _make_synthetic_external_benchmarks(tmp_path)
    eval_yaml = tmp_path / "eval_tiny.yaml"
    eval_yaml.write_text(
        "runtime:\n"
        "  precision: fp32\n"
        "  device: cpu\n"
        "point_tracking:\n"
        "  height: 48\n"
        "  width: 64\n"
        "  encoding_mode: both\n"
        "  clip_len: 3\n"
        "  query_mode: first\n"
        "  bootstrap_resamples: 50\n"
        "depth:\n"
        "  height: 48\n"
        "  width: 64\n"
        "  bootstrap_resamples: 50\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    cli = _load_eval_cli_module()
    rc = cli.main(
        [
            "--config",
            str(eval_yaml),
            "--checkpoint",
            str(run_dir),
            "--checkpoint",
            str(run_dir),
            "--all-checkpoints",
            "--include-random-baseline",
            "--tapvid-path",
            str(tap_dir),
            "--dense-depth-manifest",
            str(dense_manifest),
            "--rel-depth-manifest",
            str(rel_manifest),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    # All 4 outputs exist with strict DMSP 0o600 permissions.
    for fname in ("resolved_eval_config.json", "results.json", "results.jsonl", "results.csv"):
        fpath = out_dir / fname
        assert fpath.is_file()
        assert stat.S_IMODE(fpath.stat().st_mode) == 0o600

    resolved_meta = json.loads((out_dir / "resolved_eval_config.json").read_text(encoding="utf-8"))
    assert resolved_meta["torch_version"] == torch.__version__
    assert resolved_meta["device"] == "cpu"
    assert isinstance(resolved_meta["git_sha"], str) and len(resolved_meta["git_sha"]) > 0
    assert resolved_meta["n_targets"] == 3  # 2 milestones + 1 Step-0 random baseline

    rows = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))["results"]
    # (2 deduplicated milestones + 1 random baseline) x (2 tracking modes + 1 dense + 1 rel) = 12 rows.
    assert len(rows) == 12
    assert {r["step"] for r in rows} == {0, 2, 4}
    assert {r["benchmark"] for r in rows} == {"point_tracking", "dense_depth", "relative_depth"}
    rand_rows = [r for r in rows if r["run"] == "random_init"]
    assert len(rand_rows) == 4
    assert all(r["frame_views_seen"] == 0 and r["control_arm"] == "random_init" for r in rand_rows)
    mf_rows = [r for r in rows if r["benchmark"] == "point_tracking" and r["encoding_mode"] == "multi_frame"]
    assert all(r["clip_len"] == 3 for r in mf_rows)

    jsonl_rows = [json.loads(line) for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(jsonl_rows) == 12
    with (out_dir / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 12

    assert eval_runner.run_label(Path("step_0020000")) != ""
    assert eval_runner.run_label(Path("checkpoints/step_0020000")) != ""


def test_cross_arm_babyview_val_parity_and_unplugged_isolation(tmp_path: Path, monkeypatch) -> None:
    run_imu = tmp_path / "arm_real_imu"
    t_imu = Trainer(_tiny_exp_config(control_arm="real_imu", height=48, width=32), device=torch.device("cpu"))
    t_imu.step = 6
    t_imu.save_checkpoint(run_imu)

    run_vid = tmp_path / "arm_video_only"
    t_vid = Trainer(_tiny_exp_config(control_arm="video_only", height=48, width=32), device=torch.device("cpu"))
    t_vid.step = 6
    t_vid.save_checkpoint(run_vid)

    # Staging root with 2 val recordings: recVAL0000001 has video+IMU, recVAL0000002 has video ONLY.
    # Cross-arm parity must restrict BOTH arms to the exact intersection {recVAL0000001}.
    staging = tmp_path / "staging"
    (staging / "manifests").mkdir(parents=True)
    (staging / "videos_compact").mkdir(parents=True)
    (staging / "caches" / "imu_200hz").mkdir(parents=True)
    (staging / "videos_compact" / "recVAL0000001.mp4").write_bytes(b"stub1")
    (staging / "videos_compact" / "recVAL0000002.mp4").write_bytes(b"stub2")
    np.save(staging / "caches" / "imu_200hz" / "recVAL0000001.npy", np.zeros((24000, 9), dtype=np.float32))
    (staging / "manifests" / "babyview_nested_prefix_manifest.private.json").write_text(
        json.dumps(
            {
                "recordings": [
                    {"unique_video_id": "recVAL0000001", "duration_sec": 120.0, "split": "val", "prefix_tier": "25%"},
                    {"unique_video_id": "recVAL0000002", "duration_sec": 120.0, "split": "val", "prefix_tier": "25%"},
                ]
            }
        ),
        encoding="utf-8",
    )

    tap_dir, dense_manifest, _ = _make_synthetic_external_benchmarks(tmp_path)

    def _fake_decode(video_path: Path, timestamps_sec: np.ndarray, *, height: int = 256, width: int = 144) -> np.ndarray:
        rng = np.random.default_rng(123)
        return rng.uniform(-1.0, 1.0, size=(len(timestamps_sec), 3, height, width)).astype(np.float32)

    monkeypatch.setattr("nursery.data.stretch_dataset.decode_video_timestamps", _fake_decode)

    # Spy on learner presence AND verify via weakref that Phase A learner is freed DURING _clear_memory (before Phase B).
    observed_learners: dict[str, list[bool]] = {"babyview": [], "tracking": [], "dense": []}
    learner_refs: list[weakref.ref[torch.nn.Module]] = []
    learner_alive_after_clear: list[bool] = []
    learner_alive_at_phase_b: list[bool] = []
    orig_bv = eval_runner.evaluate_babyview_validation
    orig_pt = eval_runner.evaluate_point_tracking
    orig_dd = eval_runner.evaluate_dense_depth_probe
    orig_clear = eval_runner._clear_memory

    def _spy_bv(loaded, *args, **kwargs):
        observed_learners["babyview"].append(loaded.learner is not None)
        assert loaded.learner is not None
        learner_refs.append(weakref.ref(loaded.learner))
        return orig_bv(loaded, *args, **kwargs)

    def _spy_clear(dev_type: str) -> None:
        orig_clear(dev_type)
        if learner_refs:
            learner_alive_after_clear.append(any(ref() is not None for ref in learner_refs))

    def _spy_pt(loaded, *args, **kwargs):
        observed_learners["tracking"].append(loaded.learner is not None)
        learner_alive_at_phase_b.append(any(ref() is not None for ref in learner_refs))
        return orig_pt(loaded, *args, **kwargs)

    def _spy_dd(loaded, *args, **kwargs):
        observed_learners["dense"].append(loaded.learner is not None)
        return orig_dd(loaded, *args, **kwargs)

    monkeypatch.setattr(eval_runner, "evaluate_babyview_validation", _spy_bv)
    monkeypatch.setattr(eval_runner, "_clear_memory", _spy_clear)
    monkeypatch.setattr(eval_runner, "evaluate_point_tracking", _spy_pt)
    monkeypatch.setattr(eval_runner, "evaluate_dense_depth_probe", _spy_dd)

    out_dir = tmp_path / "parity_out"
    cfg = load_eval_config(
        overrides={
            "runtime": {"precision": "fp32", "device": "cpu", "out_dir": str(out_dir)},
            "babyview": {"staging_root": str(staging), "batch_size": 2, "max_batches": 1, "num_workers": 0},
            "point_tracking": {"dataset_path": str(tap_dir), "height": 48, "width": 64, "bootstrap_resamples": 20},
            "depth": {"dense_manifest": str(dense_manifest), "height": 48, "width": 64, "bootstrap_resamples": 20},
        }
    )
    rows = eval_runner.run_vision_evaluation(cfg, [run_imu, run_vid])

    # Strict unplugged isolation proven: BabyView used full learner; tracking & depth used vision_only (learner=None),
    # and the Phase A learner was already dead during _clear_memory (so CUDA empty_cache reclaims its VRAM) & Phase B.
    assert observed_learners["babyview"] == [True, True]
    assert observed_learners["tracking"] == [False, False]
    assert observed_learners["dense"] == [False, False]
    assert learner_alive_after_clear and all(alive is False for alive in learner_alive_after_clear)
    assert learner_alive_at_phase_b == [False, False]
    assert list(out_dir.glob("*.partial")) == []

    bv_rows = [r for r in rows if r["benchmark"] == "babyview_validation"]
    assert len(bv_rows) == 2
    assert {r["control_arm"] for r in bv_rows} == {"real_imu", "video_only"}
    assert [r["val_n_recordings"] for r in bv_rows] == [1, 1]
    assert bv_rows[0]["val_recordings_sha256"] == bv_rows[1]["val_recordings_sha256"]
    assert bv_rows[0]["val_batch_size"] == 2

    # Zero raw BabyView recording IDs in any saved output artifact (DMSP #15815).
    for fname in ("resolved_eval_config.json", "results.json", "results.jsonl", "results.csv"):
        text = (out_dir / fname).read_text(encoding="utf-8")
        assert "recVAL0000001" not in text
        assert "recVAL0000002" not in text


def test_eval_cli_sanitizes_private_paths_on_error(tmp_path: Path, capsys) -> None:
    cli = _load_eval_cli_module()
    rc = cli.main(
        [
            "--checkpoint",
            str(tmp_path / "missing_private_recXYZ99999"),
            "--tapvid-path",
            str(tmp_path / "missing.pkl"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    payload = json.loads(err.strip())
    assert payload["event"] == "eval_error"
    assert str(tmp_path) not in payload["error"]
    assert "recXYZ99999" not in payload["error"]


def test_babyview_missing_video_dir_raises_clean_value_error(tmp_path: Path) -> None:
    run_dir = tmp_path / "arm_empty_paths"
    trainer = Trainer(_tiny_exp_config(control_arm="video_only", height=48, width=32), device=torch.device("cpu"))
    trainer.save_checkpoint(run_dir)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"recordings": []}', encoding="utf-8")

    cfg = load_eval_config(
        overrides={
            "runtime": {"precision": "fp32", "device": "cpu", "out_dir": str(tmp_path / "out")},
            "babyview": {"manifest_path": str(manifest), "num_workers": 0},
        }
    )
    with pytest.raises(ValueError, match="video_dir"):
        eval_runner.run_vision_evaluation(cfg, [run_dir], write_outputs=False)


def test_eval_vision_cli_stereo_spelke_physics_and_phase_a_cleanup(tmp_path: Path, monkeypatch) -> None:
    h5py = pytest.importorskip("h5py")

    run_dir = tmp_path / "arm_full_suite"
    trainer = Trainer(_tiny_exp_config(control_arm="real_imu", height=64, width=64), device=torch.device("cpu"))
    trainer.step = 4
    trainer.save_checkpoint(run_dir)

    rng = np.random.default_rng(5)
    # 1. Tiny stereo_depth dir
    st_dir = tmp_path / "stereo"
    (st_dir / "frames").mkdir(parents=True)
    Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)).save(st_dir / "frames" / "q.png")
    Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)).save(st_dir / "frames" / "t.png")
    (st_dir / "dataset.json").write_text(
        json.dumps(
            [
                {
                    "uid": "000,000,kitti_1000_01_point0",
                    "dataset_name": "kitti_1000",
                    "query_frame_file": "q.png",
                    "target_frame_file": "t.png",
                    "query_x_raster": 0.25,
                    "query_y_raster": 0.25,
                    "depth": 5.0,
                },
                {
                    "uid": "000,000,kitti_1000_01_point1",
                    "dataset_name": "kitti_1000",
                    "query_frame_file": "q.png",
                    "target_frame_file": "t.png",
                    "query_x_raster": 0.75,
                    "query_y_raster": 0.75,
                    "depth": 15.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    # 2. Tiny SpelkeBench H5
    h5_path = tmp_path / "spelke.h5"
    with h5py.File(h5_path, "w") as hf:
        g = hf.create_group("spelke01")
        g.create_dataset("rgb", data=rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8))
        seg = np.zeros((1, 64, 64), dtype=np.uint8)
        seg[0, 16:48, 16:48] = 1
        g.create_dataset("segment", data=seg)

    # 3. Tiny Intuitive Physics dir
    phys_dir = tmp_path / "phys"
    kf = phys_dir / "keyframes" / "1.cohesion" / "v0"
    sm = phys_dir / "segment_masks" / "1.cohesion" / "v0"
    kf.mkdir(parents=True)
    sm.mkdir(parents=True)
    Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)).save(kf / "frame_02.png")
    Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)).save(kf / "frame_03.png")
    m = np.zeros((64, 64), dtype=np.uint8)
    m[16:48, 16:48] = 1
    np.save(sm / "frame2_primary_mask.npy", m)
    np.save(sm / "frame3_primary_mask.npy", m)
    np.save(sm / "frame2_overall_mask.npy", m)
    np.save(sm / "frame3_overall_mask.npy", m)
    (phys_dir / "annotations.csv").write_text(
        "category,video_id,factual_x,factual_y\n1.cohesion,v0,256,256\n",
        encoding="utf-8",
    )

    # Verify Phase A (physics) frees full learner BEFORE Phase B (stereo + spelke).
    phys_learner_refs: list[weakref.ref[torch.nn.Module]] = []
    alive_in_phase_b: list[bool] = []
    orig_phys = eval_runner.evaluate_intuitive_physics
    orig_stereo = eval_runner.evaluate_stereo_depth

    def _spy_phys(loaded, *args, **kwargs):
        assert loaded.learner is not None
        phys_learner_refs.append(weakref.ref(loaded.learner))
        return orig_phys(loaded, *args, **kwargs)

    def _spy_stereo(loaded, *args, **kwargs):
        assert loaded.learner is None
        alive_in_phase_b.append(any(r() is not None for r in phys_learner_refs))
        return orig_stereo(loaded, *args, **kwargs)

    monkeypatch.setattr(eval_runner, "evaluate_intuitive_physics", _spy_phys)
    monkeypatch.setattr(eval_runner, "evaluate_stereo_depth", _spy_stereo)

    eval_yaml = tmp_path / "vision_sub.yaml"
    eval_yaml.write_text(
        "runtime:\n  precision: fp32\n  device: cpu\n"
        "depth:\n  stereo_height: 64\n  stereo_width: 64\n  bootstrap_resamples: 20\n"
        "segmentation:\n  feat_res: 64\n  out_res: 64\n  bootstrap_resamples: 20\n"
        "physics:\n  height: 64\n  width: 64\n  seeds: [0]\n  bootstrap_resamples: 20\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_full"
    cli = _load_eval_cli_module()
    rc = cli.main(
        [
            "--config",
            str(eval_yaml),
            "--checkpoint",
            str(run_dir),
            "--include-random-baseline",
            "--stereo-depth-path",
            str(st_dir),
            "--spelke-path",
            str(h5_path),
            "--physics-dir",
            str(phys_dir),
            "--no-physics-pad-to-clip-len",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert alive_in_phase_b == [False, False]
    rows = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))["results"]
    # Checkpoint runs physics + stereo + spelke (3); random_init runs stereo + spelke (2) -> 5 rows.
    assert len(rows) == 5
    assert {r["benchmark"] for r in rows} == {"intuitive_physics", "stereo_depth", "spelke_segmentation"}
    phys_row = next(r for r in rows if r["benchmark"] == "intuitive_physics")
    assert phys_row["clip_len"] == 2

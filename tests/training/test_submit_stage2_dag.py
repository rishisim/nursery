"""Tests for declarative Slurm DAG construction and collision/starvation invariants."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_dag_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "juno" / "submit_stage2_dag.py"
    spec = importlib.util.spec_from_file_location("submit_stage2_dag", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["submit_stage2_dag"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stage2_dag_no_collisions_valid_configs_and_anti_starvation(capsys) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    mod = _load_dag_module()

    specs = mod.build_stage2_dag_specs(
        runs_base="/work/u/nursery_runs",
        staging_root="/scratch/juno/u/stage0_regime_a",
        bench_root="/scratch/juno/u/eval_benchmarks",
        seed=0,
        ngpu=1,
    )
    by_key = {s.key: s for s in specs}
    assert len(by_key) == len(specs)

    out_dirs = [s.export_vars["OUT_DIR"] for s in specs if "OUT_DIR" in s.export_vars]
    assert len(out_dirs) == len(set(out_dirs))

    train_specs = [s for s in specs if s.key.startswith("train_")]
    assert len(train_specs) == 16  # 5 core 10% + 2 ablations 10% + 4 audio 10% + 5 core 25%
    assert len(specs) == 49  # Well below Juno's 100-job queue limit
    assert "eval_vis_real_imu_25pct" in by_key and "eval_vis_video_only_25pct" in by_key
    for sk in ("eval_stitch_10pct", "eval_stitch_25pct"):
        assert sk in by_key
        assert by_key[sk].nice == 0
        assert by_key[sk].export_vars["ALL_CHECKPOINTS"] == "1"
        assert "MACHINE_DEVBENCH_DIR" in by_key[sk].export_vars
        assert "BENCH_ROOT" not in by_key[sk].export_vars

    for s in specs:
        assert (repo_root / s.script_rel).is_file(), f"Missing sbatch script: {s.script_rel}"
        for k, v in s.export_vars.items():
            assert "," not in k and "," not in v, f"Comma in sbatch --export var {k}={v!r}"
        if "CONFIG" in s.export_vars:
            assert (repo_root / s.export_vars["CONFIG"]).is_file(), f"Missing config: {s.export_vars['CONFIG']}"
        for dep in s.depends_on:
            assert dep in by_key

        if s.key.startswith(("eval_lang_", "eval_vis_")):
            assert s.nice == 0
            parent = by_key[s.depends_on[0]]
            assert s.export_vars["CHECKPOINT"] == parent.export_vars["OUT_DIR"]
            assert s.export_vars["BABYVIEW_PREFIX_TIER"] == parent.export_vars["PREFIX_TIER"]
        elif s.key.startswith("cache_"):
            assert s.nice == 0
        elif s.key.startswith("train_"):
            assert s.nice >= 100
            assert s.export_vars["NGPU"] == "1"

    # Dry-run CLI check adopting the 4 active jobs and excluding them from cancel list.
    rc = mod.main(
        [
            "--repo-dir",
            str(repo_root),
            "--runs-base",
            "/work/u/nursery_runs",
            "--staging-root",
            "/scratch/juno/u/stage0_regime_a",
            "--bench-root",
            "/scratch/juno/u/eval_benchmarks",
            "--adopt",
            "train_real_imu_10pct=611443",
            "--adopt",
            "train_video_only_10pct=611446",
            "--adopt",
            "train_optical_flow_10pct=611449",
            "--adopt",
            "dl_50pct=611482",
            "--cancel-pending",
            "611443-611485",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    for running_id in ("611443", "611446", "611449", "611482"):
        assert running_id not in payload["cancelled_pending_jobs"]
    stitch_job = next(j for j in payload["jobs"] if j["key"] == "eval_stitch_10pct")
    assert "--dependency=afterok:611443:611446" in stitch_job["cmd"]

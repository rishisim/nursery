#!/usr/bin/env python3
"""Declarative, collision-checked Slurm DAG launcher for Regime A Stage 2 & 50%/100% staging.

Submits every job via ``sbatch --parsable -J <short_name> --nice=<tier> --export=ALL,K=V,...``
so that:
1. Every queued job's exact parameters (``CONFIG``, ``CONTROL``, ``PREFIX_TIER``,
   ``AUDIO_ARM``, ``OUT_DIR``, ``CHECKPOINT``, ``BABYVIEW_PREFIX_TIER``, ``NGPU``,
   and ``afterok`` dependencies) are 100% inspectable in ``scontrol show job`` /
   ``sacct -o SubmitLine`` and persisted to an owner-private ``0o600`` DAG manifest.
2. Unlocked ``afterok`` evaluation and cache-build jobs use ``--nice=0`` while
   pending training waves use tiered ``--nice=100..200``, preventing 19-hour
   training jobs from starving fast evaluations or ``50%/100%`` cache builds under
   Juno's 4-job ``QOSMaxJobsPerUserLimit``.
3. Active ``RUNNING`` jobs can be adopted in-place (never cancelled), while opaque
   zero-runtime ``PENDING`` jobs are verified ``PD`` before ``scancel``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SlurmJobSpec:
    """Single declarative Slurm job node in the Stage 2 + staging DAG."""

    key: str
    job_name: str
    script_rel: str
    nice: int
    export_vars: dict[str, str]
    depends_on: tuple[str, ...] = ()


def build_stage2_dag_specs(
    *,
    runs_base: str,
    staging_root: str,
    bench_root: str,
    seed: int = 0,
    ngpu: int = 1,
) -> list[SlurmJobSpec]:
    """Construct the complete collision-checked Stage 2 (`10%`, `25%`, ablations, audio) + `50%/100%` DAG."""
    s2_10 = f"{runs_base}/regime_a_stage2_10pct"
    s2_25 = f"{runs_base}/regime_a_stage2_25pct"
    specs: list[SlurmJobSpec] = []
    seen_out_dirs: set[str] = set()
    seen_keys: set[str] = set()

    def _add(spec: SlurmJobSpec) -> None:
        if spec.key in seen_keys:
            raise ValueError(f"Duplicate DAG job key: {spec.key}")
        seen_keys.add(spec.key)
        od = spec.export_vars.get("OUT_DIR")
        if od:
            if od in seen_out_dirs:
                raise ValueError(f"Collision detected on OUT_DIR={od!r} (job key={spec.key})")
            seen_out_dirs.add(od)
        specs.append(spec)

    def _add_train_and_evals(
        *,
        slug: str,
        short: str,
        config: str,
        control: str,
        prefix_tier: str,
        study_root: str,
        run_dir_name: str,
        nice: int,
        audio_arm: str = "none",
        with_vision_eval: bool = True,
        train_deps: tuple[str, ...] = (),
    ) -> str:
        tier_slug = prefix_tier.replace("%", "pct")
        run_out = f"{study_root}/{run_dir_name}"
        train_key = f"train_{slug}"
        _add(
            SlurmJobSpec(
                key=train_key,
                job_name=f"s2-{short}",
                script_rel="scripts/juno/train_regime_a.sbatch",
                nice=nice,
                export_vars={
                    "CONFIG": config,
                    "CONTROL": control,
                    "AUDIO_ARM": audio_arm,
                    "PREFIX_TIER": prefix_tier,
                    "SEED": str(seed),
                    "NGPU": str(ngpu),
                    "STUDY_ROOT": study_root,
                    "OUT_DIR": run_out,
                },
                depends_on=train_deps,
            )
        )
        eval_lang_tag = f"stage2_{tier_slug}_lang_{slug}"
        _add(
            SlurmJobSpec(
                key=f"eval_lang_{slug}",
                job_name=f"evl-{short}",
                script_rel="scripts/juno/eval_language.sbatch",
                nice=0,
                export_vars={
                    "CONFIG": "configs/eval/language.yaml",
                    "CHECKPOINT": run_out,
                    "ALL_CHECKPOINTS": "1",
                    "BABYVIEW_VAL": "1",
                    "BABYVIEW_PREFIX_TIER": prefix_tier,
                    "BENCH_ROOT": bench_root,
                    "EVAL_TAG": eval_lang_tag,
                    "OUT_DIR": f"{runs_base}/eval/{eval_lang_tag}",
                    "SEED": str(seed),
                },
                depends_on=(train_key,),
            )
        )
        if with_vision_eval:
            eval_vis_tag = f"stage2_{tier_slug}_vis_{slug}"
            _add(
                SlurmJobSpec(
                    key=f"eval_vis_{slug}",
                    job_name=f"evv-{short}",
                    script_rel="scripts/juno/eval_vision.sbatch",
                    nice=0,
                    export_vars={
                        "CONFIG": "configs/eval/vision.yaml",
                        "CHECKPOINT": run_out,
                        "ALL_CHECKPOINTS": "1",
                        "BABYVIEW_VAL": "1",
                        "BABYVIEW_PREFIX_TIER": prefix_tier,
                        "BENCH_ROOT": bench_root,
                        "PHYSICS_PAD_TO_CLIP_LEN": "0",
                        "EVAL_TAG": eval_vis_tag,
                        "OUT_DIR": f"{runs_base}/eval/{eval_vis_tag}",
                        "SEED": str(seed),
                    },
                    depends_on=(train_key,),
                )
            )
        return train_key

    # 1. Wave 1A: 10% Core 5-Arm Stage 2 Control Matrix (NGPU=1 symmetry across all arms).
    core_10_arms = (
        ("real_imu", "imu-10p", 100),
        ("video_only", "vid-10p", 100),
        ("optical_flow", "flw-10p", 100),
        ("placebo_noise", "plc-10p", 100),
        ("time_shift", "shf-10p", 105),
    )
    for arm, short, nice in core_10_arms:
        _add_train_and_evals(
            slug=f"{arm}_10pct",
            short=short,
            config="configs/stage2_joint.yaml",
            control=arm,
            prefix_tier="10%",
            study_root=s2_10,
            run_dir_name=f"stage2_joint_{arm}_10pct_s{seed}",
            nice=nice,
            with_vision_eval=True,
        )

    # Rung 4 (Q5) Full-Trajectory (2k -> 20k) Bidirectional + Random-Init Model Stitching (real_imu <-> video_only).
    imu_10_dir = f"{s2_10}/stage2_joint_real_imu_10pct_s{seed}"
    vid_10_dir = f"{s2_10}/stage2_joint_video_only_10pct_s{seed}"
    stitch_tag = f"stage2_10pct_rung4_stitching_s{seed}"
    _add(
        SlurmJobSpec(
            key="eval_stitch_10pct",
            job_name="evl-stitch10",
            script_rel="scripts/juno/eval_language.sbatch",
            nice=0,
            export_vars={
                "CONFIG": "configs/eval/language.yaml",
                "CHECKPOINTS": f"{vid_10_dir}:{imu_10_dir}",
                "STITCH_SOURCE_CHECKPOINTS": f"{imu_10_dir}:{vid_10_dir}",
                "STITCH_INCLUDE_RANDOM": "1",
                "ALL_CHECKPOINTS": "1",
                "BABYVIEW_VAL": "1",
                "BABYVIEW_PREFIX_TIER": "10%",
                "MACHINE_DEVBENCH_DIR": f"{bench_root}/machine_devbench",
                "EVAL_TAG": stitch_tag,
                "OUT_DIR": f"{runs_base}/eval/{stitch_tag}",
                "SEED": str(seed),
            },
            depends_on=("train_real_imu_10pct", "train_video_only_10pct"),
        )
    )

    # 2. Wave 1B: 10% Pre-Registered Stage 2 Mechanism Ablations (Uniform No-Dustbin & +Game 3 Inverse).
    _add_train_and_evals(
        slug="no_dustbin_real_imu_10pct",
        short="nodst-10p",
        config="configs/stage2_joint_no_dustbin.yaml",
        control="real_imu",
        prefix_tier="10%",
        study_root=s2_10,
        run_dir_name=f"stage2_joint_no_dustbin_real_imu_10pct_s{seed}",
        nice=120,
        with_vision_eval=True,
    )
    _add_train_and_evals(
        slug="inverse_game3_real_imu_10pct",
        short="inv3-10p",
        config="configs/stage2_joint_inverse_game3.yaml",
        control="real_imu",
        prefix_tier="10%",
        study_root=s2_10,
        run_dir_name=f"stage2_joint_inverse_game3_real_imu_10pct_s{seed}",
        nice=125,
        with_vision_eval=True,
    )

    # 3. Wave 1C: 10% Game 4 Bidirectional 16 kHz Raw Audio Factorial Cells + Controls.
    audio_10_cells = (
        ("aud_va_10pct", "aud-va10", "video_only", "real_audio", 140, True),
        ("aud_via_10pct", "aud-via10", "real_imu", "real_audio", 142, True),
        ("aud_shf_10pct", "aud-shf10", "video_only", "time_shift", 148, False),
        ("aud_plc_10pct", "aud-plc10", "video_only", "placebo_noise", 150, False),
    )
    for slug, short, ctrl, aud_arm, nice, vis_ev in audio_10_cells:
        _add_train_and_evals(
            slug=slug,
            short=short,
            config="configs/stage2_joint_audio.yaml",
            control=ctrl,
            audio_arm=aud_arm,
            prefix_tier="10%",
            study_root=s2_10,
            run_dir_name=f"stage2_joint_audio_aud_{aud_arm}_{ctrl}_10pct_s{seed}",
            nice=nice,
            with_vision_eval=vis_ev,
        )

    # 4. Wave 2: 25% Stage 2 Unique-Hour Scaling Curve 5-Arm Matrix + Rung 4 Stitching.
    core_25_arms = (
        ("real_imu", "imu-25p", 180, True),
        ("video_only", "vid-25p", 182, True),
        ("optical_flow", "flw-25p", 185, False),
        ("placebo_noise", "plc-25p", 188, False),
        ("time_shift", "shf-25p", 190, False),
    )
    for arm, short, nice, vis_ev in core_25_arms:
        _add_train_and_evals(
            slug=f"{arm}_25pct",
            short=short,
            config="configs/stage2_joint.yaml",
            control=arm,
            prefix_tier="25%",
            study_root=s2_25,
            run_dir_name=f"stage2_joint_{arm}_25pct_s{seed}",
            nice=nice,
            with_vision_eval=vis_ev,
        )

    imu_25_dir = f"{s2_25}/stage2_joint_real_imu_25pct_s{seed}"
    vid_25_dir = f"{s2_25}/stage2_joint_video_only_25pct_s{seed}"
    stitch_25_tag = f"stage2_25pct_rung4_stitching_s{seed}"
    _add(
        SlurmJobSpec(
            key="eval_stitch_25pct",
            job_name="evl-stitch25",
            script_rel="scripts/juno/eval_language.sbatch",
            nice=0,
            export_vars={
                "CONFIG": "configs/eval/language.yaml",
                "CHECKPOINTS": f"{vid_25_dir}:{imu_25_dir}",
                "STITCH_SOURCE_CHECKPOINTS": f"{imu_25_dir}:{vid_25_dir}",
                "STITCH_INCLUDE_RANDOM": "1",
                "ALL_CHECKPOINTS": "1",
                "BABYVIEW_VAL": "1",
                "BABYVIEW_PREFIX_TIER": "25%",
                "MACHINE_DEVBENCH_DIR": f"{bench_root}/machine_devbench",
                "EVAL_TAG": stitch_25_tag,
                "OUT_DIR": f"{runs_base}/eval/{stitch_25_tag}",
                "SEED": str(seed),
            },
            depends_on=("train_real_imu_25pct", "train_video_only_25pct"),
        )
    )

    # 5. Nested 50% -> 100% Download & Cache Pipeline (CPU normal partition).
    _add(
        SlurmJobSpec(
            key="dl_50pct",
            job_name="dl-bv-50p",
            script_rel="scripts/juno/babyview_nested_download.sbatch",
            nice=50,
            export_vars={
                "STAGING_ROOT": staging_root,
                "PREFIX_TIER": "50%",
                "SKIP_REDIVIS": "1",
                "DL_WORKERS": "4",
            },
        )
    )
    _add(
        SlurmJobSpec(
            key="cache_50pct",
            job_name="cache-bv-50p",
            script_rel="scripts/juno/build_caches.sbatch",
            nice=0,
            export_vars={
                "STAGING_ROOT": staging_root,
                "PREFIX_TIER": "50%",
                "WITH_AUDIO": "1",
            },
            depends_on=("dl_50pct",),
        )
    )
    _add(
        SlurmJobSpec(
            key="dl_100pct",
            job_name="dl-bv-100p",
            script_rel="scripts/juno/babyview_nested_download.sbatch",
            nice=50,
            export_vars={
                "STAGING_ROOT": staging_root,
                "PREFIX_TIER": "100%",
                "SKIP_REDIVIS": "1",
                "DL_WORKERS": "4",
            },
            depends_on=("cache_50pct",),
        )
    )
    _add(
        SlurmJobSpec(
            key="cache_100pct",
            job_name="cache-bv100p",
            script_rel="scripts/juno/build_caches.sbatch",
            nice=0,
            export_vars={
                "STAGING_ROOT": staging_root,
                "PREFIX_TIER": "100%",
                "WITH_AUDIO": "1",
            },
            depends_on=("dl_100pct",),
        )
    )

    return specs


def format_sbatch_command(
    spec: SlurmJobSpec,
    *,
    repo_dir: Path,
    resolved_dep_ids: list[str],
) -> list[str]:
    """Build an explicit ``sbatch`` argv where all exported vars are visible in ``SubmitLine``."""
    export_pairs = ["ALL"] + [f"{k}={v}" for k, v in sorted(spec.export_vars.items())]
    cmd = [
        "sbatch",
        "--parsable",
        "-J",
        spec.job_name,
        f"--nice={spec.nice}",
        f"--export={','.join(export_pairs)}",
    ]
    if resolved_dep_ids:
        cmd.append(f"--dependency=afterok:{':'.join(resolved_dep_ids)}")
    cmd.append(str(repo_dir / spec.script_rel))
    return cmd


def _query_user_job_states(user: str) -> dict[str, str]:
    out = subprocess.check_output(
        ["squeue", "-u", user, "-h", "-o", "%i|%T"],
        text=True,
        timeout=10,
    )
    states: dict[str, str] = {}
    for line in out.strip().splitlines():
        parts = line.strip().split("|", 1)
        if len(parts) == 2:
            states[parts[0]] = parts[1]
    return states


def _parse_job_id_spec(raw: str) -> list[str]:
    ids: list[str] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid job ID range: {tok}")
            ids.extend(str(i) for i in range(lo, hi + 1))
        else:
            ids.append(str(int(tok)))
    return ids


def main(argv: list[str] | None = None) -> int:
    user = os.environ.get("USER", "dal503972")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--runs-base", default=f"/work/{user}/nursery_runs")
    parser.add_argument("--staging-root", default=f"/scratch/juno/{user}/stage0_regime_a")
    parser.add_argument("--bench-root", default=f"/scratch/juno/{user}/eval_benchmarks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ngpu", type=int, default=1)
    parser.add_argument(
        "--adopt",
        action="append",
        default=[],
        help="Adopt an already-running Slurm job for a DAG key as KEY=JOBID (never resubmitted or cancelled).",
    )
    parser.add_argument(
        "--cancel-pending",
        default="",
        help="Optional comma/range list of PENDING job IDs to scancel (strictly refuses to cancel RUNNING jobs).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Owner-private JSON output path recording every job ID, dependency, and SubmitLine.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    specs = build_stage2_dag_specs(
        runs_base=args.runs_base,
        staging_root=args.staging_root,
        bench_root=args.bench_root,
        seed=args.seed,
        ngpu=args.ngpu,
    )
    spec_keys = {s.key for s in specs}

    adopted: dict[str, str] = {}
    for item in args.adopt:
        if "=" not in item:
            raise ValueError(f"--adopt expects KEY=JOBID, got {item!r}")
        k, jid = item.split("=", 1)
        k, jid = k.strip(), jid.strip()
        if k not in spec_keys:
            raise ValueError(f"Unknown DAG key {k!r} in --adopt; valid keys: {sorted(spec_keys)}")
        adopted[k] = jid

    adopted_ids = set(adopted.values())
    cancelled_ids: list[str] = []
    if args.cancel_pending:
        target_cancel = [jid for jid in _parse_job_id_spec(args.cancel_pending) if jid not in adopted_ids]
        if not args.dry_run and target_cancel:
            live_states = _query_user_job_states(user)
            to_cancel: list[str] = []
            for jid in target_cancel:
                st = live_states.get(jid)
                if st is None:
                    continue
                if st != "PENDING":
                    raise RuntimeError(
                        f"Refusing to cancel job {jid} because state is {st!r} (only PENDING jobs may be cancelled)."
                    )
                to_cancel.append(jid)
            if to_cancel:
                subprocess.run(["scancel", *to_cancel], check=True)
                cancelled_ids = to_cancel
        else:
            cancelled_ids = target_cancel

    job_ids: dict[str, str] = dict(adopted)
    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs, start=1):
        if spec.key in adopted:
            records.append(
                {
                    "status": "adopted_running",
                    "job_id": adopted[spec.key],
                    **asdict(spec),
                }
            )
            continue
        dep_ids = [job_ids[d] for d in spec.depends_on]
        cmd = format_sbatch_command(spec, repo_dir=args.repo_dir, resolved_dep_ids=dep_ids)
        if args.dry_run:
            fake_id = f"DRY{idx:03d}"
            job_ids[spec.key] = fake_id
            records.append({"status": "dry_run", "job_id": fake_id, "cmd": cmd, **asdict(spec)})
        else:
            out = subprocess.check_output(cmd, cwd=str(args.repo_dir), text=True).strip()
            jid = out.split(";", 1)[0].strip()
            job_ids[spec.key] = jid
            records.append({"status": "submitted", "job_id": jid, "cmd": cmd, **asdict(spec)})

    payload = {
        "cancelled_pending_jobs": cancelled_ids,
        "adopted_jobs": adopted,
        "n_total_nodes": len(records),
        "jobs": records,
    }
    if args.manifest_out is not None and not args.dry_run:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(args.manifest_out.parent, 0o700)
        tmp = args.manifest_out.with_suffix(".json.partial")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, args.manifest_out)

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

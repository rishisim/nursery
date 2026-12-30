"""Multi-checkpoint evaluation orchestrator, BabyView parity loader, and atomic outputs.

Enforces:
- Strict unplugged isolation: full learner is dereferenced and garbage-collected
  (plus ``torch.cuda.empty_cache()``) before loading standalone ``vision_only=True``
  weights for downstream probes.
- Cross-arm BabyView validation parity: computes the exact common eligible
  recording intersection and logs ``val_n_recordings`` + DMSP-safe SHA-256 digest.
- DMSP #15815 output hygiene: all output files default to ``0o600`` (dirs ``0o700``)
  and error messages never expose raw private manifest paths or recording IDs.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from nursery.data.stretch_dataset import (
    BabyViewStretchDataset,
    allowed_prefix_tiers,
    configure_worker_threads,
    resolve_tier_cache_paths,
)
from nursery.eval.checkpoints import (
    EncodingMode,
    LoadedCheckpoint,
    build_random_vision_baseline,
    discover_checkpoints,
    experiment_config_from_dict,
    load_checkpoint,
)
from nursery.eval.config import EvalConfig
from nursery.eval.depth import (
    DenseDepthConfig,
    RelativeDepthConfig,
    evaluate_dense_depth_probe,
    evaluate_relative_depth_probe,
    load_dense_depth_manifest,
    load_relative_depth_manifest,
)
from nursery.eval.point_tracking import (
    PointTrackingConfig,
    QueryMode,
    evaluate_point_tracking,
    load_tapvid_dataset,
)
from nursery.eval.probes import atomic_write_csv, atomic_write_jsonl, atomic_write_text
from nursery.eval.validation import ValidationConfig, evaluate_babyview_validation
from nursery.training.config import ExperimentConfig, load_experiment_config


def _worker_init(_worker_id: int) -> None:
    configure_worker_threads()


def _git_sha() -> str:
    try:
        repo_root = Path(__file__).resolve().parents[2]
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _clear_memory(device_type: str) -> None:
    """Reclaim CPU cycles and CUDA cached blocks AFTER caller has deleted module references."""
    gc.collect()
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_label(ckpt_path: Path) -> str:
    """Derive a clean non-empty run label from a checkpoint directory path."""
    resolved = Path(ckpt_path).resolve()
    parent = resolved.parent
    if parent.name == "checkpoints":
        return parent.parent.name or resolved.name
    return parent.name or resolved.name


def recording_set_digest(recording_ids: Sequence[str]) -> str:
    """Return a DMSP-safe 16-char SHA-256 digest of sorted unique recording IDs."""
    payload = "\n".join(sorted(set(str(r) for r in recording_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _opt_path(raw: str | None) -> Path | None:
    return Path(raw) if raw else None


def _dir_has_npy(path: Path | None) -> bool:
    return path is not None and path.is_dir() and any(path.glob("*.npy"))


def _resolve_babyview_paths(eval_cfg: EvalConfig, ckpt_cfg: ExperimentConfig) -> dict[str, Path | None]:
    bv, dc = eval_cfg.babyview, ckpt_cfg.data
    staging = _opt_path(bv.staging_root)

    manifest_path = (
        _opt_path(bv.manifest_path)
        or (staging / "manifests" / "babyview_nested_prefix_manifest.private.json" if staging else None)
        or _opt_path(dc.manifest_path)
    )
    if bv.video_dir:
        video_dir: Path | None = Path(bv.video_dir)
    elif staging is not None:
        compact = staging / "videos_compact"
        video_dir = compact if compact.is_dir() else (staging / "videos")
    else:
        video_dir = _opt_path(dc.video_dir)

    imu_dir = (
        _opt_path(bv.imu_cache_dir)
        or (staging / "caches" / "imu_200hz" if staging else _opt_path(dc.imu_cache_dir))
    )
    flow_dir = (
        _opt_path(bv.flow_cache_dir)
        or (staging / "caches" / "flow_15hz" if staging else _opt_path(dc.flow_cache_dir))
    )

    if staging is not None:
        tier = resolve_tier_cache_paths(staging, dc.prefix_tier)
        imu_stats, flow_stats = tier["imu_stats_json"], tier["flow_stats_json"]
        tok_json, freq_json = tier["tokenizer_json"], tier["freq_buckets_json"]
        transcript_csv: Path | None = staging / "transcripts" / "babyview-transcripts-2025.2.csv"
    else:
        imu_stats, flow_stats = _opt_path(dc.imu_stats_json), _opt_path(dc.flow_stats_json)
        tok_json, freq_json = _opt_path(dc.tokenizer_json), _opt_path(dc.freq_buckets_json)
        transcript_csv = _opt_path(dc.transcript_csv)

    return {
        "manifest_path": manifest_path,
        "video_dir": video_dir,
        "imu_cache_dir": imu_dir,
        "flow_cache_dir": flow_dir,
        "imu_stats_json": imu_stats,
        "flow_stats_json": flow_stats,
        "tokenizer_json": tok_json,
        "freq_buckets_json": freq_json,
        "transcript_csv": transcript_csv,
    }


def resolve_common_val_recording_ids(
    *,
    manifest_path: Path,
    video_dir: Path,
    imu_cache_dir: Path | None,
    flow_cache_dir: Path | None,
    split: str,
    prefix_tier: str,
    stretch_sec: float,
    eval_arms: Sequence[str],
) -> tuple[list[str], str]:
    """Compute the exact cross-arm eligible validation recording intersection and SHA-256 digest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    tiers = allowed_prefix_tiers(prefix_tier)
    need_imu = any(arm in ("real_imu", "time_shift") for arm in eval_arms) or _dir_has_npy(imu_cache_dir)
    need_flow = any(arm == "optical_flow" for arm in eval_arms) or _dir_has_npy(flow_cache_dir)

    eligible: list[str] = []
    for rec in manifest.get("recordings", []):
        if split and rec.get("split") != split:
            continue
        if tiers is not None and rec.get("prefix_tier") not in tiers:
            continue
        uvid = str(rec["unique_video_id"])
        if not (video_dir / f"{uvid}.mp4").is_file() or float(rec.get("duration_sec") or 0.0) < stretch_sec:
            continue
        if need_imu and (imu_cache_dir is None or not (imu_cache_dir / f"{uvid}.npy").is_file()):
            continue
        if need_flow and (flow_cache_dir is None or not (flow_cache_dir / f"{uvid}.npy").is_file()):
            continue
        eligible.append(uvid)

    if not eligible:
        raise RuntimeError(
            f"BabyView validation intersection has 0 eligible recordings for split={split!r}, "
            f"prefix_tier={prefix_tier!r}, require_imu={need_imu}, require_flow={need_flow}."
        )
    return eligible, recording_set_digest(eligible)


def build_babyview_val_loader(
    eval_cfg: EvalConfig,
    ckpt_cfg: ExperimentConfig,
    *,
    allowed_recording_ids: Sequence[str] | None = None,
    fallback_imu_dir: Path | None = None,
    fallback_flow_dir: Path | None = None,
) -> tuple[DataLoader[Any], int, str]:
    """Construct a deterministic BabyView validation DataLoader and return ``(loader, n_rec, sha256)``."""
    bv = eval_cfg.babyview
    data_cfg = dataclasses.replace(ckpt_cfg.data, control_arm=bv.control_arm) if bv.control_arm else ckpt_cfg.data
    paths = _resolve_babyview_paths(eval_cfg, ckpt_cfg)
    if paths["manifest_path"] is None or paths["video_dir"] is None:
        raise ValueError("BabyView validation requires both manifest_path and video_dir (or staging_root).")

    def _if_file(p: Path | None) -> Path | None:
        return p if (p is not None and p.is_file()) else None

    dataset = BabyViewStretchDataset(
        manifest_path=paths["manifest_path"],
        video_dir=paths["video_dir"],
        imu_cache_dir=paths["imu_cache_dir"] or fallback_imu_dir,
        flow_cache_dir=paths["flow_cache_dir"] or fallback_flow_dir,
        transcript_csv=_if_file(paths["transcript_csv"]),
        tokenizer_json=_if_file(paths["tokenizer_json"]),
        imu_stats_json=_if_file(paths["imu_stats_json"]),
        flow_stats_json=_if_file(paths["flow_stats_json"]),
        freq_buckets_json=_if_file(paths["freq_buckets_json"]),
        split=bv.split,
        prefix_tier=bv.prefix_tier,
        config=data_cfg.to_stretch_config(eval_cfg.runtime.seed),
        allowed_recording_ids=allowed_recording_ids,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"BabyView validation dataset has 0 stretches for split={bv.split!r}, prefix_tier={bv.prefix_tier!r}."
        )
    rec_ids = [str(r["unique_video_id"]) for r in dataset.recordings]
    loader = DataLoader(
        dataset,
        batch_size=bv.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=bv.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_init if bv.num_workers > 0 else None,
        multiprocessing_context="spawn" if bv.num_workers > 0 else None,
    )
    return loader, len(rec_ids), recording_set_digest(rec_ids)


def format_summary_line(row: dict[str, Any]) -> str:
    """Format a compact single-line human/log summary for one benchmark row."""
    bench = row["benchmark"]
    header = (
        f"[{bench}] run={row['run']} arm={row['control_arm']} "
        f"step={row['step']} views={row.get('frame_views_seen')}"
    )
    if bench == "babyview_validation":
        return (
            f"{header} | g1={row.get('loss_game1')} g2={row.get('loss_game2')} "
            f"act_gain={row.get('action_gain_vs_shuffled')} swap_cos={row.get('target_swap_cos')} "
            f"eff_rank={row.get('h_effective_rank')} n_rec={row.get('val_n_recordings')}"
        )
    if bench == "point_tracking":
        return (
            f"{header} mode={row.get('encoding_mode')}/{row.get('query_mode')} | "
            f"avg_delta={row.get('average_pts_within_thresh')} "
            f"[{row.get('average_pts_within_thresh_ci95_lo')},{row.get('average_pts_within_thresh_ci95_hi')}] "
            f"gain={row.get('delta_over_zero_motion')} l2_256={row.get('mean_l2_px_256')}"
        )
    if bench == "dense_depth":
        return (
            f"{header} | abs_rel={row.get('abs_rel')} rmse={row.get('rmse')} "
            f"d1={row.get('delta_1')} spearman={row.get('spearman_rho')} pair_acc={row.get('pairwise_rel_acc')}"
        )
    if bench == "relative_depth":
        return (
            f"{header} | rel_acc={row.get('rel_depth_acc')} "
            f"[{row.get('rel_depth_acc_ci95_lo')},{row.get('rel_depth_acc_ci95_hi')}] "
            f"(macro={row.get('rel_depth_acc_macro')}, chance=0.5)"
        )
    return f"{header} | {row}"


def _evaluate_unplugged_probes(
    loaded: LoadedCheckpoint,
    *,
    run_name: str,
    checkpoint_name: str,
    eval_cfg: EvalConfig,
    tapvid_videos: Any,
    dense_depth_data: Any,
    rel_depth_data: Any,
) -> list[dict[str, Any]]:
    if loaded.learner is not None:
        raise RuntimeError(
            "Unplugged vision probes require vision_only loading (learner must be None to prevent VRAM/sensor bleed)."
        )
    rows: list[dict[str, Any]] = []
    rt, pt, dp = eval_cfg.runtime, eval_cfg.point_tracking, eval_cfg.depth

    def _record(res: dict[str, Any]) -> None:
        row = {"run": run_name, "checkpoint_name": checkpoint_name, **res}
        rows.append(row)
        print(format_summary_line(row), flush=True)

    if tapvid_videos is not None:
        enc_modes: list[EncodingMode] = (
            ["multi_frame", "single_frame"] if pt.encoding_mode == "both" else [pt.encoding_mode]
        )
        q_modes: list[QueryMode] = ["first", "adjacent"] if pt.query_mode == "both" else [pt.query_mode]
        for enc_mode in enc_modes:
            for q_mode in q_modes:
                _record(
                    evaluate_point_tracking(
                        loaded,
                        tapvid_videos,
                        config=PointTrackingConfig(
                            height=pt.height, width=pt.width, encoding_mode=enc_mode, clip_len=pt.clip_len,
                            feature_space=rt.feature_space, query_mode=q_mode, readout=pt.readout,
                            local_radius=pt.local_radius, temperature=pt.temperature, frame_stride=pt.frame_stride,
                            batch_size=pt.batch_size, bootstrap_resamples=pt.bootstrap_resamples,
                            seed=rt.seed, use_bf16=eval_cfg.use_bf16,
                        ),
                    )
                )

    if dense_depth_data is not None:
        _record(
            evaluate_dense_depth_probe(
                loaded,
                *dense_depth_data,
                config=DenseDepthConfig(
                    height=dp.height, width=dp.width, feature_space=rt.feature_space, concat_global=dp.concat_global,
                    min_depth=dp.min_depth, max_depth=dp.max_depth, ridge_lambdas=dp.ridge_lambdas,
                    val_fraction=dp.val_fraction, pairwise_samples_per_image=dp.pairwise_samples_per_image,
                    pairwise_min_ratio=dp.pairwise_min_ratio, batch_size=dp.batch_size,
                    bootstrap_resamples=dp.bootstrap_resamples, seed=rt.seed, use_bf16=eval_cfg.use_bf16,
                ),
            )
        )

    if rel_depth_data is not None:
        _record(
            evaluate_relative_depth_probe(
                loaded,
                *rel_depth_data,
                config=RelativeDepthConfig(
                    height=dp.height, width=dp.width, feature_space=rt.feature_space,
                    ridge_lambdas=dp.ridge_lambdas, val_fraction=dp.val_fraction, batch_size=dp.batch_size,
                    bootstrap_resamples=dp.bootstrap_resamples, seed=rt.seed, use_bf16=eval_cfg.use_bf16,
                ),
            )
        )

    return rows


def _discover_unique_checkpoints(targets: Sequence[Path], *, all_checkpoints: bool) -> list[Path]:
    ckpt_paths: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        for cand in discover_checkpoints(target, latest_only=not all_checkpoints):
            resolved = cand.resolve()
            if resolved not in seen:
                seen.add(resolved)
                ckpt_paths.append(cand)
    return ckpt_paths


def _write_eval_outputs(
    out_dir: Path,
    *,
    eval_cfg: EvalConfig,
    device: str,
    targets_summary: list[dict[str, str]],
    rows: list[dict[str, Any]],
) -> None:
    resolved_payload = {
        "config": eval_cfg.to_dict(),
        "device": device,
        "git_sha": _git_sha(),
        "n_targets": len(targets_summary),
        "targets": targets_summary,
        "torch_version": torch.__version__,
    }
    atomic_write_text(
        out_dir / "resolved_eval_config.json",
        json.dumps(resolved_payload, indent=2, sort_keys=True) + "\n",
        mode=0o600,
    )
    atomic_write_text(
        out_dir / "results.json",
        json.dumps({"results": rows}, indent=2, sort_keys=True) + "\n",
        mode=0o600,
    )
    atomic_write_jsonl(out_dir / "results.jsonl", rows, mode=0o600)
    atomic_write_csv(out_dir / "results.csv", rows, mode=0o600)


def run_vision_evaluation(
    eval_cfg: EvalConfig,
    checkpoints: Sequence[Path],
    *,
    extra_backbones: Sequence[tuple[str, LoadedCheckpoint]] = (),
    write_outputs: bool = True,
) -> list[dict[str, Any]]:
    """Execute configured vision & world-model evaluations and write DMSP-safe ``0o600`` outputs."""
    eval_cfg.validate()
    if not eval_cfg.has_any_benchmark:
        raise ValueError(
            "Select at least one benchmark in config/CLI: babyview, point_tracking, dense_depth, or relative_depth."
        )

    rt, bv, pt, dp = eval_cfg.runtime, eval_cfg.babyview, eval_cfg.point_tracking, eval_cfg.depth
    ckpt_paths = _discover_unique_checkpoints(checkpoints, all_checkpoints=rt.all_checkpoints)
    run_unplugged = pt.enabled or dp.dense_enabled or dp.relative_enabled
    if not ckpt_paths and not rt.include_random_baseline and not extra_backbones:
        raise ValueError("Provide at least one --checkpoint, --include-random-baseline, or external backbone.")
    if not ckpt_paths and not run_unplugged:
        raise ValueError(
            "BabyView validation requires at least one --checkpoint "
            "(random/external vision-only baselines only run on unplugged vision benchmarks)."
        )

    tapvid_videos = load_tapvid_dataset(Path(pt.dataset_path), max_videos=pt.max_videos) if pt.enabled else None
    dense_depth_data = (
        load_dense_depth_manifest(
            Path(dp.dense_manifest), depth_scale=dp.dense_depth_scale, max_train=dp.max_train, max_test=dp.max_test
        )
        if dp.dense_enabled
        else None
    )
    rel_depth_data = (
        load_relative_depth_manifest(Path(dp.relative_manifest), max_train=dp.max_train, max_test=dp.max_test)
        if dp.relative_enabled
        else None
    )

    ckpt_metas = [
        experiment_config_from_dict(json.loads((p / "meta.json").read_text(encoding="utf-8"))["config"])
        for p in ckpt_paths
    ]

    common_val_ids: list[str] | None = None
    ref_imu: Path | None = None
    ref_flow: Path | None = None
    if bv.enabled and ckpt_paths:
        all_resolved = [_resolve_babyview_paths(eval_cfg, cfg) for cfg in ckpt_metas]
        ref_manifest = next((p["manifest_path"] for p in all_resolved if p["manifest_path"] is not None), None)
        ref_video = next((p["video_dir"] for p in all_resolved if p["video_dir"] is not None), None)
        ref_imu = next((p["imu_cache_dir"] for p in all_resolved if p["imu_cache_dir"] is not None), None)
        ref_flow = next((p["flow_cache_dir"] for p in all_resolved if p["flow_cache_dir"] is not None), None)
        if bv.enforce_common_recordings:
            if ref_manifest is None or ref_video is None:
                raise ValueError("BabyView validation requires both manifest_path and video_dir (or staging_root).")
            common_val_ids, _ = resolve_common_val_recording_ids(
                manifest_path=ref_manifest,
                video_dir=ref_video,
                imu_cache_dir=ref_imu,
                flow_cache_dir=ref_flow,
                split=bv.split,
                prefix_tier=bv.prefix_tier,
                stretch_sec=max(cfg.data.stretch_sec for cfg in ckpt_metas),
                eval_arms=[bv.control_arm or cfg.data.control_arm for cfg in ckpt_metas],
            )

    all_rows: list[dict[str, Any]] = []
    targets_summary: list[dict[str, str]] = []
    resolved_device = rt.device or ("cuda" if torch.cuda.is_available() else "cpu")

    for ckpt_path in ckpt_paths:
        r_name = run_label(ckpt_path)
        targets_summary.append({"kind": "checkpoint", "run": r_name, "checkpoint_name": ckpt_path.name})

        # Phase A: Held-out BabyView validation with full learner, then dereference & free before Phase B.
        if bv.enabled:
            loaded_full = load_checkpoint(ckpt_path, device=rt.device, vision_only=False)
            dev_type = loaded_full.device.type
            resolved_device = str(loaded_full.device)
            val_loader, n_rec, rec_sha = build_babyview_val_loader(
                eval_cfg,
                loaded_full.config,
                allowed_recording_ids=common_val_ids,
                fallback_imu_dir=ref_imu,
                fallback_flow_dir=ref_flow,
            )
            res = evaluate_babyview_validation(
                loaded_full,
                val_loader,
                config=ValidationConfig(
                    max_batches=bv.max_batches,
                    val_batch_size=bv.batch_size,
                    max_geometry_patches=bv.max_geometry_patches,
                    seed=rt.seed,
                    use_bf16=eval_cfg.use_bf16,
                ),
            )
            row = {
                "run": r_name,
                "checkpoint_name": ckpt_path.name,
                "eval_control_arm": bv.control_arm or loaded_full.control_arm,
                "val_n_recordings": n_rec,
                "val_recordings_sha256": rec_sha,
                **res,
            }
            all_rows.append(row)
            print(format_summary_line(row), flush=True)
            del val_loader, loaded_full
            _clear_memory(dev_type)

        # Phase B: Strictly unplugged vision-only loading (ActionEncoder & WorldPredictor physically absent).
        if run_unplugged:
            loaded_vision = load_checkpoint(ckpt_path, device=rt.device, vision_only=True)
            dev_type = loaded_vision.device.type
            resolved_device = str(loaded_vision.device)
            all_rows.extend(
                _evaluate_unplugged_probes(
                    loaded_vision, run_name=r_name, checkpoint_name=ckpt_path.name, eval_cfg=eval_cfg,
                    tapvid_videos=tapvid_videos, dense_depth_data=dense_depth_data, rel_depth_data=rel_depth_data,
                )
            )
            del loaded_vision
            _clear_memory(dev_type)

    if rt.include_random_baseline and run_unplugged:
        base_cfg = (
            load_experiment_config(Path(rt.random_baseline_config))
            if rt.random_baseline_config
            else (ckpt_metas[0] if ckpt_metas else ExperimentConfig())
        )
        random_loaded = build_random_vision_baseline(base_cfg, seed=rt.seed, device=rt.device)
        dev_type = random_loaded.device.type
        resolved_device = str(random_loaded.device)
        targets_summary.append({"kind": "random_baseline", "run": "random_init", "checkpoint_name": "step_0000000"})
        all_rows.extend(
            _evaluate_unplugged_probes(
                random_loaded, run_name="random_init", checkpoint_name="step_0000000", eval_cfg=eval_cfg,
                tapvid_videos=tapvid_videos, dense_depth_data=dense_depth_data, rel_depth_data=rel_depth_data,
            )
        )
        del random_loaded
        _clear_memory(dev_type)

    for ext_name, ext_loaded in extra_backbones:
        if not run_unplugged:
            continue
        ckpt_tag = f"step_{ext_loaded.step:07d}"
        resolved_device = str(ext_loaded.device)
        targets_summary.append({"kind": "external_backbone", "run": ext_name, "checkpoint_name": ckpt_tag})
        all_rows.extend(
            _evaluate_unplugged_probes(
                ext_loaded, run_name=ext_name, checkpoint_name=ckpt_tag, eval_cfg=eval_cfg,
                tapvid_videos=tapvid_videos, dense_depth_data=dense_depth_data, rel_depth_data=rel_depth_data,
            )
        )

    if write_outputs:
        _write_eval_outputs(
            Path(rt.out_dir),
            eval_cfg=eval_cfg,
            device=resolved_device,
            targets_summary=targets_summary,
            rows=all_rows,
        )

    return all_rows

"""Multi-checkpoint evaluation orchestrator, BabyView parity loader, and atomic outputs.

Enforces:
- Strict unplugged isolation: full learner is dereferenced and garbage-collected
  (plus ``torch.cuda.empty_cache()``) before loading standalone ``vision_only=True``
  or unplugged Stage 2 ``(vision, language)`` weights for downstream probes.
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
from torch import Tensor
from torch.utils.data import DataLoader

from nursery.data.stretch_dataset import (
    BabyViewStretchDataset,
    allowed_prefix_tiers,
    configure_worker_threads,
    resolve_tier_cache_paths,
)
from nursery.data.tokenizer import load_bpe_tokenizer
from nursery.eval.checkpoints import (
    EncodingMode,
    LoadedCheckpoint,
    build_random_vision_baseline,
    discover_checkpoints,
    experiment_config_from_dict,
    load_checkpoint,
    load_huggingface_vit_backbone,
    load_unplugged_stage2_checkpoint,
    preprocess_rgb_frames,
)
from nursery.eval.config import EvalConfig
from nursery.eval.depth import (
    DenseDepthConfig,
    RelativeDepthConfig,
    StereoDepthConfig,
    StereoEncodingMode,
    evaluate_dense_depth_probe,
    evaluate_relative_depth_probe,
    evaluate_stereo_depth,
    load_dense_depth_manifest,
    load_relative_depth_manifest,
    load_stereo_depth_dataset,
)
from nursery.eval.grounding import (
    LTSwapConfig,
    MachineDevBenchConfig,
    StitchBridgeConfig,
    ZorroConfig,
    collect_calibration_images_from_batches,
    evaluate_ltswap,
    evaluate_machine_devbench,
    evaluate_stitched_machine_devbench,
    evaluate_zorro,
)
from nursery.eval.physics import (
    IntuitivePhysicsConfig,
    evaluate_intuitive_physics,
    load_intuitive_physics_dataset,
)
from nursery.eval.point_tracking import (
    PointTrackingConfig,
    QueryMode,
    evaluate_point_tracking,
    load_tapvid_dataset,
)
from nursery.eval.probes import (
    atomic_write_csv,
    atomic_write_jsonl,
    atomic_write_text,
    load_rgb_image,
)
from nursery.eval.segmentation import (
    SpelkeBenchConfig,
    evaluate_spelke_segmentation,
    load_spelke_bench_dataset,
)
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
    except Exception:  # noqa: BLE001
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
    payload = "\n".join(sorted({str(r) for r in recording_ids})).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _opt_path(raw: str | None) -> Path | None:
    return Path(raw) if raw else None


def _dir_has_npy(path: Path | None) -> bool:
    return path is not None and path.is_dir() and any(not p.name.startswith(".") for p in path.glob("*.npy"))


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
    audio_dir = staging / "caches" / "audio_16khz" if staging else _opt_path(dc.audio_cache_dir)

    if staging is not None:
        tier = resolve_tier_cache_paths(staging, dc.prefix_tier)
        imu_stats, flow_stats = tier["imu_stats_json"], tier["flow_stats_json"]
        audio_stats = tier["audio_stats_json"]
        tok_json, freq_json = tier["tokenizer_json"], tier["freq_buckets_json"]
        transcript_csv: Path | None = staging / "transcripts" / "babyview-transcripts-2025.2.csv"
    else:
        imu_stats, flow_stats = _opt_path(dc.imu_stats_json), _opt_path(dc.flow_stats_json)
        audio_stats = _opt_path(dc.audio_stats_json)
        tok_json, freq_json = _opt_path(dc.tokenizer_json), _opt_path(dc.freq_buckets_json)
        transcript_csv = _opt_path(dc.transcript_csv)

    return {
        "manifest_path": manifest_path,
        "video_dir": video_dir,
        "imu_cache_dir": imu_dir,
        "flow_cache_dir": flow_dir,
        "audio_cache_dir": audio_dir,
        "imu_stats_json": imu_stats,
        "flow_stats_json": flow_stats,
        "audio_stats_json": audio_stats,
        "tokenizer_json": tok_json,
        "freq_buckets_json": freq_json,
        "transcript_csv": transcript_csv,
    }


def _resolve_stage2_tokenizer_path(eval_cfg: EvalConfig, ckpt_cfg: ExperimentConfig) -> Path:
    candidates = [
        _opt_path(eval_cfg.grounding.tokenizer_json),
        _resolve_babyview_paths(eval_cfg, ckpt_cfg)["tokenizer_json"],
        _opt_path(ckpt_cfg.data.tokenizer_json),
    ]
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    raise ValueError(
        "Stage 2 language evaluation requires an existing BPE tokenizer JSON "
        "(pass --tokenizer-json, grounding.tokenizer_json, or --babyview-staging-root)."
    )


def resolve_common_val_recording_ids(
    *,
    manifest_path: Path,
    video_dir: Path,
    imu_cache_dir: Path | None,
    flow_cache_dir: Path | None,
    audio_cache_dir: Path | None = None,
    split: str,
    prefix_tier: str,
    stretch_sec: float,
    eval_arms: Sequence[str],
    eval_audio_arms: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Compute the exact cross-arm eligible validation recording intersection and SHA-256 digest."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    tiers = allowed_prefix_tiers(prefix_tier)
    need_imu = any(arm in ("real_imu", "time_shift") for arm in eval_arms) or _dir_has_npy(imu_cache_dir)
    need_flow = any(arm == "optical_flow" for arm in eval_arms) or _dir_has_npy(flow_cache_dir)
    need_audio = any(arm in ("real_audio", "time_shift") for arm in eval_audio_arms) or (
        any(arm != "none" for arm in eval_audio_arms) and _dir_has_npy(audio_cache_dir)
    )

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
        if need_audio and (audio_cache_dir is None or not (audio_cache_dir / f"{uvid}.npy").is_file()):
            continue
        eligible.append(uvid)

    if not eligible:
        raise RuntimeError(
            f"BabyView validation intersection has 0 eligible recordings for split={split!r}, "
            f"prefix_tier={prefix_tier!r}, require_imu={need_imu}, require_flow={need_flow}, "
            f"require_audio={need_audio}."
        )
    return eligible, recording_set_digest(eligible)


def build_babyview_val_loader(
    eval_cfg: EvalConfig,
    ckpt_cfg: ExperimentConfig,
    *,
    allowed_recording_ids: Sequence[str] | None = None,
    fallback_imu_dir: Path | None = None,
    fallback_flow_dir: Path | None = None,
    fallback_audio_dir: Path | None = None,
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
        audio_cache_dir=paths["audio_cache_dir"] or fallback_audio_dir,
        transcript_csv=_if_file(paths["transcript_csv"]),
        tokenizer_json=_if_file(paths["tokenizer_json"]),
        imu_stats_json=_if_file(paths["imu_stats_json"]),
        flow_stats_json=_if_file(paths["flow_stats_json"]),
        audio_stats_json=_if_file(paths["audio_stats_json"]),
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
        extra = f" norton={row['loss_norton']}" if "loss_norton" in row else ""
        return (
            f"{header} | g1={row.get('loss_game1')} g2={row.get('loss_game2')}{extra} "
            f"act_gain={row.get('action_gain_vs_shuffled')} swap_cos={row.get('target_swap_cos')} "
            f"eff_rank={row.get('h_effective_rank')} n_rec={row.get('val_n_recordings')}"
        )
    if bench == "point_tracking":
        return (
            f"{header} mode={row.get('encoding_mode')}/{row.get('query_mode')} | "
            f"avg_delta={row.get('average_pts_within_thresh')} "
            f"[{row.get('average_pts_within_thresh_ci95_lo')},{row.get('average_pts_within_thresh_ci95_hi')}] "
            f"AJ={row.get('average_jaccard')} gain={row.get('delta_over_zero_motion')}"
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
    if bench == "stereo_depth":
        return (
            f"{header} mode={row.get('encoding_mode')} | stereo_acc={row.get('stereo_depth_acc')} "
            f"[{row.get('stereo_depth_acc_ci95_lo')},{row.get('stereo_depth_acc_ci95_hi')}] "
            f"ratio={row.get('stereo_ratio_mean')} (chance=0.5)"
        )
    if bench == "spelke_segmentation":
        c_extra = (
            f" centered_best={row.get('centered_best_miou')}@{row.get('centered_best_tau')}"
            f" patch_cos={row.get('mean_patch_cos')}"
            if "centered_best_miou" in row
            else ""
        )
        return (
            f"{header} | best_tau={row.get('best_tau')} best_miou={row.get('best_miou')} "
            f"best_ar={row.get('best_ar')} miou@{row.get('primary_tau')}={row.get('miou')}{c_extra}"
        )
    if bench == "intuitive_physics":
        cos_extra = (
            f" cos_primary={row.get('cosine_primary_acc')} cos_overall={row.get('cosine_overall_acc')}"
            if "cosine_primary_acc" in row
            else ""
        )
        return (
            f"{header} | primary={row.get('primary_acc')} "
            f"[{row.get('primary_acc_ci95_lo')},{row.get('primary_acc_ci95_hi')}] "
            f"secondary={row.get('secondary_acc')} overall={row.get('overall_acc')}{cos_extra} (chance=0.5)"
        )
    if bench == "machine_devbench":
        return (
            f"{header} | overall={row.get('overall_acc')} "
            f"[{row.get('overall_acc_ci95_lo')},{row.get('overall_acc_ci95_hi')}] "
            f"lex={row.get('lexical_acc')} gram={row.get('grammatical_acc')}"
        )
    if bench == "model_stitching":
        return (
            f"{header} | stitch={row.get('source_run')}@{row.get('source_step')}->"
            f"{row.get('target_run')}@{row.get('target_step')} "
            f"overall={row.get('overall_acc')} lex={row.get('lexical_acc')} gram={row.get('grammatical_acc')} "
            f"val_cos={row.get('stitch_calib_val_cos')} n_cal={row.get('stitch_n_calib_images')}"
        )
    if bench == "zorro":
        return (
            f"{header} | zorro_acc={row.get('zorro_acc')} "
            f"[{row.get('zorro_acc_ci95_lo')},{row.get('zorro_acc_ci95_hi')}] "
            f"n_tasks={row.get('n_tasks')} (chance=0.5)"
        )
    if bench == "ltswap":
        return (
            f"{header} | ltswap_macro={row.get('ltswap_macro_acc')} "
            f"word={row.get('wordswap_acc')} agr={row.get('agrswap_acc')} "
            f"infl={row.get('inflswap_acc')} vp={row.get('vp_swap_acc')}"
        )
    return f"{header} | {row}"


def _resolve_tracking_encoding_modes(setting: str) -> list[EncodingMode]:
    if setting == "both":
        return ["multi_frame", "single_frame"]
    if setting == "all":
        return ["multi_frame", "pair_in_context", "single_frame"]
    return [setting]  # type: ignore[list-item]


def _evaluate_unplugged_probes(
    loaded: LoadedCheckpoint,
    *,
    run_name: str,
    checkpoint_name: str,
    eval_cfg: EvalConfig,
    tapvid_videos: Any,
    dense_depth_data: Any,
    rel_depth_data: Any,
    stereo_depth_pairs: Any,
    spelke_samples: Any,
) -> list[dict[str, Any]]:
    if loaded.learner is not None:
        raise RuntimeError(
            "Unplugged vision probes require vision_only loading (learner must be None to prevent VRAM/sensor bleed)."
        )
    rows: list[dict[str, Any]] = []
    rt, pt, dp, seg = eval_cfg.runtime, eval_cfg.point_tracking, eval_cfg.depth, eval_cfg.segmentation

    def _record(res: dict[str, Any]) -> None:
        row = {"run": run_name, "checkpoint_name": checkpoint_name, **res}
        rows.append(row)
        print(format_summary_line(row), flush=True)

    if tapvid_videos is not None:
        enc_modes = _resolve_tracking_encoding_modes(pt.encoding_mode)
        q_modes: list[QueryMode] = ["first", "adjacent"] if pt.query_mode == "both" else [pt.query_mode]
        for enc_mode in enc_modes:
            for q_mode in q_modes:
                _record(
                    evaluate_point_tracking(
                        loaded,
                        tapvid_videos,
                        config=PointTrackingConfig(
                            height=pt.height,
                            width=pt.width,
                            encoding_mode=enc_mode,
                            clip_len=pt.clip_len,
                            feature_space=rt.feature_space,
                            feature_layer=rt.feature_layer,
                            feature_norm=pt.feature_norm,
                            query_mode=q_mode,
                            readout=pt.readout,
                            local_radius=pt.local_radius,
                            temperature=pt.temperature,
                            occ_thresh=pt.occ_thresh,
                            frame_stride=pt.frame_stride,
                            batch_size=pt.batch_size,
                            bootstrap_resamples=pt.bootstrap_resamples,
                            seed=rt.seed,
                            use_bf16=eval_cfg.use_bf16,
                        ),
                    )
                )

    if dense_depth_data is not None:
        _record(
            evaluate_dense_depth_probe(
                loaded,
                *dense_depth_data,
                config=DenseDepthConfig(
                    height=dp.height,
                    width=dp.width,
                    feature_space=rt.feature_space,
                    feature_layer=rt.feature_layer,
                    feature_norm=dp.feature_norm,
                    concat_global=dp.concat_global,
                    min_depth=dp.min_depth,
                    max_depth=dp.max_depth,
                    ridge_lambdas=dp.ridge_lambdas,
                    val_fraction=dp.val_fraction,
                    pairwise_samples_per_image=dp.pairwise_samples_per_image,
                    pairwise_min_ratio=dp.pairwise_min_ratio,
                    batch_size=dp.batch_size,
                    bootstrap_resamples=dp.bootstrap_resamples,
                    seed=rt.seed,
                    use_bf16=eval_cfg.use_bf16,
                ),
            )
        )

    if rel_depth_data is not None:
        _record(
            evaluate_relative_depth_probe(
                loaded,
                *rel_depth_data,
                config=RelativeDepthConfig(
                    height=dp.height,
                    width=dp.width,
                    feature_space=rt.feature_space,
                    feature_layer=rt.feature_layer,
                    feature_norm=dp.feature_norm,
                    ridge_lambdas=dp.ridge_lambdas,
                    val_fraction=dp.val_fraction,
                    batch_size=dp.batch_size,
                    bootstrap_resamples=dp.bootstrap_resamples,
                    seed=rt.seed,
                    use_bf16=eval_cfg.use_bf16,
                ),
            )
        )

    if stereo_depth_pairs is not None:
        st_modes: list[StereoEncodingMode] = (
            ["pair_in_context", "single_frame"]
            if dp.stereo_encoding_mode == "both"
            else [dp.stereo_encoding_mode]
        )
        for st_mode in st_modes:
            _record(
                evaluate_stereo_depth(
                    loaded,
                    stereo_depth_pairs,
                    config=StereoDepthConfig(
                        height=dp.stereo_height,
                        width=dp.stereo_width,
                        encoding_mode=st_mode,
                        feature_space=rt.feature_space,
                        feature_layer=rt.feature_layer,
                        feature_norm=dp.stereo_feature_norm,
                        zoom_iters=dp.stereo_zoom_iters,
                        batch_size=dp.batch_size,
                        max_pairs=dp.stereo_max_pairs,
                        bootstrap_resamples=dp.bootstrap_resamples,
                        seed=rt.seed,
                        use_bf16=eval_cfg.use_bf16,
                    ),
                )
            )

    if spelke_samples is not None:
        _record(
            evaluate_spelke_segmentation(
                loaded,
                spelke_samples,
                config=SpelkeBenchConfig(
                    feat_res=seg.feat_res,
                    out_res=seg.out_res,
                    feature_space=rt.feature_space,
                    feature_layer=rt.feature_layer,
                    feature_norm=seg.feature_norm,
                    bipartition_taus=seg.bipartition_taus,
                    primary_tau=seg.primary_tau,
                    batch_size=seg.batch_size,
                    max_images=seg.max_images,
                    bootstrap_resamples=seg.bootstrap_resamples,
                    seed=rt.seed,
                    use_bf16=eval_cfg.use_bf16,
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


def _prepare_common_babyview_val(
    eval_cfg: EvalConfig,
    ckpt_metas: Sequence[ExperimentConfig],
) -> tuple[list[str] | None, Path | None, Path | None, Path | None]:
    bv = eval_cfg.babyview
    common_val_ids: list[str] | None = None
    ref_imu: Path | None = None
    ref_flow: Path | None = None
    ref_audio: Path | None = None
    if bv.enabled and ckpt_metas:
        all_resolved = [_resolve_babyview_paths(eval_cfg, cfg) for cfg in ckpt_metas]
        ref_manifest = next((p["manifest_path"] for p in all_resolved if p["manifest_path"] is not None), None)
        ref_video = next((p["video_dir"] for p in all_resolved if p["video_dir"] is not None), None)
        ref_imu = next((p["imu_cache_dir"] for p in all_resolved if p["imu_cache_dir"] is not None), None)
        ref_flow = next((p["flow_cache_dir"] for p in all_resolved if p["flow_cache_dir"] is not None), None)
        ref_audio = next((p["audio_cache_dir"] for p in all_resolved if p["audio_cache_dir"] is not None), None)
        if bv.enforce_common_recordings:
            if ref_manifest is None or ref_video is None:
                raise ValueError("BabyView validation requires both manifest_path and video_dir (or staging_root).")
            common_val_ids, _ = resolve_common_val_recording_ids(
                manifest_path=ref_manifest,
                video_dir=ref_video,
                imu_cache_dir=ref_imu,
                flow_cache_dir=ref_flow,
                audio_cache_dir=ref_audio,
                split=bv.split,
                prefix_tier=bv.prefix_tier,
                stretch_sec=max(cfg.data.stretch_sec for cfg in ckpt_metas),
                eval_arms=[bv.control_arm or cfg.data.control_arm for cfg in ckpt_metas],
                eval_audio_arms=[cfg.data.audio_arm for cfg in ckpt_metas],
            )
    return common_val_ids, ref_imu, ref_flow, ref_audio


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
    rt, bv, pt, dp = eval_cfg.runtime, eval_cfg.babyview, eval_cfg.point_tracking, eval_cfg.depth
    seg, ph = eval_cfg.segmentation, eval_cfg.physics
    has_vision_bench = (
        bv.enabled
        or pt.enabled
        or dp.dense_enabled
        or dp.relative_enabled
        or dp.stereo_enabled
        or seg.enabled
        or ph.enabled
    )
    if not has_vision_bench:
        raise ValueError(
            "Select at least one vision/world benchmark: babyview, point_tracking, "
            "dense_depth, relative_depth, stereo_depth, segmentation, or physics."
        )

    ckpt_paths = _discover_unique_checkpoints(checkpoints, all_checkpoints=rt.all_checkpoints)
    run_unplugged = pt.enabled or dp.dense_enabled or dp.relative_enabled or dp.stereo_enabled or seg.enabled
    has_ext = bool(extra_backbones or rt.external_hf_backbones)
    if not ckpt_paths and not rt.include_random_baseline and not has_ext:
        raise ValueError("Provide at least one --checkpoint, --include-random-baseline, or external backbone.")
    if not ckpt_paths and not run_unplugged:
        raise ValueError(
            "BabyView validation and Intuitive Physics require at least one --checkpoint "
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
    stereo_depth_pairs = (
        load_stereo_depth_dataset(Path(dp.stereo_dataset), max_pairs=dp.stereo_max_pairs)
        if dp.stereo_enabled
        else None
    )
    spelke_samples = (
        load_spelke_bench_dataset(Path(seg.dataset_path), out_res=seg.out_res, max_images=seg.max_images)
        if seg.enabled
        else None
    )
    physics_items = (
        load_intuitive_physics_dataset(Path(ph.dataset_dir), max_items=ph.max_items)
        if ph.enabled
        else None
    )

    ckpt_metas = [
        experiment_config_from_dict(json.loads((p / "meta.json").read_text(encoding="utf-8"))["config"])
        for p in ckpt_paths
    ]
    common_val_ids, ref_imu, ref_flow, ref_audio = _prepare_common_babyview_val(eval_cfg, ckpt_metas)

    all_rows: list[dict[str, Any]] = []
    targets_summary: list[dict[str, str]] = []
    resolved_device = rt.device or ("cuda" if torch.cuda.is_available() else "cpu")

    for ckpt_path in ckpt_paths:
        r_name = run_label(ckpt_path)
        targets_summary.append({"kind": "checkpoint", "run": r_name, "checkpoint_name": ckpt_path.name})

        # Phase A: Full-learner checks (BabyView validation + sensor-unplugged Game 2 Intuitive Physics),
        # strictly dereferenced and garbage-collected BEFORE Phase B unplugged vision_only probes.
        if bv.enabled or ph.enabled:
            loaded_full = load_checkpoint(ckpt_path, device=rt.device, vision_only=False)
            dev_type = loaded_full.device.type
            resolved_device = str(loaded_full.device)

            if bv.enabled:
                val_loader, n_rec, rec_sha = build_babyview_val_loader(
                    eval_cfg,
                    loaded_full.config,
                    allowed_recording_ids=common_val_ids,
                    fallback_imu_dir=ref_imu,
                    fallback_flow_dir=ref_flow,
                    fallback_audio_dir=ref_audio,
                )
                res_bv = evaluate_babyview_validation(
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
                row_bv = {
                    "run": r_name,
                    "checkpoint_name": ckpt_path.name,
                    "eval_control_arm": bv.control_arm or loaded_full.control_arm,
                    "val_n_recordings": n_rec,
                    "val_recordings_sha256": rec_sha,
                    **res_bv,
                }
                all_rows.append(row_bv)
                print(format_summary_line(row_bv), flush=True)
                del val_loader

            if ph.enabled and physics_items is not None:
                res_ph = evaluate_intuitive_physics(
                    loaded_full,
                    physics_items,
                    config=IntuitivePhysicsConfig(
                        height=ph.height,
                        width=ph.width,
                        seeds=ph.seeds,
                        pad_to_clip_len=ph.pad_to_clip_len,
                        max_items=ph.max_items,
                        bootstrap_resamples=ph.bootstrap_resamples,
                        seed=rt.seed,
                        use_bf16=eval_cfg.use_bf16,
                    ),
                )
                row_ph = {"run": r_name, "checkpoint_name": ckpt_path.name, **res_ph}
                all_rows.append(row_ph)
                print(format_summary_line(row_ph), flush=True)

            del loaded_full
            _clear_memory(dev_type)

        # Phase B: Strictly unplugged vision-only loading (ActionEncoder & WorldPredictor physically absent).
        if run_unplugged:
            loaded_vision = load_checkpoint(ckpt_path, device=rt.device, vision_only=True)
            dev_type = loaded_vision.device.type
            resolved_device = str(loaded_vision.device)
            all_rows.extend(
                _evaluate_unplugged_probes(
                    loaded_vision,
                    run_name=r_name,
                    checkpoint_name=ckpt_path.name,
                    eval_cfg=eval_cfg,
                    tapvid_videos=tapvid_videos,
                    dense_depth_data=dense_depth_data,
                    rel_depth_data=rel_depth_data,
                    stereo_depth_pairs=stereo_depth_pairs,
                    spelke_samples=spelke_samples,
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
                random_loaded,
                run_name="random_init",
                checkpoint_name="step_0000000",
                eval_cfg=eval_cfg,
                tapvid_videos=tapvid_videos,
                dense_depth_data=dense_depth_data,
                rel_depth_data=rel_depth_data,
                stereo_depth_pairs=stereo_depth_pairs,
                spelke_samples=spelke_samples,
            )
        )
        del random_loaded
        _clear_memory(dev_type)

    for hf_id in rt.external_hf_backbones:
        if not run_unplugged:
            continue
        hf_name = hf_id.rstrip("/").split("/")[-1]
        hf_loaded = load_huggingface_vit_backbone(
            hf_id,
            control_arm=hf_name,
            device=rt.device,
            local_files_only=rt.hf_local_files_only,
        )
        dev_type = hf_loaded.device.type
        resolved_device = str(hf_loaded.device)
        ckpt_tag = f"step_{hf_loaded.step:07d}"
        targets_summary.append({"kind": "huggingface_backbone", "run": hf_name, "checkpoint_name": ckpt_tag})
        all_rows.extend(
            _evaluate_unplugged_probes(
                hf_loaded,
                run_name=hf_name,
                checkpoint_name=ckpt_tag,
                eval_cfg=eval_cfg,
                tapvid_videos=tapvid_videos,
                dense_depth_data=dense_depth_data,
                rel_depth_data=rel_depth_data,
                stereo_depth_pairs=stereo_depth_pairs,
                spelke_samples=spelke_samples,
            )
        )
        del hf_loaded
        _clear_memory(dev_type)

    for ext_name, ext_loaded in extra_backbones:
        if not run_unplugged:
            continue
        ckpt_tag = f"step_{ext_loaded.step:07d}"
        resolved_device = str(ext_loaded.device)
        targets_summary.append({"kind": "external_backbone", "run": ext_name, "checkpoint_name": ckpt_tag})
        all_rows.extend(
            _evaluate_unplugged_probes(
                ext_loaded,
                run_name=ext_name,
                checkpoint_name=ckpt_tag,
                eval_cfg=eval_cfg,
                tapvid_videos=tapvid_videos,
                dense_depth_data=dense_depth_data,
                rel_depth_data=rel_depth_data,
                stereo_depth_pairs=stereo_depth_pairs,
                spelke_samples=spelke_samples,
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


def _load_stitch_calibration_images(
    eval_cfg: EvalConfig,
    ref_ckpt_cfg: ExperimentConfig,
    *,
    common_val_ids: Sequence[str] | None,
    ref_imu: Path | None,
    ref_flow: Path | None,
    ref_audio: Path | None,
) -> Tensor:
    """Load unlabeled calibration frames for Rung 4 linear stitching (zero benchmark leakage)."""
    gr, bv = eval_cfg.grounding, eval_cfg.babyview
    mdb_resolved = Path(gr.machine_devbench_dir).resolve()
    if gr.stitch_calib_dir:
        cal_root = Path(gr.stitch_calib_dir).resolve()
        if (
            cal_root == mdb_resolved
            or mdb_resolved in cal_root.parents
            or cal_root in mdb_resolved.parents
        ):
            raise ValueError(
                "stitch_calib_dir must not overlap machine_devbench_dir (benchmark leakage prohibited)."
            )
        if not cal_root.is_dir():
            raise FileNotFoundError("stitch_calib_dir directory not found")
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        img_files = sorted(
            p
            for p in cal_root.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts
        )[: gr.stitch_max_calib_images]
        if not img_files:
            raise ValueError("stitch_calib_dir contained 0 calibration image files")
        ps = ref_ckpt_cfg.model.patch_size
        return torch.stack(
            [
                preprocess_rgb_frames(load_rgb_image(p), height=gr.height, width=gr.width, patch_size=ps)[0]
                for p in img_files
            ],
            dim=0,
        )

    if bv.enabled:
        cal_loader, _, _ = build_babyview_val_loader(
            eval_cfg,
            ref_ckpt_cfg,
            allowed_recording_ids=common_val_ids,
            fallback_imu_dir=ref_imu,
            fallback_flow_dir=ref_flow,
            fallback_audio_dir=ref_audio,
        )
        try:
            return collect_calibration_images_from_batches(
                cal_loader, max_images=gr.stitch_max_calib_images
            )
        finally:
            del cal_loader

    raise ValueError(
        "Model stitching requires unlabeled calibration frames via --babyview-staging-root "
        "or --stitch-calib-dir (never Machine-DevBench)."
    )


def _checkpoint_step(ckpt_dir: Path) -> int:
    meta_path = ckpt_dir / "meta.json"
    if meta_path.is_file():
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if "step" in raw:
            return int(raw["step"])
    if ckpt_dir.name.startswith("step_"):
        try:
            return int(ckpt_dir.name.split("_", 1)[1])
        except ValueError:
            pass
    return -1


def _resolve_stitch_sources_for_target(
    source_specs: Sequence[str],
    *,
    target_ckpt: Path,
    all_checkpoints: bool,
) -> list[Path]:
    """Resolve source checkpoints for ``target_ckpt``, enforcing step parity under ``--all-checkpoints``."""
    if not source_specs:
        return []
    if not all_checkpoints:
        return _discover_unique_checkpoints([Path(p) for p in source_specs], all_checkpoints=False)

    target_step = _checkpoint_step(target_ckpt)
    matched: list[Path] = []
    seen: set[Path] = set()
    for raw_spec in source_specs:
        spec_path = Path(raw_spec)
        cands = discover_checkpoints(spec_path, latest_only=False)
        if not cands:
            raise FileNotFoundError("No checkpoints discovered for stitch_source_checkpoint")
        if len(cands) == 1 and spec_path.resolve() == cands[0].resolve():
            chosen = cands[0]
        else:
            step_matches = [
                c for c in cands if c.name == target_ckpt.name or _checkpoint_step(c) == target_step
            ]
            if not step_matches:
                raise ValueError(
                    f"Experience-matched stitching under --all-checkpoints requires a step={target_step} "
                    "checkpoint in every multi-checkpoint stitch source directory."
                )
            chosen = step_matches[-1]
        resolved = chosen.resolve()
        if resolved not in seen:
            seen.add(resolved)
            matched.append(chosen)
    return matched


def run_language_evaluation(
    eval_cfg: EvalConfig,
    checkpoints: Sequence[Path],
    *,
    write_outputs: bool = True,
) -> list[dict[str, Any]]:
    """Execute Stage 2 unplugged cross-modal grounding & grammar safety evaluations."""
    eval_cfg.validate()
    rt, bv, gr = eval_cfg.runtime, eval_cfg.babyview, eval_cfg.grounding
    if not (bv.enabled or gr.enabled):
        raise ValueError(
            "Select at least one Stage 2 benchmark: machine_devbench, zorro, ltswap, or babyview."
        )

    ckpt_paths = _discover_unique_checkpoints(checkpoints, all_checkpoints=rt.all_checkpoints)
    if not ckpt_paths:
        raise ValueError("Stage 2 language evaluation requires at least one --checkpoint.")

    ckpt_metas = [
        experiment_config_from_dict(json.loads((p / "meta.json").read_text(encoding="utf-8"))["config"])
        for p in ckpt_paths
    ]
    common_val_ids, ref_imu, ref_flow, ref_audio = _prepare_common_babyview_val(eval_cfg, ckpt_metas)
    if gr.stitch_source_checkpoints and not rt.all_checkpoints:
        # Fail fast before expensive val calibration if any stitch source path is invalid.
        _discover_unique_checkpoints(
            [Path(p) for p in gr.stitch_source_checkpoints],
            all_checkpoints=False,
        )
    stitch_calib_imgs: Tensor | None = None
    if gr.stitching_enabled:
        stitch_calib_imgs = _load_stitch_calibration_images(
            eval_cfg,
            ckpt_metas[0],
            common_val_ids=common_val_ids,
            ref_imu=ref_imu,
            ref_flow=ref_flow,
            ref_audio=ref_audio,
        )

    all_rows: list[dict[str, Any]] = []
    targets_summary: list[dict[str, str]] = []
    resolved_device = rt.device or ("cuda" if torch.cuda.is_available() else "cpu")

    for ckpt_path in ckpt_paths:
        r_name = run_label(ckpt_path)
        targets_summary.append({"kind": "checkpoint", "run": r_name, "checkpoint_name": ckpt_path.name})

        # Phase A: Optional held-out BabyView Stage 2 validation (full learner, then freed).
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
                fallback_audio_dir=ref_audio,
            )
            res_bv = evaluate_babyview_validation(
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
            row_bv = {
                "run": r_name,
                "checkpoint_name": ckpt_path.name,
                "eval_control_arm": bv.control_arm or loaded_full.control_arm,
                "val_n_recordings": n_rec,
                "val_recordings_sha256": rec_sha,
                **res_bv,
            }
            all_rows.append(row_bv)
            print(format_summary_line(row_bv), flush=True)
            del val_loader, loaded_full
            _clear_memory(dev_type)

        # Phase B: Strictly unplugged (CausalVideoEncoder, CausalLanguageEncoder) with learner=None.
        if gr.enabled:
            loaded_s2, language = load_unplugged_stage2_checkpoint(ckpt_path, device=rt.device)
            dev_type = loaded_s2.device.type
            resolved_device = str(loaded_s2.device)
            tok_path = _resolve_stage2_tokenizer_path(eval_cfg, loaded_s2.config)
            tokenizer = load_bpe_tokenizer(tok_path)
            if tokenizer.get_vocab_size() > language.config.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab_size ({tokenizer.get_vocab_size()}) exceeds "
                    f"checkpoint language vocab_size ({language.config.vocab_size})."
                )

            def _record_s2(res: dict[str, Any], _run: str = r_name, _ckpt: str = ckpt_path.name) -> None:
                row = {"run": _run, "checkpoint_name": _ckpt, **res}
                all_rows.append(row)
                print(format_summary_line(row), flush=True)

            if gr.machine_devbench_enabled:
                mdb_cfg = MachineDevBenchConfig(
                    height=gr.height,
                    width=gr.width,
                    styles=gr.styles,
                    lse_temp=gr.lse_temp,
                    batch_size=gr.batch_size,
                    max_trials_per_task=gr.max_trials_per_task,
                    bootstrap_resamples=gr.bootstrap_resamples,
                    seed=rt.seed,
                    use_bf16=eval_cfg.use_bf16,
                )
                _record_s2(
                    evaluate_machine_devbench(
                        loaded_s2,
                        language,
                        tokenizer,
                        Path(gr.machine_devbench_dir),
                        config=mdb_cfg,
                    )
                )
                if gr.stitching_enabled and stitch_calib_imgs is not None:
                    stitch_sources = _resolve_stitch_sources_for_target(
                        gr.stitch_source_checkpoints,
                        target_ckpt=ckpt_path,
                        all_checkpoints=rt.all_checkpoints,
                    )
                    stitch_cfg = StitchBridgeConfig(
                        max_calib_images=gr.stitch_max_calib_images,
                        batch_size=gr.batch_size,
                        seed=rt.seed,
                        use_bf16=eval_cfg.use_bf16,
                    )
                    for src_path in stitch_sources:
                        src_name = run_label(src_path)
                        src_loaded = load_checkpoint(src_path, device=rt.device, vision_only=True)
                        try:
                            _record_s2(
                                evaluate_stitched_machine_devbench(
                                    src_loaded,
                                    loaded_s2,
                                    language,
                                    tokenizer,
                                    stitch_calib_imgs,
                                    Path(gr.machine_devbench_dir),
                                    source_label=src_name,
                                    target_label=r_name,
                                    mdb_config=mdb_cfg,
                                    stitch_config=stitch_cfg,
                                ),
                                _run=f"{src_name}__into__{r_name}",
                                _ckpt=ckpt_path.name,
                            )
                        finally:
                            del src_loaded
                            _clear_memory(dev_type)
                    if gr.stitch_include_random_source:
                        rand_loaded = build_random_vision_baseline(
                            loaded_s2.config, seed=rt.seed, device=rt.device
                        )
                        try:
                            _record_s2(
                                evaluate_stitched_machine_devbench(
                                    rand_loaded,
                                    loaded_s2,
                                    language,
                                    tokenizer,
                                    stitch_calib_imgs,
                                    Path(gr.machine_devbench_dir),
                                    source_label="random_init",
                                    target_label=r_name,
                                    mdb_config=mdb_cfg,
                                    stitch_config=stitch_cfg,
                                ),
                                _run=f"random_init__into__{r_name}",
                                _ckpt=ckpt_path.name,
                            )
                        finally:
                            del rand_loaded
                            _clear_memory(dev_type)

            if gr.zorro_enabled:
                _record_s2(
                    evaluate_zorro(
                        loaded_s2,
                        language,
                        tokenizer,
                        Path(gr.zorro_dir),
                        config=ZorroConfig(
                            batch_size=gr.batch_size,
                            max_pairs_per_task=gr.max_trials_per_task,
                            bootstrap_resamples=gr.bootstrap_resamples,
                            seed=rt.seed,
                            use_bf16=eval_cfg.use_bf16,
                        ),
                    )
                )

            if gr.ltswap_enabled:
                _record_s2(
                    evaluate_ltswap(
                        loaded_s2,
                        language,
                        tokenizer,
                        Path(gr.ltswap_dir),
                        config=LTSwapConfig(
                            batch_size=gr.batch_size,
                            max_pairs_per_task=gr.max_trials_per_task,
                            bootstrap_resamples=gr.bootstrap_resamples,
                            seed=rt.seed,
                            use_bf16=eval_cfg.use_bf16,
                        ),
                    )
                )

            del loaded_s2, language, tokenizer
            _clear_memory(dev_type)

    if write_outputs:
        _write_eval_outputs(
            Path(rt.out_dir),
            eval_cfg=eval_cfg,
            device=resolved_device,
            targets_summary=targets_summary,
            rows=all_rows,
        )

    return all_rows

"""Thin CLI launcher for Stage 1 (World Carving) and Stage 2 (Developmental Joint) training."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nursery.data.stretch_dataset import (
    VALID_CONTROL_ARMS,
    BabyViewStretchDataset,
    configure_worker_threads,
    resolve_tier_cache_paths,
)
from nursery.training.config import load_experiment_config
from nursery.training.distributed import (
    destroy_distributed,
    init_distributed,
    is_distributed,
    is_main_process,
)
from nursery.training.trainer import Trainer, find_latest_resumable_checkpoint


def _worker_init(_worker_id: int) -> None:
    configure_worker_threads()


def resolve_staging_data_overrides(
    staging_root: Path,
    prefix_tier: str | None,
    *,
    manifest_override: Path | None = None,
    existing_data: Any | None = None,
) -> dict[str, str]:
    """Resolve shared media/cache dirs and tier-scoped train-only artifacts for ``prefix_tier``.

    When ``existing_data`` (e.g. ``cfg.data``) is provided, non-empty explicit YAML
    paths are preserved while unset fields default to the staging layout (explicit
    CLI ``manifest_override`` always wins for ``manifest_path``).
    """
    video_dir = staging_root / "videos_compact"
    if not video_dir.is_dir():
        video_dir = staging_root / "videos"
    default_manifest = staging_root / "manifests" / "babyview_nested_prefix_manifest.private.json"
    tier_paths = resolve_tier_cache_paths(staging_root, prefix_tier)
    defaults = {
        "manifest_path": str(manifest_override or default_manifest),
        "video_dir": str(video_dir),
        "imu_cache_dir": str(staging_root / "caches" / "imu_200hz"),
        "flow_cache_dir": str(staging_root / "caches" / "flow_15hz"),
        "transcript_csv": str(staging_root / "transcripts" / "babyview-transcripts-2025.2.csv"),
        "tokenizer_json": str(tier_paths["tokenizer_json"]),
        "imu_stats_json": str(tier_paths["imu_stats_json"]),
        "flow_stats_json": str(tier_paths["flow_stats_json"]),
        "freq_buckets_json": str(tier_paths["freq_buckets_json"]),
    }
    if existing_data is None:
        return defaults
    resolved: dict[str, str] = {}
    for key, val in defaults.items():
        if (key == "manifest_path" and manifest_override is not None) or not getattr(
            existing_data, key, ""
        ):
            resolved[key] = val
    return resolved


def _infinite_batches(
    loader: DataLoader[Any],
    dataset: BabyViewStretchDataset,
    sampler: DistributedSampler[Any] | None,
    *,
    start_epoch: int = 0,
) -> Iterator[dict[str, Any]]:
    epoch = max(0, int(start_epoch))
    while True:
        dataset.set_epoch(epoch)
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _trim_metrics_after_step(metrics_path: Path, max_step: int) -> None:
    """Keep only JSONL metric lines with ``step <= max_step`` after a checkpoint resume."""
    if not metrics_path.is_file():
        return
    kept: list[str] = []
    modified = False
    for raw_line in metrics_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            modified = True
            continue
        step_val = rec.get("step")
        if isinstance(step_val, int) and step_val <= max_step:
            kept.append(stripped)
        else:
            modified = True
    if modified:
        tmp_path = metrics_path.with_suffix(".jsonl.partial")
        tmp_path.write_text(("".join(f"{line}\n" for line in kept)), encoding="utf-8")
        os.replace(tmp_path, metrics_path)


def main(argv: list[str] | None = None) -> int:
    configure_worker_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, default=None, help="Root holding manifests/, videos_compact/, caches/")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--control", type=str, default=None, choices=VALID_CONTROL_ARMS)
    parser.add_argument("--prefix-tier", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--micro-stretches", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--keep-optimizer-states", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from the newest resumable checkpoints/step_* in out_dir if present.",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"data": {}, "model": {}, "optim": {}, "train": {}}
    if args.manifest is not None:
        overrides["data"]["manifest_path"] = str(args.manifest)
    if args.control is not None:
        overrides["data"]["control_arm"] = args.control
    if args.prefix_tier is not None:
        overrides["data"]["prefix_tier"] = args.prefix_tier
    if args.seed is not None:
        overrides["train"]["seed"] = args.seed
    if args.out_dir is not None:
        overrides["train"]["out_dir"] = str(args.out_dir)
    if args.max_steps is not None:
        overrides["optim"]["max_steps"] = args.max_steps
    if args.micro_stretches is not None:
        overrides["train"]["micro_stretches_per_gpu"] = args.micro_stretches
    if args.checkpoint_every is not None:
        overrides["train"]["checkpoint_every"] = args.checkpoint_every
    if args.keep_optimizer_states is not None:
        overrides["train"]["keep_optimizer_states"] = args.keep_optimizer_states
    if args.precision is not None:
        overrides["optim"]["precision"] = args.precision
    if args.grad_checkpointing:
        overrides["model"]["grad_checkpointing"] = True

    cfg = load_experiment_config(args.config, overrides=overrides)
    if args.staging_root is not None:
        overrides["data"].update(
            resolve_staging_data_overrides(
                args.staging_root,
                cfg.data.prefix_tier,
                manifest_override=args.manifest,
                existing_data=cfg.data,
            )
        )
        cfg = load_experiment_config(args.config, overrides=overrides)
    rank, world_size, local_rank = init_distributed()

    try:
        dataset = BabyViewStretchDataset(
            manifest_path=Path(cfg.data.manifest_path),
            video_dir=Path(cfg.data.video_dir),
            imu_cache_dir=Path(cfg.data.imu_cache_dir) if cfg.data.imu_cache_dir else None,
            flow_cache_dir=Path(cfg.data.flow_cache_dir) if cfg.data.flow_cache_dir else None,
            transcript_csv=Path(cfg.data.transcript_csv) if cfg.data.transcript_csv else None,
            tokenizer_json=Path(cfg.data.tokenizer_json) if cfg.data.tokenizer_json else None,
            imu_stats_json=Path(cfg.data.imu_stats_json) if cfg.data.imu_stats_json else None,
            flow_stats_json=Path(cfg.data.flow_stats_json) if cfg.data.flow_stats_json else None,
            freq_buckets_json=Path(cfg.data.freq_buckets_json) if cfg.data.freq_buckets_json else None,
            split="train",
            prefix_tier=cfg.data.prefix_tier,
            config=cfg.data.to_stretch_config(cfg.train.seed),
        )
        if len(dataset) == 0:
            raise RuntimeError("Training dataset contains 0 stretches; verify manifest and cache paths.")
        if cfg.train.stage == "developmental_joint" and dataset.tokenizer is None:
            raise RuntimeError(
                "developmental_joint stage requires a valid train-split BPE tokenizer; "
                f"tokenizer_json={cfg.data.tokenizer_json!r} not found. "
                f"Run scripts/build_caches.py --prefix-tier {cfg.data.prefix_tier} first."
            )

        sampler: DistributedSampler[Any] | None = (
            DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
            if is_distributed()
            else None
        )
        loader = DataLoader(
            dataset,
            batch_size=cfg.train.micro_stretches_per_gpu,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=cfg.data.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
            worker_init_fn=_worker_init,
            persistent_workers=cfg.data.num_workers > 0,
            multiprocessing_context="spawn" if cfg.data.num_workers > 0 else None,
        )
        if len(loader) == 0:
            raise RuntimeError(
                f"Training DataLoader has 0 batches (dataset stretches={len(dataset)}, "
                f"micro_stretches={cfg.train.micro_stretches_per_gpu}, world_size={world_size})."
            )

        out_dir = Path(cfg.train.out_dir)
        resume_ckpt: Path | None = args.resume
        if resume_ckpt is None and args.auto_resume:
            resume_ckpt = find_latest_resumable_checkpoint(out_dir)

        trainer = Trainer(cfg, local_rank=local_rank)
        if resume_ckpt is not None:
            resumed_step = trainer.load_checkpoint(resume_ckpt)
            if is_main_process():
                print(
                    json.dumps({"event": "resumed_checkpoint", "path": str(resume_ckpt), "step": resumed_step}),
                    flush=True,
                )

        metrics_path = out_dir / "metrics.jsonl"
        if is_main_process():
            out_dir.mkdir(parents=True, exist_ok=True)
            if trainer.step > 0:
                _trim_metrics_after_step(metrics_path, trainer.step)
            (out_dir / "resolved_config.json").write_text(
                json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

        start_epoch = (trainer.step * trainer.grad_accum) // max(1, len(loader))
        batch_iter = _infinite_batches(loader, dataset, sampler, start_epoch=start_epoch)
        while trainer.step < cfg.optim.max_steps:
            stats = trainer.train_step(batch_iter)
            if is_main_process() and (
                trainer.step % cfg.train.log_every == 0
                or trainer.step == 1
                or trainer.step == cfg.optim.max_steps
            ):
                line = json.dumps(stats, sort_keys=True)
                print(line, flush=True)
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            if trainer.step % cfg.train.checkpoint_every == 0 or trainer.step == cfg.optim.max_steps:
                trainer.save_checkpoint(out_dir)

        return 0
    finally:
        destroy_distributed()


if __name__ == "__main__":
    raise SystemExit(main())

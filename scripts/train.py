"""Thin CLI launcher for Stage 1 (World Carving) and Stage 2 (Developmental Joint) training."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Sampler

from nursery.data.stretch_dataset import (
    VALID_AUDIO_ARMS,
    VALID_CONTROL_ARMS,
    BabyViewStretchDataset,
    configure_worker_threads,
    resolve_tier_cache_paths,
)
from nursery.training.config import _load_yaml_with_inheritance, load_experiment_config
from nursery.training.distributed import (
    destroy_distributed,
    init_distributed,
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
        "audio_cache_dir": str(staging_root / "caches" / "audio_16khz"),
        "transcript_csv": str(staging_root / "transcripts" / "babyview-transcripts-2025.2.csv"),
        "tokenizer_json": str(tier_paths["tokenizer_json"]),
        "imu_stats_json": str(tier_paths["imu_stats_json"]),
        "flow_stats_json": str(tier_paths["flow_stats_json"]),
        "audio_stats_json": str(tier_paths["audio_stats_json"]),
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


class _ResumableEpochBatchSampler(Sampler[list[int]]):
    """Deterministic epoch-seeded batch sampler supporting single-GPU, DDP, and exact mid-epoch resume."""

    def __init__(
        self,
        dataset_len: int,
        *,
        batch_size: int,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.dataset_len = int(dataset_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.batches_per_epoch = (
            (self.dataset_len // self.world_size // self.batch_size) if self.batch_size > 0 else 0
        )
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, epoch: int, *, start_batch: int = 0) -> None:
        self.epoch = max(0, int(epoch))
        self.start_batch = max(0, min(self.batches_per_epoch, int(start_batch)))

    def __len__(self) -> int:
        return max(0, self.batches_per_epoch - self.start_batch)

    def __iter__(self) -> Iterator[list[int]]:
        if self.batches_per_epoch <= 0:
            return
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.dataset_len, generator=g).tolist()
        samples_per_rank = self.batches_per_epoch * self.batch_size
        total_used = samples_per_rank * self.world_size
        rank_indices = perm[self.rank : total_used : self.world_size]
        for batch_idx in range(self.start_batch, self.batches_per_epoch):
            lo = batch_idx * self.batch_size
            yield rank_indices[lo : lo + self.batch_size]


def _infinite_batches(
    loader: DataLoader[Any],
    dataset: BabyViewStretchDataset,
    batch_sampler: _ResumableEpochBatchSampler,
    *,
    start_epoch: int = 0,
    start_batch_offset: int = 0,
) -> Iterator[dict[str, Any]]:
    epoch = max(0, int(start_epoch))
    offset = max(0, int(start_batch_offset))
    while True:
        dataset.set_epoch(epoch)
        batch_sampler.set_epoch(epoch, start_batch=offset)
        yield from loader
        epoch += 1
        offset = 0


def _trim_metrics_after_step(metrics_path: Path, max_step: int) -> None:
    """Keep only valid JSONL metric lines with ``step <= max_step`` after a restart/resume."""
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
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, metrics_path)


def _verify_resume_compatibility(cfg: Any, resume_ckpt: Path) -> None:
    """Prevent accidental --auto-resume collisions between distinct ablations/arms."""
    meta_path = Path(resume_ckpt) / "meta.json"
    if not meta_path.is_file():
        return
    saved = json.loads(meta_path.read_text(encoding="utf-8")).get("config", {})
    sd, sm, sl, st = (
        saved.get("data", {}),
        saved.get("model", {}),
        saved.get("loss", {}),
        saved.get("train", {}),
    )
    checks = (
        ("train.stage", st.get("stage"), cfg.train.stage),
        ("data.control_arm", sd.get("control_arm"), cfg.data.control_arm),
        ("data.audio_arm", sd.get("audio_arm", "none"), cfg.data.audio_arm),
        ("model.audio_enabled", sm.get("audio_enabled", False), cfg.model.audio_enabled),
        ("model.use_pixel_anchor", sm.get("use_pixel_anchor", False), cfg.model.use_pixel_anchor),
        ("model.use_inverse_head", sm.get("use_inverse_head", False), cfg.model.use_inverse_head),
        ("loss.norton_use_dustbin", sl.get("norton_use_dustbin", True), cfg.loss.norton_use_dustbin),
    )
    for field_name, saved_val, cur_val in checks:
        if saved_val is not None and saved_val != cur_val:
            raise ValueError(
                f"Refusing to resume incompatible checkpoint at {resume_ckpt}: "
                f"{field_name} mismatch (checkpoint={saved_val!r} vs current={cur_val!r}). "
                "Use a distinct --out-dir for each ablation/control arm."
            )


def main(argv: list[str] | None = None) -> int:
    configure_worker_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--staging-root", type=Path, default=None, help="Root holding manifests/, videos_compact/, caches/")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--control", type=str, default=None, choices=VALID_CONTROL_ARMS)
    parser.add_argument("--audio-arm", type=str, default=None, choices=VALID_AUDIO_ARMS)
    parser.add_argument("--prefix-tier", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--micro-stretches", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--keep-optimizer-states", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument(
        "--norton-dustbin",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Toggle Causal Norton dustbin (use --no-norton-dustbin for uniform causal InfoNCE comparison).",
    )
    parser.add_argument("--use-pixel-anchor", action="store_true", help="Enable Pilot Check 1 pixel-patch anchor.")
    parser.add_argument("--pixel-anchor-weight", type=float, default=None)
    parser.add_argument("--use-inverse-head", action="store_true", help="Enable Pilot Check 2 Game ③ inverse head.")
    parser.add_argument("--inverse-weight", type=float, default=None)
    parser.add_argument("--audio-to-video-weight", type=float, default=None)
    parser.add_argument("--video-to-audio-weight", type=float, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from the newest resumable checkpoints/step_* in out_dir if present.",
    )
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"data": {}, "model": {}, "loss": {}, "optim": {}, "train": {}}
    if args.manifest is not None:
        overrides["data"]["manifest_path"] = str(args.manifest)
    if args.control is not None:
        overrides["data"]["control_arm"] = args.control
    if args.audio_arm is not None:
        overrides["data"]["audio_arm"] = args.audio_arm
        if args.audio_arm == "none":
            overrides["model"]["audio_enabled"] = False
            overrides["loss"]["audio_to_video_weight"] = 0.0
            overrides["loss"]["video_to_audio_weight"] = 0.0
        else:
            overrides["model"]["audio_enabled"] = True
            if args.audio_to_video_weight is None and args.video_to_audio_weight is None:
                base_loss = _load_yaml_with_inheritance(Path(args.config)).get("loss", {})
                if (
                    float(base_loss.get("audio_to_video_weight", 0.0)) <= 0.0
                    and float(base_loss.get("video_to_audio_weight", 0.0)) <= 0.0
                ):
                    overrides["loss"]["audio_to_video_weight"] = 0.5
                    overrides["loss"]["video_to_audio_weight"] = 0.5
    if args.audio_to_video_weight is not None:
        overrides["loss"]["audio_to_video_weight"] = float(args.audio_to_video_weight)
    if args.video_to_audio_weight is not None:
        overrides["loss"]["video_to_audio_weight"] = float(args.video_to_audio_weight)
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
    if args.norton_dustbin is not None:
        overrides["loss"]["norton_use_dustbin"] = bool(args.norton_dustbin)
    if args.use_pixel_anchor:
        overrides["model"]["use_pixel_anchor"] = True
        if args.pixel_anchor_weight is None:
            overrides["loss"]["pixel_anchor_weight"] = 0.05
    if args.pixel_anchor_weight is not None:
        overrides["loss"]["pixel_anchor_weight"] = float(args.pixel_anchor_weight)
    if args.use_inverse_head:
        overrides["model"]["use_inverse_head"] = True
        if args.inverse_weight is None:
            overrides["loss"]["inverse_weight"] = 0.10
    if args.inverse_weight is not None:
        overrides["loss"]["inverse_weight"] = float(args.inverse_weight)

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
            audio_cache_dir=Path(cfg.data.audio_cache_dir) if cfg.data.audio_cache_dir else None,
            transcript_csv=Path(cfg.data.transcript_csv) if cfg.data.transcript_csv else None,
            tokenizer_json=Path(cfg.data.tokenizer_json) if cfg.data.tokenizer_json else None,
            imu_stats_json=Path(cfg.data.imu_stats_json) if cfg.data.imu_stats_json else None,
            flow_stats_json=Path(cfg.data.flow_stats_json) if cfg.data.flow_stats_json else None,
            audio_stats_json=Path(cfg.data.audio_stats_json) if cfg.data.audio_stats_json else None,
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
        if (
            dataset.tokenizer is not None
            and cfg.model.language_enabled
            and dataset.tokenizer.get_vocab_size() > cfg.model.vocab_size
        ):
            raise ValueError(
                f"Tokenizer vocab_size ({dataset.tokenizer.get_vocab_size()}) exceeds "
                f"model.vocab_size ({cfg.model.vocab_size})."
            )

        batch_sampler = _ResumableEpochBatchSampler(
            len(dataset),
            batch_size=cfg.train.micro_stretches_per_gpu,
            seed=cfg.train.seed,
            rank=rank,
            world_size=world_size,
        )
        if batch_sampler.batches_per_epoch == 0:
            raise RuntimeError(
                f"Training DataLoader has 0 batches (dataset stretches={len(dataset)}, "
                f"micro_stretches={cfg.train.micro_stretches_per_gpu}, world_size={world_size})."
            )
        loader_gen = torch.Generator()
        loader_gen.manual_seed(cfg.train.seed)
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.data.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=_worker_init,
            generator=loader_gen,
            persistent_workers=cfg.data.num_workers > 0,
            multiprocessing_context="spawn" if cfg.data.num_workers > 0 else None,
        )

        out_dir = Path(cfg.train.out_dir)
        resume_ckpt: Path | None = args.resume
        if resume_ckpt is None and args.auto_resume:
            resume_ckpt = find_latest_resumable_checkpoint(out_dir)
        if resume_ckpt is not None:
            _verify_resume_compatibility(cfg, resume_ckpt)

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
            os.chmod(out_dir, 0o700)
            _trim_metrics_after_step(metrics_path, trainer.step)
            tmp_cfg = out_dir / "resolved_config.json.partial"
            tmp_cfg.write_text(
                json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            os.chmod(tmp_cfg, 0o600)
            os.replace(tmp_cfg, out_dir / "resolved_config.json")

        consumed_batches = trainer.step * trainer.grad_accum
        start_epoch = consumed_batches // batch_sampler.batches_per_epoch
        start_batch_offset = consumed_batches % batch_sampler.batches_per_epoch
        batch_iter = _infinite_batches(
            loader,
            dataset,
            batch_sampler,
            start_epoch=start_epoch,
            start_batch_offset=start_batch_offset,
        )
        while trainer.step < cfg.optim.max_steps:
            stats = trainer.train_step(batch_iter)
            if is_main_process() and (
                trainer.step % cfg.train.log_every == 0
                or trainer.step == 1
                or trainer.step == cfg.optim.max_steps
            ):
                line = json.dumps(stats, sort_keys=True)
                print(line, flush=True)
                new_metrics = not metrics_path.exists()
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                if new_metrics:
                    os.chmod(metrics_path, 0o600)
            if trainer.step % cfg.train.checkpoint_every == 0 or trainer.step == cfg.optim.max_steps:
                trainer.save_checkpoint(out_dir)

        return 0
    finally:
        destroy_distributed()


if __name__ == "__main__":
    raise SystemExit(main())

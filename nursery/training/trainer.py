"""Unified training loop for Stage 1 (World Carving) and Stage 2 (Developmental Joint).

Supports:
- Canonical effective batch layout: ``32 stretches x 8 clips = 256 clips/step``
  via automatic gradient accumulation across single-GPU or multi-GPU DDP runs.
- ``bf16`` mixed precision with hard ``fp32`` loss guards inside SIGReg, SADL,
  Causal Norton, and causal LM cross-entropy.
- Smooth Track 3 (Causal Norton) ramp ``0 -> 1`` over configurable steps.
- Pre-registered Pilot Checks 1–3 (Pixel-Patch Anchor, Game ③ Inverse, and
  word-frequency bucket dustbin rejection telemetry).
- Atomic ``safetensors`` + optimizer checkpoint save/resume.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from nursery.losses.causal_norton import CausalNortonLoss
from nursery.losses.sadl import SADLLoss
from nursery.losses.sigreg import SIGRegLoss
from nursery.models.world_learner import EmbodiedWorldLearner
from nursery.training.config import ExperimentConfig
from nursery.training.distributed import (
    all_reduce_module_grads,
    barrier,
    broadcast_module_params,
    get_world_size,
    is_distributed,
    is_main_process,
)


def compute_cosine_lr(
    step: int,
    *,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr``."""
    if max_steps <= 0:
        return lr
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    denom = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def compute_track3_ramp(step: int, *, start_step: int, end_step: int) -> float:
    """Smooth linear ramp ``0.0 -> 1.0`` for Track 3 (Causal Norton)."""
    if end_step <= start_step:
        return 1.0 if step >= start_step else 0.0
    if step <= start_step:
        return 0.0
    if step >= end_step:
        return 1.0
    return float(step - start_step) / float(end_step - start_step)


_NO_DECAY_TOKEN_PARAMS = frozenset({"mask_token", "null_tokens", "a2v_mask_token", "audio_mask_token"})


def build_param_groups(modules: list[nn.Module], weight_decay: float) -> list[dict[str, Any]]:
    """Split parameters into weight-decayed (2D+ weights) and non-decayed (norms, biases, 1D, special tokens)."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for mod in modules:
        for name, param in mod.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            leaf = name.rsplit(".", 1)[-1]
            is_special_token = leaf in _NO_DECAY_TOKEN_PARAMS or leaf.endswith(
                ("_type_embed", "_pos_embed")
            )
            if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower() or is_special_token:
                no_decay.append(param)
            else:
                decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def compute_grad_accum_steps(
    target_stretches_per_step: int,
    micro_stretches_per_gpu: int,
    world_size: int | None = None,
) -> int:
    """Compute gradient accumulation steps needed to match canonical batch layout."""
    ws = world_size if world_size is not None else get_world_size()
    per_step = max(1, micro_stretches_per_gpu * max(1, ws))
    return max(1, math.ceil(target_stretches_per_step / float(per_step)))


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        k: v.to(device=device, non_blocking=True) if isinstance(v, Tensor) else v
        for k, v in batch.items()
    }


def _safe_float(val: Tensor | float) -> float | None:
    f = float(val.detach().item()) if isinstance(val, Tensor) else float(val)
    return f if math.isfinite(f) else None


_MILESTONE_STEP_RE = re.compile(r"^step_(\d+)$")


def _parse_milestone_step(ckpt_dir: Path) -> int | None:
    match = _MILESTONE_STEP_RE.match(ckpt_dir.name)
    return int(match.group(1)) if match is not None else None


def _mkdir_private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _is_resumable_checkpoint_dir(ckpt_dir: Path) -> bool:
    return (
        ckpt_dir.is_dir()
        and (ckpt_dir / "model.safetensors").is_file()
        and (ckpt_dir / "trainer_state.pt").is_file()
        and (ckpt_dir / "meta.json").is_file()
    )


def find_latest_resumable_checkpoint(out_dir: Path) -> Path | None:
    """Return the newest complete numeric ``checkpoints/step_<N>`` directory with optimizer state."""
    ckpt_root = Path(out_dir) / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for cand in ckpt_root.iterdir():
        step_num = _parse_milestone_step(cand)
        if step_num is not None and _is_resumable_checkpoint_dir(cand):
            candidates.append((step_num, cand))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


class Trainer:
    """Canonical Stage 1 / Stage 2 trainer for ``EmbodiedWorldLearner``."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        device: torch.device | None = None,
        local_rank: int = 0,
    ) -> None:
        config.validate()
        self.config = config
        self.device = device or (
            torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.local_rank = local_rank

        torch.manual_seed(config.train.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.train.seed)

        self.raw_model = EmbodiedWorldLearner(config.model.to_world_learner_config()).to(self.device)
        if is_distributed():
            self.model: nn.Module = DDP(
                self.raw_model,
                device_ids=[local_rank] if self.device.type == "cuda" else None,
                find_unused_parameters=False,
            )
        else:
            self.model = self.raw_model

        lc = config.loss
        self.sigreg = SIGRegLoss(
            num_slices=lc.sigreg_num_slices,
            t_max=lc.sigreg_t_max,
            n_points=lc.sigreg_n_points,
            chunk_slots=lc.sigreg_chunk_slots,
        ).to(self.device)
        self.sadl = SADLLoss(
            mode=lc.sadl_mode,
            output_weight=lc.sadl_output_weight,
            bridge_weight=lc.sadl_bridge_weight,
            ridge=lc.sadl_ridge,
            snr=lc.sadl_snr,
            demand_alpha=lc.sadl_demand_alpha,
        ).to(self.device)

        self.norton: CausalNortonLoss | None = None
        if config.train.stage == "developmental_joint":
            self.norton = CausalNortonLoss(
                align_fraction=lc.norton_align_fraction,
                max_lookback_sec=lc.norton_max_lookback_sec,
                lse_temp=lc.norton_lse_temp,
                sinkhorn_eps=lc.norton_sinkhorn_eps,
                sinkhorn_iters=lc.norton_sinkhorn_iters,
                use_dustbin=lc.norton_use_dustbin,
            ).to(self.device)
            broadcast_module_params(self.norton)

        opt_modules: list[nn.Module] = [self.raw_model]
        if self.norton is not None:
            opt_modules.append(self.norton)
        self.optimizer = torch.optim.AdamW(
            build_param_groups(opt_modules, config.optim.weight_decay),
            lr=config.optim.lr,
            betas=config.optim.betas,
        )

        self.grad_accum = compute_grad_accum_steps(
            config.train.target_stretches_per_step,
            config.train.micro_stretches_per_gpu,
        )
        self.step = 0
        self.use_bf16 = config.optim.precision == "bf16" and self.device.type == "cuda"

    def compute_microbatch_loss(
        self,
        batch: dict[str, Tensor],
        *,
        step: int,
    ) -> tuple[Tensor, dict[str, float | None]]:
        """Run one microbatch forward pass and combine all active tracks + telemetry."""
        lc = self.config.loss
        autocast_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        device_type = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"

        with torch.amp.autocast(device_type=device_type, dtype=autocast_dtype, enabled=self.use_bf16):
            out = self.model(batch)

        loss_g1 = out["loss_game1"].float()
        loss_g2 = out["loss_game2"].float()
        sigreg_scale = float(self.grad_accum)
        loss_sigreg = self.sigreg(out["z_dense"], batch_scale=sigreg_scale)
        sadl_out = self.sadl(
            out["h_dense"],
            out["z_dense"],
            output_loss=loss_sigreg,
            collapse_ref=self.sigreg.collapse_reference(out["z_dense"], batch_scale=sigreg_scale),
        )
        loss_sadl = sadl_out["loss"]

        total = (
            lc.game1_weight * loss_g1
            + lc.game2_weight * loss_g2
            + lc.sigreg_weight * loss_sigreg
            + loss_sadl
        )

        z_tgt = out["z_target"].detach().float()
        target_z_std = (
            z_tgt.std(dim=0, unbiased=False).mean()
            if z_tgt.shape[0] >= 2
            else torch.zeros((), device=z_tgt.device, dtype=torch.float32)
        )

        metrics: dict[str, float | None] = {
            "loss_game1": _safe_float(loss_g1),
            "loss_game2": _safe_float(loss_g2),
            "loss_sigreg": _safe_float(loss_sigreg),
            "loss_sadl": _safe_float(loss_sadl),
            "sadl_output_penalty": _safe_float(sadl_out["output_penalty"]),
            "sadl_bridge_penalty": _safe_float(sadl_out["bridge_penalty"]),
            "sadl_supply_h": _safe_float(sadl_out["supply_h"]),
            "sadl_n_samples": _safe_float(sadl_out["n_samples"]),
            "target_z_std": _safe_float(target_z_std),
        }

        if "loss_pixel_anchor" in out:
            l_pix = out["loss_pixel_anchor"].float()
            total = total + lc.pixel_anchor_weight * l_pix
            if lc.pixel_anchor_weight > 0.0:
                metrics["loss_pixel_anchor"] = _safe_float(l_pix)

        if "loss_inverse" in out:
            l_inv = out["loss_inverse"].float()
            total = total + lc.inverse_weight * l_inv
            if lc.inverse_weight > 0.0:
                metrics["loss_inverse"] = _safe_float(l_inv)

        if "loss_audio_to_video" in out:
            l_a2v = out["loss_audio_to_video"].float()
            total = total + lc.audio_to_video_weight * l_a2v
            if lc.audio_to_video_weight > 0.0:
                metrics["loss_audio_to_video"] = _safe_float(l_a2v)

        if "loss_video_to_audio" in out:
            l_v2a = out["loss_video_to_audio"].float()
            total = total + lc.video_to_audio_weight * l_v2a
            if lc.video_to_audio_weight > 0.0:
                metrics["loss_video_to_audio"] = _safe_float(l_v2a)

        if "z_audio" in out:
            z_aud = out["z_audio"]
            loss_aud_sig = self.sigreg(z_aud, batch_scale=sigreg_scale)
            total = total + lc.sigreg_weight * loss_aud_sig
            if "h_audio" in out:
                aud_sadl_out = self.sadl(
                    out["h_audio"],
                    z_aud,
                    output_loss=loss_aud_sig,
                    collapse_ref=self.sigreg.collapse_reference(z_aud, batch_scale=sigreg_scale),
                )
                total = total + aud_sadl_out["loss"]
                metrics["loss_audio_sadl"] = _safe_float(aud_sadl_out["loss"])
                metrics["audio_sadl_supply_h"] = _safe_float(aud_sadl_out["supply_h"])
            z_aud_det = z_aud.detach().float()
            aud_std = (
                z_aud_det.std(dim=0, unbiased=False).mean()
                if z_aud_det.shape[0] >= 2
                else torch.zeros((), device=z_aud_det.device, dtype=torch.float32)
            )
            metrics["loss_audio_sigreg"] = _safe_float(loss_aud_sig)
            metrics["audio_z_std"] = _safe_float(aud_std)

        if self.config.train.stage == "world_carving":
            # Keep vision.align_proj in the autograd graph with exact zero gradient
            # so DDP (find_unused_parameters=False) completes reduction cleanly
            # while preserving identical checkpoint keys between Stage 1 and Stage 2.
            total = total + 0.0 * out["clip_embed"].float().sum()
        elif self.config.train.stage == "developmental_joint":
            # Track 2: Pure Causal LM (100% from Step 0 -> End).
            l_lm = out["lm_loss"].float()
            total = total + lc.lm_weight * l_lm
            metrics["loss_lm"] = _safe_float(l_lm)

            # Track 3: Causal Norton with smooth 0 -> 1 ramp.
            if self.norton is not None:
                ramp = compute_track3_ramp(
                    step,
                    start_step=lc.norton_ramp_start_step,
                    end_step=lc.norton_ramp_end_step,
                )
                norton_out = self.norton(
                    clip_embed=out["clip_embed_stretch"],
                    token_align=out["token_align"],
                    utt_tokens=batch["utt_tokens"],
                    clip_end_sec=batch["clip_end_sec"],
                    utt_onset_sec=batch["utt_onset_sec"],
                    utt_valid=batch["utt_valid"],
                    utt_freq_bucket=batch.get("utt_freq_bucket"),
                )
                l_norton = norton_out["loss"]
                total = total + (lc.norton_weight * ramp) * l_norton
                metrics["loss_norton"] = _safe_float(l_norton)
                metrics["norton_ramp"] = ramp
                metrics["norton_tau"] = _safe_float(norton_out["tau"])
                metrics["norton_align_mass"] = _safe_float(norton_out["mean_align_mass"])
                metrics["norton_valid_utts"] = _safe_float(norton_out["n_valid_utts"])
                metrics["pilot3_reject_overall"] = _safe_float(norton_out["dustbin_reject_rate_overall"])
                metrics["pilot3_reject_frequent"] = _safe_float(norton_out["dustbin_reject_rate_frequent"])
                metrics["pilot3_reject_medium"] = _safe_float(norton_out["dustbin_reject_rate_medium"])
                metrics["pilot3_reject_rare"] = _safe_float(norton_out["dustbin_reject_rate_rare"])

        metrics["loss_total"] = _safe_float(total)
        return total, metrics

    def _measure_target_pixel_sensitivity(self, frames: Tensor) -> dict[str, float | None]:
        """Run RNG-free counterfactual Frame-K swap & pitch-black diagnostic probes.

        Holds past frames ``0 .. K-2`` bit-identically fixed while:
        1. Swapping target frame ``K-1`` across distinct stretches/rooms in the batch
           (``target_swap_cos`` = ``cos(Z_K_orig, Z_K_swapped_room)``).
        2. Turning target frame ``K-1`` pitch black (``-1.0`` in ``[-1, 1]`` RGB scale,
           ``target_black_cos`` = ``cos(Z_K_orig, Z_K_black)``).

        Healthy pixel-sensitive representations stay near ``0.0`` on swapped rooms;
        either a past-frame copy shortcut or constant-offset collapse drives ``cos -> 1.0``.
        """
        bsz, m_clips, k_frames, ch, height, width = frames.shape
        if bsz >= 2:
            # Prefer 1 clip per stretch so swapped Frame K comes from a different recording/room.
            probe = frames[:, 0]
        else:
            probe = frames.reshape(bsz * m_clips, k_frames, ch, height, width)[:8]

        swapped = probe.clone()
        if probe.shape[0] >= 2:
            swapped[:, -1] = torch.roll(probe[:, -1], shifts=1, dims=0)
        else:
            swapped[:, -1] = -probe[:, -1]

        black = probe.clone()
        black[:, -1] = -1.0

        autocast_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        device_type = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"
        was_training = self.raw_model.vision.training
        self.raw_model.vision.eval()
        try:
            with (
                torch.no_grad(),
                torch.amp.autocast(device_type=device_type, dtype=autocast_dtype, enabled=self.use_bf16),
            ):
                z_orig = self.raw_model.extract_prediction_target(probe)["z"].float()
                z_swap = self.raw_model.extract_prediction_target(swapped)["z"].float()
                z_blk = self.raw_model.extract_prediction_target(black)["z"].float()
        finally:
            self.raw_model.vision.train(was_training)

        swap_cos = F.cosine_similarity(z_orig, z_swap, dim=-1, eps=1e-8).mean()
        black_cos = F.cosine_similarity(z_orig, z_blk, dim=-1, eps=1e-8).mean()
        return {
            "target_swap_cos": _safe_float(swap_cos),
            "target_black_cos": _safe_float(black_cos),
        }

    def train_step(self, microbatch_iter: Iterator[dict[str, Any]]) -> dict[str, Any]:
        """Execute one full optimizer step across ``grad_accum`` microbatches."""
        self.model.train()
        if self.norton is not None:
            self.norton.train()

        t0 = time.monotonic()
        lr = compute_cosine_lr(
            self.step,
            lr=self.config.optim.lr,
            min_lr=self.config.optim.min_lr,
            warmup_steps=self.config.optim.warmup_steps,
            max_steps=self.config.optim.max_steps,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        self.optimizer.zero_grad(set_to_none=True)
        accum_metrics: dict[str, list[float]] = {}
        total_clips = 0
        last_frames: Tensor | None = None

        for micro_idx in range(self.grad_accum):
            batch = _move_batch(next(microbatch_iter), self.device)
            last_frames = batch["frames"]
            bsz, m_clips = int(batch["frames"].shape[0]), int(batch["frames"].shape[1])
            total_clips += bsz * m_clips * get_world_size()

            is_last = micro_idx == self.grad_accum - 1
            sync_ctx = (
                self.model.no_sync()
                if (is_distributed() and not is_last and hasattr(self.model, "no_sync"))
                else _NullContext()
            )
            with sync_ctx:
                loss, metrics = self.compute_microbatch_loss(batch, step=self.step)
                (loss / float(self.grad_accum)).backward()

            for k, v in metrics.items():
                if v is not None:
                    accum_metrics.setdefault(k, []).append(v)

        if self.norton is not None:
            all_reduce_module_grads(self.norton)

        all_params = [p for g in self.optimizer.param_groups for p in g["params"]]
        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, self.config.optim.grad_clip_norm)
        self.optimizer.step()
        self.step += 1

        probe_metrics = (
            self._measure_target_pixel_sensitivity(last_frames) if last_frames is not None else {}
        )

        summary: dict[str, Any] = {
            "step": self.step,
            "lr": lr,
            "grad_norm": _safe_float(grad_norm),
            "clips_this_step": total_clips,
            "step_sec": round(time.monotonic() - t0, 4),
        }
        for k, vals in accum_metrics.items():
            summary[k] = round(sum(vals) / float(len(vals)), 6)
        for k, v in probe_metrics.items():
            if v is not None:
                summary[k] = round(v, 6)
        return summary

    def save_checkpoint(self, out_dir: Path, tag: str | None = None) -> Path:
        """Atomically save model weights (safetensors), optimizer/RNG state, and metadata."""
        out_root = Path(out_dir)
        ckpt_root = out_root / "checkpoints"
        ckpt_dir = ckpt_root / (tag or f"step_{self.step:07d}")
        if not is_main_process():
            barrier()
            return ckpt_dir
        _mkdir_private(out_root)
        _mkdir_private(ckpt_root)
        _mkdir_private(ckpt_dir)

        # Save model weights cleanly without weight-tying duplication errors in safetensors.
        model_sd = {k: v.detach().cpu().contiguous() for k, v in self.raw_model.state_dict().items()}
        if "language.lm_head.weight" in model_sd and "language.tok_emb.weight" in model_sd:
            model_sd.pop("language.lm_head.weight")
        tmp_model = ckpt_dir / "model.safetensors.partial"
        save_safetensors(model_sd, str(tmp_model))
        os.chmod(tmp_model, 0o600)
        os.replace(tmp_model, ckpt_dir / "model.safetensors")

        rng_state: dict[str, Tensor] = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda" and torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state(self.device)

        extra_state: dict[str, Any] = {
            "step": self.step,
            "optimizer": self.optimizer.state_dict(),
            "rng_state": rng_state,
        }
        if self.norton is not None:
            extra_state["norton"] = self.norton.state_dict()
        tmp_opt = ckpt_dir / "trainer_state.pt.partial"
        torch.save(extra_state, tmp_opt)
        os.chmod(tmp_opt, 0o600)
        os.replace(tmp_opt, ckpt_dir / "trainer_state.pt")

        meta: dict[str, Any] = {
            "step": self.step,
            "config": self.config.to_dict(),
        }
        if self.norton is not None:
            meta["norton"] = {"log_scale": float(self.norton.log_scale.detach().cpu().item())}
        tmp_meta = ckpt_dir / "meta.json.partial"
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(tmp_meta, 0o600)
        os.replace(tmp_meta, ckpt_dir / "meta.json")

        keep_opt = self.config.train.keep_optimizer_states
        if tag is None and keep_opt > 0:
            resumable_steps: list[tuple[int, Path]] = []
            for cand in ckpt_root.iterdir():
                step_num = _parse_milestone_step(cand)
                if step_num is not None and _is_resumable_checkpoint_dir(cand):
                    resumable_steps.append((step_num, cand))
            resumable_steps.sort(key=lambda item: item[0])
            for _, old_dir in resumable_steps[:-keep_opt]:
                (old_dir / "trainer_state.pt").unlink(missing_ok=True)

        barrier()
        return ckpt_dir

    def load_checkpoint(self, ckpt_dir: Path) -> int:
        """Restore model weights, Norton state, optimizer/RNG state, and global step."""
        ckpt_dir = Path(ckpt_dir)
        state_path = ckpt_dir / "trainer_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Optimizer state missing at {state_path}; milestone checkpoints prune trainer_state.pt "
                "when keep_optimizer_states > 0. Resume from the latest resumable step_* checkpoint."
            )
        model_sd = load_safetensors(str(ckpt_dir / "model.safetensors"), device="cpu")
        if self.raw_model.language is not None and "language.tok_emb.weight" in model_sd:
            model_sd["language.lm_head.weight"] = model_sd["language.tok_emb.weight"]
        self.raw_model.load_state_dict(model_sd, strict=True)
        if self.raw_model.language is not None:
            self.raw_model.language.lm_head.weight = self.raw_model.language.tok_emb.weight

        state = torch.load(state_path, map_location="cpu", weights_only=True)
        self.step = int(state["step"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.norton is not None and "norton" in state:
            self.norton.load_state_dict(state["norton"])

        fallback_seed = (self.config.train.seed + self.step * 100_003 + self.local_rank) & 0x7FFF_FFFF
        rng_state = state.get("rng_state")
        restored_cpu = False
        restored_cuda = False
        if isinstance(rng_state, dict):
            cpu_rng = rng_state.get("cpu")
            if isinstance(cpu_rng, Tensor) and cpu_rng.dtype == torch.uint8:
                try:
                    torch.set_rng_state(cpu_rng.cpu())
                    restored_cpu = True
                except RuntimeError:
                    restored_cpu = False
            cuda_rng = rng_state.get("cuda")
            if (
                self.device.type == "cuda"
                and torch.cuda.is_available()
                and isinstance(cuda_rng, Tensor)
                and cuda_rng.dtype == torch.uint8
            ):
                try:
                    torch.cuda.set_rng_state(cuda_rng.cpu(), device=self.device)
                    restored_cuda = True
                except RuntimeError:
                    restored_cuda = False
        if not restored_cpu:
            torch.manual_seed(fallback_seed)
        if self.device.type == "cuda" and torch.cuda.is_available() and not restored_cuda:
            torch.cuda.manual_seed_all(fallback_seed)

        return self.step


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None

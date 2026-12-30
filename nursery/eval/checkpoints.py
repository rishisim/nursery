"""Shared checkpoint loading, VisionBackbone protocol, preprocessing, and feature extraction.

Supports:
- Full ``EmbodiedWorldLearner`` loading (for held-out BabyView validation losses and
  action-counterfactual diagnostics),
- Strictly unplugged ``CausalVideoEncoder`` loading (loading only ``vision.*``
  weights so the predictor and action encoder are physically absent at eval time),
- Step-0 randomly initialized ``CausalVideoEncoder`` baselines, and
- Any external frozen vision backbone (e.g. ``babyview-dino-vitb16``) via the
  lightweight ``VisionBackbone`` structural protocol.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch import Tensor, nn

from nursery.models.vision import CausalVideoEncoder
from nursery.models.world_learner import EmbodiedWorldLearner
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)

EncodingMode = Literal["single_frame", "multi_frame"]
FeatureSpace = Literal["h", "z"]

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")


@runtime_checkable
class VisionBackbone(Protocol):
    """Minimal structural interface satisfied by CausalVideoEncoder and external ViT adapters."""

    def eval(self) -> Any: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...

    def encode_image_zero_shot(self, images: Tensor) -> dict[str, Tensor]: ...

    def encode_dense(self, frames: Tensor) -> dict[str, Tensor]: ...


def compute_frame_views_seen(step: int, cfg: ExperimentConfig) -> int:
    """Compute exact training frame views seen (``step * stretches * clips * frames``)."""
    return int(
        max(0, int(step))
        * cfg.train.target_stretches_per_step
        * cfg.data.clips_per_stretch
        * cfg.data.frames_per_clip
    )


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Metadata and modules loaded from a Nursery checkpoint or compatible vision backbone."""

    checkpoint_dir: Path | None
    step: int
    config: ExperimentConfig
    vision: VisionBackbone
    learner: EmbodiedWorldLearner | None
    device: torch.device
    control_arm_override: str | None = None
    prefix_tier_override: str | None = None
    seed_override: int | None = None
    patch_size_override: int | None = None
    frame_views_seen_override: int | None = None
    has_frame_views_override: bool = False

    @property
    def control_arm(self) -> str:
        return self.control_arm_override if self.control_arm_override is not None else self.config.data.control_arm

    @property
    def prefix_tier(self) -> str:
        return self.prefix_tier_override if self.prefix_tier_override is not None else self.config.data.prefix_tier

    @property
    def seed(self) -> int:
        return self.seed_override if self.seed_override is not None else self.config.train.seed

    @property
    def patch_size(self) -> int:
        return self.patch_size_override if self.patch_size_override is not None else self.config.model.patch_size

    @property
    def frame_views_seen(self) -> int | None:
        if self.has_frame_views_override:
            return self.frame_views_seen_override
        return compute_frame_views_seen(self.step, self.config)

    def metadata_fields(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "frame_views_seen": self.frame_views_seen,
            "control_arm": self.control_arm,
            "prefix_tier": self.prefix_tier,
            "seed": self.seed,
        }


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_backbone_device(vision: VisionBackbone) -> torch.device:
    first_param = next(vision.parameters(), None)
    if first_param is not None:
        return first_param.device
    dev = getattr(vision, "device", None)
    return torch.device(dev) if dev is not None else torch.device("cpu")


def _dataclass_from_dict(cls: type[Any], raw: dict[str, Any] | None, *, strict: bool = False) -> Any:
    if not raw:
        return cls()
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    if strict:
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return cls(**filtered)


def experiment_config_from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    """Reconstruct a validated ``ExperimentConfig`` from ``meta.json['config']``."""
    optim_raw = dict(raw.get("optim", {}))
    if "betas" in optim_raw and isinstance(optim_raw["betas"], list):
        optim_raw["betas"] = (float(optim_raw["betas"][0]), float(optim_raw["betas"][1]))
    cfg = ExperimentConfig(
        data=_dataclass_from_dict(DataConfig, raw.get("data")),
        model=_dataclass_from_dict(ModelConfig, raw.get("model"), strict=True),
        loss=_dataclass_from_dict(LossConfig, raw.get("loss")),
        optim=_dataclass_from_dict(OptimConfig, optim_raw),
        train=_dataclass_from_dict(TrainConfig, raw.get("train")),
    )
    cfg.validate()
    return cfg


def parse_checkpoint_step(ckpt_dir: Path) -> int | None:
    """Extract numeric step from ``step_<N>`` directory name, or ``None``."""
    match = _STEP_DIR_RE.match(Path(ckpt_dir).name)
    return int(match.group(1)) if match is not None else None


def is_eval_checkpoint_dir(path: Path) -> bool:
    """Return True if ``path`` contains ``model.safetensors`` and ``meta.json``."""
    p = Path(path)
    return p.is_dir() and (p / "model.safetensors").is_file() and (p / "meta.json").is_file()


def discover_checkpoints(path: Path, *, latest_only: bool = False) -> list[Path]:
    """Discover sorted evaluation checkpoints from a checkpoint dir or run dir."""
    root = Path(path)
    if is_eval_checkpoint_dir(root):
        return [root]

    ckpt_root = root / "checkpoints" if (root / "checkpoints").is_dir() else root
    if not ckpt_root.is_dir():
        raise FileNotFoundError("Checkpoint directory not found")

    found: list[tuple[int, str, Path]] = []
    for cand in ckpt_root.iterdir():
        if not is_eval_checkpoint_dir(cand):
            continue
        step_num = parse_checkpoint_step(cand)
        if step_num is None:
            meta = json.loads((cand / "meta.json").read_text(encoding="utf-8"))
            step_num = int(meta.get("step", -1))
        found.append((step_num, cand.name, cand))

    if not found:
        raise FileNotFoundError("No valid checkpoints (model.safetensors + meta.json) found")

    found.sort(key=lambda item: (item[0], item[1]))
    ordered = [item[2] for item in found]
    return [ordered[-1]] if latest_only else ordered


def load_checkpoint(
    ckpt_dir: Path,
    *,
    device: torch.device | str | None = None,
    vision_only: bool = True,
) -> LoadedCheckpoint:
    """Load a Nursery checkpoint in eval mode.

    When ``vision_only=True`` (default), instantiates ONLY ``CausalVideoEncoder``
    so predictor and action encoder weights are physically absent from memory/VRAM.
    """
    ckpt_path = Path(ckpt_dir)
    if not is_eval_checkpoint_dir(ckpt_path):
        raise FileNotFoundError("Expected checkpoint directory with model.safetensors and meta.json")

    dev = _resolve_device(device)
    meta = json.loads((ckpt_path / "meta.json").read_text(encoding="utf-8"))
    step = int(meta["step"])
    cfg = experiment_config_from_dict(meta["config"])
    world_cfg = cfg.model.to_world_learner_config()
    raw_sd = load_safetensors(str(ckpt_path / "model.safetensors"), device="cpu")

    if vision_only:
        vision_sd = {k[len("vision.") :]: v for k, v in raw_sd.items() if k.startswith("vision.")}
        if not vision_sd:
            raise KeyError("No 'vision.*' weights found in checkpoint")
        vision = CausalVideoEncoder(world_cfg.vision)
        vision.load_state_dict(vision_sd, strict=True)
        vision.to(dev).eval()
        for param in vision.parameters():
            param.requires_grad_(False)
        return LoadedCheckpoint(
            checkpoint_dir=ckpt_path,
            step=step,
            config=cfg,
            vision=vision,
            learner=None,
            device=dev,
        )

    learner = EmbodiedWorldLearner(world_cfg)
    model_sd = dict(raw_sd)
    if learner.language is not None and "language.tok_emb.weight" in model_sd:
        model_sd["language.lm_head.weight"] = model_sd["language.tok_emb.weight"]
    learner.load_state_dict(model_sd, strict=True)
    if learner.language is not None:
        learner.language.lm_head.weight = learner.language.tok_emb.weight
    learner.to(dev).eval()
    for param in learner.parameters():
        param.requires_grad_(False)
    return LoadedCheckpoint(
        checkpoint_dir=ckpt_path,
        step=step,
        config=cfg,
        vision=learner.vision,
        learner=learner,
        device=dev,
    )


def build_random_vision_baseline(
    config: ExperimentConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> LoadedCheckpoint:
    """Construct a deterministic Step-0 randomly initialized unplugged ``CausalVideoEncoder``."""
    cfg = config or ExperimentConfig()
    dev = _resolve_device(device)
    world_cfg = cfg.model.to_world_learner_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        vision = CausalVideoEncoder(world_cfg.vision)
    vision.to(dev).eval()
    for param in vision.parameters():
        param.requires_grad_(False)
    return LoadedCheckpoint(
        checkpoint_dir=None,
        step=0,
        config=cfg,
        vision=vision,
        learner=None,
        device=dev,
        control_arm_override="random_init",
        prefix_tier_override="none",
        seed_override=int(seed),
    )


def wrap_vision_backbone(
    vision: VisionBackbone,
    *,
    control_arm: str,
    patch_size: int = 16,
    step: int = 0,
    frame_views_seen: int | None = None,
    frames_per_clip: int = 6,
    prefix_tier: str = "external",
    seed: int = 0,
    device: torch.device | str | None = None,
) -> LoadedCheckpoint:
    """Wrap any external ``VisionBackbone`` (e.g. ``babyview-dino-vitb16``) for shared evaluation."""
    if not isinstance(vision, VisionBackbone):
        raise TypeError(f"{type(vision).__name__} does not satisfy the VisionBackbone protocol")
    vision.eval()
    for param in vision.parameters():
        param.requires_grad_(False)
    dev = _resolve_device(device) if device is not None else _resolve_backbone_device(vision)
    cfg = ExperimentConfig(
        data=DataConfig(frames_per_clip=frames_per_clip),
        model=ModelConfig(patch_size=patch_size),
        train=TrainConfig(seed=seed),
    )
    return LoadedCheckpoint(
        checkpoint_dir=None,
        step=int(step),
        config=cfg,
        vision=vision,
        learner=None,
        device=dev,
        control_arm_override=control_arm,
        prefix_tier_override=prefix_tier,
        seed_override=int(seed),
        patch_size_override=int(patch_size),
        frame_views_seen_override=int(frame_views_seen) if frame_views_seen is not None else None,
        has_frame_views_override=True,
    )


def _to_writable_tensor(arr: np.ndarray) -> Tensor:
    contig = np.ascontiguousarray(arr)
    if not contig.flags.writeable:
        contig = contig.copy()
    return torch.from_numpy(contig)


def preprocess_rgb_frames(
    frames: np.ndarray | Tensor,
    *,
    height: int,
    width: int,
    patch_size: int = 16,
    input_range: Literal["auto", "uint8", "0_1", "-1_1"] = "auto",
) -> Tensor:
    """Resize RGB image(s) to ``(height, width)`` and normalize to ``[-1, 1]`` float32."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Target size must be positive, got ({height}, {width})")
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"Target size ({height}x{width}) must be divisible by patch_size={patch_size}")

    arr = _to_writable_tensor(frames) if isinstance(frames, np.ndarray) else frames
    if arr.ndim == 3:
        if arr.shape[-1] == 3:
            arr = arr.unsqueeze(0).permute(0, 3, 1, 2)
        elif arr.shape[0] == 3:
            arr = arr.unsqueeze(0)
        else:
            raise ValueError(f"Ambiguous 3D RGB shape {tuple(arr.shape)}; expected (H,W,3) or (3,H,W)")
    elif arr.ndim == 4:
        if arr.shape[-1] == 3 and arr.shape[1] != 3:
            arr = arr.permute(0, 3, 1, 2)
        elif arr.shape[1] != 3:
            raise ValueError(f"Expected 4D RGB shape (N,H,W,3) or (N,3,H,W), got {tuple(arr.shape)}")
    else:
        raise ValueError(f"Expected 3D or 4D frames, got {tuple(arr.shape)}")

    if input_range not in ("auto", "uint8", "0_1", "-1_1"):
        raise ValueError(f"Unsupported input_range={input_range!r}")

    if input_range == "uint8" or (input_range == "auto" and arr.dtype == torch.uint8):
        x = arr.to(dtype=torch.float32) / 127.5 - 1.0
    elif input_range == "0_1":
        x = arr.to(dtype=torch.float32) * 2.0 - 1.0
    elif input_range == "-1_1":
        x = arr.to(dtype=torch.float32)
    else:
        x = arr.to(dtype=torch.float32)
        if x.numel() > 0:
            x_min = float(x.min().item())
            x_max = float(x.max().item())
            if x_max > 1.5:
                x = x / 127.5 - 1.0
            elif x_min >= 0.0 and x_max <= 1.0:
                x = x * 2.0 - 1.0
            elif x_min < -1.05 or x_max > 1.05:
                raise ValueError(
                    f"Unexpected float RGB range [{x_min:.3f}, {x_max:.3f}]; "
                    "expected uint8 [0,255], float [0,1], or float [-1,1]."
                )

    if x.shape[2] != height or x.shape[3] != width:
        x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def extract_image_patch_features(
    vision: VisionBackbone,
    images: Tensor,
    *,
    feature_space: FeatureSpace = "h",
    batch_size: int = 32,
    use_bf16: bool = True,
) -> Tensor:
    """Extract unplugged single-frame patch features ``(N, H_p, W_p, D)`` in float32."""
    if feature_space not in ("h", "z"):
        raise ValueError(f"feature_space must be 'h' or 'z', got {feature_space!r}")
    if images.ndim != 4:
        raise ValueError(f"Expected 4D images (N, 3, H, W), got {tuple(images.shape)}")
    if images.shape[0] == 0:
        raise ValueError("images batch must be non-empty")

    device = _resolve_backbone_device(vision)
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"
    chunks: list[Tensor] = []

    for start in range(0, images.shape[0], max(1, batch_size)):
        batch = images[start : start + batch_size].to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = vision.encode_image_zero_shot(batch)
        feats = out[feature_space].float()
        gh = int(out["grid_hw"][0].item())
        gw = int(out["grid_hw"][1].item())
        chunks.append(feats.reshape(batch.shape[0], gh, gw, -1).cpu())

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def extract_video_patch_features(
    vision: VisionBackbone,
    frames: Tensor,
    *,
    encoding_mode: EncodingMode = "multi_frame",
    clip_len: int = 6,
    feature_space: FeatureSpace = "h",
    batch_size: int = 16,
    use_bf16: bool = True,
) -> Tensor:
    """Extract per-frame patch features ``(T, H_p, W_p, D)`` for a video in float32."""
    if frames.ndim != 4:
        raise ValueError(f"Expected 4D video frames (T, 3, H, W), got {tuple(frames.shape)}")
    t_total = int(frames.shape[0])
    if t_total == 0:
        raise ValueError("Video frames must be non-empty")
    if feature_space not in ("h", "z"):
        raise ValueError(f"feature_space must be 'h' or 'z', got {feature_space!r}")
    if clip_len < 1:
        raise ValueError(f"clip_len must be >= 1, got {clip_len}")

    if encoding_mode == "single_frame" or clip_len <= 1 or t_total == 1:
        return extract_image_patch_features(
            vision,
            frames,
            feature_space=feature_space,
            batch_size=batch_size,
            use_bf16=use_bf16,
        )
    if encoding_mode != "multi_frame":
        raise ValueError(f"encoding_mode must be 'single_frame' or 'multi_frame', got {encoding_mode!r}")

    device = _resolve_backbone_device(vision)
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"

    k_init = min(t_total, clip_len)
    init_clip = frames[:k_init].unsqueeze(0).to(device=device, non_blocking=True)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        init_out = vision.encode_dense(init_clip)
    gh = int(init_out["grid_hw"][0].item())
    gw = int(init_out["grid_hw"][1].item())
    prefix_feats = init_out[feature_space][0].float().reshape(k_init, gh, gw, -1).cpu()

    if t_total <= clip_len:
        return prefix_feats

    tail_chunks: list[Tensor] = [prefix_feats]
    tail_indices = list(range(clip_len, t_total))
    step_bsz = max(1, batch_size)
    for start in range(0, len(tail_indices), step_bsz):
        idx_chunk = tail_indices[start : start + step_bsz]
        clips = torch.stack([frames[t - clip_len + 1 : t + 1] for t in idx_chunk], dim=0)
        clips = clips.to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = vision.encode_dense(clips)
        last_feats = out[feature_space][:, -1].float().reshape(len(idx_chunk), gh, gw, -1).cpu()
        tail_chunks.append(last_feats)

    return torch.cat(tail_chunks, dim=0)

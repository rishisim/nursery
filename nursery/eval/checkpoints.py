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
import inspect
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

from nursery.models.language import CausalLanguageEncoder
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
FeatureNorm = Literal["none", "layernorm"]

_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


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
    norton_log_scale: float | None = None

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


def _read_saved_norton_log_scale(ckpt_path: Path, meta: dict[str, Any]) -> float | None:
    norton_meta = meta.get("norton")
    if isinstance(norton_meta, dict) and "log_scale" in norton_meta:
        return float(norton_meta["log_scale"])
    state_path = ckpt_path / "trainer_state.pt"
    if state_path.is_file():
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            norton_sd = state.get("norton") if isinstance(state, dict) else None
            if isinstance(norton_sd, dict) and "log_scale" in norton_sd:
                val = norton_sd["log_scale"]
                return float(val.detach().cpu().item() if isinstance(val, Tensor) else val)
        except Exception:  # noqa: BLE001
            return None
    return None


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
    norton_log_scale = _read_saved_norton_log_scale(ckpt_path, meta)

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
            norton_log_scale=norton_log_scale,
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
        norton_log_scale=norton_log_scale,
    )


def load_unplugged_stage2_checkpoint(
    ckpt_dir: Path,
    *,
    device: torch.device | str | None = None,
) -> tuple[LoadedCheckpoint, CausalLanguageEncoder]:
    """Load ONLY ``vision.*`` and ``language.*`` weights (predictor & action encoder absent)."""
    ckpt_path = Path(ckpt_dir)
    if not is_eval_checkpoint_dir(ckpt_path):
        raise FileNotFoundError("Expected checkpoint directory with model.safetensors and meta.json")

    dev = _resolve_device(device)
    meta = json.loads((ckpt_path / "meta.json").read_text(encoding="utf-8"))
    step = int(meta["step"])
    cfg = experiment_config_from_dict(meta["config"])
    world_cfg = cfg.model.to_world_learner_config()
    if world_cfg.language is None:
        raise ValueError("Stage 2 language evaluation requires a checkpoint with model.language_enabled=True")

    raw_sd = load_safetensors(str(ckpt_path / "model.safetensors"), device="cpu")
    vision_sd = {k[len("vision.") :]: v for k, v in raw_sd.items() if k.startswith("vision.")}
    lang_sd = {k[len("language.") :]: v for k, v in raw_sd.items() if k.startswith("language.")}
    if not vision_sd or not lang_sd:
        raise KeyError("Expected both 'vision.*' and 'language.*' weights in Stage 2 checkpoint")

    vision = CausalVideoEncoder(world_cfg.vision)
    vision.load_state_dict(vision_sd, strict=True)
    vision.to(dev).eval()
    for param in vision.parameters():
        param.requires_grad_(False)

    if "tok_emb.weight" in lang_sd:
        lang_sd["lm_head.weight"] = lang_sd["tok_emb.weight"]
    language = CausalLanguageEncoder(world_cfg.language)
    language.load_state_dict(lang_sd, strict=True)
    language.lm_head.weight = language.tok_emb.weight
    language.to(dev).eval()
    for param in language.parameters():
        param.requires_grad_(False)

    loaded = LoadedCheckpoint(
        checkpoint_dir=ckpt_path,
        step=step,
        config=cfg,
        vision=vision,
        learner=None,
        device=dev,
        norton_log_scale=_read_saved_norton_log_scale(ckpt_path, meta),
    )
    return loaded, language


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


class HuggingFaceViTBackbone(nn.Module):
    """Adapter wrapping a frozen HuggingFace ViT / DINOv2 / DINOv3 model as a ``VisionBackbone``.

    Converts Nursery's ``[-1, 1]`` evaluation images back to ``[0, 1]`` and applies
    the external model's exact ``(rgb01 - image_mean) / image_std`` normalization,
    strips ``[CLS]`` / register prefix tokens, and supports resolution-agnostic
    patch extraction across arbitrary multiples of ``patch_size``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        patch_size: int = 16,
        image_mean: tuple[float, float, float] = _IMAGENET_MEAN,
        image_std: tuple[float, float, float] = _IMAGENET_STD,
    ) -> None:
        super().__init__()
        self.model = model
        self.patch_size = int(patch_size)
        mean_t = torch.tensor(image_mean, dtype=torch.float32).reshape(1, 3, 1, 1)
        std_t = torch.tensor(image_std, dtype=torch.float32).reshape(1, 3, 1, 1)
        self.register_buffer("_mean", mean_t, persistent=False)
        self.register_buffer("_std", std_t, persistent=False)
        sig = inspect.signature(self.model.forward)
        self._accepts_interp_pos = "interpolate_pos_encoding" in sig.parameters
        self._accepts_hidden_states = "output_hidden_states" in sig.parameters

    def _renormalize(self, images: Tensor) -> Tensor:
        rgb01 = ((images.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        mean = self._mean.to(device=images.device, dtype=torch.float32)
        std = self._std.to(device=images.device, dtype=torch.float32)
        return ((rgb01 - mean) / std).to(dtype=images.dtype)

    def encode_image_zero_shot(self, images: Tensor, *, layer: int = -1) -> dict[str, Tensor]:
        if images.ndim != 4:
            raise ValueError(f"Expected 4D images (B, 3, H, W), got {tuple(images.shape)}")
        _, _, height, width = images.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(f"Image size ({height}x{width}) must be divisible by patch_size={self.patch_size}")
        gh, gw = height // self.patch_size, width // self.patch_size
        expected_patches = gh * gw

        pv = self._renormalize(images)
        kwargs: dict[str, Any] = {}
        if self._accepts_interp_pos:
            kwargs["interpolate_pos_encoding"] = True
        if layer >= 0:
            if not self._accepts_hidden_states:
                raise ValueError(f"{type(self.model).__name__} does not support intermediate layer={layer}")
            kwargs["output_hidden_states"] = True

        out = self.model(pixel_values=pv, **kwargs)
        if layer >= 0:
            hidden_states = getattr(out, "hidden_states", None)
            if hidden_states is None or layer + 1 >= len(hidden_states):
                raise ValueError(f"layer={layer} out of range for {type(self.model).__name__}")
            toks = hidden_states[layer + 1]
        else:
            toks = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        n_prefix = int(toks.shape[1]) - expected_patches
        if n_prefix < 0 or n_prefix > 32:
            raise RuntimeError(
                f"Unexpected token count {toks.shape[1]} for {gh}x{gw}={expected_patches} patches"
            )
        patches = toks[:, n_prefix:, :]
        return {
            "h": patches,
            "z": patches,
            "grid_hw": torch.tensor([gh, gw], device=images.device, dtype=torch.long),
        }

    def encode_dense(self, frames: Tensor, *, layer: int = -1) -> dict[str, Tensor]:
        if frames.ndim != 5:
            raise ValueError(f"Expected 5D frames (B, K, 3, H, W), got {tuple(frames.shape)}")
        bsz, k_frames, ch, height, width = frames.shape
        out = self.encode_image_zero_shot(frames.reshape(bsz * k_frames, ch, height, width), layer=layer)
        h = out["h"].reshape(bsz, k_frames, -1, out["h"].shape[-1])
        return {"h": h, "z": h, "grid_hw": out["grid_hw"]}


def load_huggingface_vit_backbone(
    model_id_or_path: str,
    *,
    control_arm: str | None = None,
    step: int = 0,
    frame_views_seen: int | None = None,
    device: torch.device | str | None = None,
    local_files_only: bool = False,
) -> LoadedCheckpoint:
    """Load a HuggingFace ViT/DINOv2/DINOv3 model (e.g. ``mcxfrank/babyview-dino-vitb16``) for evaluation."""
    from transformers import AutoImageProcessor, AutoModel

    dev = _resolve_device(device)
    mean = _IMAGENET_MEAN
    std = _IMAGENET_STD
    try:
        proc = AutoImageProcessor.from_pretrained(model_id_or_path, local_files_only=local_files_only)
        raw_mean = getattr(proc, "image_mean", None)
        raw_std = getattr(proc, "image_std", None)
        if raw_mean is not None and len(raw_mean) == 3:
            mean = (float(raw_mean[0]), float(raw_mean[1]), float(raw_mean[2]))
        if raw_std is not None and len(raw_std) == 3:
            std = (float(raw_std[0]), float(raw_std[1]), float(raw_std[2]))
    except Exception:  # noqa: BLE001, S110
        pass

    hf_model = AutoModel.from_pretrained(model_id_or_path, local_files_only=local_files_only)
    patch_size = int(getattr(hf_model.config, "patch_size", 16))
    adapter = HuggingFaceViTBackbone(hf_model, patch_size=patch_size, image_mean=mean, image_std=std)
    adapter.to(dev).eval()
    arm_label = control_arm or Path(model_id_or_path).name.replace("-", "_")
    return wrap_vision_backbone(
        adapter,
        control_arm=arm_label,
        patch_size=patch_size,
        step=step,
        frame_views_seen=frame_views_seen,
        prefix_tier="external",
        device=dev,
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


def _normalize_extracted_features(feats: Tensor, feature_norm: FeatureNorm) -> Tensor:
    f32 = feats.float()
    if feature_norm == "none":
        return f32
    if feature_norm == "layernorm":
        return F.layer_norm(f32, (f32.shape[-1],))
    raise ValueError(f"feature_norm must be 'none' or 'layernorm', got {feature_norm!r}")


def _call_encode_image(vision: VisionBackbone, batch: Tensor, *, layer: int) -> dict[str, Tensor]:
    if layer == -1:
        return vision.encode_image_zero_shot(batch)
    sig = inspect.signature(vision.encode_image_zero_shot)
    if "layer" not in sig.parameters:
        raise ValueError(f"{type(vision).__name__}.encode_image_zero_shot does not support layer={layer}")
    return vision.encode_image_zero_shot(batch, layer=layer)  # type: ignore[call-arg]


def _call_encode_dense(vision: VisionBackbone, clips: Tensor, *, layer: int) -> dict[str, Tensor]:
    if layer == -1:
        return vision.encode_dense(clips)
    sig = inspect.signature(vision.encode_dense)
    if "layer" not in sig.parameters:
        raise ValueError(f"{type(vision).__name__}.encode_dense does not support layer={layer}")
    return vision.encode_dense(clips, layer=layer)  # type: ignore[call-arg]


@torch.no_grad()
def extract_image_patch_features(
    vision: VisionBackbone,
    images: Tensor,
    *,
    feature_space: FeatureSpace = "h",
    feature_layer: int = -1,
    feature_norm: FeatureNorm = "none",
    batch_size: int = 32,
    use_bf16: bool = True,
) -> Tensor:
    """Extract unplugged single-frame patch features ``(N, H_p, W_p, D)`` in float32."""
    if feature_space not in ("h", "z"):
        raise ValueError(f"feature_space must be 'h' or 'z', got {feature_space!r}")
    if feature_norm not in ("none", "layernorm"):
        raise ValueError(f"feature_norm must be 'none' or 'layernorm', got {feature_norm!r}")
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
            out = _call_encode_image(vision, batch, layer=feature_layer)
        raw_feats = out[feature_space] if feature_space in out else out["h"]
        feats = _normalize_extracted_features(raw_feats, feature_norm)
        gh = int(out["grid_hw"][0].item())
        gw = int(out["grid_hw"][1].item())
        chunks.append(feats.reshape(batch.shape[0], gh, gw, -1).cpu())

    return torch.cat(chunks, dim=0)


@torch.no_grad()
def extract_pair_in_context_features(
    vision: VisionBackbone,
    query_images: Tensor,
    target_images: Tensor,
    *,
    feature_space: FeatureSpace = "h",
    feature_layer: int = -1,
    feature_norm: FeatureNorm = "none",
    batch_size: int = 16,
    use_bf16: bool = True,
) -> tuple[Tensor, Tensor]:
    """Encode ``(query_images, target_images)`` jointly as 2-frame clips ``(N, 2, 3, H, W)``.

    Returns ``(query_feats, target_feats)`` each of shape ``(N, H_p, W_p, D)`` in float32,
    so ``target_feats`` attends causally to ``query_feats`` across arbitrary frame gaps
    or stereo baselines.
    """
    if feature_space not in ("h", "z"):
        raise ValueError(f"feature_space must be 'h' or 'z', got {feature_space!r}")
    if feature_norm not in ("none", "layernorm"):
        raise ValueError(f"feature_norm must be 'none' or 'layernorm', got {feature_norm!r}")
    if query_images.ndim != 4 or query_images.shape != target_images.shape:
        raise ValueError(
            f"Expected matching 4D (N, 3, H, W) tensors, got {tuple(query_images.shape)} vs {tuple(target_images.shape)}"
        )
    if query_images.shape[0] == 0:
        raise ValueError("query_images batch must be non-empty")

    device = _resolve_backbone_device(vision)
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = use_bf16 and device.type == "cuda"
    q_chunks: list[Tensor] = []
    t_chunks: list[Tensor] = []

    step = max(1, batch_size)
    for start in range(0, query_images.shape[0], step):
        q_b = query_images[start : start + step]
        t_b = target_images[start : start + step]
        clips = torch.stack([q_b, t_b], dim=1).to(device=device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = _call_encode_dense(vision, clips, layer=feature_layer)
        raw_feats = out[feature_space] if feature_space in out else out["h"]
        feats = _normalize_extracted_features(raw_feats, feature_norm)
        gh = int(out["grid_hw"][0].item())
        gw = int(out["grid_hw"][1].item())
        q_chunks.append(feats[:, 0].reshape(q_b.shape[0], gh, gw, -1).cpu())
        t_chunks.append(feats[:, 1].reshape(t_b.shape[0], gh, gw, -1).cpu())

    return torch.cat(q_chunks, dim=0), torch.cat(t_chunks, dim=0)


@torch.no_grad()
def extract_video_patch_features(
    vision: VisionBackbone,
    frames: Tensor,
    *,
    encoding_mode: EncodingMode = "multi_frame",
    clip_len: int = 6,
    feature_space: FeatureSpace = "h",
    feature_layer: int = -1,
    feature_norm: FeatureNorm = "none",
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
    if feature_norm not in ("none", "layernorm"):
        raise ValueError(f"feature_norm must be 'none' or 'layernorm', got {feature_norm!r}")
    if clip_len < 1:
        raise ValueError(f"clip_len must be >= 1, got {clip_len}")

    if encoding_mode == "single_frame" or clip_len <= 1 or t_total == 1:
        return extract_image_patch_features(
            vision,
            frames,
            feature_space=feature_space,
            feature_layer=feature_layer,
            feature_norm=feature_norm,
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
        init_out = _call_encode_dense(vision, init_clip, layer=feature_layer)
    gh = int(init_out["grid_hw"][0].item())
    gw = int(init_out["grid_hw"][1].item())
    raw_init = init_out[feature_space] if feature_space in init_out else init_out["h"]
    prefix_feats = _normalize_extracted_features(raw_init[0], feature_norm).reshape(k_init, gh, gw, -1).cpu()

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
            out = _call_encode_dense(vision, clips, layer=feature_layer)
        raw_tail = out[feature_space] if feature_space in out else out["h"]
        last_feats = _normalize_extracted_features(raw_tail[:, -1], feature_norm).reshape(
            len(idx_chunk), gh, gw, -1
        ).cpu()
        tail_chunks.append(last_feats)

    return torch.cat(tail_chunks, dim=0)

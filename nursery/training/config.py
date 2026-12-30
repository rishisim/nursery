"""Typed YAML experiment configuration loader with base-file inheritance and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from nursery.data.stretch_dataset import (
    VALID_AUDIO_ARMS,
    VALID_CONTROL_ARMS,
    AudioArm,
    ControlArm,
    StretchDatasetConfig,
    allowed_prefix_tiers,
)
from nursery.data.tokenizer import DEFAULT_VOCAB_SIZE

if TYPE_CHECKING:
    from nursery.models.world_learner import WorldLearnerConfig


@dataclass(frozen=True)
class DataConfig:
    """Data paths, prefix tier, control arm, audio arm, and stretch sampling settings."""

    manifest_path: str = ""
    video_dir: str = ""
    imu_cache_dir: str = ""
    flow_cache_dir: str = ""
    audio_cache_dir: str = ""
    transcript_csv: str = ""
    tokenizer_json: str = ""
    imu_stats_json: str = ""
    flow_stats_json: str = ""
    audio_stats_json: str = ""
    freq_buckets_json: str = ""
    prefix_tier: str = "10%"
    control_arm: ControlArm = "real_imu"
    audio_arm: AudioArm = "none"
    stretch_sec: float = 60.0
    clips_per_stretch: int = 8
    frames_per_clip: int = 6
    clip_fps: float = 2.0
    height: int = 256
    width: int = 144
    imu_hz: float = 200.0
    flow_hz: float = 15.0
    audio_hz: float = 50.0
    max_utterances: int = 16
    max_utt_tokens: int = 32
    min_transcript_conf: float = 0.5
    time_shift_min_sec: float = 30.0
    enforce_common_caches: bool = True
    num_workers: int = 4

    def to_stretch_config(self, seed: int) -> StretchDatasetConfig:
        return StretchDatasetConfig(
            control_arm=self.control_arm,
            audio_arm=self.audio_arm,
            stretch_sec=self.stretch_sec,
            clips_per_stretch=self.clips_per_stretch,
            frames_per_clip=self.frames_per_clip,
            clip_fps=self.clip_fps,
            height=self.height,
            width=self.width,
            imu_hz=self.imu_hz,
            flow_hz=self.flow_hz,
            audio_hz=self.audio_hz,
            max_utterances=self.max_utterances,
            max_utt_tokens=self.max_utt_tokens,
            min_transcript_conf=self.min_transcript_conf,
            time_shift_min_sec=self.time_shift_min_sec,
            enforce_common_caches=self.enforce_common_caches,
            seed=seed,
        )


@dataclass(frozen=True)
class ModelConfig:
    """Canonical ViT-B Factorized Predictive architecture config."""

    vision_dim: int = 768
    vision_depth: int = 12
    vision_heads: int = 12
    patch_size: int = 16
    proj_dim: int = 768
    align_dim: int = 512

    action_channels: int = 9
    action_conv_dim: int = 128
    action_tokens: int = 8

    pred_dim: int = 384
    pred_depth: int = 4
    pred_heads: int = 6
    game2_visible_ratio: float = 0.10
    detach_pred_target: bool = False
    use_pixel_anchor: bool = False
    use_inverse_head: bool = False

    audio_enabled: bool = False
    audio_channels: int = 64
    audio_conv_dim: int = 192
    audio_tokens: int = 8
    audio_proj_dim: int = 384
    detach_a2v_target: bool = True
    detach_audio_target: bool = False

    language_enabled: bool = False
    vocab_size: int = DEFAULT_VOCAB_SIZE
    lang_dim: int = 768
    lang_depth: int = 12
    lang_heads: int = 12
    lang_max_seq_len: int = 128
    dropout: float = 0.0
    grad_checkpointing: bool = False

    def to_world_learner_config(self) -> WorldLearnerConfig:
        from nursery.models.action_encoder import ActionEncoderConfig
        from nursery.models.audio_encoder import AudioEncoderConfig
        from nursery.models.language import LanguageEncoderConfig
        from nursery.models.predictor import PredictorConfig
        from nursery.models.vision import VisionEncoderConfig
        from nursery.models.world_learner import WorldLearnerConfig

        vision_cfg = VisionEncoderConfig(
            embed_dim=self.vision_dim,
            depth=self.vision_depth,
            num_heads=self.vision_heads,
            patch_size=self.patch_size,
            proj_dim=self.proj_dim,
            align_dim=self.align_dim,
            dropout=self.dropout,
            grad_checkpointing=self.grad_checkpointing,
        )
        action_cfg = ActionEncoderConfig(
            in_channels=self.action_channels,
            pred_dim=self.pred_dim,
            conv_hidden_dim=self.action_conv_dim,
            num_tokens=self.action_tokens,
        )
        pred_cfg = PredictorConfig(
            vision_dim=self.vision_dim,
            proj_dim=self.proj_dim,
            pred_dim=self.pred_dim,
            depth=self.pred_depth,
            num_heads=self.pred_heads,
            patch_size=self.patch_size,
            action_channels=self.action_channels,
            dropout=self.dropout,
            use_pixel_anchor=self.use_pixel_anchor,
            use_inverse_head=self.use_inverse_head,
            use_audio_prediction=self.audio_enabled,
            audio_proj_dim=self.audio_proj_dim,
        )
        audio_cfg = (
            AudioEncoderConfig(
                in_channels=self.audio_channels,
                pred_dim=self.pred_dim,
                proj_dim=self.audio_proj_dim,
                conv_hidden_dim=self.audio_conv_dim,
                num_tokens=self.audio_tokens,
            )
            if self.audio_enabled
            else None
        )
        lang_cfg = (
            LanguageEncoderConfig(
                vocab_size=self.vocab_size,
                embed_dim=self.lang_dim,
                depth=self.lang_depth,
                num_heads=self.lang_heads,
                max_seq_len=self.lang_max_seq_len,
                align_dim=self.align_dim,
                dropout=self.dropout,
                grad_checkpointing=self.grad_checkpointing,
            )
            if self.language_enabled
            else None
        )
        return WorldLearnerConfig(
            vision=vision_cfg,
            action=action_cfg,
            predictor=pred_cfg,
            language=lang_cfg,
            audio=audio_cfg,
            game2_visible_ratio=self.game2_visible_ratio,
            detach_pred_target=self.detach_pred_target,
            detach_a2v_target=self.detach_a2v_target,
            detach_audio_target=self.detach_audio_target,
        )


@dataclass(frozen=True)
class LossConfig:
    """Loss weights and SIGReg / SADL / Causal Norton hyperparameters."""

    game1_weight: float = 1.0
    game2_weight: float = 1.0
    sigreg_weight: float = 0.05
    sigreg_num_slices: int = 1024
    sigreg_t_max: float = 3.0
    sigreg_n_points: int = 17
    sigreg_chunk_slots: int = 64

    sadl_mode: str = "reference_excitation_free_energy"
    sadl_output_weight: float = 0.015
    sadl_bridge_weight: float = 0.01
    sadl_ridge: float = 1e-3
    sadl_snr: float = 9.0
    sadl_demand_alpha: float = 0.5

    pixel_anchor_weight: float = 0.0
    inverse_weight: float = 0.0
    audio_to_video_weight: float = 0.0
    video_to_audio_weight: float = 0.0

    lm_weight: float = 1.0
    norton_weight: float = 1.0
    norton_align_fraction: float = 0.15
    norton_max_lookback_sec: float | None = 15.0
    norton_lse_temp: float = 0.1
    norton_sinkhorn_eps: float = 0.05
    norton_sinkhorn_iters: int = 50
    norton_use_dustbin: bool = True
    norton_ramp_start_step: int = 0
    norton_ramp_end_step: int = 2000


@dataclass(frozen=True)
class OptimConfig:
    """Optimization and learning-rate schedule settings."""

    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    warmup_steps: int = 1000
    max_steps: int = 20000
    precision: str = "bf16"


@dataclass(frozen=True)
class TrainConfig:
    """Batch layout (canonical 32 stretches x 8 clips = 256 clips/step) & checkpointing."""

    stage: str = "world_carving"
    seed: int = 0
    target_stretches_per_step: int = 32
    micro_stretches_per_gpu: int = 4
    log_every: int = 20
    checkpoint_every: int = 2000
    keep_optimizer_states: int = 1
    out_dir: str = "outputs/runs/regime_a_stage1"


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete validated experiment configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.data.control_arm not in VALID_CONTROL_ARMS:
            raise ValueError(f"Invalid control_arm={self.data.control_arm!r}; expected {VALID_CONTROL_ARMS}")
        if self.data.audio_arm not in VALID_AUDIO_ARMS:
            raise ValueError(f"Invalid audio_arm={self.data.audio_arm!r}; expected {VALID_AUDIO_ARMS}")
        allowed_prefix_tiers(self.data.prefix_tier)
        if self.train.stage not in ("world_carving", "developmental_joint"):
            raise ValueError(f"Invalid stage={self.train.stage!r}")
        if self.train.stage == "developmental_joint" and not self.model.language_enabled:
            raise ValueError("developmental_joint stage requires model.language_enabled=True")
        if self.data.height % self.model.patch_size != 0 or self.data.width % self.model.patch_size != 0:
            raise ValueError(
                f"Input ({self.data.height}x{self.data.width}) must be divisible by patch_size={self.model.patch_size}"
            )
        if self.model.vision_dim % self.model.vision_heads != 0:
            raise ValueError("vision_dim must be divisible by vision_heads")
        if self.model.pred_dim % self.model.pred_heads != 0:
            raise ValueError("pred_dim must be divisible by pred_heads")
        if self.model.language_enabled and self.model.lang_dim % self.model.lang_heads != 0:
            raise ValueError("lang_dim must be divisible by lang_heads")
        if self.loss.pixel_anchor_weight > 0.0 and not self.model.use_pixel_anchor:
            raise ValueError("pixel_anchor_weight > 0 requires model.use_pixel_anchor=True")
        if self.loss.inverse_weight > 0.0 and not self.model.use_inverse_head:
            raise ValueError("inverse_weight > 0 requires model.use_inverse_head=True")
        if self.loss.audio_to_video_weight < 0.0 or self.loss.video_to_audio_weight < 0.0:
            raise ValueError("audio_to_video_weight and video_to_audio_weight must be >= 0")
        if (self.loss.audio_to_video_weight > 0.0 or self.loss.video_to_audio_weight > 0.0) and (
            not self.model.audio_enabled
        ):
            raise ValueError("audio_to_video_weight/video_to_audio_weight > 0 requires model.audio_enabled=True")
        if self.model.audio_enabled and not (
            self.loss.audio_to_video_weight > 0.0 or self.loss.video_to_audio_weight > 0.0
        ):
            raise ValueError(
                "model.audio_enabled=True requires audio_to_video_weight > 0 or video_to_audio_weight > 0"
            )
        if self.model.audio_enabled and self.data.audio_arm == "none":
            raise ValueError("model.audio_enabled=True requires data.audio_arm != 'none'")
        if self.data.audio_arm != "none" and not self.model.audio_enabled:
            raise ValueError("data.audio_arm != 'none' requires model.audio_enabled=True")
        if self.optim.precision not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported precision={self.optim.precision!r}; use 'bf16' or 'fp32'")
        if self.train.checkpoint_every <= 0:
            raise ValueError(f"checkpoint_every must be > 0, got {self.train.checkpoint_every}")
        if self.train.keep_optimizer_states < 0:
            raise ValueError(f"keep_optimizer_states must be >= 0, got {self.train.keep_optimizer_states}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_yaml_with_inheritance(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    base_rel = raw.pop("base", None)
    if base_rel:
        base_path = (path.parent / str(base_rel)).resolve()
        base_dict = _load_yaml_with_inheritance(base_path)
        return _deep_merge(base_dict, raw)
    return raw


def load_experiment_config(
    config_path: Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> ExperimentConfig:
    """Load, inherit, override, and validate an ``ExperimentConfig`` from YAML."""
    merged = _load_yaml_with_inheritance(Path(config_path))
    if overrides:
        merged = _deep_merge(merged, overrides)

    optim_raw = dict(merged.get("optim", {}))
    if "betas" in optim_raw and isinstance(optim_raw["betas"], list):
        optim_raw["betas"] = (float(optim_raw["betas"][0]), float(optim_raw["betas"][1]))

    cfg = ExperimentConfig(
        data=DataConfig(**merged.get("data", {})),
        model=ModelConfig(**merged.get("model", {})),
        loss=LossConfig(**merged.get("loss", {})),
        optim=OptimConfig(**optim_raw),
        train=TrainConfig(**merged.get("train", {})),
    )
    cfg.validate()
    return cfg

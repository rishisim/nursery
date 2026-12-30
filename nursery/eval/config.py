"""Typed YAML evaluation configuration loader with inheritance and strict validation."""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from nursery.data.stretch_dataset import (
    VALID_CONTROL_ARMS,
    ControlArm,
    allowed_prefix_tiers,
)

DEFAULT_RIDGE_LAMBDAS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
EvalFeatureSpace = Literal["h", "z"]
EvalPrecision = Literal["bf16", "fp32"]
TrackingEncodingSetting = Literal["multi_frame", "single_frame", "both"]
TrackingQuerySetting = Literal["first", "adjacent", "both"]
TrackingReadoutSetting = Literal["soft_argmax_local", "argmax"]


@dataclass(frozen=True)
class RuntimeEvalConfig:
    """Shared runtime, precision, checkpoint discovery, and output settings."""

    feature_space: EvalFeatureSpace = "h"
    precision: EvalPrecision = "bf16"
    seed: int = 0
    all_checkpoints: bool = False
    include_random_baseline: bool = False
    random_baseline_config: str = ""
    device: str | None = None
    out_dir: str = "outputs/eval/vision"


@dataclass(frozen=True)
class BabyViewEvalConfig:
    """Held-out BabyView validation loader and parity settings."""

    staging_root: str = ""
    manifest_path: str = ""
    video_dir: str = ""
    imu_cache_dir: str = ""
    flow_cache_dir: str = ""
    split: str = "val"
    prefix_tier: str = "all"
    control_arm: ControlArm | None = None
    batch_size: int = 4
    max_batches: int = 32
    num_workers: int = 2
    max_geometry_patches: int = 4096
    enforce_common_recordings: bool = True

    @property
    def enabled(self) -> bool:
        return bool(self.staging_root or self.manifest_path)


@dataclass(frozen=True)
class PointTrackingEvalConfig:
    """Zero-shot TAP-Vid-DAVIS dense correspondence evaluation settings."""

    dataset_path: str = ""
    height: int = 144
    width: int = 256
    encoding_mode: TrackingEncodingSetting = "multi_frame"
    clip_len: int | None = None
    query_mode: TrackingQuerySetting = "first"
    readout: TrackingReadoutSetting = "soft_argmax_local"
    local_radius: int = 1
    temperature: float = 0.05
    frame_stride: int = 1
    batch_size: int = 16
    max_videos: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def enabled(self) -> bool:
        return bool(self.dataset_path)


@dataclass(frozen=True)
class DepthEvalConfig:
    """Frozen-backbone closed-form ridge depth probe settings (NYUv2 & UniQA-3D)."""

    dense_manifest: str = ""
    dense_depth_scale: float = 1000.0
    relative_manifest: str = ""
    height: int = 192
    width: int = 256
    concat_global: bool = True
    min_depth: float = 0.1
    max_depth: float = 10.0
    ridge_lambdas: tuple[float, ...] = DEFAULT_RIDGE_LAMBDAS
    val_fraction: float = 0.15
    pairwise_samples_per_image: int = 200
    pairwise_min_ratio: float = 1.10
    batch_size: int = 32
    max_train: int | None = None
    max_test: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def dense_enabled(self) -> bool:
        return bool(self.dense_manifest)

    @property
    def relative_enabled(self) -> bool:
        return bool(self.relative_manifest)


@dataclass(frozen=True)
class EvalConfig:
    """Complete validated vision & world-model evaluation configuration."""

    runtime: RuntimeEvalConfig = field(default_factory=RuntimeEvalConfig)
    babyview: BabyViewEvalConfig = field(default_factory=BabyViewEvalConfig)
    point_tracking: PointTrackingEvalConfig = field(default_factory=PointTrackingEvalConfig)
    depth: DepthEvalConfig = field(default_factory=DepthEvalConfig)

    @property
    def use_bf16(self) -> bool:
        return self.runtime.precision == "bf16"

    @property
    def has_any_benchmark(self) -> bool:
        return (
            self.babyview.enabled
            or self.point_tracking.enabled
            or self.depth.dense_enabled
            or self.depth.relative_enabled
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["depth"]["ridge_lambdas"] = list(self.depth.ridge_lambdas)
        return raw

    def validate(self) -> None:
        rt = self.runtime
        if rt.feature_space not in ("h", "z"):
            raise ValueError(f"runtime.feature_space must be 'h' or 'z', got {rt.feature_space!r}")
        if rt.precision not in ("bf16", "fp32"):
            raise ValueError(f"runtime.precision must be 'bf16' or 'fp32', got {rt.precision!r}")

        bv = self.babyview
        if bv.control_arm is not None and bv.control_arm not in VALID_CONTROL_ARMS:
            raise ValueError(f"Invalid babyview.control_arm={bv.control_arm!r}; expected {VALID_CONTROL_ARMS}")
        allowed_prefix_tiers(bv.prefix_tier)
        if bv.batch_size <= 0:
            raise ValueError(f"babyview.batch_size must be > 0, got {bv.batch_size}")
        if bv.max_batches < 0:
            raise ValueError(f"babyview.max_batches must be >= 0, got {bv.max_batches}")
        if bv.num_workers < 0:
            raise ValueError(f"babyview.num_workers must be >= 0, got {bv.num_workers}")
        if bv.max_geometry_patches <= 0:
            raise ValueError(f"babyview.max_geometry_patches must be > 0, got {bv.max_geometry_patches}")

        pt = self.point_tracking
        if pt.height <= 0 or pt.width <= 0:
            raise ValueError(f"point_tracking size must be positive, got ({pt.height}, {pt.width})")
        if pt.encoding_mode not in ("multi_frame", "single_frame", "both"):
            raise ValueError(f"Invalid point_tracking.encoding_mode={pt.encoding_mode!r}")
        if pt.clip_len is not None and pt.clip_len < 1:
            raise ValueError(f"point_tracking.clip_len must be >= 1, got {pt.clip_len}")
        if pt.query_mode not in ("first", "adjacent", "both"):
            raise ValueError(f"Invalid point_tracking.query_mode={pt.query_mode!r}")
        if pt.readout not in ("soft_argmax_local", "argmax"):
            raise ValueError(f"Invalid point_tracking.readout={pt.readout!r}")
        if pt.local_radius < 0:
            raise ValueError(f"point_tracking.local_radius must be >= 0, got {pt.local_radius}")
        if pt.temperature <= 0.0:
            raise ValueError(f"point_tracking.temperature must be > 0, got {pt.temperature}")
        if pt.frame_stride < 1:
            raise ValueError(f"point_tracking.frame_stride must be >= 1, got {pt.frame_stride}")
        if pt.batch_size < 1:
            raise ValueError(f"point_tracking.batch_size must be >= 1, got {pt.batch_size}")
        if pt.max_videos is not None and pt.max_videos <= 0:
            raise ValueError(f"point_tracking.max_videos must be > 0, got {pt.max_videos}")
        if pt.bootstrap_resamples < 0:
            raise ValueError(f"point_tracking.bootstrap_resamples must be >= 0, got {pt.bootstrap_resamples}")

        dp = self.depth
        if dp.height <= 0 or dp.width <= 0:
            raise ValueError(f"depth size must be positive, got ({dp.height}, {dp.width})")
        if dp.dense_depth_scale <= 0.0:
            raise ValueError(f"depth.dense_depth_scale must be > 0, got {dp.dense_depth_scale}")
        if not (0.0 < dp.min_depth < dp.max_depth):
            raise ValueError(f"depth requires 0 < min_depth < max_depth, got ({dp.min_depth}, {dp.max_depth})")
        if not dp.ridge_lambdas or any(float(lam) <= 0.0 for lam in dp.ridge_lambdas):
            raise ValueError("depth.ridge_lambdas must be a non-empty sequence of positive floats")
        if not (0.0 <= dp.val_fraction < 1.0):
            raise ValueError(f"depth.val_fraction must be in [0, 1), got {dp.val_fraction}")
        if dp.pairwise_samples_per_image < 0:
            raise ValueError(f"depth.pairwise_samples_per_image must be >= 0, got {dp.pairwise_samples_per_image}")
        if dp.pairwise_min_ratio < 1.0:
            raise ValueError(f"depth.pairwise_min_ratio must be >= 1.0, got {dp.pairwise_min_ratio}")
        if dp.batch_size < 1:
            raise ValueError(f"depth.batch_size must be >= 1, got {dp.batch_size}")
        if dp.max_train is not None and dp.max_train <= 0:
            raise ValueError(f"depth.max_train must be > 0, got {dp.max_train}")
        if dp.max_test is not None and dp.max_test <= 0:
            raise ValueError(f"depth.max_test must be > 0, got {dp.max_test}")
        if dp.bootstrap_resamples < 0:
            raise ValueError(f"depth.bootstrap_resamples must be >= 0, got {dp.bootstrap_resamples}")


_TOP_LEVEL_SECTIONS: dict[str, type[Any]] = {
    "runtime": RuntimeEvalConfig,
    "babyview": BabyViewEvalConfig,
    "point_tracking": PointTrackingEvalConfig,
    "depth": DepthEvalConfig,
}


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
        raise TypeError("Expected top-level YAML mapping in eval config")
    base_rel = raw.pop("base", None)
    if base_rel:
        base_path = (path.parent / str(base_rel)).resolve()
        base_dict = _load_yaml_with_inheritance(base_path)
        return _deep_merge(base_dict, raw)
    return raw


def _strict_section(cls: type[Any], section_name: str, raw: Any) -> Any:
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise TypeError(f"Section {section_name!r} must be a mapping, got {type(raw).__name__}")
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw.keys()) - valid
    if unknown:
        raise ValueError(f"Unknown keys in eval config section {section_name!r}: {sorted(unknown)}")
    return cls(**raw)


def eval_config_from_dict(raw: dict[str, Any]) -> EvalConfig:
    """Hydrate and strictly validate an ``EvalConfig`` from a nested mapping."""
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping for EvalConfig, got {type(raw).__name__}")
    unknown_top = set(raw.keys()) - set(_TOP_LEVEL_SECTIONS.keys())
    if unknown_top:
        raise ValueError(f"Unknown top-level keys in eval config: {sorted(unknown_top)}")

    depth_raw = raw.get("depth")
    if isinstance(depth_raw, dict) and "ridge_lambdas" in depth_raw:
        depth_raw = dict(depth_raw)
        lambdas = depth_raw["ridge_lambdas"]
        if not isinstance(lambdas, (list, tuple)) or any(isinstance(v, bool) for v in lambdas):
            raise TypeError("depth.ridge_lambdas must be a list or tuple of positive floats")
        depth_raw["ridge_lambdas"] = tuple(float(v) for v in lambdas)

    cfg = EvalConfig(
        runtime=_strict_section(RuntimeEvalConfig, "runtime", raw.get("runtime")),
        babyview=_strict_section(BabyViewEvalConfig, "babyview", raw.get("babyview")),
        point_tracking=_strict_section(PointTrackingEvalConfig, "point_tracking", raw.get("point_tracking")),
        depth=_strict_section(DepthEvalConfig, "depth", depth_raw),
    )
    cfg.validate()
    return cfg


def load_eval_config(
    config_path: Path | None = None,
    *,
    overrides: dict[str, Any] | None = None,
) -> EvalConfig:
    """Load, inherit, override, and strictly validate an ``EvalConfig`` from YAML."""
    merged: dict[str, Any] = _load_yaml_with_inheritance(Path(config_path)) if config_path is not None else {}
    if overrides:
        merged = _deep_merge(merged, overrides)
    return eval_config_from_dict(merged)

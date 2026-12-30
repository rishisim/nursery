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
DEFAULT_SPELKE_TAUS: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_PHYSICS_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
DEFAULT_MDB_STYLES: tuple[str, ...] = ("realistic", "cartoon")

EvalFeatureSpace = Literal["h", "z"]
EvalFeatureNorm = Literal["layernorm", "none"]
EvalPrecision = Literal["bf16", "fp32"]
TrackingEncodingSetting = Literal["multi_frame", "pair_in_context", "single_frame", "both", "all"]
TrackingQuerySetting = Literal["first", "adjacent", "both"]
TrackingReadoutSetting = Literal["soft_argmax_local", "argmax"]
StereoEncodingSetting = Literal["pair_in_context", "single_frame", "both"]


@dataclass(frozen=True)
class RuntimeEvalConfig:
    """Shared runtime, precision, checkpoint discovery, external baselines, and output settings."""

    feature_space: EvalFeatureSpace = "h"
    feature_layer: int = -1
    precision: EvalPrecision = "bf16"
    seed: int = 0
    all_checkpoints: bool = False
    include_random_baseline: bool = False
    random_baseline_config: str = ""
    external_hf_backbones: tuple[str, ...] = ()
    hf_local_files_only: bool = False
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
    feature_norm: EvalFeatureNorm = "layernorm"
    query_mode: TrackingQuerySetting = "first"
    readout: TrackingReadoutSetting = "soft_argmax_local"
    local_radius: int = 1
    temperature: float = 0.05
    occ_thresh: float = 0.05
    frame_stride: int = 1
    batch_size: int = 16
    max_videos: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def enabled(self) -> bool:
        return bool(self.dataset_path)


@dataclass(frozen=True)
class DepthEvalConfig:
    """Frozen-backbone ridge depth (NYUv2) & zero-shot stereo disparity (UniQA-3D) settings."""

    dense_manifest: str = ""
    dense_depth_scale: float = 1000.0
    relative_manifest: str = ""
    height: int = 192
    width: int = 256
    feature_norm: EvalFeatureNorm = "none"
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
    stereo_dataset: str = ""
    stereo_height: int = 256
    stereo_width: int = 256
    stereo_encoding_mode: StereoEncodingSetting = "single_frame"
    stereo_feature_norm: EvalFeatureNorm = "layernorm"
    stereo_zoom_iters: int = 2
    stereo_max_pairs: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def dense_enabled(self) -> bool:
        return bool(self.dense_manifest)

    @property
    def relative_enabled(self) -> bool:
        return bool(self.relative_manifest)

    @property
    def stereo_enabled(self) -> bool:
        return bool(self.stereo_dataset)


@dataclass(frozen=True)
class SegmentationEvalConfig:
    """Zero-shot class-agnostic SpelkeBench Feature-NN segmentation settings."""

    dataset_path: str = ""
    feat_res: int = 512
    out_res: int = 256
    feature_norm: EvalFeatureNorm = "layernorm"
    bipartition_taus: tuple[float, ...] = DEFAULT_SPELKE_TAUS
    primary_tau: float = 0.2
    batch_size: int = 16
    max_images: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def enabled(self) -> bool:
        return bool(self.dataset_path)


@dataclass(frozen=True)
class PhysicsEvalConfig:
    """Sensor-unplugged Game 2 Intuitive Physics rollout evaluation settings."""

    dataset_dir: str = ""
    height: int = 256
    width: int = 256
    seeds: tuple[int, ...] = DEFAULT_PHYSICS_SEEDS
    pad_to_clip_len: bool = True
    max_items: int | None = None
    bootstrap_resamples: int = 1000

    @property
    def enabled(self) -> bool:
        return bool(self.dataset_dir)


@dataclass(frozen=True)
class GroundingEvalConfig:
    """Unplugged Stage 2 cross-modal language grounding, grammar safety & Rung 4 stitching settings."""

    machine_devbench_dir: str = ""
    zorro_dir: str = ""
    ltswap_dir: str = ""
    tokenizer_json: str = ""
    height: int = 256
    width: int = 256
    styles: tuple[str, ...] = DEFAULT_MDB_STYLES
    lse_temp: float | None = None
    batch_size: int = 64
    max_trials_per_task: int | None = None
    bootstrap_resamples: int = 1000
    stitch_source_checkpoints: tuple[str, ...] = ()
    stitch_include_random_source: bool = False
    stitch_calib_dir: str = ""
    stitch_max_calib_images: int = 512

    @property
    def machine_devbench_enabled(self) -> bool:
        return bool(self.machine_devbench_dir)

    @property
    def zorro_enabled(self) -> bool:
        return bool(self.zorro_dir)

    @property
    def ltswap_enabled(self) -> bool:
        return bool(self.ltswap_dir)

    @property
    def stitching_enabled(self) -> bool:
        return self.machine_devbench_enabled and (
            bool(self.stitch_source_checkpoints) or self.stitch_include_random_source
        )

    @property
    def enabled(self) -> bool:
        return self.machine_devbench_enabled or self.zorro_enabled or self.ltswap_enabled


@dataclass(frozen=True)
class EvalConfig:
    """Complete validated vision, world-model, and Stage 2 language evaluation configuration."""

    runtime: RuntimeEvalConfig = field(default_factory=RuntimeEvalConfig)
    babyview: BabyViewEvalConfig = field(default_factory=BabyViewEvalConfig)
    point_tracking: PointTrackingEvalConfig = field(default_factory=PointTrackingEvalConfig)
    depth: DepthEvalConfig = field(default_factory=DepthEvalConfig)
    segmentation: SegmentationEvalConfig = field(default_factory=SegmentationEvalConfig)
    physics: PhysicsEvalConfig = field(default_factory=PhysicsEvalConfig)
    grounding: GroundingEvalConfig = field(default_factory=GroundingEvalConfig)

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
            or self.depth.stereo_enabled
            or self.segmentation.enabled
            or self.physics.enabled
            or self.grounding.enabled
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["runtime"]["external_hf_backbones"] = list(self.runtime.external_hf_backbones)
        raw["depth"]["ridge_lambdas"] = list(self.depth.ridge_lambdas)
        raw["segmentation"]["bipartition_taus"] = list(self.segmentation.bipartition_taus)
        raw["physics"]["seeds"] = list(self.physics.seeds)
        raw["grounding"]["styles"] = list(self.grounding.styles)
        raw["grounding"]["stitch_source_checkpoints"] = list(self.grounding.stitch_source_checkpoints)
        return raw

    def validate(self) -> None:
        rt = self.runtime
        if rt.feature_space not in ("h", "z"):
            raise ValueError(f"runtime.feature_space must be 'h' or 'z', got {rt.feature_space!r}")
        if rt.feature_layer < -1:
            raise ValueError(f"runtime.feature_layer must be -1 or >= 0, got {rt.feature_layer}")
        if rt.precision not in ("bf16", "fp32"):
            raise ValueError(f"runtime.precision must be 'bf16' or 'fp32', got {rt.precision!r}")
        if any(not str(m).strip() for m in rt.external_hf_backbones):
            raise ValueError("runtime.external_hf_backbones entries must be non-empty strings")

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
        if pt.encoding_mode not in ("multi_frame", "pair_in_context", "single_frame", "both", "all"):
            raise ValueError(f"Invalid point_tracking.encoding_mode={pt.encoding_mode!r}")
        if pt.clip_len is not None and pt.clip_len < 1:
            raise ValueError(f"point_tracking.clip_len must be >= 1, got {pt.clip_len}")
        if pt.feature_norm not in ("layernorm", "none"):
            raise ValueError(f"Invalid point_tracking.feature_norm={pt.feature_norm!r}")
        if pt.query_mode not in ("first", "adjacent", "both"):
            raise ValueError(f"Invalid point_tracking.query_mode={pt.query_mode!r}")
        if pt.readout not in ("soft_argmax_local", "argmax"):
            raise ValueError(f"Invalid point_tracking.readout={pt.readout!r}")
        if pt.local_radius < 0:
            raise ValueError(f"point_tracking.local_radius must be >= 0, got {pt.local_radius}")
        if pt.temperature <= 0.0:
            raise ValueError(f"point_tracking.temperature must be > 0, got {pt.temperature}")
        if not (-1.0 <= pt.occ_thresh <= 1.0):
            raise ValueError(f"point_tracking.occ_thresh must be in [-1, 1], got {pt.occ_thresh}")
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
        if dp.feature_norm not in ("layernorm", "none"):
            raise ValueError(f"Invalid depth.feature_norm={dp.feature_norm!r}")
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
        if dp.stereo_height <= 0 or dp.stereo_width <= 0:
            raise ValueError(f"depth.stereo size must be positive, got ({dp.stereo_height}, {dp.stereo_width})")
        if dp.stereo_encoding_mode not in ("pair_in_context", "single_frame", "both"):
            raise ValueError(f"Invalid depth.stereo_encoding_mode={dp.stereo_encoding_mode!r}")
        if dp.stereo_feature_norm not in ("layernorm", "none"):
            raise ValueError(f"Invalid depth.stereo_feature_norm={dp.stereo_feature_norm!r}")
        if dp.stereo_zoom_iters < 0:
            raise ValueError(f"depth.stereo_zoom_iters must be >= 0, got {dp.stereo_zoom_iters}")
        if dp.stereo_max_pairs is not None and dp.stereo_max_pairs <= 0:
            raise ValueError(f"depth.stereo_max_pairs must be > 0, got {dp.stereo_max_pairs}")
        if dp.bootstrap_resamples < 0:
            raise ValueError(f"depth.bootstrap_resamples must be >= 0, got {dp.bootstrap_resamples}")

        seg = self.segmentation
        if seg.feat_res <= 0 or seg.out_res <= 0:
            raise ValueError(f"segmentation resolutions must be > 0, got ({seg.feat_res}, {seg.out_res})")
        if seg.feature_norm not in ("layernorm", "none"):
            raise ValueError(f"Invalid segmentation.feature_norm={seg.feature_norm!r}")
        if not seg.bipartition_taus:
            raise ValueError("segmentation.bipartition_taus must be non-empty")
        if seg.batch_size < 1:
            raise ValueError(f"segmentation.batch_size must be >= 1, got {seg.batch_size}")
        if seg.max_images is not None and seg.max_images <= 0:
            raise ValueError(f"segmentation.max_images must be > 0, got {seg.max_images}")
        if seg.bootstrap_resamples < 0:
            raise ValueError(f"segmentation.bootstrap_resamples must be >= 0, got {seg.bootstrap_resamples}")

        ph = self.physics
        if ph.height <= 0 or ph.width <= 0:
            raise ValueError(f"physics size must be positive, got ({ph.height}, {ph.width})")
        if not ph.seeds:
            raise ValueError("physics.seeds must be non-empty")
        if ph.max_items is not None and ph.max_items <= 0:
            raise ValueError(f"physics.max_items must be > 0, got {ph.max_items}")
        if ph.bootstrap_resamples < 0:
            raise ValueError(f"physics.bootstrap_resamples must be >= 0, got {ph.bootstrap_resamples}")

        gr = self.grounding
        if gr.height <= 0 or gr.width <= 0:
            raise ValueError(f"grounding size must be positive, got ({gr.height}, {gr.width})")
        if not gr.styles or any(not str(s).strip() for s in gr.styles):
            raise ValueError("grounding.styles must be a non-empty sequence of style names")
        if gr.lse_temp is not None and gr.lse_temp <= 0.0:
            raise ValueError(f"grounding.lse_temp must be > 0, got {gr.lse_temp}")
        if gr.batch_size < 1:
            raise ValueError(f"grounding.batch_size must be >= 1, got {gr.batch_size}")
        if gr.max_trials_per_task is not None and gr.max_trials_per_task <= 0:
            raise ValueError(f"grounding.max_trials_per_task must be > 0, got {gr.max_trials_per_task}")
        if gr.bootstrap_resamples < 0:
            raise ValueError(f"grounding.bootstrap_resamples must be >= 0, got {gr.bootstrap_resamples}")
        if any(not str(p).strip() for p in gr.stitch_source_checkpoints):
            raise ValueError("grounding.stitch_source_checkpoints entries must be non-empty strings")
        if gr.stitch_max_calib_images <= 0:
            raise ValueError(
                f"grounding.stitch_max_calib_images must be > 0, got {gr.stitch_max_calib_images}"
            )
        if (gr.stitch_source_checkpoints or gr.stitch_include_random_source) and not gr.machine_devbench_enabled:
            raise ValueError(
                "Model stitching requires grounding.machine_devbench_dir to evaluate cross-modal grounding."
            )


_TOP_LEVEL_SECTIONS: dict[str, type[Any]] = {
    "runtime": RuntimeEvalConfig,
    "babyview": BabyViewEvalConfig,
    "point_tracking": PointTrackingEvalConfig,
    "depth": DepthEvalConfig,
    "segmentation": SegmentationEvalConfig,
    "physics": PhysicsEvalConfig,
    "grounding": GroundingEvalConfig,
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


def _coerce_float_tuple(val: Any, field_label: str) -> tuple[float, ...]:
    if not isinstance(val, (list, tuple)) or any(isinstance(v, bool) for v in val):
        raise TypeError(f"{field_label} must be a list or tuple of floats")
    return tuple(float(v) for v in val)


def _coerce_int_tuple(val: Any, field_label: str) -> tuple[int, ...]:
    if not isinstance(val, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, int) for v in val):
        raise TypeError(f"{field_label} must be a list or tuple of ints")
    return tuple(int(v) for v in val)


def _coerce_str_tuple(val: Any, field_label: str) -> tuple[str, ...]:
    if not isinstance(val, (list, tuple)) or any(not isinstance(v, str) for v in val):
        raise TypeError(f"{field_label} must be a list or tuple of strings")
    return tuple(str(v) for v in val)


def eval_config_from_dict(raw: dict[str, Any]) -> EvalConfig:
    """Hydrate and strictly validate an ``EvalConfig`` from a nested mapping."""
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping for EvalConfig, got {type(raw).__name__}")
    unknown_top = set(raw.keys()) - set(_TOP_LEVEL_SECTIONS.keys())
    if unknown_top:
        raise ValueError(f"Unknown top-level keys in eval config: {sorted(unknown_top)}")

    runtime_raw = raw.get("runtime")
    if isinstance(runtime_raw, dict) and "external_hf_backbones" in runtime_raw:
        runtime_raw = dict(runtime_raw)
        runtime_raw["external_hf_backbones"] = _coerce_str_tuple(
            runtime_raw["external_hf_backbones"], "runtime.external_hf_backbones"
        )

    depth_raw = raw.get("depth")
    if isinstance(depth_raw, dict) and "ridge_lambdas" in depth_raw:
        depth_raw = dict(depth_raw)
        depth_raw["ridge_lambdas"] = _coerce_float_tuple(depth_raw["ridge_lambdas"], "depth.ridge_lambdas")

    seg_raw = raw.get("segmentation")
    if isinstance(seg_raw, dict) and "bipartition_taus" in seg_raw:
        seg_raw = dict(seg_raw)
        seg_raw["bipartition_taus"] = _coerce_float_tuple(seg_raw["bipartition_taus"], "segmentation.bipartition_taus")

    phys_raw = raw.get("physics")
    if isinstance(phys_raw, dict) and "seeds" in phys_raw:
        phys_raw = dict(phys_raw)
        phys_raw["seeds"] = _coerce_int_tuple(phys_raw["seeds"], "physics.seeds")

    gr_raw = raw.get("grounding")
    if isinstance(gr_raw, dict) and ("styles" in gr_raw or "stitch_source_checkpoints" in gr_raw):
        gr_raw = dict(gr_raw)
        if "styles" in gr_raw:
            gr_raw["styles"] = _coerce_str_tuple(gr_raw["styles"], "grounding.styles")
        if "stitch_source_checkpoints" in gr_raw:
            gr_raw["stitch_source_checkpoints"] = _coerce_str_tuple(
                gr_raw["stitch_source_checkpoints"], "grounding.stitch_source_checkpoints"
            )

    cfg = EvalConfig(
        runtime=_strict_section(RuntimeEvalConfig, "runtime", runtime_raw),
        babyview=_strict_section(BabyViewEvalConfig, "babyview", raw.get("babyview")),
        point_tracking=_strict_section(PointTrackingEvalConfig, "point_tracking", raw.get("point_tracking")),
        depth=_strict_section(DepthEvalConfig, "depth", depth_raw),
        segmentation=_strict_section(SegmentationEvalConfig, "segmentation", seg_raw),
        physics=_strict_section(PhysicsEvalConfig, "physics", phys_raw),
        grounding=_strict_section(GroundingEvalConfig, "grounding", gr_raw),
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

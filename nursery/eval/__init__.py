"""Unplugged vision and world-model evaluation suite."""

from nursery.eval.checkpoints import (
    LoadedCheckpoint,
    VisionBackbone,
    build_random_vision_baseline,
    discover_checkpoints,
    load_checkpoint,
    wrap_vision_backbone,
)
from nursery.eval.config import EvalConfig, load_eval_config
from nursery.eval.depth import (
    DenseDepthConfig,
    RelativeDepthConfig,
    evaluate_dense_depth_probe,
    evaluate_relative_depth_probe,
)
from nursery.eval.point_tracking import (
    PointTrackingConfig,
    evaluate_point_tracking,
    load_tapvid_dataset,
)
from nursery.eval.probes import clustered_bootstrap_ci
from nursery.eval.runner import run_vision_evaluation
from nursery.eval.validation import ValidationConfig, evaluate_babyview_validation

__all__ = [
    "DenseDepthConfig",
    "EvalConfig",
    "LoadedCheckpoint",
    "PointTrackingConfig",
    "RelativeDepthConfig",
    "ValidationConfig",
    "VisionBackbone",
    "build_random_vision_baseline",
    "clustered_bootstrap_ci",
    "discover_checkpoints",
    "evaluate_babyview_validation",
    "evaluate_dense_depth_probe",
    "evaluate_point_tracking",
    "evaluate_relative_depth_probe",
    "load_checkpoint",
    "load_eval_config",
    "load_tapvid_dataset",
    "run_vision_evaluation",
    "wrap_vision_backbone",
]

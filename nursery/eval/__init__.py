"""Unplugged vision, world-model, and Stage 2 language evaluation suite."""

from nursery.eval.checkpoints import (
    HuggingFaceViTBackbone,
    LoadedCheckpoint,
    VisionBackbone,
    build_random_vision_baseline,
    discover_checkpoints,
    load_checkpoint,
    load_huggingface_vit_backbone,
    load_unplugged_stage2_checkpoint,
    wrap_vision_backbone,
)
from nursery.eval.config import EvalConfig, load_eval_config
from nursery.eval.depth import (
    DenseDepthConfig,
    RelativeDepthConfig,
    StereoDepthConfig,
    evaluate_dense_depth_probe,
    evaluate_relative_depth_probe,
    evaluate_stereo_depth,
    load_stereo_depth_dataset,
)
from nursery.eval.grounding import (
    LTSwapConfig,
    MachineDevBenchConfig,
    StitchBridgeConfig,
    StitchBridgeFit,
    ZorroConfig,
    collect_calibration_images_from_batches,
    evaluate_ltswap,
    evaluate_machine_devbench,
    evaluate_stitched_machine_devbench,
    evaluate_zorro,
    fit_linear_stitch_bridge,
)
from nursery.eval.physics import (
    IntuitivePhysicsConfig,
    evaluate_intuitive_physics,
    load_intuitive_physics_dataset,
)
from nursery.eval.point_tracking import (
    PointTrackingConfig,
    evaluate_point_tracking,
    load_tapvid_dataset,
)
from nursery.eval.probes import clustered_bootstrap_ci
from nursery.eval.runner import run_language_evaluation, run_vision_evaluation
from nursery.eval.segmentation import (
    SpelkeBenchConfig,
    evaluate_spelke_segmentation,
    load_spelke_bench_dataset,
)
from nursery.eval.validation import ValidationConfig, evaluate_babyview_validation

__all__ = [
    "DenseDepthConfig",
    "EvalConfig",
    "HuggingFaceViTBackbone",
    "IntuitivePhysicsConfig",
    "LTSwapConfig",
    "LoadedCheckpoint",
    "MachineDevBenchConfig",
    "PointTrackingConfig",
    "RelativeDepthConfig",
    "SpelkeBenchConfig",
    "StereoDepthConfig",
    "StitchBridgeConfig",
    "StitchBridgeFit",
    "ValidationConfig",
    "VisionBackbone",
    "ZorroConfig",
    "build_random_vision_baseline",
    "clustered_bootstrap_ci",
    "collect_calibration_images_from_batches",
    "discover_checkpoints",
    "evaluate_babyview_validation",
    "evaluate_dense_depth_probe",
    "evaluate_intuitive_physics",
    "evaluate_ltswap",
    "evaluate_machine_devbench",
    "evaluate_point_tracking",
    "evaluate_relative_depth_probe",
    "evaluate_spelke_segmentation",
    "evaluate_stereo_depth",
    "evaluate_stitched_machine_devbench",
    "evaluate_zorro",
    "fit_linear_stitch_bridge",
    "load_checkpoint",
    "load_eval_config",
    "load_huggingface_vit_backbone",
    "load_intuitive_physics_dataset",
    "load_spelke_bench_dataset",
    "load_stereo_depth_dataset",
    "load_tapvid_dataset",
    "load_unplugged_stage2_checkpoint",
    "run_language_evaluation",
    "run_vision_evaluation",
    "wrap_vision_backbone",
]

"""Thin CLI launcher for unplugged vision & world-model evaluation.

Loads locked evaluation settings from ``configs/eval/vision.yaml`` (or ``--config``)
and applies minimal runtime/path overrides before delegating to
``nursery.eval.runner.run_vision_evaluation``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nursery.data.stretch_dataset import VALID_CONTROL_ARMS, configure_worker_threads
from nursery.eval.config import load_eval_config
from nursery.eval.probes import sanitize_error_summary
from nursery.eval.runner import run_vision_evaluation

DEFAULT_EVAL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval" / "vision.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EVAL_CONFIG,
        help="YAML evaluation config (default: configs/eval/vision.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Checkpoint dir, checkpoints/ dir, or run root. Repeatable.",
    )
    parser.add_argument(
        "--all-checkpoints",
        action="store_true",
        default=None,
        help="Evaluate every milestone checkpoint under each run dir.",
    )
    parser.add_argument(
        "--include-random-baseline",
        action="store_true",
        default=None,
        help="Also evaluate a Step-0 randomly initialized unplugged CausalVideoEncoder.",
    )
    parser.add_argument(
        "--hf-backbone",
        type=str,
        action="append",
        default=[],
        help="Optional HuggingFace ViT backbone ID or local cache path (repeatable).",
    )
    parser.add_argument(
        "--hf-local-files-only",
        action="store_true",
        default=None,
        help="Load HuggingFace backbones strictly from local HF cache without network calls.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    parser.add_argument("--feature-space", type=str, default=None, choices=("h", "z"))
    parser.add_argument("--feature-layer", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--babyview-staging-root", type=Path, default=None)
    parser.add_argument("--babyview-manifest", type=Path, default=None)
    parser.add_argument("--babyview-video-dir", type=Path, default=None)
    parser.add_argument("--babyview-prefix-tier", type=str, default=None)
    parser.add_argument("--val-control-arm", type=str, default=None, choices=VALID_CONTROL_ARMS)
    parser.add_argument("--tapvid-path", type=Path, default=None)
    parser.add_argument(
        "--tracking-encoding-mode",
        type=str,
        default=None,
        choices=("multi_frame", "pair_in_context", "single_frame", "both", "all"),
    )
    parser.add_argument(
        "--tracking-query-mode",
        type=str,
        default=None,
        choices=("first", "adjacent", "both"),
    )
    parser.add_argument("--tracking-height", type=int, default=None)
    parser.add_argument("--tracking-width", type=int, default=None)
    parser.add_argument("--dense-depth-manifest", type=Path, default=None)
    parser.add_argument("--rel-depth-manifest", type=Path, default=None)
    parser.add_argument("--stereo-depth-path", type=Path, default=None)
    parser.add_argument(
        "--stereo-encoding-mode",
        type=str,
        default=None,
        choices=("pair_in_context", "single_frame", "both"),
    )
    parser.add_argument("--spelke-path", type=Path, default=None)
    parser.add_argument("--physics-dir", type=Path, default=None)
    parser.add_argument(
        "--physics-pad-to-clip-len",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pad 2-frame Intuitive Physics transitions [f2..f2, f3] to K frames (or --no-physics-pad-to-clip-len for K=2).",
    )
    return parser


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {
        "runtime": {},
        "babyview": {},
        "point_tracking": {},
        "depth": {},
        "segmentation": {},
        "physics": {},
    }
    if args.all_checkpoints:
        overrides["runtime"]["all_checkpoints"] = True
    if args.include_random_baseline:
        overrides["runtime"]["include_random_baseline"] = True
    if args.hf_backbone:
        overrides["runtime"]["external_hf_backbones"] = list(args.hf_backbone)
    if args.hf_local_files_only:
        overrides["runtime"]["hf_local_files_only"] = True
    if args.out_dir is not None:
        overrides["runtime"]["out_dir"] = str(args.out_dir)
    if args.device is not None:
        overrides["runtime"]["device"] = args.device
    if args.precision is not None:
        overrides["runtime"]["precision"] = args.precision
    if args.feature_space is not None:
        overrides["runtime"]["feature_space"] = args.feature_space
    if args.feature_layer is not None:
        overrides["runtime"]["feature_layer"] = args.feature_layer
    if args.seed is not None:
        overrides["runtime"]["seed"] = args.seed
    if args.babyview_staging_root is not None:
        overrides["babyview"]["staging_root"] = str(args.babyview_staging_root)
    if args.babyview_manifest is not None:
        overrides["babyview"]["manifest_path"] = str(args.babyview_manifest)
    if args.babyview_video_dir is not None:
        overrides["babyview"]["video_dir"] = str(args.babyview_video_dir)
    if args.babyview_prefix_tier is not None:
        overrides["babyview"]["prefix_tier"] = args.babyview_prefix_tier
    if args.val_control_arm is not None:
        overrides["babyview"]["control_arm"] = args.val_control_arm
    if args.tapvid_path is not None:
        overrides["point_tracking"]["dataset_path"] = str(args.tapvid_path)
    if args.tracking_encoding_mode is not None:
        overrides["point_tracking"]["encoding_mode"] = args.tracking_encoding_mode
    if args.tracking_query_mode is not None:
        overrides["point_tracking"]["query_mode"] = args.tracking_query_mode
    if args.tracking_height is not None:
        overrides["point_tracking"]["height"] = args.tracking_height
    if args.tracking_width is not None:
        overrides["point_tracking"]["width"] = args.tracking_width
    if args.dense_depth_manifest is not None:
        overrides["depth"]["dense_manifest"] = str(args.dense_depth_manifest)
    if args.rel_depth_manifest is not None:
        overrides["depth"]["relative_manifest"] = str(args.rel_depth_manifest)
    if args.stereo_depth_path is not None:
        overrides["depth"]["stereo_dataset"] = str(args.stereo_depth_path)
    if args.stereo_encoding_mode is not None:
        overrides["depth"]["stereo_encoding_mode"] = args.stereo_encoding_mode
    if args.spelke_path is not None:
        overrides["segmentation"]["dataset_path"] = str(args.spelke_path)
    if args.physics_dir is not None:
        overrides["physics"]["dataset_dir"] = str(args.physics_dir)
    if args.physics_pad_to_clip_len is not None:
        overrides["physics"]["pad_to_clip_len"] = bool(args.physics_pad_to_clip_len)
    return overrides


def main(argv: list[str] | None = None) -> int:
    configure_worker_threads()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        eval_cfg = load_eval_config(args.config, overrides=_build_overrides(args))
        run_vision_evaluation(eval_cfg, args.checkpoint)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps({"event": "eval_error", "error": sanitize_error_summary(exc)}, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

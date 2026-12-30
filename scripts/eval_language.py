"""Thin CLI launcher for Stage 2 unplugged language grounding & grammar evaluation.

Loads locked evaluation settings from ``configs/eval/language.yaml`` (or ``--config``)
and applies minimal runtime/path overrides before delegating to
``nursery.eval.runner.run_language_evaluation``.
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
from nursery.eval.runner import run_language_evaluation

DEFAULT_EVAL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval" / "language.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EVAL_CONFIG,
        help="YAML evaluation config (default: configs/eval/language.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Stage 2 checkpoint dir, checkpoints/ dir, or run root. Repeatable.",
    )
    parser.add_argument(
        "--all-checkpoints",
        action="store_true",
        default=None,
        help="Evaluate every milestone checkpoint under each run dir.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--babyview-staging-root", type=Path, default=None)
    parser.add_argument("--babyview-manifest", type=Path, default=None)
    parser.add_argument("--babyview-video-dir", type=Path, default=None)
    parser.add_argument("--babyview-prefix-tier", type=str, default=None)
    parser.add_argument("--val-control-arm", type=str, default=None, choices=VALID_CONTROL_ARMS)
    parser.add_argument("--machine-devbench-dir", type=Path, default=None)
    parser.add_argument("--zorro-dir", type=Path, default=None)
    parser.add_argument("--ltswap-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument(
        "--stitch-source-checkpoint",
        type=Path,
        action="append",
        default=[],
        help="Source Vision checkpoint dir/run root to stitch into each target Language Head (repeatable).",
    )
    parser.add_argument(
        "--stitch-include-random",
        action="store_true",
        default=None,
        help="Also stitch a Step-0 randomly initialized Vision Encoder into each target Language Head.",
    )
    parser.add_argument(
        "--stitch-calib-dir",
        type=Path,
        default=None,
        help="Optional directory of unlabeled calibration images (disjoint from Machine-DevBench).",
    )
    parser.add_argument("--stitch-max-calib-images", type=int, default=None)
    return parser


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {"runtime": {}, "babyview": {}, "grounding": {}}
    if args.all_checkpoints:
        overrides["runtime"]["all_checkpoints"] = True
    if args.out_dir is not None:
        overrides["runtime"]["out_dir"] = str(args.out_dir)
    if args.device is not None:
        overrides["runtime"]["device"] = args.device
    if args.precision is not None:
        overrides["runtime"]["precision"] = args.precision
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
    if args.machine_devbench_dir is not None:
        overrides["grounding"]["machine_devbench_dir"] = str(args.machine_devbench_dir)
    if args.zorro_dir is not None:
        overrides["grounding"]["zorro_dir"] = str(args.zorro_dir)
    if args.ltswap_dir is not None:
        overrides["grounding"]["ltswap_dir"] = str(args.ltswap_dir)
    if args.tokenizer_json is not None:
        overrides["grounding"]["tokenizer_json"] = str(args.tokenizer_json)
    if args.stitch_source_checkpoint:
        overrides["grounding"]["stitch_source_checkpoints"] = [
            str(p) for p in args.stitch_source_checkpoint
        ]
    if args.stitch_include_random:
        overrides["grounding"]["stitch_include_random_source"] = True
    if args.stitch_calib_dir is not None:
        overrides["grounding"]["stitch_calib_dir"] = str(args.stitch_calib_dir)
    if args.stitch_max_calib_images is not None:
        overrides["grounding"]["stitch_max_calib_images"] = int(args.stitch_max_calib_images)
    return overrides


def main(argv: list[str] | None = None) -> int:
    configure_worker_threads()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        eval_cfg = load_eval_config(args.config, overrides=_build_overrides(args))
        run_language_evaluation(eval_cfg, args.checkpoint)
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

"""Tests for YAML EvalConfig validation, clustered bootstrap CIs, DMSP hygiene, and import DAG."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from nursery.eval.config import EvalConfig, load_eval_config
from nursery.eval.probes import (
    RidgeAccumulator,
    clustered_bootstrap_ci,
    sanitize_error_summary,
    spearman_rank_correlation,
    split_train_val_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_canonical_vision_yaml_loads_and_supports_inheritance(tmp_path: Path) -> None:
    canonical = REPO_ROOT / "configs" / "eval" / "vision.yaml"
    cfg = load_eval_config(canonical)
    assert isinstance(cfg, EvalConfig)
    assert cfg.runtime.feature_space == "h"
    assert cfg.runtime.precision == "bf16"
    assert cfg.babyview.batch_size == 4
    assert cfg.point_tracking.height == 144
    assert cfg.point_tracking.width == 256
    assert cfg.point_tracking.encoding_mode == "multi_frame"
    assert cfg.point_tracking.query_mode == "first"
    assert cfg.depth.height == 192
    assert cfg.depth.width == 256
    assert len(cfg.depth.ridge_lambdas) == 7

    child_yaml = tmp_path / "custom_eval.yaml"
    child_yaml.write_text(
        f"base: {canonical}\n"
        "runtime:\n"
        "  precision: fp32\n"
        "  seed: 42\n"
        "point_tracking:\n"
        "  encoding_mode: both\n"
        "depth:\n"
        "  ridge_lambdas: [0.01, 1.0, 100.0]\n",
        encoding="utf-8",
    )
    child = load_eval_config(child_yaml, overrides={"babyview": {"batch_size": 2}})
    assert child.runtime.precision == "fp32"
    assert child.runtime.seed == 42
    assert child.point_tracking.encoding_mode == "both"
    assert child.depth.ridge_lambdas == (0.01, 1.0, 100.0)
    assert child.babyview.batch_size == 2
    assert child.depth.height == 192  # inherited


def test_eval_config_rejects_unknown_top_level_and_nested_keys(tmp_path: Path) -> None:
    bad_top = tmp_path / "bad_top.yaml"
    bad_top.write_text("runtime:\n  seed: 0\nextra_section:\n  foo: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level keys.*extra_section"):
        load_eval_config(bad_top)

    bad_nested = tmp_path / "bad_nested.yaml"
    bad_nested.write_text("depth:\n  ridge_lam: [1.0]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys in eval config section 'depth'.*ridge_lam"):
        load_eval_config(bad_nested)

    bad_type = tmp_path / "bad_type.yaml"
    bad_type.write_text("point_tracking: not_a_dict\n", encoding="utf-8")
    with pytest.raises(TypeError, match="Section 'point_tracking' must be a mapping"):
        load_eval_config(bad_type)

    with pytest.raises(ValueError, match="min_depth < max_depth"):
        load_eval_config(overrides={"depth": {"min_depth": 5.0, "max_depth": 2.0}})

    with pytest.raises(ValueError, match="babyview.batch_size"):
        load_eval_config(overrides={"babyview": {"batch_size": 0}})

    with pytest.raises(TypeError, match="ridge_lambdas"):
        load_eval_config(overrides={"depth": {"ridge_lambdas": "1.0"}})

    with pytest.raises(TypeError, match="ridge_lambdas"):
        load_eval_config(overrides={"depth": {"ridge_lambdas": [True]}})

    with pytest.raises(ValueError, match="max_videos"):
        load_eval_config(overrides={"point_tracking": {"max_videos": 0}})

    with pytest.raises(ValueError, match="max_train"):
        load_eval_config(overrides={"depth": {"max_train": -1}})

    with pytest.raises(ValueError, match="max_test"):
        load_eval_config(overrides={"depth": {"max_test": 0}})


def test_clustered_bootstrap_ci_determinism_weighting_and_correlation_width() -> None:
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    np.random.seed(1)
    ci1 = clustered_bootstrap_ci(vals, n_resamples=500, seed=13)
    np.random.seed(999)
    ci2 = clustered_bootstrap_ci(vals, n_resamples=500, seed=13)
    assert ci1 == ci2
    assert ci1[0] <= 0.6 <= ci1[1]

    # Single cluster or 0 resamples -> exact point estimate.
    assert clustered_bootstrap_ci([0.3, 0.7], cluster_ids=["s0", "s0"], n_resamples=200) == (0.5, 0.5)
    assert clustered_bootstrap_ci(vals, n_resamples=0) == (0.6, 0.6)

    # Weighted ratio estimator matches exact weighted mean for single cluster & brackets weighted mean.
    lo_w, hi_w = clustered_bootstrap_ci(
        [0.0, 1.0, 1.0, 0.5],
        cluster_ids=["c0", "c1", "c2", "c3"],
        weights=[10.0, 1.0, 1.0, 2.0],
        n_resamples=500,
        seed=5,
    )
    weighted_mean = (0.0 * 10 + 1.0 * 1 + 1.0 * 1 + 0.5 * 2) / 14.0
    assert lo_w <= weighted_mean <= hi_w

    # Miller (2024) correlation effect: 10 scenes each repeated 8 times identically.
    # Cluster bootstrap on scene_id must produce a substantially wider CI than naive item-level bootstrap.
    scene_vals = np.linspace(0.1, 0.9, 10)
    repeated_vals = np.repeat(scene_vals, 8).tolist()
    scene_ids = np.repeat([f"scene_{i}" for i in range(10)], 8).tolist()
    lo_naive, hi_naive = clustered_bootstrap_ci(repeated_vals, cluster_ids=None, n_resamples=1000, seed=7)
    lo_clust, hi_clust = clustered_bootstrap_ci(repeated_vals, cluster_ids=scene_ids, n_resamples=1000, seed=7)
    assert (hi_clust - lo_clust) > 1.8 * (hi_naive - lo_naive)

    with pytest.raises(ValueError, match="non-empty"):
        clustered_bootstrap_ci([])
    with pytest.raises(ValueError, match="alpha"):
        clustered_bootstrap_ci([1.0, 2.0], alpha=1.5)


def test_split_train_val_indices_scene_disjoint() -> None:
    groups = ["s0", "s0", "s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]
    fit_idx, val_idx = split_train_val_indices(len(groups), val_fraction=0.2, seed=0, groups=groups)
    assert fit_idx and val_idx
    assert set(fit_idx).isdisjoint(set(val_idx))
    assert sorted(fit_idx + val_idx) == list(range(len(groups)))
    fit_scenes = {groups[i] for i in fit_idx}
    val_scenes = {groups[i] for i in val_idx}
    assert fit_scenes.isdisjoint(val_scenes)

    # Literal "__sample_0" scene name must not collide with ungrouped None entry at index 0.
    mixed_groups: list[str | None] = [None, "__sample_0", "__sample_0", "s1", "s1", "s2"]
    f2, v2 = split_train_val_indices(len(mixed_groups), val_fraction=0.33, seed=1, groups=mixed_groups)
    assert sorted(f2 + v2) == list(range(len(mixed_groups)))
    # Both indices 1 and 2 belong to "__sample_0" so they must land on the same side.
    assert (1 in f2) == (2 in f2)

    with pytest.raises(ValueError, match="groups length"):
        split_train_val_indices(4, val_fraction=0.2, seed=0, groups=["a", "b"])
    with pytest.raises(ValueError, match="val_fraction"):
        split_train_val_indices(4, val_fraction=1.0, seed=0)


def test_sanitize_error_summary_scrubs_paths_and_recording_ids() -> None:
    exc = FileNotFoundError("Missing /scratch/juno/user/stage0/recABC12345.mp4 from manifest.private.json")
    summary = sanitize_error_summary(exc)
    assert "/scratch" not in summary
    assert "recABC12345" not in summary
    assert "manifest.private.json" not in summary
    assert "FileNotFoundError" in summary


def test_eval_suite_strict_one_way_imports_and_zero_forbidden_deps() -> None:
    forbidden_roots = {"scipy", "sklearn", "datasets", "timm"}
    layer_rank = {
        "config": 0,
        "probes": 0,
        "checkpoints": 0,
        "validation": 1,
        "point_tracking": 1,
        "depth": 1,
        "runner": 2,
        "__init__": 3,
    }
    eval_dir = REPO_ROOT / "nursery" / "eval"
    targets = list(sorted(eval_dir.glob("*.py"))) + [REPO_ROOT / "scripts" / "eval_vision.py"]

    for py_file in targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        src_mod = py_file.stem if py_file.parent == eval_dir else None
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"Forbidden import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import {node.module} in {py_file.name}"
                if src_mod is not None and node.module.startswith("nursery.eval."):
                    dst_mod = node.module.split(".")[2]
                    assert dst_mod in layer_rank, f"Unclassified eval module {dst_mod}"
                    assert layer_rank[dst_mod] < layer_rank[src_mod], (
                        f"Sideways/upward eval import forbidden: {src_mod} (L{layer_rank[src_mod]}) "
                        f"-> {dst_mod} (L{layer_rank[dst_mod]})"
                    )


def test_spearman_and_ridge_accumulator_basics() -> None:
    assert spearman_rank_correlation(np.array([1, 2, 2, 4]), np.array([1, 3, 2, 4])) == pytest.approx(
        np.sqrt(0.9), abs=1e-6
    )
    acc = RidgeAccumulator(2)
    assert acc.count == 0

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
    forbidden_top_level = {"cv2", "h5py"}
    layer_rank = {
        "config": 0,
        "probes": 0,
        "checkpoints": 0,
        "validation": 1,
        "point_tracking": 1,
        "depth": 1,
        "segmentation": 1,
        "physics": 1,
        "grounding": 1,
        "runner": 2,
        "__init__": 3,
    }
    eval_dir = REPO_ROOT / "nursery" / "eval"
    targets = list(sorted(eval_dir.glob("*.py"))) + [
        REPO_ROOT / "scripts" / "eval_vision.py",
        REPO_ROOT / "scripts" / "eval_language.py",
    ]

    for py_file in targets:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        src_mod = py_file.stem if py_file.parent == eval_dir else None
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, (
                        f"Eager top-level optional import {alias.name} forbidden in {py_file.name}"
                    )
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                assert top_node.module.split(".")[0] not in forbidden_top_level, (
                    f"Eager top-level optional import {top_node.module} forbidden in {py_file.name}"
                )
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


def test_canonical_language_yaml_and_pure_numpy_hungarian_and_cc() -> None:
    import itertools

    from nursery.eval.probes import (
        choice_credit,
        connected_component_at_seed,
        linear_sum_assignment_min,
    )

    lang_cfg = load_eval_config(REPO_ROOT / "configs" / "eval" / "language.yaml")
    assert lang_cfg.runtime.out_dir == "outputs/eval/language"
    assert lang_cfg.grounding.styles == ("realistic", "cartoon")

    assert choice_credit(0.8, 0.2) == 1.0
    assert choice_credit(0.2, 0.8) == 0.0
    assert choice_credit(0.5, 0.5) == 0.5
    assert choice_credit(float("nan"), 0.5) == 0.5

    # 4-connected component at seed vs diagonal (must NOT bridge diagonal!).
    mask = np.array(
        [
            [True, True, False, False],
            [True, False, True, True],
            [False, False, True, True],
            [False, False, True, False],
        ],
        dtype=bool,
    )
    # Seed at (0, 0) extracts size-3 top-left CC without crossing diagonal to (1, 2).
    cc_seed = connected_component_at_seed(mask, 0, 0)
    assert int(cc_seed.sum()) == 3
    assert bool(cc_seed[0, 0]) and bool(cc_seed[0, 1]) and bool(cc_seed[1, 0])
    assert not bool(cc_seed[1, 2])

    # Seed on False pixel (0, 3) falls back to LARGEST CC (size-5 bottom-right CC).
    cc_fallback = connected_component_at_seed(mask, 0, 3)
    assert int(cc_fallback.sum()) == 5 and bool(cc_fallback[2, 2])

    # Empty mask -> all-False without error.
    assert int(connected_component_at_seed(np.zeros((3, 3), dtype=bool), 1, 1).sum()) == 0

    # Kuhn-Munkres checked against exact brute-force permutation oracle across square, wide, tall, tied, negative.
    rng = np.random.default_rng(123)
    for n_rows, n_cols in [(0, 3), (3, 0), (4, 4), (3, 5), (5, 3), (5, 5)]:
        for trial in range(8):
            if trial == 0 and n_rows > 0 and n_cols > 0:
                cost = rng.integers(-3, 4, size=(n_rows, n_cols)).astype(np.float64)  # heavy ties & negatives
            else:
                cost = rng.normal(size=(n_rows, n_cols))
            r_idx, c_idx = linear_sum_assignment_min(cost)
            k = min(n_rows, n_cols)
            assert len(r_idx) == k and len(c_idx) == k
            if k == 0:
                continue
            got_cost = float(cost[r_idx, c_idx].sum())
            if n_rows <= n_cols:
                best = min(
                    sum(float(cost[r, perm[r]]) for r in range(n_rows))
                    for perm in itertools.permutations(range(n_cols), n_rows)
                )
            else:
                best = min(
                    sum(float(cost[perm[c], c]) for c in range(n_cols))
                    for perm in itertools.permutations(range(n_rows), n_cols)
                )
            assert got_cost == pytest.approx(best, abs=1e-9)


def test_prepare_eval_benchmarks_matlab_v5_parser_and_zorro_converter(tmp_path: Path) -> None:
    import importlib.util
    import json
    import struct
    import zlib

    script_path = REPO_ROOT / "scripts" / "prepare_eval_benchmarks.py"
    spec = importlib.util.spec_from_file_location("prep_bench", script_path)
    assert spec is not None and spec.loader is not None
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)

    def _pack_elem(dtype_code: int, payload: bytes) -> bytes:
        pad = (8 - (len(payload) % 8)) % 8
        return struct.pack("<II", dtype_code, len(payload)) + payload + (b"\x00" * pad)

    def _pack_matrix(name: str, values: list[int]) -> bytes:
        e0 = _pack_elem(6, struct.pack("<II", 6, 0))  # array flags
        e1 = _pack_elem(5, struct.pack("<ii", 1, len(values)))  # dims
        e2 = _pack_elem(1, name.encode("ascii"))  # name
        e3 = _pack_elem(5, struct.pack(f"<{len(values)}i", *values))  # int32 data
        body = e0 + e1 + e2 + e3
        raw_mat = struct.pack("<II", 14, len(body)) + body
        comp = zlib.compress(raw_mat)
        return struct.pack("<II", 15, len(comp)) + comp

    header = b"MATLAB 5.0 MAT-file".ljust(128, b" ")
    blob = header + _pack_matrix("trainNdxs", [1, 3, 5]) + _pack_matrix("testNdxs", [2, 4])
    parsed = prep.parse_matlab_v5_int_vectors(blob)
    assert parsed["trainNdxs"].tolist() == [1, 3, 5]
    assert parsed["testNdxs"].tolist() == [2, 4]

    # Zorro raw sentences converter: alternating (bad, good) lines -> explicit sentence_good / sentence_bad JSONL.
    raw_dir = tmp_path / "zorro_raw"
    raw_dir.mkdir()
    (raw_dir / "agreement_subject_verb-in_animacy.txt").write_text(
        "the dogs runs .\nthe dogs run .\n",
        encoding="utf-8",
    )
    out_z = tmp_path / "zorro_out"
    counts = prep.convert_zorro_sentences_dir(raw_dir, out_z)
    assert counts == {"subject_verb_agreement": 1}
    rec = json.loads((out_z / "subject_verb_agreement.json").read_text(encoding="utf-8").strip())
    assert rec["sentence_good"] == "the dogs run."
    assert rec["sentence_bad"] == "the dogs runs."

    # Tar extraction enforces 0o700/0o600 permissions, fresh mtimes (never backdated >30d), and blocks "../".
    import io
    import stat
    import tarfile
    import time

    tar_p = tmp_path / "stale_perms.tar"
    old_mtime = 1_500_000_000
    with tarfile.open(tar_p, "w") as tf:
        d_info = tarfile.TarInfo("sub")
        d_info.type = tarfile.DIRTYPE
        d_info.mode = 0o755
        d_info.mtime = old_mtime
        tf.addfile(d_info)

        payload = b"hello benchmark\n"
        f_info = tarfile.TarInfo("sub/item.txt")
        f_info.size = len(payload)
        f_info.mode = 0o755
        f_info.mtime = old_mtime
        tf.addfile(f_info, io.BytesIO(payload))

    ext_dir = tmp_path / "extracted_fresh"
    now = time.time()
    prep._extract_tar_private_fresh(tar_p, ext_dir)
    out_file = ext_dir / "sub" / "item.txt"
    assert out_file.read_bytes() == b"hello benchmark\n"
    assert stat.S_IMODE((ext_dir / "sub").stat().st_mode) == 0o700
    assert stat.S_IMODE(out_file.stat().st_mode) == 0o600
    assert out_file.stat().st_mtime >= now - 5.0

    bad_tar = tmp_path / "traversal.tar"
    with tarfile.open(bad_tar, "w") as tf:
        evil = tarfile.TarInfo("../escape.txt")
        evil.size = 1
        tf.addfile(evil, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe path"):
        prep._extract_tar_private_fresh(bad_tar, tmp_path / "bad_dest")

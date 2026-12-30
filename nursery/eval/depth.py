"""Frozen-backbone monocular dense depth (NYUv2) & pairwise relative depth (UniQA-3D) probes.

Uses closed-form float64 ridge regression (``nursery.eval.probes.RidgeAccumulator``)
over unplugged single-frame patch features, with optional ``scene_id`` group-aware
validation splits for lambda tuning and clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from nursery.eval.checkpoints import (
    FeatureNorm,
    FeatureSpace,
    LoadedCheckpoint,
    extract_image_patch_features,
    extract_pair_in_context_features,
    preprocess_rgb_frames,
)
from nursery.eval.probes import (
    RidgeAccumulator,
    choice_credit,
    clustered_bootstrap_ci,
    load_rgb_image,
    read_manifest_records,
    resolve_manifest_path,
    sample_feature_grid,
    spearman_rank_correlation,
    split_train_val_indices,
)

DEFAULT_RIDGE_LAMBDAS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
StereoEncodingMode = Literal["pair_in_context", "single_frame"]
StereoReadoutMode = Literal["soft_argmax_local", "argmax"]
_SampleT = TypeVar("_SampleT")


@dataclass(frozen=True)
class DenseDepthConfig:
    """Configuration for frozen-backbone dense depth linear probe (e.g. NYUv2)."""

    height: int = 192
    width: int = 256
    feature_space: FeatureSpace = "h"
    feature_layer: int = -1
    feature_norm: FeatureNorm = "none"
    concat_global: bool = True
    min_depth: float = 0.1
    max_depth: float = 10.0
    ridge_lambdas: tuple[float, ...] = DEFAULT_RIDGE_LAMBDAS
    val_fraction: float = 0.15
    pairwise_samples_per_image: int = 200
    pairwise_min_ratio: float = 1.10
    batch_size: int = 32
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class RelativeDepthConfig:
    """Configuration for frozen-backbone pairwise relative depth probe (e.g. DIW / monocular pairs)."""

    height: int = 192
    width: int = 256
    feature_space: FeatureSpace = "h"
    feature_layer: int = -1
    feature_norm: FeatureNorm = "none"
    ridge_lambdas: tuple[float, ...] = DEFAULT_RIDGE_LAMBDAS
    val_fraction: float = 0.15
    batch_size: int = 32
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class StereoDepthConfig:
    """Configuration for zero-shot UniQA-3D / BabyZWM stereo-disparity relative depth."""

    height: int = 256
    width: int = 256
    encoding_mode: StereoEncodingMode = "pair_in_context"
    feature_space: FeatureSpace = "h"
    feature_layer: int = -1
    feature_norm: FeatureNorm = "layernorm"
    readout: StereoReadoutMode = "soft_argmax_local"
    local_radius: int = 1
    temperature: float = 0.05
    zoom_iters: int = 2
    zoom_factor: float = 0.5
    batch_size: int = 32
    max_pairs: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class DenseDepthSample:
    """Single RGB + dense depth map example."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H_d, W_d) float32 in meters (<= 0 indicates invalid pixels)
    split: str = "test"
    scene_id: str | None = None


@dataclass(frozen=True)
class RelativeDepthSample:
    """Single RGB + pairwise relative depth query example (UniQA-3D / DIW style)."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    pairs: np.ndarray  # (P, 4) float32 normalized [0, 1] in (x1, y1, x2, y2) order
    closer: np.ndarray  # (P,) int64: 0 if point 1 is closer, 1 if point 2 is closer
    split: str = "test"
    scene_id: str | None = None


def _load_depth_array(path: Path, *, depth_scale: float = 1000.0) -> np.ndarray:
    if path.suffix == ".npy":
        return np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            key = "depth" if "depth" in data.files else data.files[0]
            return np.ascontiguousarray(data[key], dtype=np.float32)
    if depth_scale <= 0.0:
        raise ValueError(f"depth_scale must be > 0, got {depth_scale}")
    with Image.open(path) as img:
        return np.ascontiguousarray(np.asarray(img, dtype=np.float32) / float(depth_scale), dtype=np.float32)


def _scene_id(rec: dict[str, Any]) -> str | None:
    raw = rec.get("scene_id")
    return None if raw is None or str(raw).strip() == "" else str(raw)


def _load_split_samples(
    manifest_path: Path,
    builder: Callable[[dict[str, Any], int, Path, str], _SampleT],
    *,
    max_train: int | None = None,
    max_test: int | None = None,
) -> tuple[list[_SampleT], list[_SampleT]]:
    if max_train is not None and max_train <= 0:
        raise ValueError(f"max_train must be > 0, got {max_train}")
    if max_test is not None and max_test <= 0:
        raise ValueError(f"max_test must be > 0, got {max_test}")
    mpath = Path(manifest_path)
    base_dir = mpath.parent
    train_s: list[_SampleT] = []
    test_s: list[_SampleT] = []
    for idx, rec in enumerate(read_manifest_records(mpath)):
        split = str(rec.get("split", "test")).lower()
        target, limit = (train_s, max_train) if split == "train" else (test_s, max_test)
        if limit is not None and len(target) >= limit:
            continue
        target.append(builder(rec, idx, base_dir, split))
    return train_s, test_s


def load_dense_depth_manifest(
    manifest_path: Path,
    *,
    depth_scale: float = 1000.0,
    max_train: int | None = None,
    max_test: int | None = None,
) -> tuple[list[DenseDepthSample], list[DenseDepthSample]]:
    """Load train/test dense depth samples from a JSONL or JSON manifest."""

    def _build(rec: dict[str, Any], idx: int, base_dir: Path, split: str) -> DenseDepthSample:
        rgb = load_rgb_image(resolve_manifest_path(base_dir, str(rec["rgb"])))
        depth = _load_depth_array(
            resolve_manifest_path(base_dir, str(rec["depth"])),
            depth_scale=float(rec.get("depth_scale", depth_scale)),
        )
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            raise ValueError(f"Record {idx}: expected 2D depth map, got {depth.shape}")
        return DenseDepthSample(
            name=str(rec.get("name", f"sample_{idx:05d}")),
            rgb=rgb,
            depth=depth,
            split=split,
            scene_id=_scene_id(rec),
        )

    return _load_split_samples(manifest_path, _build, max_train=max_train, max_test=max_test)


def _parse_relative_pairs(rec: dict[str, Any], idx: int, img_h: int, img_w: int) -> tuple[np.ndarray, np.ndarray]:
    if "pairs" in rec:
        raw_pairs = rec["pairs"]
        if len(raw_pairs) == 0:
            coords, closer = np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        else:
            arr = np.asarray(raw_pairs, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 5:
                raise ValueError(f"Record {idx}: expected pairs shape (P, 5), got {arr.shape}")
            raw_closer = arr[:, 4]
            if not np.all((raw_closer == 0.0) | (raw_closer == 1.0)):
                raise ValueError(f"Record {idx}: closer labels must be 0 or 1")
            coords, closer = arr[:, :4].copy(), raw_closer.astype(np.int64)
    else:
        pts_a = np.asarray(rec["points_a"], dtype=np.float32)
        pts_b = np.asarray(rec["points_b"], dtype=np.float32)
        raw_closer = np.asarray(rec["closer"])
        if raw_closer.ndim != 1:
            raise ValueError(f"Record {idx}: expected 1D closer array, got {raw_closer.shape}")
        if raw_closer.size == 0 and pts_a.size == 0 and pts_b.size == 0:
            coords, closer = np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        else:
            if pts_a.ndim != 2 or pts_a.shape[1] != 2 or pts_b.shape != pts_a.shape:
                raise ValueError(f"Record {idx}: expected points_a/b (P, 2), got {pts_a.shape} and {pts_b.shape}")
            if raw_closer.shape[0] != pts_a.shape[0]:
                raise ValueError(f"Record {idx}: closer length ({raw_closer.shape[0]}) != points ({pts_a.shape[0]})")
            if not np.all((raw_closer == 0) | (raw_closer == 1)):
                raise ValueError(f"Record {idx}: closer labels must be 0 or 1")
            coords, closer = np.concatenate([pts_a, pts_b], axis=-1), raw_closer.astype(np.int64)

    coord_space = str(rec.get("coord_space", "auto")).lower()
    if coord_space == "pixel" or (coord_space == "auto" and coords.size > 0 and float(coords.max()) > 1.5):
        coords[:, [0, 2]] /= float(img_w)
        coords[:, [1, 3]] /= float(img_h)
    return coords, closer


def load_relative_depth_manifest(
    manifest_path: Path,
    *,
    max_train: int | None = None,
    max_test: int | None = None,
) -> tuple[list[RelativeDepthSample], list[RelativeDepthSample]]:
    """Load train/test pairwise relative depth samples (UniQA-3D / DIW format)."""

    def _build(rec: dict[str, Any], idx: int, base_dir: Path, split: str) -> RelativeDepthSample:
        rgb = load_rgb_image(resolve_manifest_path(base_dir, str(rec["rgb"])))
        coords, closer = _parse_relative_pairs(rec, idx, rgb.shape[0], rgb.shape[1])
        return RelativeDepthSample(
            name=str(rec.get("name", f"rel_{idx:05d}")),
            rgb=rgb,
            pairs=coords,
            closer=closer,
            split=split,
            scene_id=_scene_id(rec),
        )

    return _load_split_samples(manifest_path, _build, max_train=max_train, max_test=max_test)


def _validate_ridge_lambdas(lambdas: Sequence[float]) -> None:
    if not lambdas or any(float(lam) <= 0.0 for lam in lambdas):
        raise ValueError("ridge_lambdas must be a non-empty sequence of positive floats")


def _extract_features_for_samples(
    loaded: LoadedCheckpoint,
    rgbs: Sequence[np.ndarray],
    cfg: DenseDepthConfig | RelativeDepthConfig,
) -> Tensor:
    step = max(1, cfg.batch_size)
    chunks: list[Tensor] = []
    for s in range(0, len(rgbs), step):
        batch = torch.stack(
            [
                preprocess_rgb_frames(rgb, height=cfg.height, width=cfg.width, patch_size=loaded.patch_size)[0]
                for rgb in rgbs[s : s + step]
            ],
            dim=0,
        )
        chunks.append(
            extract_image_patch_features(
                loaded.vision,
                batch,
                feature_space=cfg.feature_space,
                feature_layer=cfg.feature_layer,
                feature_norm=cfg.feature_norm,
                batch_size=step,
                use_bf16=cfg.use_bf16,
            )
        )
    return torch.cat(chunks, dim=0)


def _patch_design(feat_map: Tensor, *, concat_global: bool) -> Tensor:
    h_p, w_p, dim = feat_map.shape
    flat = feat_map.reshape(h_p * w_p, dim)
    if not concat_global:
        return flat
    return torch.cat([flat, flat.mean(dim=0, keepdim=True).expand(h_p * w_p, dim)], dim=-1)


def _downsample_log_depth(
    depth_hw: np.ndarray, *, grid_h: int, grid_w: int, min_depth: float, max_depth: float
) -> tuple[Tensor, Tensor]:
    d = torch.from_numpy(np.array(depth_hw, dtype=np.float32, copy=True))
    valid = (d > min_depth) & (d < max_depth) & torch.isfinite(d)
    safe_log = torch.where(valid, torch.log(d.clamp(min=min_depth, max=max_depth)), torch.zeros_like(d))
    num = F.adaptive_avg_pool2d(safe_log[None, None], (grid_h, grid_w))[0, 0]
    den = F.adaptive_avg_pool2d(valid.float()[None, None], (grid_h, grid_w))[0, 0]
    patch_valid = den > 1e-4
    patch_log = torch.where(patch_valid, num / den.clamp(min=1e-6), torch.zeros_like(num))
    return patch_log.reshape(-1), patch_valid.reshape(-1)


def compute_dense_depth_metrics(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    *,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    pairwise_samples: int = 200,
    pairwise_min_ratio: float = 1.10,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Compute NYUv2 dense depth + sampled pairwise ordering metrics on valid pixels."""
    pred, gt = np.asarray(pred_depth, dtype=np.float64), np.asarray(gt_depth, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"pred_depth {pred.shape} must match gt_depth {gt.shape}")
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(gt) & np.isfinite(pred)
    if not np.any(valid):
        return {}

    p, g = np.clip(pred[valid], min_depth, max_depth), gt[valid]
    ratio, diff, log_diff = np.maximum(p / g, g / p), p - g, np.log(p) - np.log(g)
    silog_var = max(0.0, float(np.mean(log_diff**2) - (np.mean(log_diff) ** 2)))
    metrics: dict[str, float] = {
        "abs_rel": float(np.mean(np.abs(diff) / g)),
        "sq_rel": float(np.mean((diff**2) / g)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rmse_log": float(np.sqrt(np.mean(log_diff**2))),
        "silog": float(100.0 * math.sqrt(silog_var)),
        "delta_1": float(np.mean(ratio < 1.25)),
        "delta_2": float(np.mean(ratio < 1.25**2)),
        "delta_3": float(np.mean(ratio < 1.25**3)),
        "spearman_rho": spearman_rank_correlation(p, g),
    }
    if pairwise_samples > 0 and p.size >= 2:
        gen = rng if rng is not None else np.random.default_rng(0)
        ia = gen.integers(0, p.size, size=pairwise_samples * 4)
        ib = gen.integers(0, p.size, size=pairwise_samples * 4)
        keep = (ia != ib) & (np.maximum(g[ia] / g[ib], g[ib] / g[ia]) >= pairwise_min_ratio)
        if np.any(keep):
            ka, kb = ia[keep][:pairwise_samples], ib[keep][:pairwise_samples]
            pred_diff = p[ka] - p[kb]
            ties = np.abs(pred_diff) <= 1e-8
            correct = np.where(ties, 0.5, ((pred_diff < 0.0) == (g[ka] < g[kb])).astype(np.float64))
            metrics["pairwise_rel_acc"] = float(np.mean(correct))
    return metrics


def _predict_dense_depth(
    feat_map: Tensor, w: Tensor, b: float, cfg: DenseDepthConfig, target_hw: tuple[int, int]
) -> np.ndarray:
    h_p, w_p, _ = feat_map.shape
    log_grid = (_patch_design(feat_map, concat_global=cfg.concat_global) @ w + b).reshape(1, 1, h_p, w_p)
    log_up = F.interpolate(log_grid, size=target_hw, mode="bilinear", align_corners=False)[0, 0]
    return torch.exp(log_up.clamp(math.log(cfg.min_depth), math.log(cfg.max_depth))).numpy()


@torch.no_grad()
def evaluate_dense_depth_probe(
    loaded: LoadedCheckpoint,
    train_samples: Sequence[DenseDepthSample],
    test_samples: Sequence[DenseDepthSample],
    *,
    config: DenseDepthConfig | None = None,
) -> dict[str, Any]:
    """Fit a closed-form ridge linear depth probe on ``train_samples`` and evaluate on ``test_samples``."""
    if not train_samples or not test_samples:
        raise ValueError("evaluate_dense_depth_probe requires non-empty train_samples and test_samples")
    cfg = config or DenseDepthConfig()
    _validate_ridge_lambdas(cfg.ridge_lambdas)

    loaded.vision.eval()
    tr_f = _extract_features_for_samples(loaded, [s.rgb for s in train_samples], cfg)
    te_f = _extract_features_for_samples(loaded, [s.rgb for s in test_samples], cfg)
    grid_h, grid_w, raw_dim = int(tr_f.shape[1]), int(tr_f.shape[2]), int(tr_f.shape[3])
    feat_dim = raw_dim * 2 if cfg.concat_global else raw_dim
    fit_idx, val_idx = split_train_val_indices(
        len(train_samples), cfg.val_fraction, cfg.seed, groups=[s.scene_id for s in train_samples]
    )

    def _accum(indices: Sequence[int]) -> RidgeAccumulator:
        acc = RidgeAccumulator(feat_dim)
        for i in indices:
            y_log, valid = _downsample_log_depth(
                train_samples[i].depth,
                grid_h=grid_h,
                grid_w=grid_w,
                min_depth=cfg.min_depth,
                max_depth=cfg.max_depth,
            )
            if valid.any():
                acc.update(_patch_design(tr_f[i], concat_global=cfg.concat_global)[valid], y_log[valid])
        return acc

    fit_acc, val_acc = _accum(fit_idx), _accum(val_idx)
    best_lam = cfg.ridge_lambdas[len(cfg.ridge_lambdas) // 2]
    if fit_acc.count > 0 and val_acc.count > 0 and len(cfg.ridge_lambdas) > 1:
        best_val = float("inf")
        for lam in cfg.ridge_lambdas:
            w_c, b_c = fit_acc.solve(lam, fit_intercept=True)
            scores = [
                mv["rmse_log"]
                for i in val_idx
                if "rmse_log"
                in (
                    mv := compute_dense_depth_metrics(
                        _predict_dense_depth(tr_f[i], w_c, b_c, cfg, train_samples[i].depth.shape),
                        train_samples[i].depth,
                        min_depth=cfg.min_depth,
                        max_depth=cfg.max_depth,
                        pairwise_samples=0,
                    )
                )
            ]
            if scores and (mean_v := sum(scores) / float(len(scores))) < best_val:
                best_val, best_lam = mean_v, lam

    full_acc = fit_acc.merge(val_acc)
    weights, bias = full_acc.solve(best_lam, fit_intercept=True)
    mean_train_depth = math.exp(float((full_acc.sum_y / float(full_acc.count)).item()))

    per_img: list[dict[str, float]] = []
    clusters: list[str] = []
    baselines: list[dict[str, float]] = []
    for idx, sample in enumerate(test_samples):
        pred = _predict_dense_depth(te_f[idx], weights, bias, cfg, sample.depth.shape)
        m = compute_dense_depth_metrics(
            pred, sample.depth, min_depth=cfg.min_depth, max_depth=cfg.max_depth,
            pairwise_samples=cfg.pairwise_samples_per_image, pairwise_min_ratio=cfg.pairwise_min_ratio,
            rng=np.random.default_rng(cfg.seed + idx * 1009 + 7),
        )
        if not m:
            continue
        per_img.append(m)
        clusters.append(sample.scene_id if sample.scene_id is not None else f"__img_{idx}")
        bm = compute_dense_depth_metrics(
            np.full_like(sample.depth, mean_train_depth, dtype=np.float32),
            sample.depth, min_depth=cfg.min_depth, max_depth=cfg.max_depth, pairwise_samples=0,
        )
        if bm:
            baselines.append(bm)
    if not per_img:
        raise RuntimeError("No valid depth pixels found in test_samples.")

    result: dict[str, Any] = {
        "benchmark": "dense_depth", **loaded.metadata_fields(), "encoding_mode": "single_frame",
        "height": cfg.height, "width": cfg.width, "concat_global": cfg.concat_global,
        "selected_ridge_lambda": best_lam, "n_train_images": len(train_samples),
        "n_test_images": len(per_img), "n_test_clusters": len(set(clusters)),
    }
    for k in sorted({key for m in per_img for key in m}):
        vals = [m[k] for m in per_img if k in m]
        if vals:
            result[k] = round(sum(vals) / float(len(vals)), 6)
    if cfg.bootstrap_resamples > 0:
        for off, key in enumerate(("abs_rel", "rmse", "delta_1", "spearman_rho", "pairwise_rel_acc")):
            pairs = [(m[key], c) for m, c in zip(per_img, clusters) if key in m]
            if pairs:
                lo, hi = clustered_bootstrap_ci(
                    [v for v, _ in pairs], cluster_ids=[c for _, c in pairs],
                    n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + off,
                )
                result[f"{key}_ci95_lo"], result[f"{key}_ci95_hi"] = round(lo, 6), round(hi, 6)
    if baselines:
        result["constant_baseline_abs_rel"] = round(sum(m["abs_rel"] for m in baselines) / float(len(baselines)), 6)
        result["constant_baseline_delta_1"] = round(sum(m["delta_1"] for m in baselines) / float(len(baselines)), 6)
    return result


def _pair_differences(feat_map: Tensor, sample: RelativeDepthSample) -> tuple[Tensor, Tensor]:
    if sample.pairs.shape[0] == 0:
        return torch.empty((0, feat_map.shape[-1]), dtype=torch.float32), torch.empty((0,), dtype=torch.float32)
    ca = torch.from_numpy(np.array(sample.pairs[:, :2], dtype=np.float32, copy=True))
    cb = torch.from_numpy(np.array(sample.pairs[:, 2:4], dtype=np.float32, copy=True))
    diff = sample_feature_grid(feat_map, ca) - sample_feature_grid(feat_map, cb)
    is_a = torch.from_numpy(np.array(sample.closer == 0, dtype=bool, copy=True))
    labels = torch.where(is_a, torch.ones(sample.closer.shape[0]), -torch.ones(sample.closer.shape[0]))
    return diff, labels


def _score_pairs(diffs: Tensor, labels: Tensor, weights: Tensor) -> tuple[float, int]:
    if diffs.shape[0] == 0:
        return 0.0, 0
    scores = diffs @ weights
    correct = ((scores > 0.0) == (labels > 0.0)).float()
    credits = torch.where(scores.abs() <= 1e-8, torch.full_like(correct, 0.5), correct)
    return float(credits.sum().item()), int(diffs.shape[0])


@torch.no_grad()
def evaluate_relative_depth_probe(
    loaded: LoadedCheckpoint,
    train_samples: Sequence[RelativeDepthSample],
    test_samples: Sequence[RelativeDepthSample],
    *,
    config: RelativeDepthConfig | None = None,
) -> dict[str, Any]:
    """Fit a zero-bias antisymmetric ridge probe on pairwise relative depth (UniQA-3D style)."""
    if not train_samples or not test_samples:
        raise ValueError("evaluate_relative_depth_probe requires non-empty train_samples and test_samples")
    cfg = config or RelativeDepthConfig()
    _validate_ridge_lambdas(cfg.ridge_lambdas)

    loaded.vision.eval()
    tr_f = _extract_features_for_samples(loaded, [s.rgb for s in train_samples], cfg)
    te_f = _extract_features_for_samples(loaded, [s.rgb for s in test_samples], cfg)
    fit_idx, val_idx = split_train_val_indices(
        len(train_samples), cfg.val_fraction, cfg.seed, groups=[s.scene_id for s in train_samples]
    )

    fit_acc, val_acc = RidgeAccumulator(int(tr_f.shape[-1])), RidgeAccumulator(int(tr_f.shape[-1]))
    for i in fit_idx:
        fit_acc.update(*_pair_differences(tr_f[i], train_samples[i]))
    val_pairs = [_pair_differences(tr_f[i], train_samples[i]) for i in val_idx]
    for x_p, y_p in val_pairs:
        val_acc.update(x_p, y_p)

    best_lam = cfg.ridge_lambdas[len(cfg.ridge_lambdas) // 2]
    if fit_acc.count > 0 and val_acc.count > 0 and len(cfg.ridge_lambdas) > 1:
        best_acc = -1.0
        for lam in cfg.ridge_lambdas:
            w_c, _ = fit_acc.solve(lam, fit_intercept=False)
            scored = [_score_pairs(x_v, y_v, w_c) for x_v, y_v in val_pairs]
            tot_n = sum(n for _, n in scored)
            if tot_n > 0 and (acc := sum(c for c, _ in scored) / float(tot_n)) > best_acc:
                best_acc, best_lam = acc, lam

    weights, _ = fit_acc.merge(val_acc).solve(best_lam, fit_intercept=False)
    total_cred, total_pairs = 0.0, 0
    img_accs, img_counts, clusters = [], [], []
    for idx, sample in enumerate(test_samples):
        cred, cnt = _score_pairs(*_pair_differences(te_f[idx], sample), weights)
        if cnt > 0:
            total_cred += cred
            total_pairs += cnt
            img_accs.append(cred / float(cnt))
            img_counts.append(float(cnt))
            clusters.append(sample.scene_id if sample.scene_id is not None else f"__img_{idx}")
    if total_pairs == 0:
        raise RuntimeError("No valid point pairs found in test_samples.")

    result: dict[str, Any] = {
        "benchmark": "relative_depth", **loaded.metadata_fields(), "encoding_mode": "single_frame",
        "height": cfg.height, "width": cfg.width, "selected_ridge_lambda": best_lam,
        "n_train_images": len(train_samples), "n_test_images": len(img_accs),
        "n_test_clusters": len(set(clusters)), "n_test_pairs": total_pairs,
        "rel_depth_acc": round(total_cred / float(total_pairs), 6),
        "rel_depth_acc_macro": round(sum(img_accs) / float(len(img_accs)), 6), "chance": 0.5,
    }
    if cfg.bootstrap_resamples > 0:
        mi_lo, mi_hi = clustered_bootstrap_ci(
            img_accs, cluster_ids=clusters, weights=img_counts, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed
        )
        ma_lo, ma_hi = clustered_bootstrap_ci(
            img_accs, cluster_ids=clusters, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + 1
        )
        result["rel_depth_acc_ci95_lo"], result["rel_depth_acc_ci95_hi"] = round(mi_lo, 6), round(mi_hi, 6)
        result["rel_depth_acc_macro_ci95_lo"], result["rel_depth_acc_macro_ci95_hi"] = round(ma_lo, 6), round(ma_hi, 6)
    return result


@dataclass(frozen=True)
class StereoDepthPair:
    """Single binocular stereo pair with two ground-truth depth points (UniQA-3D / BabyZWM)."""

    pair_id: str
    dataset_name: str
    query_rgb: np.ndarray  # (H, W, 3) uint8
    target_rgb: np.ndarray  # (H, W, 3) uint8
    point0_xy: tuple[float, float]  # normalized [0, 1] (x, y)
    point1_xy: tuple[float, float]  # normalized [0, 1] (x, y)
    depth0: float
    depth1: float


def load_stereo_depth_dataset(
    path: Path,
    *,
    frames_root: Path | None = None,
    max_pairs: int | None = None,
) -> list[StereoDepthPair]:
    """Load official BabyZWM / UniQA-3D ``stereo_depth/dataset.json`` + stereo PNG frames."""
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError(f"max_pairs must be > 0, got {max_pairs}")
    src = Path(path)
    if src.is_dir():
        candidates = [src / "stereo_depth" / "dataset.json", src / "dataset.json"]
        json_path = next((p for p in candidates if p.is_file()), None)
        if json_path is None:
            raise FileNotFoundError("stereo_depth dataset.json not found")
    else:
        if not src.is_file():
            raise FileNotFoundError("stereo_depth dataset.json not found")
        json_path = src

    f_root = Path(frames_root) if frames_root is not None else (json_path.parent / "frames")
    entries = read_manifest_records(json_path)
    by_uid = {str(e["uid"]): e for e in entries if "uid" in e}

    img_cache: dict[str, np.ndarray] = {}

    def _get_img(rel_path: str) -> np.ndarray:
        if rel_path not in img_cache:
            img_cache[rel_path] = load_rgb_image(resolve_manifest_path(f_root, rel_path))
        return img_cache[rel_path]

    pairs: list[StereoDepthPair] = []
    for uid0 in sorted(by_uid):
        if not uid0.endswith("_point0"):
            continue
        base_id = uid0[: -len("_point0")]
        uid1 = f"{base_id}_point1"
        if uid1 not in by_uid:
            continue
        e0, e1 = by_uid[uid0], by_uid[uid1]
        ds_name = str(e0.get("dataset_name", "stereo"))
        if str(e1.get("dataset_name", "stereo")) != ds_name:
            raise ValueError("Mismatched dataset_name between _point0 and _point1")
        q_rgb = _get_img(str(e0["query_frame_file"]))
        t_rgb = _get_img(str(e0["target_frame_file"]))
        pairs.append(
            StereoDepthPair(
                pair_id=base_id,
                dataset_name=ds_name,
                query_rgb=q_rgb,
                target_rgb=t_rgb,
                point0_xy=(float(e0["query_x_raster"]), float(e0["query_y_raster"])),
                point1_xy=(float(e1["query_x_raster"]), float(e1["query_y_raster"])),
                depth0=float(e0["depth"]),
                depth1=float(e1["depth"]),
            )
        )
        if max_pairs is not None and len(pairs) >= max_pairs:
            break

    if not pairs:
        raise ValueError("No valid (_point0, _point1) pairs found in stereo_depth dataset")
    return pairs


def _match_single_query(
    q_feat: Tensor,
    t_feat: Tensor,
    q_xy: tuple[float, float],
    *,
    readout: StereoReadoutMode,
    local_radius: int,
    temperature: float,
) -> tuple[float, float]:
    coords = torch.tensor([[q_xy[0], q_xy[1]]], dtype=torch.float32)
    q_desc = sample_feature_grid(q_feat, coords)  # (1, D)
    h_p, w_p, _ = t_feat.shape
    q_norm = F.normalize(q_desc.float(), dim=-1, eps=1e-8)
    t_norm = F.normalize(t_feat.float(), dim=-1, eps=1e-8)
    sim = torch.einsum("nd,hwd->nhw", q_norm, t_norm)[0]  # (H_p, W_p)

    flat_idx = int(sim.reshape(-1).argmax().item())
    peak_r, peak_c = divmod(flat_idx, w_p)
    if readout == "argmax" or local_radius <= 0:
        return (peak_c + 0.5) / float(w_p), (peak_r + 0.5) / float(h_p)

    r_lo = max(0, peak_r - local_radius)
    r_hi = min(h_p - 1, peak_r + local_radius)
    c_lo = max(0, peak_c - local_radius)
    c_hi = min(w_p - 1, peak_c + local_radius)
    sub = sim[r_lo : r_hi + 1, c_lo : c_hi + 1].reshape(-1)
    weights = torch.softmax(sub / float(temperature), dim=0)
    rr, cc = torch.meshgrid(
        torch.arange(r_lo, r_hi + 1, dtype=torch.float32),
        torch.arange(c_lo, c_hi + 1, dtype=torch.float32),
        indexing="ij",
    )
    px = float((weights * ((cc.reshape(-1) + 0.5) / float(w_p))).sum().item())
    py = float((weights * ((rr.reshape(-1) + 0.5) / float(h_p))).sum().item())
    return px, py


def _crop_normalized_window(
    rgb: np.ndarray,
    center_xy: tuple[float, float],
    span: float,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Crop a clamped normalized square window of width ``span`` in ``(0, 1]`` around ``center_xy``."""
    h, w, _ = rgb.shape
    span_c = min(1.0, max(4.0 / float(min(h, w)), float(span)))
    half = 0.5 * span_c
    cx = min(max(float(center_xy[0]), half), 1.0 - half)
    cy = min(max(float(center_xy[1]), half), 1.0 - half)

    x0_px = max(0, min(w - 2, round((cx - half) * w)))
    x1_px = max(x0_px + 2, min(w, round((cx + half) * w)))
    y0_px = max(0, min(h - 2, round((cy - half) * h)))
    y1_px = max(y0_px + 2, min(h, round((cy + half) * h)))

    crop = np.ascontiguousarray(rgb[y0_px:y1_px, x0_px:x1_px])
    box_norm = (x0_px / float(w), y0_px / float(h), x1_px / float(w), y1_px / float(h))
    return crop, box_norm


def _encode_stereo_crops(
    loaded: LoadedCheckpoint,
    q_rgbs: Sequence[np.ndarray],
    t_rgbs: Sequence[np.ndarray],
    cfg: StereoDepthConfig,
) -> tuple[Tensor, Tensor]:
    q_t = torch.stack(
        [
            preprocess_rgb_frames(rgb, height=cfg.height, width=cfg.width, patch_size=loaded.patch_size)[0]
            for rgb in q_rgbs
        ],
        dim=0,
    )
    t_t = torch.stack(
        [
            preprocess_rgb_frames(rgb, height=cfg.height, width=cfg.width, patch_size=loaded.patch_size)[0]
            for rgb in t_rgbs
        ],
        dim=0,
    )
    if cfg.encoding_mode == "pair_in_context":
        return extract_pair_in_context_features(
            loaded.vision,
            q_t,
            t_t,
            feature_space=cfg.feature_space,
            feature_layer=cfg.feature_layer,
            feature_norm=cfg.feature_norm,
            batch_size=cfg.batch_size,
            use_bf16=cfg.use_bf16,
        )
    if cfg.encoding_mode == "single_frame":
        qf = extract_image_patch_features(
            loaded.vision,
            q_t,
            feature_space=cfg.feature_space,
            feature_layer=cfg.feature_layer,
            feature_norm=cfg.feature_norm,
            batch_size=cfg.batch_size,
            use_bf16=cfg.use_bf16,
        )
        tf = extract_image_patch_features(
            loaded.vision,
            t_t,
            feature_space=cfg.feature_space,
            feature_layer=cfg.feature_layer,
            feature_norm=cfg.feature_norm,
            batch_size=cfg.batch_size,
            use_bf16=cfg.use_bf16,
        )
        return qf, tf
    raise ValueError(f"Unsupported stereo encoding_mode={cfg.encoding_mode!r}")


@torch.no_grad()
def evaluate_stereo_depth(
    loaded: LoadedCheckpoint,
    pairs: Sequence[StereoDepthPair],
    *,
    config: StereoDepthConfig | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot UniQA-3D / BabyZWM binocular stereo relative depth ordering."""
    if not pairs:
        raise ValueError("evaluate_stereo_depth requires non-empty pairs")
    cfg = config or StereoDepthConfig()
    if cfg.zoom_iters < 0:
        raise ValueError(f"zoom_iters must be >= 0, got {cfg.zoom_iters}")
    if not (0.0 < cfg.zoom_factor < 1.0):
        raise ValueError(f"zoom_factor must be in (0, 1), got {cfg.zoom_factor}")
    if cfg.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {cfg.temperature}")

    selected = list(pairs[: cfg.max_pairs]) if cfg.max_pairs is not None else list(pairs)
    loaded.vision.eval()

    # Pass 0: batch-extract full-image stereo features across all pairs.
    q_feats0, t_feats0 = _encode_stereo_crops(
        loaded,
        [p.query_rgb for p in selected],
        [p.target_rgb for p in selected],
        cfg,
    )
    preds0: list[tuple[float, float]] = []
    preds1: list[tuple[float, float]] = []
    for i, p in enumerate(selected):
        preds0.append(
            _match_single_query(
                q_feats0[i],
                t_feats0[i],
                p.point0_xy,
                readout=cfg.readout,
                local_radius=cfg.local_radius,
                temperature=cfg.temperature,
            )
        )
        preds1.append(
            _match_single_query(
                q_feats0[i],
                t_feats0[i],
                p.point1_xy,
                readout=cfg.readout,
                local_radius=cfg.local_radius,
                temperature=cfg.temperature,
            )
        )

    # Optional batched zoom refinement passes for sub-patch stereo disparity precision.
    for z_idx in range(cfg.zoom_iters):
        span = float(cfg.zoom_factor ** (z_idx + 1))
        q_crops: list[np.ndarray] = []
        t_crops: list[np.ndarray] = []
        q_locs: list[tuple[float, float]] = []
        t_boxes: list[tuple[float, float, float, float]] = []

        for i, p in enumerate(selected):
            for q_xy, cur_pred in ((p.point0_xy, preds0[i]), (p.point1_xy, preds1[i])):
                qc, (qx0, qy0, qx1, qy1) = _crop_normalized_window(p.query_rgb, q_xy, span)
                tc, tbox = _crop_normalized_window(p.target_rgb, cur_pred, span)
                q_loc = (
                    (q_xy[0] - qx0) / max(qx1 - qx0, 1e-8),
                    (q_xy[1] - qy0) / max(qy1 - qy0, 1e-8),
                )
                q_crops.append(qc)
                t_crops.append(tc)
                q_locs.append(q_loc)
                t_boxes.append(tbox)

        qz_f, tz_f = _encode_stereo_crops(loaded, q_crops, t_crops, cfg)
        for i in range(len(selected)):
            for pt_j, target_list in ((0, preds0), (1, preds1)):
                k = 2 * i + pt_j
                px_loc, py_loc = _match_single_query(
                    qz_f[k],
                    tz_f[k],
                    q_locs[k],
                    readout=cfg.readout,
                    local_radius=cfg.local_radius,
                    temperature=cfg.temperature,
                )
                tx0, ty0, tx1, ty1 = t_boxes[k]
                target_list[i] = (tx0 + px_loc * (tx1 - tx0), ty0 + py_loc * (ty1 - ty0))

    credits: list[float] = []
    ratios: list[float] = []
    cluster_ids: list[str] = []
    by_subset: dict[str, list[float]] = {}

    for i, p in enumerate(selected):
        og_h, og_w = p.query_rgb.shape[:2]
        epe0 = math.hypot((preds0[i][0] - p.point0_xy[0]) * og_w, (preds0[i][1] - p.point0_xy[1]) * og_h)
        epe1 = math.hypot((preds1[i][0] - p.point1_xy[0]) * og_w, (preds1[i][1] - p.point1_xy[1]) * og_h)

        # Closer object (smaller depth) has larger binocular stereo disparity (larger EPE).
        if abs(p.depth0 - p.depth1) <= 1e-8:
            cred = 0.5
        elif p.depth0 < p.depth1:
            cred = choice_credit(epe0, epe1)
        else:
            cred = choice_credit(epe1, epe0)

        if epe0 > 0.0 and epe1 > 0.0 and p.depth0 > 0.0 and p.depth1 > 0.0:
            pred_d1 = p.depth0 * (epe0 / epe1)
            ratio = min(pred_d1, p.depth1) / max(pred_d1, p.depth1) if pred_d1 > 0.0 else 0.0
        else:
            ratio = 0.0

        credits.append(cred)
        ratios.append(ratio)
        cluster_ids.append(p.pair_id)
        by_subset.setdefault(p.dataset_name, []).append(cred)

    overall_acc = sum(credits) / float(len(credits))
    result: dict[str, Any] = {
        "benchmark": "stereo_depth",
        **loaded.metadata_fields(),
        "encoding_mode": cfg.encoding_mode,
        "feature_layer": cfg.feature_layer,
        "feature_norm": cfg.feature_norm,
        "readout": cfg.readout,
        "zoom_iters": cfg.zoom_iters,
        "height": cfg.height,
        "width": cfg.width,
        "n_pairs": len(credits),
        "stereo_depth_acc": round(overall_acc, 6),
        "stereo_ratio_mean": round(sum(ratios) / float(len(ratios)), 6),
        "chance": 0.5,
    }
    for sub_name, sub_vals in sorted(by_subset.items()):
        result[f"{sub_name}_acc"] = round(sum(sub_vals) / float(len(sub_vals)), 6)
        result[f"{sub_name}_n"] = len(sub_vals)

    if cfg.bootstrap_resamples > 0:
        lo, hi = clustered_bootstrap_ci(
            credits,
            cluster_ids=cluster_ids,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
        )
        result["stereo_depth_acc_ci95_lo"] = round(lo, 6)
        result["stereo_depth_acc_ci95_hi"] = round(hi, 6)
    return result

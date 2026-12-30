"""Zero-shot class-agnostic physical object segmentation evaluation (SpelkeBench).

Matches the parameter-free Feature-NN point-prompted segmentation protocol used
by BabyZWM, V-JEPA 2, and DINOv3 on SpelkeBench (``spelke_bench.h5``):
1. Encode each image once at ``feat_res`` (e.g. ``512x512`` -> ``32x32`` patch grid
   at ``patch_size=16``) with optional parameter-free ``LayerNorm``.
2. For each ground-truth Spelke segment's seed centroid, compute cosine similarity
   from the seed patch to all patches, threshold at ``tau``, extract the 4-connected
   component containing the seed (or largest CC if seed <= ``tau``), and upsample to
   ``out_res`` (``256x256``).
3. Grade via Hungarian assignment (``1 - IoU``) for ``AP`` / ``AR`` across
   ``0.50:0.05:0.95`` and mean best-match ``mIoU``, with image-clustered 95% CIs.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from nursery.eval.checkpoints import (
    FeatureNorm,
    FeatureSpace,
    LoadedCheckpoint,
    extract_image_patch_features,
    preprocess_rgb_frames,
)
from nursery.eval.probes import (
    clustered_bootstrap_ci,
    connected_component_at_seed,
    linear_sum_assignment_min,
)

DEFAULT_SPELKE_TAUS: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
_BUCKET_RE = re.compile(r"^[a-zA-Z]+")


@dataclass(frozen=True)
class SpelkeBenchConfig:
    """Configuration for zero-shot SpelkeBench point-prompted segmentation."""

    feat_res: int = 512
    out_res: int = 256
    feature_space: FeatureSpace = "h"
    feature_layer: int = -1
    feature_norm: FeatureNorm = "layernorm"
    bipartition_taus: tuple[float, ...] = DEFAULT_SPELKE_TAUS
    primary_tau: float = 0.2
    batch_size: int = 16
    max_images: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class SpelkeBenchSample:
    """Single SpelkeBench image with binary object masks and ``[x, y]`` seed centroids."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    segments: np.ndarray  # (N, out_res, out_res) bool
    centroids_xy: np.ndarray  # (N, 2) float32 in [0, out_res) (x, y) order


def _bucket_from_key(key: str) -> str:
    m = _BUCKET_RE.match(key)
    return m.group(0).lower() if m else "other"


def _resize_mask_nearest(mask_hw: np.ndarray, out_res: int) -> np.ndarray:
    """Nearest-neighbor resize of a 2D binary mask to ``(out_res, out_res)`` (zero cv2 dependency)."""
    t = torch.from_numpy(np.ascontiguousarray(mask_hw > 0, dtype=np.float32))[None, None]
    up = F.interpolate(t, size=(out_res, out_res), mode="nearest")[0, 0]
    return np.ascontiguousarray(up.numpy() > 0.5, dtype=bool)


def _interior_distance_map(binary_u8: np.ndarray) -> np.ndarray:
    """Compute interior boundary distance via OpenCV L2 when available, else exact 4-connected BFS."""
    try:
        import cv2  # type: ignore

        return cv2.distanceTransform(binary_u8, cv2.DIST_L2, 5)
    except ImportError:
        h, w = binary_u8.shape
        dist = np.full((h, w), -1, dtype=np.int32)
        q: deque[tuple[int, int]] = deque()
        for r in range(h):
            for c in range(w):
                if binary_u8[r, c] == 0:
                    dist[r, c] = 0
                    q.append((r, c))
                elif r == 0 or r == h - 1 or c == 0 or c == w - 1:
                    dist[r, c] = 1
                    q.append((r, c))
        while q:
            r, c = q.popleft()
            nxt = dist[r, c] + 1
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] < 0:
                    dist[nr, nc] = nxt
                    q.append((nr, nc))
        return np.maximum(dist, 0).astype(np.float32)


def safe_central_point_xy(mask_hw: np.ndarray, *, erosion_kernel: int = 5) -> tuple[float, float]:
    """Pick an interior ``(x, y)`` seed point inside a binary mask (zero scipy/cv2 hard dependency)."""
    binary = np.ascontiguousarray(np.asarray(mask_hw) > 0, dtype=np.uint8)
    ys, xs = np.nonzero(binary)
    if xs.size == 0:
        return 0.0, 0.0
    yc = int(np.rint(ys.mean()))
    xc = int(np.rint(xs.mean()))
    h, w = binary.shape
    if 0 <= yc < h and 0 <= xc < w and binary[yc, xc] > 0:
        return float(xc), float(yc)

    mask_t = torch.from_numpy(binary.astype(np.float32))[None, None]
    eroded_t = -F.max_pool2d(
        -mask_t, kernel_size=erosion_kernel, stride=1, padding=erosion_kernel // 2
    )
    eroded = np.ascontiguousarray((eroded_t[0, 0].numpy() > 0.5), dtype=np.uint8)
    used = eroded if int(eroded.sum()) > 0 else binary
    dist = _interior_distance_map(used)
    y_best, x_best = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x_best), float(y_best)


def _prepare_spelke_entry(
    name: str,
    rgb: np.ndarray,
    raw_segments: np.ndarray,
    raw_centroids: np.ndarray | None,
    *,
    out_res: int,
) -> SpelkeBenchSample | None:
    rgb_u8 = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    orig_h, orig_w = rgb_u8.shape[:2]
    segs = np.asarray(raw_segments)
    if segs.ndim == 2:
        segs = segs[None, :, :]
    if segs.ndim != 3 or segs.shape[0] == 0:
        return None

    seg_h, seg_w = segs.shape[1], segs.shape[2]
    if seg_h != out_res or seg_w != out_res:
        segs_bool = np.stack([_resize_mask_nearest(s, out_res) for s in segs], axis=0)
    else:
        segs_bool = np.ascontiguousarray(segs > 0, dtype=bool)

    n_seg = segs_bool.shape[0]
    if raw_centroids is not None and len(raw_centroids) >= n_seg:
        cen = np.asarray(raw_centroids[:n_seg], dtype=np.float32).copy()
        ref_w = float(seg_w if seg_w > 0 else orig_w)
        ref_h = float(seg_h if seg_h > 0 else orig_h)
        if ref_w != float(out_res) or ref_h != float(out_res):
            cen[:, 0] *= float(out_res) / max(ref_w, 1.0)
            cen[:, 1] *= float(out_res) / max(ref_h, 1.0)
    else:
        cen = np.asarray([safe_central_point_xy(s) for s in segs_bool], dtype=np.float32)

    return SpelkeBenchSample(name=name, rgb=rgb_u8, segments=segs_bool, centroids_xy=cen)


def load_spelke_bench_dataset(
    path: Path,
    *,
    out_res: int = 256,
    max_images: int | None = None,
) -> list[SpelkeBenchSample]:
    """Load SpelkeBench from ``spelke_bench.h5`` or a directory of ``.npz`` files."""
    if out_res <= 0:
        raise ValueError(f"out_res must be > 0, got {out_res}")
    if max_images is not None and max_images <= 0:
        raise ValueError(f"max_images must be > 0, got {max_images}")
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError("SpelkeBench dataset path not found")

    samples: list[SpelkeBenchSample] = []
    if src.is_dir():
        h5_cand = src / "spelke_bench.h5"
        if h5_cand.is_file():
            src = h5_cand
        else:
            npz_files = sorted(p for p in src.glob("*.npz") if not p.name.startswith("."))
            if not npz_files:
                raise FileNotFoundError("No spelke_bench.h5 or .npz files found in SpelkeBench directory")
            for p in npz_files:
                with np.load(p, allow_pickle=False) as data:
                    cen = data["centroid"] if "centroid" in data.files else None
                    entry = _prepare_spelke_entry(p.stem, data["rgb"], data["segment"], cen, out_res=out_res)
                    if entry is not None:
                        samples.append(entry)
                if max_images is not None and len(samples) >= max_images:
                    break
            return samples

    if src.suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(src, "r") as hf:
            for key in sorted(hf.keys()):
                grp = hf[key]
                cen = grp["centroid"][:] if "centroid" in grp else None
                entry = _prepare_spelke_entry(str(key), grp["rgb"][:], grp["segment"][:], cen, out_res=out_res)
                if entry is not None:
                    samples.append(entry)
                if max_images is not None and len(samples) >= max_images:
                    break
        if not samples:
            raise ValueError("SpelkeBench HDF5 contained 0 valid segmented images")
        return samples

    raise ValueError("Unsupported SpelkeBench format; expected .h5/.hdf5 or directory")


def segment_from_patch_features(
    feat_map: Tensor,
    centroid_xy: tuple[float, float],
    *,
    out_res: int,
    tau: float,
) -> np.ndarray:
    """Segment one object around ``centroid_xy`` (in ``out_res`` pixels) from ``(H_p, W_p, D)``."""
    h_p, w_p, dim = feat_map.shape
    patch_px_w = float(out_res) / float(w_p)
    patch_px_h = float(out_res) / float(h_p)
    qcol = min(max(int(float(centroid_xy[0]) // patch_px_w), 0), w_p - 1)
    qrow = min(max(int(float(centroid_xy[1]) // patch_px_h), 0), h_p - 1)

    flat = feat_map.reshape(h_p * w_p, dim).float()
    seed_feat = flat[qrow * w_p + qcol]
    cos = F.cosine_similarity(seed_feat.unsqueeze(0), flat, dim=-1).reshape(h_p, w_p)
    mask_grid = (cos > float(tau)).cpu().numpy()
    cc_mask = connected_component_at_seed(mask_grid, qrow, qcol)
    return _resize_mask_nearest(cc_mask, out_res)


def compute_spelke_image_metrics(pred_segments: np.ndarray, gt_segments: np.ndarray) -> dict[str, float]:
    """Compute official SpelkeBench Hungarian ``AP``, ``AR`` (0.50:0.05:0.95), and ``mIoU``."""
    pred = np.asarray(pred_segments, dtype=bool)
    gt = np.asarray(gt_segments, dtype=bool)
    if pred.ndim != 3 or gt.ndim != 3 or pred.shape[1:] != gt.shape[1:]:
        raise ValueError(f"Expected (N_p, H, W) and (N_g, H, W), got {pred.shape} and {gt.shape}")

    n_gt, n_pred = gt.shape[0], pred.shape[0]
    if n_gt == 0:
        return {"ap": 0.0, "ar": 0.0, "miou": 0.0}
    if n_pred == 0:
        return {"ap": 0.0, "ar": 0.0, "miou": 0.0}

    inter = np.logical_and(gt[:, None], pred[None, :]).sum(axis=(-1, -2)).astype(np.float64)
    union = np.logical_or(gt[:, None], pred[None, :]).sum(axis=(-1, -2)).astype(np.float64)
    iou_mat = np.where(union > 0.0, inter / np.maximum(union, 1.0), 0.0)

    gt_inds, pred_inds = linear_sum_assignment_min(1.0 - iou_mat)
    matched_ious = iou_mat[gt_inds, pred_inds]

    # Matches ZWM/zwm/eval/segments/segment.py: np.arange(start=0.50, stop=0.95, step=0.05) -> 9 thresholds.
    thresholds = np.arange(0.50, 0.95, 0.05)
    precisions = [float(np.count_nonzero(matched_ious >= th)) / float(n_pred) for th in thresholds]
    recalls = [float(np.count_nonzero(matched_ious >= th)) / float(n_gt) for th in thresholds]

    return {
        "ap": float(np.mean(precisions)),
        "ar": float(np.mean(recalls)),
        "miou": float(np.mean(iou_mat.max(axis=-1))),
    }


def _mean_offdiag_patch_cosine(feats_nhwd: Tensor) -> float:
    """Compute exact mean off-diagonal within-image patch cosine similarity in O(N * P * D)."""
    n_img, h_p, w_p, dim = feats_nhwd.shape
    n_patches = h_p * w_p
    if n_patches <= 1:
        return 1.0
    normed = F.normalize(feats_nhwd.reshape(n_img, n_patches, dim).float(), dim=-1, eps=1e-8)
    mean_vec_sq = normed.mean(dim=1).pow(2).sum(dim=-1)  # ||(1/P) sum_i u_i||^2
    per_img_offdiag = (float(n_patches) * mean_vec_sq - 1.0) / float(n_patches - 1)
    return float(per_img_offdiag.mean().item())


@torch.no_grad()
def evaluate_spelke_segmentation(
    loaded: LoadedCheckpoint,
    samples: Sequence[SpelkeBenchSample],
    *,
    config: SpelkeBenchConfig | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot point-prompted SpelkeBench object segmentation."""
    if not samples:
        raise ValueError("evaluate_spelke_segmentation requires non-empty samples")
    cfg = config or SpelkeBenchConfig()
    if not cfg.bipartition_taus:
        raise ValueError("bipartition_taus must be non-empty")

    taus = tuple(dict.fromkeys([*cfg.bipartition_taus, cfg.primary_tau]))
    selected = list(samples[: cfg.max_images]) if cfg.max_images is not None else list(samples)
    loaded.vision.eval()

    # Extract features once per image across the dataset in batches.
    step = max(1, cfg.batch_size)
    feat_chunks: list[Tensor] = []
    for s in range(0, len(selected), step):
        batch = torch.stack(
            [
                preprocess_rgb_frames(
                    item.rgb,
                    height=cfg.feat_res,
                    width=cfg.feat_res,
                    patch_size=loaded.patch_size,
                )[0]
                for item in selected[s : s + step]
            ],
            dim=0,
        )
        feat_chunks.append(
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
    all_feats = torch.cat(feat_chunks, dim=0)

    per_tau_metrics: dict[float, list[dict[str, float]]] = {t: [] for t in taus}
    image_ids = [item.name for item in selected]
    buckets = [_bucket_from_key(item.name) for item in selected]
    total_segments = sum(int(item.segments.shape[0]) for item in selected)

    # Also evaluate per-image spatial-mean-centered features (zero extra ViT pass) to factor out
    # per-image illumination/scene common-mode offsets when SIGReg isotropy is applied across batch B.
    centered_feats = all_feats - all_feats.mean(dim=(1, 2), keepdim=True)
    mean_patch_cos = _mean_offdiag_patch_cosine(all_feats)
    centered_mean_patch_cos = _mean_offdiag_patch_cosine(centered_feats)
    centered_per_tau: dict[float, list[dict[str, float]]] = {t: [] for t in cfg.bipartition_taus}

    for idx, item in enumerate(selected):
        fmap = all_feats[idx]
        cfmap = centered_feats[idx]
        for tau in taus:
            preds = np.stack(
                [
                    segment_from_patch_features(
                        fmap,
                        (float(c[0]), float(c[1])),
                        out_res=cfg.out_res,
                        tau=tau,
                    )
                    for c in item.centroids_xy
                ],
                axis=0,
            )
            per_tau_metrics[tau].append(compute_spelke_image_metrics(preds, item.segments))
        for tau in cfg.bipartition_taus:
            cpreds = np.stack(
                [
                    segment_from_patch_features(
                        cfmap,
                        (float(c[0]), float(c[1])),
                        out_res=cfg.out_res,
                        tau=tau,
                    )
                    for c in item.centroids_xy
                ],
                axis=0,
            )
            centered_per_tau[tau].append(compute_spelke_image_metrics(cpreds, item.segments))

    n_img = float(len(selected))
    tau_means: dict[float, dict[str, float]] = {
        tau: {
            k: sum(m[k] for m in mlist) / n_img
            for k in ("miou", "ap", "ar")
        }
        for tau, mlist in per_tau_metrics.items()
    }
    centered_tau_means: dict[float, dict[str, float]] = {
        tau: {
            k: sum(m[k] for m in mlist) / n_img
            for k in ("miou", "ap", "ar")
        }
        for tau, mlist in centered_per_tau.items()
    }
    best_tau = max(cfg.bipartition_taus, key=lambda t: tau_means[t]["miou"])
    centered_best_tau = max(cfg.bipartition_taus, key=lambda t: centered_tau_means[t]["miou"])
    prim = tau_means[cfg.primary_tau]
    best = tau_means[best_tau]
    cbest = centered_tau_means[centered_best_tau]

    result: dict[str, Any] = {
        "benchmark": "spelke_segmentation",
        **loaded.metadata_fields(),
        "encoding_mode": "single_frame",
        "feat_res": cfg.feat_res,
        "out_res": cfg.out_res,
        "feature_layer": cfg.feature_layer,
        "feature_norm": cfg.feature_norm,
        "n_images": len(selected),
        "n_segments": total_segments,
        "primary_tau": cfg.primary_tau,
        "miou": round(prim["miou"], 6),
        "ap": round(prim["ap"], 6),
        "ar": round(prim["ar"], 6),
        "best_tau": best_tau,
        "best_miou": round(best["miou"], 6),
        "best_ap": round(best["ap"], 6),
        "best_ar": round(best["ar"], 6),
        "centered_best_tau": centered_best_tau,
        "centered_best_miou": round(cbest["miou"], 6),
        "centered_best_ap": round(cbest["ap"], 6),
        "centered_best_ar": round(cbest["ar"], 6),
        "mean_patch_cos": round(mean_patch_cos, 6),
        "centered_mean_patch_cos": round(centered_mean_patch_cos, 6),
    }

    for tau in cfg.bipartition_taus:
        tag = f"{tau:.2f}".replace(".", "p")
        result[f"miou_tau_{tag}"] = round(tau_means[tau]["miou"], 6)
        result[f"ap_tau_{tag}"] = round(tau_means[tau]["ap"], 6)

    for b_name in sorted(set(buckets)):
        b_vals = [m["miou"] for m, b in zip(per_tau_metrics[best_tau], buckets) if b == b_name]
        if b_vals:
            result[f"bucket_{b_name}_best_miou"] = round(sum(b_vals) / float(len(b_vals)), 6)

    if cfg.bootstrap_resamples > 0:
        prim_mious = [m["miou"] for m in per_tau_metrics[cfg.primary_tau]]
        best_mious = [m["miou"] for m in per_tau_metrics[best_tau]]
        cbest_mious = [m["miou"] for m in centered_per_tau[centered_best_tau]]
        lo_p, hi_p = clustered_bootstrap_ci(
            prim_mious, cluster_ids=image_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed
        )
        lo_b, hi_b = clustered_bootstrap_ci(
            best_mious, cluster_ids=image_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + 1
        )
        lo_cb, hi_cb = clustered_bootstrap_ci(
            cbest_mious, cluster_ids=image_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + 2
        )
        result["miou_ci95_lo"], result["miou_ci95_hi"] = round(lo_p, 6), round(hi_p, 6)
        result["best_miou_ci95_lo"], result["best_miou_ci95_hi"] = round(lo_b, 6), round(hi_b, 6)
        result["centered_best_miou_ci95_lo"], result["centered_best_miou_ci95_hi"] = (
            round(lo_cb, 6),
            round(hi_cb, 6),
        )

    return result

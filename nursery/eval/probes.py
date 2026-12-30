"""Shared low-level probe math, clustered bootstrap CIs, manifest I/O, and DMSP helpers.

Leaf module (zero imports from sibling ``nursery.eval`` modules) so all evaluation
modules follow a strict one-way dependency DAG.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import deque
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

_PATH_RE = re.compile(r"[^\s'\",;()]*[/\\][^\s'\",;()]*")
_FILE_RE = re.compile(
    r"\b[A-Za-z0-9._-]+\.(?:mp4|zip|npy|npz|pkl|csv|json|jsonl|yaml|txt|pt|safetensors)\b",
    re.IGNORECASE,
)
_ID_RE = re.compile(r"\b(?:rec[A-Z0-9][A-Za-z0-9_-]{2,}|(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{6,})\b")


def sanitize_error_summary(exc: Exception) -> str:
    """Return non-identifying exception class and sanitized message (DMSP #15815)."""
    cls_name = type(exc).__name__
    raw_msg = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
    msg = _PATH_RE.sub("<path>", raw_msg)
    msg = _FILE_RE.sub("<file>", msg)
    msg = _ID_RE.sub("<id>", msg)
    msg = " ".join(msg.split()).strip()
    if not msg:
        return cls_name
    if len(msg) > 160:
        msg = msg[:157] + "..."
    return f"{cls_name}: {msg}"


def choice_credit(score_pos: float, score_neg: float, *, atol: float = 1e-8) -> float:
    """Return 1.0 if ``score_pos > score_neg + atol``, 0.5 on exact/near tie or NaN, else 0.0."""
    diff = float(score_pos) - float(score_neg)
    if not math.isfinite(diff) or abs(diff) <= atol:
        return 0.5
    return 1.0 if diff > 0.0 else 0.0


def apply_feature_norm(
    feats: Tensor,
    feature_norm: Literal["none", "layernorm"] = "none",
) -> Tensor:
    """Apply optional parameter-free ``LayerNorm`` across the last dimension in fp32."""
    if feature_norm == "none":
        return feats.float()
    if feature_norm == "layernorm":
        f32 = feats.float()
        return F.layer_norm(f32, (f32.shape[-1],))
    raise ValueError(f"feature_norm must be 'none' or 'layernorm', got {feature_norm!r}")


def connected_component_at_seed(mask_hw: np.ndarray, seed_row: int, seed_col: int) -> np.ndarray:
    """Return 4-connected binary component containing ``(seed_row, seed_col)`` (or largest CC if seed is 0).

    Matches ``scipy.ndimage.label(mask_grid)`` default 2D 4-connectivity + fallback rule
    in ``ZWM/zwm/eval/segments/feature_nn.py`` with zero ``scipy`` dependency.
    """
    binary = np.asarray(mask_hw, dtype=bool)
    if binary.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got {binary.shape}")
    h, w = binary.shape
    if h == 0 or w == 0 or not binary.any():
        return np.zeros((h, w), dtype=np.uint8)

    sr = min(max(int(seed_row), 0), h - 1)
    sc = min(max(int(seed_col), 0), w - 1)

    labels = np.zeros((h, w), dtype=np.int32)
    comp_sizes: list[int] = []
    comp_id = 0
    for r0 in range(h):
        for c0 in range(w):
            if not binary[r0, c0] or labels[r0, c0] != 0:
                continue
            comp_id += 1
            labels[r0, c0] = comp_id
            q: deque[tuple[int, int]] = deque([(r0, c0)])
            size = 0
            while q:
                r, c = q.popleft()
                size += 1
                if r > 0 and binary[r - 1, c] and labels[r - 1, c] == 0:
                    labels[r - 1, c] = comp_id
                    q.append((r - 1, c))
                if r + 1 < h and binary[r + 1, c] and labels[r + 1, c] == 0:
                    labels[r + 1, c] = comp_id
                    q.append((r + 1, c))
                if c > 0 and binary[r, c - 1] and labels[r, c - 1] == 0:
                    labels[r, c - 1] = comp_id
                    q.append((r, c - 1))
                if c + 1 < w and binary[r, c + 1] and labels[r, c + 1] == 0:
                    labels[r, c + 1] = comp_id
                    q.append((r, c + 1))
            comp_sizes.append(size)

    chosen = int(labels[sr, sc])
    if chosen == 0:
        chosen = int(np.argmax(comp_sizes)) + 1
    return (labels == chosen).astype(np.uint8)


def linear_sum_assignment_min(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve exact minimum-cost rectangular assignment via Kuhn-Munkres in pure NumPy (zero scipy)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"Expected 2D cost_matrix, got {cost.shape}")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost_matrix entries must all be finite")

    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_cost = cost[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j] if i0 == i else cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1

    rows = np.arange(n_rows, dtype=np.int64)
    if transposed:
        order = np.argsort(col_for_row)
        return col_for_row[order], rows[order]
    return rows, col_for_row


def sample_feature_grid(feature_map: Tensor, coords_xy: Tensor) -> Tensor:
    """Bilinearly sample normalized ``(x, y)`` coordinates in ``[0, 1]`` from ``(H_p, W_p, D)``.

    Uses ``align_corners=False`` so patch center ``((c + 0.5) / W_p, (r + 0.5) / H_p)``
    samples exact integer patch index ``(r, c)``.
    """
    if feature_map.ndim != 3:
        raise ValueError(f"Expected feature_map (H_p, W_p, D), got {tuple(feature_map.shape)}")
    if coords_xy.ndim != 2 or coords_xy.shape[-1] != 2:
        raise ValueError(f"Expected coords_xy (N, 2), got {tuple(coords_xy.shape)}")
    if coords_xy.shape[0] == 0:
        return torch.empty((0, feature_map.shape[-1]), dtype=feature_map.dtype, device=feature_map.device)

    feat_bchw = feature_map.permute(2, 0, 1).unsqueeze(0).float()  # (1, D, H_p, W_p)
    grid = coords_xy.to(device=feature_map.device, dtype=torch.float32).clamp(0.0, 1.0) * 2.0 - 1.0
    grid = grid.unsqueeze(0).unsqueeze(2)  # (1, N, 1, 2)
    sampled = F.grid_sample(
        feat_bchw,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled[0, :, :, 0].transpose(0, 1)  # (N, D)


class RidgeAccumulator:
    """Streaming float64 sufficient statistics for exact closed-form ridge regression."""

    def __init__(self, feat_dim: int) -> None:
        self.feat_dim = int(feat_dim)
        self.sum_x = torch.zeros(self.feat_dim, dtype=torch.float64)
        self.sum_y = torch.zeros((), dtype=torch.float64)
        self.sum_xx = torch.zeros((self.feat_dim, self.feat_dim), dtype=torch.float64)
        self.sum_xy = torch.zeros(self.feat_dim, dtype=torch.float64)
        self.count = 0

    def update(self, x: Tensor, y: Tensor) -> None:
        if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError(f"Expected x (N, D) and y (N,), got {tuple(x.shape)} and {tuple(y.shape)}")
        if x.shape[0] == 0:
            return
        xf = x.to(dtype=torch.float64, device="cpu")
        yf = y.to(dtype=torch.float64, device="cpu")
        self.sum_x += xf.sum(dim=0)
        self.sum_y += yf.sum()
        self.sum_xx += xf.T @ xf
        self.sum_xy += xf.T @ yf
        self.count += int(xf.shape[0])

    def merge(self, other: RidgeAccumulator) -> RidgeAccumulator:
        out = RidgeAccumulator(self.feat_dim)
        out.sum_x = self.sum_x + other.sum_x
        out.sum_y = self.sum_y + other.sum_y
        out.sum_xx = self.sum_xx + other.sum_xx
        out.sum_xy = self.sum_xy + other.sum_xy
        out.count = self.count + other.count
        return out

    def solve(self, lam: float, *, fit_intercept: bool = True) -> tuple[Tensor, float]:
        """Return ``(weights, bias)`` as float32 tensor and float scalar."""
        if self.count == 0:
            raise RuntimeError("Cannot solve ridge regression with 0 training samples.")
        inv_n = 1.0 / float(self.count)
        eye = torch.eye(self.feat_dim, dtype=torch.float64)
        reg = max(float(lam), 1e-12) * eye

        if fit_intercept:
            mean_x = self.sum_x * inv_n
            mean_y = float((self.sum_y * inv_n).item())
            cov_xx = self.sum_xx * inv_n - torch.outer(mean_x, mean_x)
            cov_xx = 0.5 * (cov_xx + cov_xx.T)
            cov_xy = self.sum_xy * inv_n - mean_x * mean_y
            w = torch.linalg.solve(cov_xx + reg, cov_xy)
            bias = mean_y - float(torch.dot(mean_x, w).item())
            return w.to(dtype=torch.float32), bias

        gram = self.sum_xx * inv_n
        gram = 0.5 * (gram + gram.T)
        rhs = self.sum_xy * inv_n
        w = torch.linalg.solve(gram + reg, rhs)
        return w.to(dtype=torch.float32), 0.0


_RidgeAccumulator = RidgeAccumulator


def _average_ranks_1d(arr: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks in pure NumPy (zero scipy dependency)."""
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    edges = np.flatnonzero(np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True])))
    counts = np.diff(edges)
    starts = edges[:-1]
    ends = edges[1:] - 1
    avg_ranks = 0.5 * (starts + ends)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def spearman_rank_correlation(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute exact tie-aware Spearman rank correlation between two 1D arrays."""
    a = np.asarray(pred, dtype=np.float64).reshape(-1)
    b = np.asarray(target, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"Mismatched lengths {a.size} vs {b.size}")
    if a.size < 2:
        return 0.0
    ra = _average_ranks_1d(a)
    rb = _average_ranks_1d(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(ra, rb) / denom, -1.0, 1.0))


def clustered_bootstrap_ci(
    values: Sequence[float],
    *,
    cluster_ids: Sequence[Hashable] | None = None,
    weights: Sequence[float] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute deterministic percentile ``(1 - alpha)`` clustered bootstrap CI (Miller 2024).

    Resamples whole clusters (e.g., videos, scenes, or images) with replacement so
    within-cluster correlation does not produce artificially narrow error bars.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_resamples < 0:
        raise ValueError(f"n_resamples must be >= 0, got {n_resamples}")

    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    n = vals.size
    if n == 0:
        raise ValueError("values must be non-empty")
    if not np.all(np.isfinite(vals)):
        raise ValueError("values must all be finite")

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != n or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must match values length and be finite non-negative")

    if cluster_ids is None:
        keys: Sequence[Hashable] = range(n)
    else:
        if len(cluster_ids) != n:
            raise ValueError(f"cluster_ids length ({len(cluster_ids)}) must match values ({n})")
        keys = cluster_ids

    cluster_map: dict[Hashable, list[int]] = {}
    for idx, cid in enumerate(keys):
        cluster_map.setdefault(cid, []).append(idx)

    c_num_list: list[float] = []
    c_den_list: list[float] = []
    for idxs in cluster_map.values():
        w_sum = float(w[idxs].sum())
        if w_sum > 0.0:
            c_num_list.append(float(np.dot(w[idxs], vals[idxs])))
            c_den_list.append(w_sum)

    if not c_den_list:
        raise ValueError("Total cluster weight must be positive")

    c_num = np.asarray(c_num_list, dtype=np.float64)
    c_den = np.asarray(c_den_list, dtype=np.float64)
    point_est = float(c_num.sum() / c_den.sum())

    n_clusters = c_num.size
    if n_clusters == 1 or n_resamples == 0:
        return point_est, point_est

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    boot = c_num[draws].sum(axis=1) / c_den[draws].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an RGB image file as contiguous ``(H, W, 3)`` uint8 NumPy array."""
    with Image.open(path) as img:
        return np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)


def read_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    """Read records from a JSONL, JSON list, or ``{'samples': [...]}`` manifest."""
    text = Path(manifest_path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise TypeError("Expected JSON list in manifest")
        return data
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "samples" in obj and isinstance(obj["samples"], list):
                return obj["samples"]
        except json.JSONDecodeError:
            pass
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def resolve_manifest_path(base_dir: Path, raw_path: str) -> Path:
    """Resolve an absolute or manifest-relative asset path."""
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def split_train_val_indices(
    n_train: int,
    val_fraction: float,
    seed: int,
    *,
    groups: Sequence[str | None] | None = None,
) -> tuple[list[int], list[int]]:
    """Split train indices into fit/val for hyperparameter tuning (group-disjoint when groups present)."""
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if groups is not None and len(groups) != n_train:
        raise ValueError(f"groups length ({len(groups)}) must match n_train ({n_train})")
    if val_fraction <= 0.0:
        return list(range(n_train)), []
    has_groups = groups is not None and any(g is not None for g in groups)
    if not has_groups:
        if n_train < 8:
            return list(range(n_train)), []
        perm = np.random.default_rng(seed).permutation(n_train).tolist()
        n_val = max(2, min(n_train - 2, round(n_train * val_fraction)))
        return perm[n_val:], perm[:n_val]

    assert groups is not None
    group_to_idxs: dict[tuple[bool, str | int], list[int]] = {}
    for idx, g in enumerate(groups):
        key: tuple[bool, str | int] = (True, g) if g is not None else (False, idx)
        group_to_idxs.setdefault(key, []).append(idx)
    unique_groups = list(group_to_idxs.keys())
    if len(unique_groups) < 2:
        return list(range(n_train)), []
    order = np.random.default_rng(seed).permutation(len(unique_groups)).tolist()
    n_val_g = max(1, min(len(unique_groups) - 1, round(len(unique_groups) * val_fraction)))
    val_groups = {unique_groups[i] for i in order[:n_val_g]}
    fit_idx = [idx for g, idxs in group_to_idxs.items() if g not in val_groups for idx in idxs]
    val_idx = [idx for g, idxs in group_to_idxs.items() if g in val_groups for idx in idxs]
    return fit_idx, val_idx


def _prepare_private_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    return path.parent / f".{path.name}.{os.getpid()}.partial"


def atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Atomically write a UTF-8 file created strictly with ``mode`` (default ``0o600``)."""
    tmp = _prepare_private_parent(path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            os.fchmod(fh.fileno(), mode)
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]], *, mode: int = 0o600) -> None:
    """Atomically write rows as newline-delimited JSON with restricted permissions."""
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    atomic_write_text(path, body, mode=mode)


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]], *, mode: int = 0o600) -> None:
    """Atomically write rows as CSV preserving first-seen column order (default ``0o600``)."""
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    tmp = _prepare_private_parent(path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            os.fchmod(fh.fileno(), mode)
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

"""Zero-shot dense correspondence & point tracking evaluation (TAP-Vid-DAVIS).

Evaluates an unplugged ``CausalVideoEncoder`` with zero trained probe parameters:
- Supports both ``encoding_mode="multi_frame"`` (causal ``K``-frame clips matching
  how the encoder was trained) and ``encoding_mode="single_frame"`` (independent
  frame-by-frame encoding) for direct head-to-head comparison.
- Supports both official TAP-Vid ``"first"`` tracking (query at first visible
  frame, track across the rest of the video) and ``"adjacent"`` 2-frame
  correspondence (optical-flow-style frame-to-frame matching).
- Computes exact TAP-Vid position accuracy thresholds ``delta_{1,2,4,8,16}``
  and ``average_pts_within_thresh`` on the canonical ``256x256`` grid, alongside
  a matched zero-motion baseline so motion tracking gains are immediately clear.
"""

from __future__ import annotations

import io
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from nursery.eval.checkpoints import (
    FeatureNorm,
    FeatureSpace,
    LoadedCheckpoint,
    extract_pair_in_context_features,
    extract_video_patch_features,
    preprocess_rgb_frames,
)
from nursery.eval.probes import clustered_bootstrap_ci, sample_feature_grid

TrackingMode = Literal["single_frame", "multi_frame", "pair_in_context"]
QueryMode = Literal["first", "adjacent"]
ReadoutMode = Literal["soft_argmax_local", "argmax"]

TAPVID_THRESHOLDS_PX: tuple[int, ...] = (1, 2, 4, 8, 16)
TAPVID_CANONICAL_GRID: float = 256.0


@dataclass(frozen=True)
class PointTrackingConfig:
    """Configuration for zero-shot TAP-Vid / dense correspondence evaluation."""

    height: int = 144
    width: int = 256
    encoding_mode: TrackingMode = "multi_frame"
    clip_len: int | None = None
    feature_space: FeatureSpace = "h"
    feature_layer: int = -1
    feature_norm: FeatureNorm = "layernorm"
    query_mode: QueryMode = "first"
    readout: ReadoutMode = "soft_argmax_local"
    local_radius: int = 1
    temperature: float = 0.05
    occ_thresh: float = 0.05
    frame_stride: int = 1
    batch_size: int = 16
    max_videos: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class PointTrackingVideo:
    """Single point-tracking sequence in standard TAP-Vid normalized coordinates."""

    name: str
    frames: np.ndarray  # (T, H, W, 3) uint8 RGB
    points: np.ndarray  # (N, T, 2) float32 normalized [0, 1] in (x, y) order
    occluded: np.ndarray  # (N, T) bool (True = occluded / not visible)


def _array_to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 or float ``[0, 1]`` / ``[0, 255]`` RGB array to contiguous uint8."""
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        arr_f = np.asarray(arr, dtype=np.float32)
        if arr_f.size > 0:
            max_val = float(np.nanmax(arr_f))
            min_val = float(np.nanmin(arr_f))
            if max_val <= 1.5 and min_val >= -0.05:
                arr_f = arr_f * 255.0
            elif max_val <= 1.05 and min_val >= -1.05:
                arr_f = (arr_f + 1.0) * 127.5
        return np.ascontiguousarray(np.rint(np.clip(arr_f, 0.0, 255.0)).astype(np.uint8))
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def _decode_tapvid_frames(raw_video: Any) -> np.ndarray:
    """Decode TAP-Vid video field (either ``(T,H,W,3)`` RGB array or JPEG byte sequence)."""
    if isinstance(raw_video, np.ndarray) and raw_video.ndim == 4:
        return _array_to_uint8_rgb(raw_video)
    decoded: list[np.ndarray] = []
    for item in raw_video:
        if isinstance(item, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(item))) as img:
                decoded.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        elif isinstance(item, np.ndarray) and item.ndim == 3:
            decoded.append(_array_to_uint8_rgb(item))
        else:
            raise TypeError(f"Unsupported TAP-Vid frame element type: {type(item).__name__}")
    if not decoded:
        raise ValueError("TAP-Vid video entry contains 0 frames")
    return np.stack(decoded, axis=0)


def _validate_video_entry(
    name: str,
    frames: np.ndarray,
    points: np.ndarray,
    occluded: np.ndarray,
) -> PointTrackingVideo:
    frames_u8 = np.ascontiguousarray(frames, dtype=np.uint8)
    pts_f32 = np.ascontiguousarray(points, dtype=np.float32)
    occ_bool = np.ascontiguousarray(occluded, dtype=bool)
    if frames_u8.ndim != 4 or frames_u8.shape[-1] != 3:
        raise ValueError(f"Video {name!r}: expected frames (T,H,W,3), got {frames_u8.shape}")
    if pts_f32.ndim != 3 or pts_f32.shape[-1] != 2:
        raise ValueError(f"Video {name!r}: expected points (N,T,2), got {pts_f32.shape}")
    if occ_bool.ndim != 2:
        raise ValueError(f"Video {name!r}: expected occluded (N,T), got {occ_bool.shape}")
    t_frames = frames_u8.shape[0]
    if pts_f32.shape[1] != t_frames or occ_bool.shape != pts_f32.shape[:2]:
        raise ValueError(
            f"Video {name!r}: shape mismatch frames={frames_u8.shape}, "
            f"points={pts_f32.shape}, occluded={occ_bool.shape}"
        )
    return PointTrackingVideo(name=name, frames=frames_u8, points=pts_f32, occluded=occ_bool)


def load_tapvid_dataset(path: Path, *, max_videos: int | None = None) -> list[PointTrackingVideo]:
    """Load TAP-Vid-DAVIS from official ``.pkl``, single ``.npz``, or directory of ``.npz`` files."""
    if max_videos is not None and max_videos <= 0:
        raise ValueError(f"max_videos must be > 0, got {max_videos}")
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError("TAP-Vid dataset path not found")

    videos: list[PointTrackingVideo] = []
    if src.is_dir():
        npz_files = sorted(p for p in src.glob("*.npz") if not p.name.startswith("."))
        if not npz_files:
            raise FileNotFoundError("No .npz video files found in TAP-Vid directory")
        for npz_path in npz_files[:max_videos]:
            with np.load(npz_path, allow_pickle=False) as data:
                frames = _decode_tapvid_frames(data["video"])
                videos.append(
                    _validate_video_entry(
                        npz_path.stem, frames, data["points"], data["occluded"]
                    )
                )
        return videos

    if src.suffix == ".npz":
        with np.load(src, allow_pickle=False) as data:
            frames = _decode_tapvid_frames(data["video"])
            videos.append(_validate_video_entry(src.stem, frames, data["points"], data["occluded"]))
        return videos

    if src.suffix in (".pkl", ".pickle"):
        with src.open("rb") as fh:
            raw = pickle.load(fh)
        if isinstance(raw, dict):
            items = sorted(raw.items(), key=lambda kv: str(kv[0]))
        elif isinstance(raw, list):
            items = [(f"video_{idx:03d}", entry) for idx, entry in enumerate(raw)]
        else:
            raise TypeError(f"Unsupported TAP-Vid pickle root type: {type(raw).__name__}")
        for name, entry in items[:max_videos]:
            frames = _decode_tapvid_frames(entry["video"])
            videos.append(
                _validate_video_entry(str(name), frames, entry["points"], entry["occluded"])
            )
        return videos

    raise ValueError("Unsupported TAP-Vid path format; expected .pkl, .npz, or dir of .npz")


def match_query_to_frame_with_conf(
    query_desc: Tensor,
    target_feat: Tensor,
    *,
    readout: ReadoutMode = "soft_argmax_local",
    local_radius: int = 1,
    temperature: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Match L2-normalized query descriptors ``(N, D)`` against ``(H_p, W_p, D)``.

    Returns ``(pred_xy, max_cos)`` where ``pred_xy`` has shape ``(N, 2)`` in ``[0, 1]``
    ``(x, y)`` order and ``max_cos`` has shape ``(N,)`` with peak cosine similarity.
    """
    if query_desc.shape[0] == 0:
        empty_xy = torch.empty((0, 2), dtype=torch.float32, device=target_feat.device)
        empty_c = torch.empty((0,), dtype=torch.float32, device=target_feat.device)
        return empty_xy, empty_c
    if readout not in ("soft_argmax_local", "argmax"):
        raise ValueError(f"Unsupported readout={readout!r}; use 'soft_argmax_local' or 'argmax'")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    h_p, w_p, _ = target_feat.shape
    q_norm = F.normalize(query_desc.float(), dim=-1, eps=1e-8)
    t_norm = F.normalize(target_feat.float(), dim=-1, eps=1e-8)
    sim = torch.einsum("nd,hwd->nhw", q_norm, t_norm)  # (N, H_p, W_p)

    sim_flat = sim.reshape(query_desc.shape[0], -1)
    max_cos, flat_idx = sim_flat.max(dim=-1)
    peak_r = torch.div(flat_idx, w_p, rounding_mode="floor")
    peak_c = flat_idx % w_p

    if readout == "argmax" or local_radius <= 0:
        pred_x = (peak_c.float() + 0.5) / float(w_p)
        pred_y = (peak_r.float() + 0.5) / float(h_p)
        return torch.stack([pred_x, pred_y], dim=-1), max_cos

    offsets = torch.arange(-local_radius, local_radius + 1, device=target_feat.device, dtype=torch.long)
    dr, dc = torch.meshgrid(offsets, offsets, indexing="ij")
    dr = dr.reshape(-1)  # (K_loc,)
    dc = dc.reshape(-1)

    cand_r = peak_r[:, None] + dr[None, :]  # (N, K_loc)
    cand_c = peak_c[:, None] + dc[None, :]
    in_bounds = (cand_r >= 0) & (cand_r < h_p) & (cand_c >= 0) & (cand_c < w_p)

    safe_r = cand_r.clamp(0, h_p - 1)
    safe_c = cand_c.clamp(0, w_p - 1)
    row_ids = torch.arange(query_desc.shape[0], device=target_feat.device)[:, None]
    local_sim = sim[row_ids, safe_r, safe_c]
    local_sim = local_sim.masked_fill(~in_bounds, float("-inf"))
    weights = torch.softmax(local_sim / float(temperature), dim=-1)

    cand_x = (safe_c.float() + 0.5) / float(w_p)
    cand_y = (safe_r.float() + 0.5) / float(h_p)
    pred_x = (weights * cand_x).sum(dim=-1)
    pred_y = (weights * cand_y).sum(dim=-1)
    return torch.stack([pred_x, pred_y], dim=-1), max_cos


def match_query_to_frame(
    query_desc: Tensor,
    target_feat: Tensor,
    *,
    readout: ReadoutMode = "soft_argmax_local",
    local_radius: int = 1,
    temperature: float = 0.05,
) -> Tensor:
    """Match L2-normalized query descriptors ``(N, D)`` against frame features ``(H_p, W_p, D)``.

    Returns predicted normalized coordinates ``(N, 2)`` in ``[0, 1]`` ``(x, y)`` order.
    """
    pred_xy, _ = match_query_to_frame_with_conf(
        query_desc,
        target_feat,
        readout=readout,
        local_radius=local_radius,
        temperature=temperature,
    )
    return pred_xy


def compute_tracking_metrics(pred_xy: Tensor, gt_xy: Tensor) -> dict[str, float]:
    """Compute canonical TAP-Vid ``256x256`` threshold accuracy, L2 pixel error, and PCK."""
    if pred_xy.shape != gt_xy.shape or pred_xy.ndim != 2 or pred_xy.shape[-1] != 2:
        raise ValueError(f"Expected matching (M, 2) tensors, got {tuple(pred_xy.shape)} vs {tuple(gt_xy.shape)}")
    if pred_xy.shape[0] == 0:
        return {}

    diff_norm = (pred_xy.float() - gt_xy.float())
    err_norm = torch.linalg.norm(diff_norm, dim=-1)
    err_px = err_norm * TAPVID_CANONICAL_GRID

    metrics: dict[str, float] = {}
    deltas: list[float] = []
    for thresh in TAPVID_THRESHOLDS_PX:
        val = float((err_px < float(thresh)).float().mean().item())
        metrics[f"delta_{thresh}"] = val
        deltas.append(val)

    metrics["average_pts_within_thresh"] = float(sum(deltas) / len(deltas))
    metrics["mean_l2_px_256"] = float(err_px.mean().item())
    metrics["median_l2_px_256"] = float(err_px.median().item())
    metrics["pck_005"] = float((err_norm < 0.05).float().mean().item())
    metrics["pck_010"] = float((err_norm < 0.10).float().mean().item())
    return metrics


def compute_occlusion_and_jaccard_metrics(
    pred_xy_all: Tensor,
    gt_xy_all: Tensor,
    gt_occluded_all: Tensor,
    max_cos_all: Tensor,
    *,
    occ_thresh: float = 0.05,
) -> dict[str, float]:
    """Compute official TAP-Vid ``occlusion_accuracy`` (OA) and ``average_jaccard`` (AJ)."""
    if pred_xy_all.shape[0] == 0:
        return {}
    gt_occ = gt_occluded_all.bool()
    pred_occ = max_cos_all.float() < float(occ_thresh)
    occ_acc = float((pred_occ == gt_occ).float().mean().item())

    vis = ~gt_occ
    pred_vis = ~pred_occ
    err_px = torch.linalg.norm(pred_xy_all.float() - gt_xy_all.float(), dim=-1) * TAPVID_CANONICAL_GRID

    out: dict[str, float] = {"occlusion_accuracy": occ_acc}
    jaccards: list[float] = []
    gt_pos = float(vis.float().sum().item())
    for thresh in TAPVID_THRESHOLDS_PX:
        within = err_px < float(thresh)
        is_correct = within & vis
        tp = float((is_correct & pred_vis).float().sum().item())
        fp = float(((~vis | ~within) & pred_vis).float().sum().item())
        denom = gt_pos + fp
        jac = tp / denom if denom > 0.0 else 0.0
        out[f"jaccard_{thresh}"] = jac
        jaccards.append(jac)
    out["average_jaccard"] = float(sum(jaccards) / len(jaccards))
    return out


def _validate_and_prepare_points(points: np.ndarray, occluded: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    pts_np = np.array(points, dtype=np.float32, copy=True)
    occ_np = np.array(occluded, dtype=bool, copy=True)
    pts_t = torch.from_numpy(pts_np)
    finite_pts = torch.isfinite(pts_t).all(dim=-1)
    vis_t = (~torch.from_numpy(occ_np)) & finite_pts
    if vis_t.any():
        vis_coords = pts_t[vis_t]
        min_coord = float(vis_coords.min().item())
        max_coord = float(vis_coords.max().item())
        if min_coord < -0.25 or max_coord > 1.25:
            raise ValueError(
                f"Expected normalized point coordinates in [0, 1], got visible range "
                f"[{min_coord:.3f}, {max_coord:.3f}]. Divide pixel coordinates by (W, H) first."
            )
    pts_t = torch.nan_to_num(pts_t, nan=0.0, posinf=0.0, neginf=0.0)
    return pts_t, ~vis_t, vis_t


def _track_from_feature_lookup(
    get_pair_features: Any,
    t_total: int,
    points: np.ndarray,
    occluded: np.ndarray,
    *,
    query_mode: QueryMode,
    readout: ReadoutMode,
    local_radius: int,
    temperature: float,
) -> dict[str, Tensor]:
    if query_mode not in ("first", "adjacent"):
        raise ValueError(f"Unsupported query_mode={query_mode!r}; use 'first' or 'adjacent'")

    pts_t, occ_t, vis_t = _validate_and_prepare_points(points, occluded)
    preds_vis: list[Tensor] = []
    gts_vis: list[Tensor] = []
    zeros_vis: list[Tensor] = []

    preds_all: list[Tensor] = []
    gts_all: list[Tensor] = []
    occ_all: list[Tensor] = []
    cos_all: list[Tensor] = []

    if query_mode == "first":
        any_vis = vis_t.any(dim=1)
        first_t = vis_t.float().argmax(dim=1)
        for t_q in range(t_total - 1):
            q_pts = torch.nonzero(any_vis & (first_t == t_q), as_tuple=False).squeeze(-1)
            if q_pts.numel() == 0:
                continue
            q_coords = pts_t[q_pts, t_q]
            for t in range(t_q + 1, t_total):
                q_feat_map, t_feat_map = get_pair_features(t_q, t)
                q_desc = sample_feature_grid(q_feat_map, q_coords)
                pred_xy, max_cos = match_query_to_frame_with_conf(
                    q_desc,
                    t_feat_map,
                    readout=readout,
                    local_radius=local_radius,
                    temperature=temperature,
                )
                preds_all.append(pred_xy)
                gts_all.append(pts_t[q_pts, t])
                occ_all.append(occ_t[q_pts, t])
                cos_all.append(max_cos)

                vis_mask = vis_t[q_pts, t]
                if vis_mask.any():
                    preds_vis.append(pred_xy[vis_mask])
                    gts_vis.append(pts_t[q_pts[vis_mask], t])
                    zeros_vis.append(q_coords[vis_mask])
    else:
        for t in range(t_total - 1):
            q_pts = torch.nonzero(vis_t[:, t], as_tuple=False).squeeze(-1)
            if q_pts.numel() == 0:
                continue
            q_coords = pts_t[q_pts, t]
            q_feat_map, t_feat_map = get_pair_features(t, t + 1)
            q_desc = sample_feature_grid(q_feat_map, q_coords)
            pred_xy, max_cos = match_query_to_frame_with_conf(
                q_desc,
                t_feat_map,
                readout=readout,
                local_radius=local_radius,
                temperature=temperature,
            )
            preds_all.append(pred_xy)
            gts_all.append(pts_t[q_pts, t + 1])
            occ_all.append(occ_t[q_pts, t + 1])
            cos_all.append(max_cos)

            vis_next = vis_t[q_pts, t + 1]
            if vis_next.any():
                preds_vis.append(pred_xy[vis_next])
                gts_vis.append(pts_t[q_pts[vis_next], t + 1])
                zeros_vis.append(q_coords[vis_next])

    empty2 = torch.empty((0, 2), dtype=torch.float32)
    empty1 = torch.empty((0,), dtype=torch.float32)
    empty_b = torch.empty((0,), dtype=torch.bool)
    return {
        "pred_vis": torch.cat(preds_vis, dim=0) if preds_vis else empty2,
        "gt_vis": torch.cat(gts_vis, dim=0) if gts_vis else empty2,
        "zero_vis": torch.cat(zeros_vis, dim=0) if zeros_vis else empty2,
        "pred_all": torch.cat(preds_all, dim=0) if preds_all else empty2,
        "gt_all": torch.cat(gts_all, dim=0) if gts_all else empty2,
        "occ_all": torch.cat(occ_all, dim=0) if occ_all else empty_b,
        "cos_all": torch.cat(cos_all, dim=0) if cos_all else empty1,
    }


def track_video_from_features(
    features: Tensor,
    points: np.ndarray,
    occluded: np.ndarray,
    *,
    query_mode: QueryMode = "first",
    readout: ReadoutMode = "soft_argmax_local",
    local_radius: int = 1,
    temperature: float = 0.05,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run dense feature correspondence tracking on pre-extracted ``(T, H_p, W_p, D)`` features.

    Returns:
        ``(pred_xy, gt_xy, zero_motion_xy)`` each of shape ``(M_pairs, 2)`` in normalized ``[0, 1]``.
    """
    tracked = _track_from_feature_lookup(
        lambda t_q, t: (features[t_q], features[t]),
        int(features.shape[0]),
        points,
        occluded,
        query_mode=query_mode,
        readout=readout,
        local_radius=local_radius,
        temperature=temperature,
    )
    return tracked["pred_vis"], tracked["gt_vis"], tracked["zero_vis"]


@torch.no_grad()
def evaluate_point_tracking(
    loaded: LoadedCheckpoint,
    videos: Sequence[PointTrackingVideo],
    *,
    config: PointTrackingConfig | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot point tracking on TAP-Vid-DAVIS or compatible sequences."""
    cfg = config or PointTrackingConfig()
    if cfg.frame_stride <= 0:
        raise ValueError(f"frame_stride must be >= 1, got {cfg.frame_stride}")
    if cfg.max_videos is not None and cfg.max_videos <= 0:
        raise ValueError(f"max_videos must be > 0, got {cfg.max_videos}")
    if not videos:
        raise ValueError("videos sequence must be non-empty")

    clip_len = cfg.clip_len if cfg.clip_len is not None else loaded.config.data.frames_per_clip
    patch_size = loaded.patch_size
    loaded.vision.eval()

    selected = list(videos[: cfg.max_videos]) if cfg.max_videos is not None else list(videos)
    per_video_metrics: list[dict[str, float]] = []
    per_video_zero: list[dict[str, float]] = []
    per_video_ids: list[str] = []
    total_pairs = 0

    for idx, vid in enumerate(selected):
        frames_np = vid.frames[:: cfg.frame_stride]
        points_np = vid.points[:, :: cfg.frame_stride, :]
        occluded_np = vid.occluded[:, :: cfg.frame_stride]
        if frames_np.shape[0] < 2:
            continue

        frames_t = preprocess_rgb_frames(
            frames_np,
            height=cfg.height,
            width=cfg.width,
            patch_size=patch_size,
        )
        t_total = int(frames_t.shape[0])

        if cfg.encoding_mode == "pair_in_context":
            _, _, vis_check = _validate_and_prepare_points(points_np, occluded_np)
            needed_pairs: list[tuple[int, int]] = []
            if cfg.query_mode == "first":
                any_v = vis_check.any(dim=1)
                first_v = vis_check.float().argmax(dim=1)
                for t_q in range(t_total - 1):
                    if bool((any_v & (first_v == t_q)).any().item()):
                        for t in range(t_q + 1, t_total):
                            needed_pairs.append((t_q, t))
            else:
                for t in range(t_total - 1):
                    if bool(vis_check[:, t].any().item()):
                        needed_pairs.append((t, t + 1))
            if not needed_pairs:
                continue
            q_batch = torch.stack([frames_t[tq] for tq, _ in needed_pairs], dim=0)
            t_batch = torch.stack([frames_t[tt] for _, tt in needed_pairs], dim=0)
            q_feats, t_feats = extract_pair_in_context_features(
                loaded.vision,
                q_batch,
                t_batch,
                feature_space=cfg.feature_space,
                feature_layer=cfg.feature_layer,
                feature_norm=cfg.feature_norm,
                batch_size=cfg.batch_size,
                use_bf16=cfg.use_bf16,
            )
            pair_map = {pair: (q_feats[i], t_feats[i]) for i, pair in enumerate(needed_pairs)}
            tracked = _track_from_feature_lookup(
                lambda t_q, t, pm=pair_map: pm[(t_q, t)],
                t_total,
                points_np,
                occluded_np,
                query_mode=cfg.query_mode,
                readout=cfg.readout,
                local_radius=cfg.local_radius,
                temperature=cfg.temperature,
            )
        else:
            feats = extract_video_patch_features(
                loaded.vision,
                frames_t,
                encoding_mode=cfg.encoding_mode,
                clip_len=clip_len,
                feature_space=cfg.feature_space,
                feature_layer=cfg.feature_layer,
                feature_norm=cfg.feature_norm,
                batch_size=cfg.batch_size,
                use_bf16=cfg.use_bf16,
            )
            tracked = _track_from_feature_lookup(
                lambda t_q, t, fm=feats: (fm[t_q], fm[t]),
                t_total,
                points_np,
                occluded_np,
                query_mode=cfg.query_mode,
                readout=cfg.readout,
                local_radius=cfg.local_radius,
                temperature=cfg.temperature,
            )

        pred_xy = tracked["pred_vis"]
        gt_xy = tracked["gt_vis"]
        zero_xy = tracked["zero_vis"]
        if pred_xy.shape[0] == 0:
            continue
        total_pairs += int(pred_xy.shape[0])
        vid_m = compute_tracking_metrics(pred_xy, gt_xy)
        vid_m.update(
            compute_occlusion_and_jaccard_metrics(
                tracked["pred_all"],
                tracked["gt_all"],
                tracked["occ_all"],
                tracked["cos_all"],
                occ_thresh=cfg.occ_thresh,
            )
        )
        per_video_metrics.append(vid_m)
        per_video_zero.append(compute_tracking_metrics(zero_xy, gt_xy))
        per_video_ids.append(f"{vid.name}_{idx}")

    if not per_video_metrics:
        raise RuntimeError("No valid visible query-target pairs found across evaluation videos.")

    effective_clip_len = (
        clip_len if cfg.encoding_mode == "multi_frame" else (2 if cfg.encoding_mode == "pair_in_context" else 1)
    )
    result: dict[str, Any] = {
        "benchmark": "point_tracking",
        **loaded.metadata_fields(),
        "encoding_mode": cfg.encoding_mode,
        "clip_len": effective_clip_len,
        "feature_layer": cfg.feature_layer,
        "feature_norm": cfg.feature_norm,
        "query_mode": cfg.query_mode,
        "readout": cfg.readout,
        "height": cfg.height,
        "width": cfg.width,
        "frame_stride": cfg.frame_stride,
        "n_videos": len(per_video_metrics),
        "n_pairs": total_pairs,
    }
    keys = sorted(per_video_metrics[0].keys())
    raw_means = {
        k: sum(m[k] for m in per_video_metrics) / float(len(per_video_metrics))
        for k in keys
    }
    for k, mean_val in raw_means.items():
        result[k] = round(mean_val, 6)

    zero_avg = sum(m["average_pts_within_thresh"] for m in per_video_zero) / float(len(per_video_zero))
    zero_l2 = sum(m["mean_l2_px_256"] for m in per_video_zero) / float(len(per_video_zero))
    result["zero_motion_average_pts_within_thresh"] = round(zero_avg, 6)
    result["zero_motion_mean_l2_px_256"] = round(zero_l2, 6)
    result["delta_over_zero_motion"] = round(raw_means["average_pts_within_thresh"] - zero_avg, 6)

    if cfg.bootstrap_resamples > 0:
        avg_vals = [m["average_pts_within_thresh"] for m in per_video_metrics]
        l2_vals = [m["mean_l2_px_256"] for m in per_video_metrics]
        delta_vals = [
            m["average_pts_within_thresh"] - z["average_pts_within_thresh"]
            for m, z in zip(per_video_metrics, per_video_zero)
        ]
        avg_lo, avg_hi = clustered_bootstrap_ci(
            avg_vals, cluster_ids=per_video_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed
        )
        l2_lo, l2_hi = clustered_bootstrap_ci(
            l2_vals, cluster_ids=per_video_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + 1
        )
        d_lo, d_hi = clustered_bootstrap_ci(
            delta_vals, cluster_ids=per_video_ids, n_resamples=cfg.bootstrap_resamples, seed=cfg.seed + 2
        )
        result["average_pts_within_thresh_ci95_lo"] = round(avg_lo, 6)
        result["average_pts_within_thresh_ci95_hi"] = round(avg_hi, 6)
        result["mean_l2_px_256_ci95_lo"] = round(l2_lo, 6)
        result["mean_l2_px_256_ci95_hi"] = round(l2_hi, 6)
        result["delta_over_zero_motion_ci95_lo"] = round(d_lo, 6)
        result["delta_over_zero_motion_ci95_hi"] = round(d_hi, 6)

    return result

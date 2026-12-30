"""Zero-shot Intuitive Physics benchmark evaluation (BabyZWM 5-category physical reasoning).

Evaluates a checkpoint's sensor-unplugged **Game ② Visual Track**
(``vision.encode_masked`` + ``predictor`` with ``null_action_tokens``, zero IMU)
across the 5 categories of ``awwkl/zwm-intuitive-physics``:
1. ``1.cohesion`` — moving part of an object moves the whole object.
2. ``2.support_top`` — pushing the top object moves only the top object.
3. ``3.support_bottom`` — pushing the bottom object moves both objects.
4. ``4.force_transfer`` — pushing A into B makes B move.
5. ``5.force_separation`` — moving A leaves spatially separated B stationary.

For each ``(frame_02, frame_03)`` pair and mask seed (default 8 seeds -> 800 rollouts),
reveals the factual interaction box + random top/bottom border anchor boxes on
``frame_03`` and tests whether predicted masked latents ``z_pred`` are closer to the
true physical outcome ``frame_03`` than to the static context ``frame_02`` across
``primary``, ``secondary``, ``overall``, and ``whole`` masked regions, with
item-clustered 95% bootstrap CIs across the 100 physical scenes.
"""

from __future__ import annotations

import csv
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from nursery.eval.checkpoints import LoadedCheckpoint, preprocess_rgb_frames
from nursery.eval.probes import choice_credit, clustered_bootstrap_ci, load_rgb_image
from nursery.models.predictor import patchify_rgb_targets

PHYSICS_CATEGORIES: tuple[str, ...] = (
    "1.cohesion",
    "2.support_top",
    "3.support_bottom",
    "4.force_transfer",
    "5.force_separation",
)
PHYSICS_REGIONS: tuple[str, ...] = ("primary", "secondary", "overall")
DEFAULT_PHYSICS_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)


@dataclass(frozen=True)
class IntuitivePhysicsConfig:
    """Configuration for sensor-unplugged Game ② Intuitive Physics evaluation."""

    height: int = 256
    width: int = 256
    seeds: tuple[int, ...] = DEFAULT_PHYSICS_SEEDS
    pad_to_clip_len: bool = True
    box_frac_512: float = 64.0 / 512.0
    max_items: int | None = None
    bootstrap_resamples: int = 1000
    seed: int = 0
    use_bf16: bool = True


@dataclass(frozen=True)
class IntuitivePhysicsItem:
    """Single physical scene pair (``frame_02 -> frame_03``) with object region masks."""

    item_key: str
    category: str
    video_id: str
    factual_x_512: int
    factual_y_512: int
    frame2_rgb: np.ndarray  # (H, W, 3) uint8
    frame3_rgb: np.ndarray  # (H, W, 3) uint8
    frame2_masks: dict[str, np.ndarray | None]  # region -> (H_m, W_m) float32 or None
    frame3_masks: dict[str, np.ndarray | None]


def _load_optional_mask(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    arr = np.load(path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D segment mask, got {arr.shape}")
    return np.ascontiguousarray(arr > 0, dtype=np.float32)


def load_intuitive_physics_dataset(
    dataset_dir: Path,
    *,
    max_items: int | None = None,
) -> list[IntuitivePhysicsItem]:
    """Load ``awwkl/zwm-intuitive-physics`` items from ``annotations.csv`` + ``keyframes/``."""
    if max_items is not None and max_items <= 0:
        raise ValueError(f"max_items must be > 0, got {max_items}")
    root = Path(dataset_dir)
    ann_csv = root / "annotations.csv"
    if not ann_csv.is_file():
        raise FileNotFoundError("Intuitive physics annotations.csv not found")

    keyframes_dir = root / "keyframes"
    masks_dir = root / "segment_masks"
    items: list[IntuitivePhysicsItem] = []

    with ann_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat = str(row["category"]).strip()
            vid = str(row["video_id"]).strip()
            item_key = f"{cat}_{vid}"
            fx = int(float(row["factual_x"]))
            fy = int(float(row["factual_y"]))

            kdir = keyframes_dir / cat / vid
            f2 = load_rgb_image(kdir / "frame_02.png")
            f3 = load_rgb_image(kdir / "frame_03.png")

            mdir = masks_dir / cat / vid
            f2_masks = {r: _load_optional_mask(mdir / f"frame2_{r}_mask.npy") for r in PHYSICS_REGIONS}
            f3_masks = {r: _load_optional_mask(mdir / f"frame3_{r}_mask.npy") for r in PHYSICS_REGIONS}

            items.append(
                IntuitivePhysicsItem(
                    item_key=item_key,
                    category=cat,
                    video_id=vid,
                    factual_x_512=fx,
                    factual_y_512=fy,
                    frame2_rgb=f2,
                    frame3_rgb=f3,
                    frame2_masks=f2_masks,
                    frame3_masks=f3_masks,
                )
            )
            if max_items is not None and len(items) >= max_items:
                break

    if not items:
        raise ValueError("Intuitive physics annotations.csv contained 0 items")
    return items


def sample_unmask_points_512(factual_x: int, factual_y: int, seed: int) -> list[tuple[int, int]]:
    """Verbatim ZWM unmask sampler: 1 factual point + 3-5 top + 3-5 bottom border anchors."""
    rng = random.Random(int(seed))
    pts: list[tuple[int, int]] = [(int(factual_x), int(factual_y))]
    top_pts = [(i, 32) for i in range(32, 481, 64)]
    bot_pts = [(i, 480) for i in range(32, 481, 64)]
    pts.extend(rng.sample(top_pts, rng.randint(3, 5)))
    pts.extend(rng.sample(bot_pts, rng.randint(3, 5)))
    return pts


def build_physics_patch_split(
    unmask_points_512: Sequence[tuple[int, int]],
    *,
    grid_h: int,
    grid_w: int,
    box_frac_512: float = 64.0 / 512.0,
) -> tuple[list[int], list[int]]:
    """Map 512x512 conditioning boxes onto ``(grid_h, grid_w)`` disjoint ``(visible_idx, masked_idx)``."""
    num_patches = grid_h * grid_w
    if num_patches < 2:
        raise ValueError(f"Physics evaluation requires at least 2 patches, got {grid_h}x{grid_w}")

    side_h = max(1, round(box_frac_512 * grid_h))
    side_w = max(1, round(box_frac_512 * grid_w))
    vis_set: set[int] = set()

    for ux, uy in unmask_points_512:
        cx = min(max(float(ux) / 512.0, 0.0), 1.0) * grid_w
        cy = min(max(float(uy) / 512.0, 0.0), 1.0) * grid_h
        c0 = math.floor(cx - 0.5 * side_w)
        r0 = math.floor(cy - 0.5 * side_h)
        for dr in range(side_h):
            r = min(max(r0 + dr, 0), grid_h - 1)
            for dc in range(side_w):
                c = min(max(c0 + dc, 0), grid_w - 1)
                vis_set.add(r * grid_w + c)

    if not vis_set:
        vis_set.add(0)
    if len(vis_set) >= num_patches:
        # Guarantee at least 1 masked patch even on ultra-tiny test grids.
        fx, fy = unmask_points_512[0]
        keep_c = min(max(int((float(fx) / 512.0) * grid_w), 0), grid_w - 1)
        keep_r = min(max(int((float(fy) / 512.0) * grid_h), 0), grid_h - 1)
        vis_set = {keep_r * grid_w + keep_c}

    visible = sorted(vis_set)
    masked = [idx for idx in range(num_patches) if idx not in vis_set]
    return visible, masked


def _downsample_region_mask(mask_hw: np.ndarray | None, grid_h: int, grid_w: int) -> Tensor | None:
    if mask_hw is None:
        return None
    m = torch.from_numpy(np.asarray(mask_hw, dtype=np.float32))[None, None]
    pooled = F.adaptive_avg_pool2d(m, (grid_h, grid_w))[0, 0]
    return pooled.reshape(-1)


def _score_region_distances(
    err_ctx: Tensor,
    err_tgt: Tensor,
    masked_idx_cpu: Tensor,
    w_ctx_full: Tensor | None,
    w_tgt_full: Tensor | None,
) -> tuple[float | None, float | None]:
    if w_ctx_full is None or w_tgt_full is None:
        return None, None
    wc = w_ctx_full[masked_idx_cpu]
    wt = w_tgt_full[masked_idx_cpu]
    sc = float(wc.sum().item())
    st = float(wt.sum().item())
    if sc <= 1e-6 or st <= 1e-6:
        return None, None
    d_ctx = float((err_ctx * wc).sum().item()) / sc
    d_tgt = float((err_tgt * wt).sum().item()) / st
    if not (math.isfinite(d_ctx) and math.isfinite(d_tgt)):
        return None, None
    acc = choice_credit(d_ctx, d_tgt)
    denom = d_ctx + d_tgt
    graded = (d_ctx / denom) if denom > 1e-12 else 0.5
    return acc, graded


@torch.no_grad()
def evaluate_intuitive_physics(
    loaded: LoadedCheckpoint,
    items: Sequence[IntuitivePhysicsItem],
    *,
    config: IntuitivePhysicsConfig | None = None,
) -> dict[str, Any]:
    """Evaluate sensor-unplugged Game ② physical rollout accuracy on ``awwkl/zwm-intuitive-physics``."""
    if loaded.learner is None:
        raise ValueError(
            "evaluate_intuitive_physics requires predictor weights for Game ②; "
            "call load_checkpoint(..., vision_only=False)."
        )
    if not items:
        raise ValueError("evaluate_intuitive_physics requires non-empty items")
    cfg = config or IntuitivePhysicsConfig()
    if not cfg.seeds:
        raise ValueError("seeds must be non-empty")

    learner = loaded.learner
    learner.eval()
    device = loaded.device
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    amp_enabled = cfg.use_bf16 and device.type == "cuda"
    ps = loaded.patch_size
    if cfg.height % ps != 0 or cfg.width % ps != 0:
        raise ValueError(f"Physics size ({cfg.height}x{cfg.width}) must be divisible by patch_size={ps}")
    grid_h, grid_w = cfg.height // ps, cfg.width // ps
    k_clip = max(2, loaded.config.data.frames_per_clip) if cfg.pad_to_clip_len else 2

    selected = list(items[: cfg.max_items]) if cfg.max_items is not None else list(items)
    rows: list[dict[str, Any]] = []

    for item in selected:
        f2_t = preprocess_rgb_frames(item.frame2_rgb, height=cfg.height, width=cfg.width, patch_size=ps).to(device)
        f3_t = preprocess_rgb_frames(item.frame3_rgb, height=cfg.height, width=cfg.width, patch_size=ps).to(device)

        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
            z_f2 = learner.extract_prediction_target(f2_t)["z"][0].float().cpu()  # (P, D_z)
            z_f3 = learner.extract_prediction_target(f3_t)["z"][0].float().cpu()
        z_f2_norm = F.normalize(z_f2, dim=-1, eps=1e-8)
        z_f3_norm = F.normalize(z_f3, dim=-1, eps=1e-8)

        has_pix = learner.predictor.pixel_anchor_head is not None
        rgb_f2 = patchify_rgb_targets(f2_t, ps)[0].float().cpu() if has_pix else None
        rgb_f3 = patchify_rgb_targets(f3_t, ps)[0].float().cpu() if has_pix else None

        past_seq = f2_t.unsqueeze(1).expand(1, k_clip - 1, -1, -1, -1)
        clip = torch.cat([past_seq, f3_t.unsqueeze(1)], dim=1)  # (1, K, 3, H, W)
        null_act = learner.action_encoder.get_null_tokens(1)

        f2_grid_masks = {r: _downsample_region_mask(item.frame2_masks.get(r), grid_h, grid_w) for r in PHYSICS_REGIONS}
        f3_grid_masks = {r: _downsample_region_mask(item.frame3_masks.get(r), grid_h, grid_w) for r in PHYSICS_REGIONS}
        ones_mask = torch.ones(grid_h * grid_w, dtype=torch.float32)

        for seed in cfg.seeds:
            unmask_pts = sample_unmask_points_512(item.factual_x_512, item.factual_y_512, seed)
            vis_list, mask_list = build_physics_patch_split(
                unmask_pts,
                grid_h=grid_h,
                grid_w=grid_w,
                box_frac_512=cfg.box_frac_512,
            )
            vis_idx = torch.tensor([vis_list], device=device, dtype=torch.long)
            mask_idx = torch.tensor([mask_list], device=device, dtype=torch.long)
            mask_idx_cpu = mask_idx[0].cpu()

            mask_t_b = torch.full((1, mask_idx.shape[1]), k_clip - 1, device=device, dtype=torch.long)
            mask_h_b = torch.div(mask_idx, grid_w, rounding_mode="floor")
            mask_w_b = mask_idx % grid_w

            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
                masked_enc = learner.vision.encode_masked(clip, vis_idx)
                pred_out = learner.predictor(
                    ctx_h=masked_enc["h_vis"],
                    ctx_pos_t=masked_enc["pos_t"],
                    ctx_pos_h=masked_enc["pos_h"],
                    ctx_pos_w=masked_enc["pos_w"],
                    action_tokens=null_act,
                    target_pos_t=mask_t_b,
                    target_pos_h=mask_h_b,
                    target_pos_w=mask_w_b,
                    extra_sensory_tokens=None,
                )

            z_pred = pred_out["z_pred"][0].float().cpu()  # (M_mask, D_z)
            err_ctx = (z_pred - z_f2[mask_idx_cpu]).pow(2).mean(dim=-1)
            err_tgt = (z_pred - z_f3[mask_idx_cpu]).pow(2).mean(dim=-1)

            z_pred_norm = F.normalize(z_pred, dim=-1, eps=1e-8)
            cos_err_ctx = 1.0 - (z_pred_norm * z_f2_norm[mask_idx_cpu]).sum(dim=-1)
            cos_err_tgt = 1.0 - (z_pred_norm * z_f3_norm[mask_idx_cpu]).sum(dim=-1)

            whole_acc, whole_graded = _score_region_distances(
                err_ctx, err_tgt, mask_idx_cpu, ones_mask, ones_mask
            )
            c_whole_acc, _ = _score_region_distances(
                cos_err_ctx, cos_err_tgt, mask_idx_cpu, ones_mask, ones_mask
            )
            trial: dict[str, Any] = {
                "item_key": item.item_key,
                "category": item.category,
                "seed": int(seed),
                "whole_acc": whole_acc,
                "whole_graded": whole_graded,
                "cosine_whole_acc": c_whole_acc,
                "z_pred_energy": float(z_pred.pow(2).mean().item()),
                "z_ctx_energy": float(z_f2[mask_idx_cpu].pow(2).mean().item()),
                "z_tgt_energy": float(z_f3[mask_idx_cpu].pow(2).mean().item()),
            }
            for r in PHYSICS_REGIONS:
                r_acc, r_graded = _score_region_distances(
                    err_ctx, err_tgt, mask_idx_cpu, f2_grid_masks[r], f3_grid_masks[r]
                )
                cr_acc, _ = _score_region_distances(
                    cos_err_ctx, cos_err_tgt, mask_idx_cpu, f2_grid_masks[r], f3_grid_masks[r]
                )
                trial[f"{r}_acc"] = r_acc
                trial[f"{r}_graded"] = r_graded
                trial[f"cosine_{r}_acc"] = cr_acc

            if has_pix and "pixel_pred" in pred_out and rgb_f2 is not None and rgb_f3 is not None:
                p_pred = pred_out["pixel_pred"][0].float().cpu()
                p_err_ctx = (p_pred - rgb_f2[mask_idx_cpu]).pow(2).mean(dim=-1)
                p_err_tgt = (p_pred - rgb_f3[mask_idx_cpu]).pow(2).mean(dim=-1)
                pw_acc, _ = _score_region_distances(p_err_ctx, p_err_tgt, mask_idx_cpu, ones_mask, ones_mask)
                pp_acc, _ = _score_region_distances(
                    p_err_ctx, p_err_tgt, mask_idx_cpu, f2_grid_masks["primary"], f3_grid_masks["primary"]
                )
                trial["pixel_whole_acc"] = pw_acc
                trial["pixel_primary_acc"] = pp_acc

            rows.append(trial)

    result: dict[str, Any] = {
        "benchmark": "intuitive_physics",
        **loaded.metadata_fields(),
        "encoding_mode": "game2_unplugged",
        "clip_len": k_clip,
        "height": cfg.height,
        "width": cfg.width,
        "n_items": len(selected),
        "n_seeds": len(cfg.seeds),
        "n_trials": len(rows),
        "chance": 0.5,
    }

    metric_keys = [
        "primary_acc",
        "primary_graded",
        "secondary_acc",
        "secondary_graded",
        "overall_acc",
        "overall_graded",
        "whole_acc",
        "whole_graded",
        "cosine_primary_acc",
        "cosine_secondary_acc",
        "cosine_overall_acc",
        "cosine_whole_acc",
        "z_pred_energy",
        "z_ctx_energy",
        "z_tgt_energy",
        "pixel_primary_acc",
        "pixel_whole_acc",
    ]
    for key in metric_keys:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if vals:
            out_key = f"mean_{key}" if key.startswith("z_") else key
            result[out_key] = round(sum(vals) / float(len(vals)), 6)

    for cat in sorted({r["category"] for r in rows}):
        cat_slug = cat.split(".", 1)[-1]
        for key in (
            "primary_acc",
            "overall_acc",
            "whole_acc",
            "cosine_primary_acc",
            "cosine_overall_acc",
        ):
            vals = [float(r[key]) for r in rows if r["category"] == cat and r.get(key) is not None]
            if vals:
                result[f"cat_{cat_slug}_{key}"] = round(sum(vals) / float(len(vals)), 6)

    if cfg.bootstrap_resamples > 0:
        for off, key in enumerate(
            ("primary_acc", "overall_acc", "whole_acc", "cosine_primary_acc", "cosine_overall_acc")
        ):
            pairs = [(float(r[key]), str(r["item_key"])) for r in rows if r.get(key) is not None]
            if pairs:
                lo, hi = clustered_bootstrap_ci(
                    [v for v, _ in pairs],
                    cluster_ids=[c for _, c in pairs],
                    n_resamples=cfg.bootstrap_resamples,
                    seed=cfg.seed + off,
                )
                result[f"{key}_ci95_lo"], result[f"{key}_ci95_hi"] = round(lo, 6), round(hi, 6)

    return result

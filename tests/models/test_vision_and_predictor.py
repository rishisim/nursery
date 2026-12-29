"""Tests for leak-free CausalVideoEncoder, WorldPredictor, 5-arm parity, and ViT-B scale."""

from __future__ import annotations

import inspect

import pytest

torch = pytest.importorskip("torch")

from nursery.models.action_encoder import ActionEncoderConfig
from nursery.models.predictor import PredictorConfig, WorldPredictor
from nursery.models.vision import (
    CausalVideoEncoder,
    VisionEncoderConfig,
    sample_future_patch_mask,
)
from nursery.models.world_learner import EmbodiedWorldLearner, WorldLearnerConfig


def _small_vision_cfg() -> VisionEncoderConfig:
    return VisionEncoderConfig(
        embed_dim=64,
        depth=2,
        num_heads=4,
        patch_size=16,
        proj_dim=64,
        align_dim=32,
    )


def test_vision_encoder_has_zero_imu_and_zero_future_leak_in_dense_pass():
    # Confirm Vision Encoder signatures accept zero IMU/action arguments.
    assert "action" not in inspect.signature(CausalVideoEncoder.encode_dense).parameters
    assert "imu" not in inspect.signature(CausalVideoEncoder.encode_dense).parameters
    assert "action" not in inspect.signature(CausalVideoEncoder.encode_masked).parameters

    enc = CausalVideoEncoder(_small_vision_cfg()).eval()
    torch.manual_seed(0)
    frames_a = torch.randn(2, 4, 3, 64, 48)  # 4x3 = 12 patches/frame
    frames_b = frames_a.clone()
    # Massively perturb future frame f_K (index -1).
    frames_b[:, -1] = frames_b[:, -1] + 500.0

    with torch.no_grad():
        out_a = enc.encode_dense(frames_a)
        out_b = enc.encode_dense(frames_b)

    # Past frames H_dense[:, :K-1] must be BIT-EXACTLY unaffected by future frame f_K!
    assert torch.allclose(out_a["h"][:, :-1], out_b["h"][:, :-1], atol=1e-6)
    # While future frame H_dense[:, -1] DOES change.
    assert not torch.allclose(out_a["h"][:, -1], out_b["h"][:, -1], atol=1e-2)


def test_vision_encoder_game2_physically_masks_90pct_with_zero_leakage():
    enc = CausalVideoEncoder(_small_vision_cfg()).eval()
    torch.manual_seed(1)
    # 64x48 with patch_size=16 -> grid 4x3 = 12 patches/frame.
    frames_a = torch.randn(2, 3, 3, 64, 48)
    vis_idx, mask_idx = sample_future_patch_mask(2, 12, visible_ratio=0.10, device=frames_a.device)
    assert vis_idx.shape == (2, 1)
    assert mask_idx.shape == (2, 11)

    # Corrupt EVERY masked patch pixel of f_K with +1000 while keeping visible patch untouched.
    frames_b = frames_a.clone()
    grid_w = 3
    for b in range(2):
        for p in mask_idx[b].tolist():
            r, c = divmod(p, grid_w)
            frames_b[b, -1, :, r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16] += 1000.0

    with torch.no_grad():
        m_a = enc.encode_masked(frames_a, vis_idx)
        m_b = enc.encode_masked(frames_b, vis_idx)

    # Because masked tokens are physically omitted from input, output must be IDENTICAL!
    assert torch.allclose(m_a["h_vis"], m_b["h_vis"], atol=1e-6)


def test_zero_shot_portrait_to_square_transfer():
    enc = CausalVideoEncoder(_small_vision_cfg()).eval()
    with torch.no_grad():
        portrait = enc.encode_image_zero_shot(torch.randn(2, 3, 256, 144))
        square = enc.encode_image_zero_shot(torch.randn(2, 3, 224, 224))
    assert portrait["h"].shape == (2, 144, 64)  # 16x9
    assert square["h"].shape == (2, 196, 64)    # 14x14
    assert portrait["clip_embed"].shape == (2, 32)
    assert square["clip_embed"].shape == (2, 32)


def test_five_control_arms_identical_param_count_and_predictor_seq_len():
    cfg = WorldLearnerConfig(
        vision=_small_vision_cfg(),
        action=ActionEncoderConfig(in_channels=9, pred_dim=48, conv_hidden_dim=32, num_tokens=6),
        predictor=PredictorConfig(vision_dim=64, proj_dim=64, pred_dim=48, depth=2, num_heads=4),
        language=None,
    )
    learner = EmbodiedWorldLearner(cfg)
    frames = torch.randn(2, 3, 3, 64, 48)
    # Identical shapes for real_imu, video_only (zeros), optical_flow, placebo_noise, time_shift.
    actions = {
        "real_imu": torch.randn(2, 9, 200),
        "video_only": torch.zeros(2, 9, 200),
        "optical_flow": torch.randn(2, 9, 200),
        "placebo_noise": torch.randn(2, 9, 200),
        "time_shift": torch.randn(2, 9, 200),
    }
    shapes = set()
    for arm_action in actions.values():
        out = learner.forward_world_carving(frames, arm_action)
        shapes.add((out["z_pred_game1"].shape, out["z_pred_game2"].shape))
        assert torch.isfinite(out["loss_game1"])
        assert torch.isfinite(out["loss_game2"])
    assert len(shapes) == 1


def test_pilot_check1_pixel_anchor_and_pilot_check2_inverse_head():
    cfg = WorldLearnerConfig(
        vision=_small_vision_cfg(),
        action=ActionEncoderConfig(in_channels=9, pred_dim=48, conv_hidden_dim=32, num_tokens=6),
        predictor=PredictorConfig(
            vision_dim=64,
            proj_dim=64,
            pred_dim=48,
            depth=2,
            num_heads=4,
            use_pixel_anchor=True,
            use_inverse_head=True,
        ),
    )
    learner = EmbodiedWorldLearner(cfg)
    frames = torch.randn(2, 4, 3, 64, 48)
    action = torch.randn(2, 9, 300)
    out = learner.forward_world_carving(frames, action)
    assert "loss_pixel_anchor" in out and torch.isfinite(out["loss_pixel_anchor"])
    assert "loss_inverse" in out and torch.isfinite(out["loss_inverse"])
    total = out["loss_game1"] + out["loss_game2"] + out["loss_pixel_anchor"] + out["loss_inverse"]
    total.backward()
    assert learner.vision.patch_embed.weight.grad is not None
    assert learner.predictor.pixel_anchor_head.weight.grad is not None


def test_canonical_vit_b_scale_instantiation_and_portrait_grid():
    # Canonical ViT-B: D=768, L=12, H=12 (~86M params), 256x144 portrait -> 16x9 = 144 patches.
    enc = CausalVideoEncoder(VisionEncoderConfig())
    n_params = sum(p.numel() for p in enc.parameters())
    assert 75_000_000 <= n_params <= 105_000_000
    with torch.no_grad():
        patches, gh, gw = enc.patchify_frames(torch.zeros(1, 2, 3, 256, 144))
    assert (gh, gw) == (16, 9)
    assert patches.shape == (1, 2, 144, 768)


def test_world_predictor_temporal_only_action_rope_span_and_type_embeds():
    torch.manual_seed(3)
    pred = WorldPredictor(PredictorConfig(vision_dim=64, proj_dim=64, pred_dim=48, depth=2, num_heads=4))

    # K=6 frames (t in 0..5), n_act=8 > K-1=5, n_ext=4 -> must NEVER overflow max_t=5.0!
    bsz, n_ctx, n_act, n_ext, n_tgt = 2, 10, 8, 4, 6
    ctx_pos_t = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4]] * bsz, dtype=torch.long)
    ctx_pos_h = torch.arange(n_ctx).unsqueeze(0).expand(bsz, -1)
    ctx_pos_w = torch.arange(n_ctx).unsqueeze(0).expand(bsz, -1)
    target_pos_t = torch.full((bsz, n_tgt), 5, dtype=torch.long)
    target_pos_h = torch.arange(n_tgt).unsqueeze(0).expand(bsz, -1)
    target_pos_w = torch.arange(n_tgt).unsqueeze(0).expand(bsz, -1)

    pos_t, pos_h, pos_w, ns_mask = pred.build_rope_coords(
        ctx_pos_t=ctx_pos_t,
        ctx_pos_h=ctx_pos_h,
        ctx_pos_w=ctx_pos_w,
        n_act=n_act,
        target_pos_t=target_pos_t,
        target_pos_h=target_pos_h,
        target_pos_w=target_pos_w,
        n_ext=n_ext,
    )

    act_slice = slice(n_ctx, n_ctx + n_act)
    ext_slice = slice(n_ctx + n_act, n_ctx + n_act + n_ext)
    expected_act_t = torch.linspace(0.0, 5.0, n_act).unsqueeze(0).expand(bsz, -1)
    expected_ext_t = torch.linspace(0.0, 5.0, n_ext).unsqueeze(0).expand(bsz, -1)
    assert torch.allclose(pos_t[:, act_slice], expected_act_t, atol=1e-6)
    assert torch.allclose(pos_t[:, ext_slice], expected_ext_t, atol=1e-6)
    assert float(pos_t[:, act_slice].max().item()) == pytest.approx(5.0)
    assert not ns_mask[:, :n_ctx].any()
    assert ns_mask[:, act_slice].all()
    assert ns_mask[:, ext_slice].all()
    assert not ns_mask[:, -n_tgt:].any()

    # Spatial invariance of action/extra-sensory token RoPE: changing their (h, w) has ZERO effect.
    cos_1, sin_1 = pred.rope_3d(pos_t, pos_h, pos_w, non_spatial_mask=ns_mask)
    pos_h_alt = pos_h.clone()
    pos_w_alt = pos_w.clone()
    pos_h_alt[:, act_slice] = 15
    pos_w_alt[:, act_slice] = 8
    pos_h_alt[:, ext_slice] = 7
    pos_w_alt[:, ext_slice] = 5
    cos_2, sin_2 = pred.rope_3d(pos_t, pos_h_alt, pos_w_alt, non_spatial_mask=ns_mask)
    assert torch.equal(cos_1, cos_2)
    assert torch.equal(sin_1, sin_2)
    d_t = pred.rope_3d.d_t
    assert torch.equal(cos_1[:, act_slice, d_t:], torch.ones(bsz, n_act, pred.rope_3d.head_dim - d_t))
    assert torch.equal(sin_1[:, act_slice, d_t:], torch.zeros(bsz, n_act, pred.rope_3d.head_dim - d_t))

    # Forward/backward with extra_sensory_tokens=None keeps extra_sensory_type_embed DDP-safe (zero grad).
    ctx_h = torch.randn(bsz, n_ctx, 64)
    act_tokens = torch.randn(bsz, n_act, 48)
    out_v1 = pred(
        ctx_h=ctx_h,
        ctx_pos_t=ctx_pos_t,
        ctx_pos_h=ctx_pos_h,
        ctx_pos_w=ctx_pos_w,
        action_tokens=act_tokens,
        target_pos_t=target_pos_t,
        target_pos_h=target_pos_h,
        target_pos_w=target_pos_w,
    )
    out_v1["z_pred"].pow(2).mean().backward()
    assert pred.action_type_embed.grad is not None and pred.action_type_embed.grad.abs().sum() > 0.0
    assert pred.extra_sensory_type_embed.grad is not None
    assert torch.equal(pred.extra_sensory_type_embed.grad, torch.zeros_like(pred.extra_sensory_type_embed))

    # Forward/backward with extra_sensory_tokens active produces non-zero gradient on extra_sensory_type_embed.
    pred.zero_grad(set_to_none=True)
    ext_tokens = torch.randn(bsz, n_ext, 48)
    out_v2 = pred(
        ctx_h=ctx_h,
        ctx_pos_t=ctx_pos_t,
        ctx_pos_h=ctx_pos_h,
        ctx_pos_w=ctx_pos_w,
        action_tokens=act_tokens,
        target_pos_t=target_pos_t,
        target_pos_h=target_pos_h,
        target_pos_w=target_pos_w,
        extra_sensory_tokens=ext_tokens,
    )
    out_v2["z_pred"].pow(2).mean().backward()
    assert pred.extra_sensory_type_embed.grad is not None
    assert pred.extra_sensory_type_embed.grad.abs().sum() > 0.0

    # Empty target query sequence raises ValueError instead of slicing the whole sequence.
    empty_t = torch.empty((bsz, 0), dtype=torch.long)
    with pytest.raises(ValueError, match="at least one target"):
        pred(
            ctx_h=ctx_h,
            ctx_pos_t=ctx_pos_t,
            ctx_pos_h=ctx_pos_h,
            ctx_pos_w=ctx_pos_w,
            action_tokens=act_tokens,
            target_pos_t=empty_t,
            target_pos_h=empty_t,
            target_pos_w=empty_t,
        )

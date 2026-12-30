"""Tests for shared checkpoint loading, preprocessing, and single/multi-frame feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nursery.eval.checkpoints import (
    VisionBackbone,
    build_random_vision_baseline,
    compute_frame_views_seen,
    discover_checkpoints,
    extract_image_patch_features,
    extract_video_patch_features,
    load_checkpoint,
    preprocess_rgb_frames,
    wrap_vision_backbone,
)
from nursery.training.config import (
    DataConfig,
    ExperimentConfig,
    LossConfig,
    ModelConfig,
    OptimConfig,
    TrainConfig,
)
from nursery.training.trainer import Trainer


def _tiny_config(*, language_enabled: bool = False, control_arm: str = "real_imu") -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(
            control_arm=control_arm,  # type: ignore[arg-type]
            clips_per_stretch=2,
            frames_per_clip=4,
            height=64,
            width=48,
        ),
        model=ModelConfig(
            vision_dim=48,
            vision_depth=2,
            vision_heads=4,
            patch_size=16,
            proj_dim=48,
            align_dim=32,
            action_channels=9,
            action_conv_dim=16,
            action_tokens=4,
            pred_dim=32,
            pred_depth=1,
            pred_heads=4,
            language_enabled=language_enabled,
            vocab_size=64,
            lang_dim=48,
            lang_depth=1,
            lang_heads=4,
            lang_max_seq_len=32,
        ),
        loss=LossConfig(sigreg_num_slices=16, sigreg_chunk_slots=8),
        optim=OptimConfig(precision="fp32", max_steps=10),
        train=TrainConfig(
            stage="developmental_joint" if language_enabled else "world_carving",
            seed=7,
            target_stretches_per_step=2,
            micro_stretches_per_gpu=2,
        ),
    )


def test_discover_and_load_pruned_milestone_checkpoints(tmp_path: Path) -> None:
    cfg = _tiny_config(language_enabled=False)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    run_dir = tmp_path / "run_real_imu"

    trainer.step = 2
    ckpt2 = trainer.save_checkpoint(run_dir)
    trainer.step = 10
    ckpt10 = trainer.save_checkpoint(run_dir)

    # Simulate pruned milestone checkpoint (trainer_state.pt removed).
    (ckpt2 / "trainer_state.pt").unlink(missing_ok=True)
    assert not (ckpt2 / "trainer_state.pt").exists()

    discovered_all = discover_checkpoints(run_dir, latest_only=False)
    assert discovered_all == [ckpt2, ckpt10]
    assert discover_checkpoints(run_dir, latest_only=True) == [ckpt10]
    assert discover_checkpoints(ckpt2, latest_only=False) == [ckpt2]

    # Vision-only load: unplugged encoder matches saved model bit-for-bit.
    loaded_v = load_checkpoint(ckpt10, device="cpu", vision_only=True)
    assert loaded_v.learner is None
    assert loaded_v.step == 10
    assert loaded_v.frame_views_seen == compute_frame_views_seen(10, cfg)
    assert loaded_v.frame_views_seen == 10 * 2 * 2 * 4
    assert isinstance(loaded_v.vision, VisionBackbone)
    assert not loaded_v.vision.training
    assert all(not p.requires_grad for p in loaded_v.vision.parameters())

    trainer.raw_model.eval()
    x_img = torch.randn(2, 3, 64, 48)
    with torch.no_grad():
        ref = trainer.raw_model.vision.encode_image_zero_shot(x_img)["h"]
        got = loaded_v.vision.encode_image_zero_shot(x_img)["h"]
    assert torch.allclose(ref, got, atol=1e-6)

    # Full learner load on pruned milestone works without trainer_state.pt.
    loaded_full = load_checkpoint(ckpt2, device="cpu", vision_only=False)
    assert loaded_full.learner is not None
    assert loaded_full.step == 2
    assert loaded_full.vision is loaded_full.learner.vision


def test_stage2_weight_tying_preserved_on_full_load(tmp_path: Path) -> None:
    cfg = _tiny_config(language_enabled=True)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.step = 5
    ckpt = trainer.save_checkpoint(tmp_path / "stage2_run")

    loaded = load_checkpoint(ckpt, device="cpu", vision_only=False)
    assert loaded.learner is not None
    assert loaded.learner.language is not None
    assert loaded.learner.language.lm_head.weight is loaded.learner.language.tok_emb.weight


def test_preprocess_rgb_frames_scaling_and_validation() -> None:
    # Exact [0, 255] -> [-1, 1] mapping without ImageNet stats.
    img_black = np.zeros((32, 48, 3), dtype=np.uint8)
    img_white = np.full((32, 48, 3), 255, dtype=np.uint8)
    batch = np.stack([img_black, img_white], axis=0)
    out = preprocess_rgb_frames(batch, height=32, width=48, patch_size=16)
    assert out.shape == (2, 3, 32, 48)
    assert out.dtype == torch.float32
    assert torch.allclose(out[0], torch.full((3, 32, 48), -1.0), atol=1e-5)
    assert torch.allclose(out[1], torch.full((3, 32, 48), 1.0), atol=1e-5)

    # Float [0, 1] scaling and resize.
    out_f01 = preprocess_rgb_frames(np.ones((20, 30, 3), dtype=np.float32), height=32, width=32)
    assert out_f01.shape == (1, 3, 32, 32)
    assert torch.allclose(out_f01, torch.ones_like(out_f01), atol=1e-5)

    # Non-multiple of patch_size rejected.
    with pytest.raises(ValueError, match="divisible by patch_size"):
        preprocess_rgb_frames(img_black, height=30, width=48, patch_size=16)

    # Out-of-range float rejected.
    with pytest.raises(ValueError, match="Unexpected float RGB range"):
        preprocess_rgb_frames(torch.full((1, 3, 32, 32), -5.0), height=32, width=32)

    # Explicit input_range="-1_1" preserves bright images in [0.2, 0.8] without rescaling.
    bright = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float32)
    out_bright = preprocess_rgb_frames(bright, height=32, width=32, input_range="-1_1")
    assert torch.allclose(out_bright, bright, atol=1e-6)

    # Read-only numpy arrays convert cleanly without warnings.
    ro = np.full((32, 48, 3), 127, dtype=np.uint8)
    ro.setflags(write=False)
    out_ro = preprocess_rgb_frames(ro, height=32, width=48)
    assert out_ro.shape == (1, 3, 32, 48)


def test_extract_video_features_causality_and_sliding_window(tmp_path: Path) -> None:
    cfg = _tiny_config(language_enabled=False)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    ckpt = trainer.save_checkpoint(tmp_path / "vid_run")
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)

    torch.manual_seed(0)
    t_total = 7
    clip_len = 4
    frames = torch.randn(t_total, 3, 48, 64).clamp(-1.0, 1.0)

    # Multi-frame sliding window matches manual causal encode_dense windows bit-for-bit.
    feats_mf = extract_video_patch_features(
        loaded.vision,
        frames,
        encoding_mode="multi_frame",
        clip_len=clip_len,
        feature_space="h",
        batch_size=2,
        use_bf16=False,
    )
    assert feats_mf.shape == (t_total, 3, 4, 48)

    with torch.no_grad():
        for t in range(clip_len, t_total):
            manual = loaded.vision.encode_dense(frames[t - clip_len + 1 : t + 1].unsqueeze(0))["h"][0, -1]
            assert torch.allclose(feats_mf[t].reshape(-1, 48), manual, atol=1e-5)

    # Strict causality: perturbing future frame t=3 must not alter features at t=0,1,2.
    frames_pert = frames.clone()
    frames_pert[3] = -frames_pert[3]
    feats_pert = extract_video_patch_features(
        loaded.vision,
        frames_pert,
        encoding_mode="multi_frame",
        clip_len=clip_len,
        use_bf16=False,
    )
    assert torch.allclose(feats_mf[:3], feats_pert[:3], atol=1e-6)
    assert not torch.allclose(feats_mf[3], feats_pert[3], atol=1e-4)

    # Single-frame mode matches extract_image_patch_features exactly.
    feats_sf = extract_video_patch_features(
        loaded.vision,
        frames,
        encoding_mode="single_frame",
        feature_space="z",
        use_bf16=False,
    )
    feats_img = extract_image_patch_features(
        loaded.vision,
        frames,
        feature_space="z",
        use_bf16=False,
    )
    assert torch.allclose(feats_sf, feats_img, atol=1e-6)

    # T = 1 edge case works cleanly in multi_frame mode, and clip_len < 1 is rejected.
    feats_t1 = extract_video_patch_features(
        loaded.vision, frames[:1], encoding_mode="multi_frame", clip_len=4, use_bf16=False
    )
    assert feats_t1.shape == (1, 3, 4, 48)
    with pytest.raises(ValueError, match="clip_len"):
        extract_video_patch_features(loaded.vision, frames, clip_len=0, use_bf16=False)


def test_random_baseline_and_external_vision_backbone_protocol() -> None:
    cfg = _tiny_config(language_enabled=False)
    torch.manual_seed(999)
    before = torch.randn(3)
    torch.manual_seed(999)
    b1 = build_random_vision_baseline(cfg, seed=17, device="cpu")
    after = torch.randn(3)
    assert torch.allclose(before, after)  # fork_rng preserves global RNG

    b2 = build_random_vision_baseline(cfg, seed=17, device="cpu")
    assert b1.step == 0
    assert b1.frame_views_seen == 0
    assert b1.control_arm == "random_init"
    assert b1.prefix_tier == "none"
    assert b1.seed == 17
    assert b1.learner is None
    assert isinstance(b1.vision, VisionBackbone)

    x = torch.randn(2, 3, 64, 48)
    with torch.no_grad():
        assert torch.allclose(
            b1.vision.encode_image_zero_shot(x)["h"],
            b2.vision.encode_image_zero_shot(x)["h"],
        )

    # Custom lightweight adapter (e.g., cached babyview-dino-vitb16) satisfies VisionBackbone protocol.
    class _ExternalViTStub(torch.nn.Module):
        def __init__(self, patch_size: int = 16, dim: int = 24) -> None:
            super().__init__()
            self.patch_size = patch_size
            self.proj = torch.nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

        def encode_image_zero_shot(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
            y = self.proj(images)
            gh, gw = y.shape[2], y.shape[3]
            h = y.flatten(2).transpose(1, 2)
            return {"h": h, "grid_hw": torch.tensor([gh, gw], dtype=torch.long)}

        def encode_dense(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
            b, k, c, hh, ww = frames.shape
            out = self.encode_image_zero_shot(frames.reshape(b * k, c, hh, ww))
            return {"h": out["h"].reshape(b, k, -1, out["h"].shape[-1]), "grid_hw": out["grid_hw"]}

    stub = _ExternalViTStub(patch_size=16, dim=24)
    wrapped = wrap_vision_backbone(stub, control_arm="babyview_dino_vitb16", patch_size=16, step=200000)
    assert isinstance(stub, VisionBackbone)
    assert wrapped.control_arm == "babyview_dino_vitb16"
    assert wrapped.patch_size == 16
    assert wrapped.frame_views_seen is None  # never fabricate Nursery stretch formula for external models
    assert wrapped.learner is None
    feats = extract_image_patch_features(wrapped.vision, x, feature_space="h", use_bf16=False)
    assert feats.shape == (2, 4, 3, 24)

    wrapped_explicit = wrap_vision_backbone(
        stub, control_arm="babyview_dino_vitb16", patch_size=16, step=200000, frame_views_seen=123456
    )
    assert wrapped_explicit.frame_views_seen == 123456

    # Direct-library exception hygiene: missing private path never leaks recording/dir name.
    with pytest.raises(FileNotFoundError) as exc_info:
        discover_checkpoints(Path("/private/secret_recABC99999"))
    assert "secret_recABC99999" not in str(exc_info.value)


def test_huggingface_vit_adapter_renorm_prefix_stripping_and_pair_in_context(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from nursery.eval.checkpoints import (
        HuggingFaceViTBackbone,
        extract_pair_in_context_features,
    )

    class _DummyHFViT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(patch_size=16, num_register_tokens=2)
            self.seen_pixel_values: list[torch.Tensor] = []

        def forward(
            self,
            pixel_values: torch.Tensor,
            output_hidden_states: bool = False,
            **_kwargs,
        ):
            self.seen_pixel_values.append(pixel_values.detach().clone())
            b, _c, hh, ww = pixel_values.shape
            n_patches = (hh // 16) * (ww // 16)
            # 1 CLS + 2 register tokens = 3 prefix tokens + n_patches spatial tokens.
            tok_l0 = torch.full((b, 3 + n_patches, 8), 1.0, device=pixel_values.device)
            tok_final = torch.full((b, 3 + n_patches, 8), 2.0, device=pixel_values.device)
            tok_final[:, :3] = -999.0  # prefix tokens must be stripped!
            hs = (tok_l0, tok_l0, tok_final) if output_hidden_states else None
            return SimpleNamespace(last_hidden_state=tok_final, hidden_states=hs)

    dummy_hf = _DummyHFViT()
    adapter = HuggingFaceViTBackbone(
        dummy_hf,
        patch_size=16,
        image_mean=(0.5, 0.25, 0.75),
        image_std=(0.25, 0.5, 0.25),
    )
    # Nursery [-1, 1] black image (-1.0) -> rgb01 = 0.0 -> (0.0 - mean) / std = (-2.0, -0.5, -3.0).
    black_nursery = torch.full((1, 3, 32, 48), -1.0)
    out = adapter.encode_image_zero_shot(black_nursery)
    assert out["h"].shape == (1, 6, 8)
    assert torch.allclose(out["h"], torch.full_like(out["h"], 2.0))
    pv = dummy_hf.seen_pixel_values[-1]
    assert pv[0, 0, 0, 0].item() == pytest.approx(-2.0, abs=1e-5)
    assert pv[0, 1, 0, 0].item() == pytest.approx(-0.5, abs=1e-5)
    assert pv[0, 2, 0, 0].item() == pytest.approx(-3.0, abs=1e-5)

    # Intermediate layer extraction works on both HuggingFaceViTBackbone and Nursery CausalVideoEncoder.
    out_l0 = adapter.encode_image_zero_shot(black_nursery, layer=0)
    assert torch.allclose(out_l0["h"], torch.full_like(out_l0["h"], 1.0))

    cfg = _tiny_config(language_enabled=False)
    ckpt = Trainer(cfg, device=torch.device("cpu")).save_checkpoint(tmp_path / "pair_ctx")
    loaded = load_checkpoint(ckpt, device="cpu", vision_only=True)
    q = torch.randn(3, 3, 32, 48).clamp(-1.0, 1.0)
    t = torch.randn(3, 3, 32, 48).clamp(-1.0, 1.0)
    qf, tf = extract_pair_in_context_features(
        loaded.vision, q, t, feature_layer=0, feature_norm="layernorm", batch_size=2, use_bf16=False
    )
    assert qf.shape == (3, 2, 3, 48) and tf.shape == (3, 2, 3, 48)
    # Parameter-free LayerNorm enforces zero mean across channels at every patch.
    assert torch.allclose(qf.mean(dim=-1), torch.zeros(3, 2, 3), atol=1e-5)

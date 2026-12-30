"""Unit tests for AudioEncoder and Game ④ bidirectional Video <-> Audio prediction."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nursery.common import REPO
from nursery.eval.checkpoints import (
    load_checkpoint,
    load_unplugged_stage2_checkpoint,
)
from nursery.models.audio_encoder import AudioEncoder, AudioEncoderConfig
from nursery.training.config import load_experiment_config
from nursery.training.trainer import Trainer


def test_audio_encoder_shapes_and_validation():
    cfg = AudioEncoderConfig(in_channels=64, pred_dim=48, proj_dim=32, conv_hidden_dim=64, num_tokens=6)
    enc = AudioEncoder(cfg)
    x = torch.randn(4, 64, 125)
    out = enc.encode(x)
    assert out["h"].shape == (4, 6, 48)
    assert out["z"].shape == (4, 6, 32)
    assert torch.allclose(enc(x), out["h"])

    with pytest.raises(ValueError, match="Expected audio tensor"):
        enc(torch.randn(4, 9, 125))


def test_game4_bidirectional_video_audio_gradients_and_unplugged_checkpoint_roundtrip(tmp_path: Path):
    cfg = load_experiment_config(
        REPO / "configs" / "stage2_joint_audio.yaml",
        overrides={
            "data": {"height": 48, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3},
            "model": {
                "vision_dim": 64,
                "vision_depth": 2,
                "vision_heads": 4,
                "proj_dim": 64,
                "align_dim": 32,
                "pred_dim": 48,
                "pred_depth": 2,
                "pred_heads": 4,
                "action_conv_dim": 32,
                "action_tokens": 4,
                "audio_channels": 64,
                "audio_conv_dim": 32,
                "audio_tokens": 4,
                "audio_proj_dim": 48,
                "vocab_size": 128,
                "lang_dim": 64,
                "lang_depth": 2,
                "lang_heads": 4,
            },
            "loss": {
                "sigreg_num_slices": 32,
                "norton_ramp_start_step": 0,
                "norton_ramp_end_step": 0,
            },
            "optim": {"precision": "fp32", "warmup_steps": 1, "max_steps": 4},
            "train": {"target_stretches_per_step": 2, "micro_stretches_per_gpu": 2},
        },
    )

    tr = Trainer(cfg, device=torch.device("cpu"))
    assert tr.raw_model.audio_encoder is not None
    assert tr.raw_model.predictor.audio_mask_token is not None
    assert tr.raw_model.predictor.audio_out_proj is not None

    # audio_mask_token must sit in the zero-weight-decay parameter group.
    no_decay_ids = {id(p) for g in tr.optimizer.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(tr.raw_model.predictor.audio_mask_token) in no_decay_ids

    g = torch.Generator().manual_seed(42)
    batch = {
        "frames": torch.randn(2, 2, 3, 3, 48, 32, generator=g),
        "action": torch.randn(2, 2, 9, 100, generator=g),
        "audio": torch.randn(2, 2, 64, 125, generator=g),
        "clip_start_sec": torch.tensor([[0.0, 20.0], [0.0, 20.0]]),
        "clip_end_sec": torch.tensor([[2.5, 22.5], [2.5, 22.5]]),
        "utt_tokens": torch.randint(1, 128, (2, 3, 8), generator=g),
        "utt_lengths": torch.full((2, 3), 8, dtype=torch.long),
        "utt_onset_sec": torch.tensor([[5.0, 15.0, 30.0], [5.0, 15.0, 30.0]]),
        "utt_valid": torch.ones((2, 3), dtype=torch.bool),
        "utt_freq_bucket": torch.tensor([[0, 1, 2], [0, 1, 2]]),
    }

    # Verify both directions independently drive gradients into their respective encoders without peeking.
    out = tr.raw_model(batch, generator=torch.Generator().manual_seed(7))
    assert "loss_audio_to_video" in out and "loss_video_to_audio" in out

    tr.raw_model.zero_grad(set_to_none=True)
    out["loss_audio_to_video"].backward(retain_graph=True)
    aud_grad_a2v = sum(
        float(p.grad.abs().sum().item())
        for p in tr.raw_model.audio_encoder.parameters()
        if p.grad is not None
    )
    assert aud_grad_a2v > 0.0

    tr.raw_model.zero_grad(set_to_none=True)
    out["loss_video_to_audio"].backward()
    vis_grad_v2a = sum(
        float(p.grad.abs().sum().item())
        for p in tr.raw_model.vision.parameters()
        if p.grad is not None
    )
    assert vis_grad_v2a > 0.0

    # Full Trainer step + checkpoint save + strict unplugged & full checkpoint loads!
    def _stream():
        while True:
            yield batch

    stats = tr.train_step(_stream())
    assert stats["loss_audio_to_video"] is not None and stats["loss_audio_to_video"] > 0.0
    assert stats["loss_video_to_audio"] is not None and stats["loss_video_to_audio"] > 0.0
    assert stats["loss_audio_sigreg"] is not None
    assert stats["audio_z_std"] is not None and stats["audio_z_std"] > 0.0

    ckpt_dir = tr.save_checkpoint(tmp_path / "audio_run")
    loaded_vis = load_checkpoint(ckpt_dir, device="cpu", vision_only=True)
    assert loaded_vis.learner is None

    loaded_full = load_checkpoint(ckpt_dir, device="cpu", vision_only=False)
    assert loaded_full.learner is not None and loaded_full.learner.audio_encoder is not None

    loaded_s2, lang_s2 = load_unplugged_stage2_checkpoint(ckpt_dir, device="cpu")
    assert loaded_s2.learner is None
    assert lang_s2 is not None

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
    assert tr.raw_model.predictor.a2v_mask_token is not None
    assert tr.raw_model.predictor.a2v_out_proj is not None
    assert tr.raw_model.predictor.audio_mask_token is not None
    assert tr.raw_model.predictor.audio_out_proj is not None

    # Special audio query tokens must sit in the zero-weight-decay parameter group.
    no_decay_ids = {id(p) for g in tr.optimizer.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(tr.raw_model.predictor.a2v_mask_token) in no_decay_ids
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
    vis_grad_a2v = sum(
        float(p.grad.abs().sum().item())
        for p in tr.raw_model.vision.parameters()
        if p.grad is not None
    )
    assert aud_grad_a2v > 0.0
    # detach_a2v_target=True prevents zero-vision Audio->Video from shrinking 2D VisionEncoder patches!
    assert vis_grad_a2v == 0.0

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
    assert stats["loss_audio_sadl"] is not None
    assert stats["audio_sadl_supply_h"] is not None
    assert stats["audio_z_std"] is not None and stats["audio_z_std"] > 0.0

    ckpt_dir = tr.save_checkpoint(tmp_path / "audio_run")
    loaded_vis = load_checkpoint(ckpt_dir, device="cpu", vision_only=True)
    assert loaded_vis.learner is None

    loaded_full = load_checkpoint(ckpt_dir, device="cpu", vision_only=False)
    assert loaded_full.learner is not None and loaded_full.learner.audio_encoder is not None

    # Verify evaluate_babyview_validation forwards h_audio into action counterfactuals
    # so action_mse_matched equals loss_game1 and logs audio SIGReg/SADL telemetry.
    from nursery.eval.validation import ValidationConfig, evaluate_babyview_validation

    val_res = evaluate_babyview_validation(
        loaded_full,
        [batch],
        config=ValidationConfig(max_batches=1, use_bf16=False),
    )
    assert abs(val_res["action_mse_matched"] - val_res["loss_game1"]) < 1e-5
    assert "loss_audio_sigreg" in val_res and "loss_audio_sadl" in val_res and "audio_z_std" in val_res

    loaded_s2, lang_s2 = load_unplugged_stage2_checkpoint(ckpt_dir, device="cpu")
    assert loaded_s2.learner is None
    assert lang_s2 is not None


def test_audio_cli_weight_defaults_and_common_val_audio_cache_intersection(tmp_path: Path):
    import json

    import numpy as np

    from nursery.eval.runner import resolve_common_val_recording_ids
    from nursery.training.config import _load_yaml_with_inheritance

    # Verify CLI --audio-arm on stage2_joint.yaml (whose base weights are 0.0) resolves cleanly
    # when auto-defaulting audio_to_video_weight / video_to_audio_weight to 0.5.
    base_loss = _load_yaml_with_inheritance(REPO / "configs" / "stage2_joint.yaml").get("loss", {})
    assert float(base_loss.get("audio_to_video_weight", 0.0)) == 0.0
    cfg_cli = load_experiment_config(
        REPO / "configs" / "stage2_joint.yaml",
        overrides={
            "data": {"audio_arm": "real_audio"},
            "model": {"audio_enabled": True},
            "loss": {"audio_to_video_weight": 0.5, "video_to_audio_weight": 0.5},
        },
    )
    assert cfg_cli.loss.audio_to_video_weight == 0.5
    assert cfg_cli.loss.video_to_audio_weight == 0.5

    # Verify resolve_common_val_recording_ids excludes recordings missing audio_16khz/*.npy
    # when evaluating a mix of non-audio and audio arms together.
    vid_dir = tmp_path / "videos"
    imu_dir = tmp_path / "imu"
    flow_dir = tmp_path / "flow"
    aud_dir = tmp_path / "audio"
    for d in (vid_dir, imu_dir, flow_dir, aud_dir):
        d.mkdir()
    for uvid, has_aud in (("recVAL001", True), ("recVAL002", False)):
        (vid_dir / f"{uvid}.mp4").write_bytes(b"mp4")
        np.save(imu_dir / f"{uvid}.npy", np.ones((100, 9), dtype=np.float16))
        np.save(flow_dir / f"{uvid}.npy", np.ones((100, 9), dtype=np.float16))
        if has_aud:
            np.save(aud_dir / f"{uvid}.npy", np.ones((100, 64), dtype=np.float16))
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "recordings": [
                    {"unique_video_id": "recVAL001", "split": "val", "prefix_tier": "10%", "duration_sec": 120.0},
                    {"unique_video_id": "recVAL002", "split": "val", "prefix_tier": "10%", "duration_sec": 120.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    ids_no_aud, _ = resolve_common_val_recording_ids(
        manifest_path=manifest_p,
        video_dir=vid_dir,
        imu_cache_dir=imu_dir,
        flow_cache_dir=flow_dir,
        audio_cache_dir=aud_dir,
        split="val",
        prefix_tier="10%",
        stretch_sec=60.0,
        eval_arms=["real_imu", "video_only"],
        eval_audio_arms=["none", "none"],
    )
    assert ids_no_aud == ["recVAL001", "recVAL002"]

    ids_mixed, _ = resolve_common_val_recording_ids(
        manifest_path=manifest_p,
        video_dir=vid_dir,
        imu_cache_dir=imu_dir,
        flow_cache_dir=flow_dir,
        audio_cache_dir=aud_dir,
        split="val",
        prefix_tier="10%",
        stretch_sec=60.0,
        eval_arms=["real_imu", "real_imu"],
        eval_audio_arms=["none", "real_audio"],
    )
    assert ids_mixed == ["recVAL001"]

    # Directly exercise scripts.train.main CLI --audio-arm on stage2_joint.yaml (0.0 base audio weights).
    from nursery.data.tokenizer import train_byte_level_bpe
    from scripts.train import main as train_cli_main

    staging = tmp_path / "cli_staging"
    for sub in ("manifests", "videos_compact", "caches/imu_200hz", "caches/flow_15hz", "caches/audio_16khz", "caches/tiers/10pct", "transcripts"):
        (staging / sub).mkdir(parents=True, exist_ok=True)
    (staging / "manifests" / "babyview_nested_prefix_manifest.private.json").write_text(
        json.dumps({"recordings": [{"unique_video_id": "recTR01", "split": "train", "prefix_tier": "10%", "duration_sec": 90.0}]}),
        encoding="utf-8",
    )
    (staging / "videos_compact" / "recTR01.mp4").write_bytes(b"fake")
    np.save(staging / "caches" / "imu_200hz" / "recTR01.npy", np.zeros((18000, 9), dtype=np.float16))
    np.save(staging / "caches" / "flow_15hz" / "recTR01.npy", np.zeros((1350, 9), dtype=np.float16))
    np.save(staging / "caches" / "audio_16khz" / "recTR01.npy", np.zeros((4500, 64), dtype=np.float16))
    train_byte_level_bpe(["look at the ball"], staging / "caches" / "tiers" / "10pct" / "bpe_tokenizer.json", vocab_size=300)

    tiny_s2 = tmp_path / "tiny_stage2_joint.yaml"
    tiny_s2.write_text(
        "base: " + str(REPO / "configs" / "stage2_joint.yaml") + "\n"
        "data:\n  height: 32\n  width: 32\n  clips_per_stretch: 2\n  frames_per_clip: 2\n  num_workers: 0\n"
        "model:\n  vision_dim: 32\n  vision_depth: 1\n  vision_heads: 4\n  proj_dim: 32\n  align_dim: 16\n"
        "  pred_dim: 32\n  pred_depth: 1\n  pred_heads: 4\n  action_conv_dim: 16\n  action_tokens: 2\n"
        "  audio_conv_dim: 16\n  audio_tokens: 2\n  audio_proj_dim: 32\n"
        "  vocab_size: 300\n  lang_dim: 32\n  lang_depth: 1\n  lang_heads: 4\n"
        "loss:\n  sigreg_num_slices: 16\n"
        "optim:\n  precision: fp32\n"
        "train:\n  target_stretches_per_step: 1\n  micro_stretches_per_gpu: 1\n",
        encoding="utf-8",
    )

    from unittest import mock

    out_cli = tmp_path / "cli_out"
    with mock.patch(
        "nursery.data.stretch_dataset.decode_video_timestamps",
        side_effect=lambda _p, ts, *, height=32, width=32: np.zeros((len(ts), 3, height, width), dtype=np.float32),
    ):
        rc = train_cli_main(
            [
                "--config",
                str(tiny_s2),
                "--staging-root",
                str(staging),
                "--audio-arm",
                "real_audio",
                "--max-steps",
                "1",
                "--out-dir",
                str(out_cli),
            ]
        )
    assert rc == 0
    resolved = json.loads((out_cli / "resolved_config.json").read_text(encoding="utf-8"))
    assert resolved["loss"]["audio_to_video_weight"] == 0.5
    assert resolved["loss"]["video_to_audio_weight"] == 0.5
    metrics_row = json.loads((out_cli / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "loss_audio_to_video" in metrics_row and "loss_video_to_audio" in metrics_row
    assert "loss_audio_sadl" in metrics_row

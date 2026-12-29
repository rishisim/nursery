"""Unit tests for Pure Causal LM (zero future/video bleed) and EmbodiedWorldLearner."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nursery.models.action_encoder import ActionEncoderConfig
from nursery.models.language import CausalLanguageEncoder, LanguageEncoderConfig
from nursery.models.predictor import PredictorConfig
from nursery.models.vision import VisionEncoderConfig
from nursery.models.world_learner import EmbodiedWorldLearner, WorldLearnerConfig


def test_causal_language_encoder_strict_causality_weight_tying_and_silent_batch():
    cfg = LanguageEncoderConfig(vocab_size=256, embed_dim=64, depth=2, num_heads=4, align_dim=32)
    lm = CausalLanguageEncoder(cfg).eval()
    assert lm.lm_head.weight is lm.tok_emb.weight

    ids_a = torch.tensor([[1, 10, 20, 30, 2, 0, 0]])
    ids_b = torch.tensor([[1, 10, 20, 99, 2, 0, 0]])
    with torch.no_grad():
        out_a = lm(ids_a)
        out_b = lm(ids_b)

    # Positions 0, 1, 2 must have ZERO dependence on token at position 3!
    assert torch.allclose(out_a["logits"][:, :3], out_b["logits"][:, :3], atol=1e-6)
    assert not torch.allclose(out_a["logits"][:, 3], out_b["logits"][:, 3], atol=1e-2)

    # Silent batch (valid_mask all False) must yield finite differentiable 0.0 loss.
    lm.train()
    silent_out = lm(ids_a, valid_mask=torch.tensor([False]))
    assert silent_out["lm_loss"].item() == 0.0
    silent_out["lm_loss"].backward()


def test_world_learner_clean_none_hooks_and_joint_grad_isolation():
    cfg = WorldLearnerConfig(
        vision=VisionEncoderConfig(embed_dim=64, depth=2, num_heads=4, patch_size=16, proj_dim=64, align_dim=32),
        action=ActionEncoderConfig(in_channels=9, pred_dim=48, conv_hidden_dim=32, num_tokens=6),
        predictor=PredictorConfig(vision_dim=64, proj_dim=64, pred_dim=48, depth=2, num_heads=4),
        language=LanguageEncoderConfig(vocab_size=256, embed_dim=64, depth=2, num_heads=4, align_dim=32),
    )
    learner = EmbodiedWorldLearner(cfg)
    assert learner.audio_encoder is None
    assert learner.tactile_encoder is None
    assert learner.caption_decoder is None
    assert learner.unplugged_vision_encoder() is learner.vision

    batch = {
        "frames": torch.randn(2, 2, 3, 3, 64, 48),  # (B=2 stretches, M=2 clips, K=3 frames, C=3)
        "action": torch.randn(2, 2, 9, 200),
        "utt_tokens": torch.tensor(
            [
                [[1, 5, 6, 7, 2, 0], [1, 8, 9, 2, 0, 0]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            dtype=torch.long,
        ),
        "utt_valid": torch.tensor([[True, True], [False, False]]),
    }
    out = learner(batch)
    assert out["clip_embed_stretch"].shape == (2, 2, 32)
    assert out["token_align"].shape == (2, 2, 6, 32)
    assert torch.isfinite(out["lm_loss"]) and out["lm_loss"].item() > 0.0

    # Verify Track 2 L_LM has ZERO gradient bleed into the Vision Encoder!
    learner.zero_grad()
    out["lm_loss"].backward()
    assert learner.language.tok_emb.weight.grad is not None
    assert learner.vision.patch_embed.weight.grad is None


def test_world_learner_simultaneous_audio_and_tactile_stretch_hooks():
    from torch import nn

    cfg = WorldLearnerConfig(
        vision=VisionEncoderConfig(embed_dim=64, depth=2, num_heads=4, patch_size=16, proj_dim=64, align_dim=32),
        action=ActionEncoderConfig(in_channels=9, pred_dim=48, conv_hidden_dim=32, num_tokens=6),
        predictor=PredictorConfig(vision_dim=64, proj_dim=64, pred_dim=48, depth=2, num_heads=4),
        language=LanguageEncoderConfig(vocab_size=256, embed_dim=64, depth=2, num_heads=4, align_dim=32),
    )

    class _DummyModalityEncoder(nn.Module):
        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(in_dim, out_dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    audio_enc = _DummyModalityEncoder(8, 48)
    tactile_enc = _DummyModalityEncoder(6, 48)
    learner = EmbodiedWorldLearner(cfg, audio_encoder=audio_enc, tactile_encoder=tactile_enc)

    batch = {
        "frames": torch.randn(2, 2, 3, 3, 64, 48),
        "action": torch.randn(2, 2, 9, 200),
        "audio": torch.randn(2, 2, 3, 8),
        "tactile": torch.randn(2, 2, 2, 6),
        "utt_tokens": torch.tensor(
            [
                [[1, 5, 6, 7, 2, 0], [1, 8, 9, 2, 0, 0]],
                [[1, 4, 2, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            dtype=torch.long,
        ),
        "utt_valid": torch.tensor([[True, True], [True, False]]),
    }
    out = learner(batch)
    assert torch.isfinite(out["loss_game1"])
    assert torch.isfinite(out["loss_game2"])
    assert torch.isfinite(out["lm_loss"])

    (out["loss_game1"] + out["loss_game2"]).backward()
    assert audio_enc.proj.weight.grad is not None
    assert torch.isfinite(audio_enc.proj.weight.grad).all()
    assert audio_enc.proj.weight.grad.abs().sum().item() > 0.0
    assert tactile_enc.proj.weight.grad is not None
    assert torch.isfinite(tactile_enc.proj.weight.grad).all()
    assert tactile_enc.proj.weight.grad.abs().sum().item() > 0.0
    assert learner.predictor.extra_sensory_type_embed.grad is not None
    assert learner.predictor.extra_sensory_type_embed.grad.abs().sum().item() > 0.0


def test_causal_language_encoder_bfloat16_autocast():
    cfg = LanguageEncoderConfig(vocab_size=256, embed_dim=64, depth=2, num_heads=4, align_dim=32)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device_type in devices:
        device = torch.device(device_type)
        lm = CausalLanguageEncoder(cfg).to(device)
        ids = torch.tensor([[1, 10, 20, 30, 2, 0], [1, 12, 18, 2, 0, 0]], device=device)
        valid_mask = torch.tensor([True, True], device=device)

        with torch.amp.autocast(device_type, dtype=torch.bfloat16):
            out = lm(ids, valid_mask=valid_mask, compute_lm_loss=True)

        assert out["h"].dtype == torch.bfloat16
        assert out["token_align"].dtype == torch.float32
        assert out["lm_loss"].dtype == torch.float32
        assert torch.isfinite(out["lm_loss"]) and out["lm_loss"].item() > 0.0

        loss = out["lm_loss"] + 0.1 * out["token_align"].pow(2).mean()
        loss.backward()
        assert lm.tok_emb.weight.grad is not None
        assert torch.isfinite(lm.tok_emb.weight.grad).all()
        assert lm.align_proj.weight.grad is not None
        assert torch.isfinite(lm.align_proj.weight.grad).all()
        for param in lm.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()

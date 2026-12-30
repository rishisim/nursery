"""Dedicated 16 kHz Raw Audio Sensory Encoder for Game ④ bidirectional cross-prediction.

Processes standardized 64-channel ``16 kHz`` log-mel spectrogram strips
``(B, 64, L_aud)`` (aligned ``real_audio``, non-wrapping ``time_shift``, or
matched-statistics ``placebo_noise``) into:
- ``h``: ``(B, T_aud, D_pred)`` continuous temporal audio tokens injected into
  ``WorldPredictor`` via ``extra_sensory_tokens`` for ``Audio -> Video`` prediction,
- ``z``: ``(B, T_aud, D_proj)`` projected acoustic latent targets predicted by
  ``Video -> Audio`` cross-prediction and regularized against collapse via ``SIGReg``.

Never enters ``CausalVideoEncoder`` or ``CausalLanguageEncoder``, guaranteeing
zero distribution shift when deleted at cue-unplugged test time.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from nursery.models.blocks import RMSNorm


@dataclass(frozen=True)
class AudioEncoderConfig:
    """Configuration for the dedicated 16 kHz log-mel audio sensory encoder."""

    in_channels: int = 64
    pred_dim: int = 384
    proj_dim: int = 384
    conv_hidden_dim: int = 192
    num_tokens: int = 8


class AudioEncoder(nn.Module):
    """Strided 1D-Conv stem + AdaptiveAvgPool1d + dual ``(h, z)`` projections."""

    def __init__(self, config: AudioEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or AudioEncoderConfig()
        c = self.config

        self.conv = nn.Sequential(
            nn.Conv1d(c.in_channels, c.conv_hidden_dim, kernel_size=7, stride=2, padding=3, bias=False),
            nn.SiLU(),
            nn.Conv1d(c.conv_hidden_dim, c.conv_hidden_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.SiLU(),
            nn.Conv1d(c.conv_hidden_dim, c.conv_hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(c.num_tokens)
        self.token_mlp = nn.Sequential(
            nn.Linear(c.conv_hidden_dim, c.pred_dim, bias=False),
            RMSNorm(c.pred_dim),
            nn.SiLU(),
            nn.Linear(c.pred_dim, c.pred_dim, bias=False),
            RMSNorm(c.pred_dim),
        )
        self.target_proj = nn.Sequential(
            nn.Linear(c.pred_dim, c.proj_dim, bias=False),
            RMSNorm(c.proj_dim),
            nn.SiLU(),
            nn.Linear(c.proj_dim, c.proj_dim, bias=False),
        )

    def encode(self, audio: Tensor) -> dict[str, Tensor]:
        """Encode ``(B, C_aud, L_aud)`` into ``{'h': (B, T_aud, D_pred), 'z': (B, T_aud, D_proj)}``."""
        if audio.ndim != 3 or audio.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected audio tensor (B, {self.config.in_channels}, L_aud), got {tuple(audio.shape)}"
            )
        feat = self.pool(self.conv(audio)).transpose(1, 2)  # (B, T_aud, conv_hidden_dim)
        h = self.token_mlp(feat)
        z = self.target_proj(h)
        return {"h": h, "z": z}

    def forward(self, audio: Tensor) -> Tensor:
        """Return ``(B, T_aud, D_pred)`` predictor conditioning tokens ``h``."""
        return self.encode(audio)["h"]

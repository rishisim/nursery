"""Continuous 1D-Conv + MLP Action Encoder for predictor-only self-action Δa.

Processes raw 200 Hz 9-channel IMU strips (or matched-shape 9-channel optical
flow / placebo noise / time-shifted IMU / video-only zero strips) into a fixed
number of continuous action tokens ``T_act`` inside the World Predictor.

Guarantees identical sequence length, parameter count, and active FLOPs/token
across all 5 control arms while preserving high-frequency turn trajectory, jerk,
and gravity rather than averaging them away.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from nursery.models.blocks import RMSNorm


@dataclass(frozen=True)
class ActionEncoderConfig:
    """Configuration for the predictor-only continuous 1D-Conv action encoder."""

    in_channels: int = 9
    pred_dim: int = 384
    conv_hidden_dim: int = 128
    num_tokens: int = 8


class ActionEncoder(nn.Module):
    """Strided 1D-Conv stem + AdaptiveAvgPool1d + MLP producing ``(B, T_act, D_pred)``."""

    def __init__(self, config: ActionEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or ActionEncoderConfig()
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
        self.mlp = nn.Sequential(
            nn.Linear(c.conv_hidden_dim, c.pred_dim, bias=False),
            RMSNorm(c.pred_dim),
            nn.SiLU(),
            nn.Linear(c.pred_dim, c.pred_dim, bias=False),
            RMSNorm(c.pred_dim),
        )
        # Learned null tokens substituted in Game ② (Visual Track) where Δa is hidden.
        self.null_tokens = nn.Parameter(torch.zeros(1, c.num_tokens, c.pred_dim))
        nn.init.trunc_normal_(self.null_tokens, std=0.02)

    def forward(self, action: Tensor) -> Tensor:
        """Encode ``(B, 9, L_a)`` continuous stream into ``(B, T_act, D_pred)``."""
        if action.ndim != 3 or action.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected action tensor (B, {self.config.in_channels}, L_a), got {tuple(action.shape)}"
            )
        feat = self.conv(action)
        feat = self.pool(feat).transpose(1, 2)  # (B, T_act, conv_hidden_dim)
        return self.mlp(feat)

    def get_null_tokens(self, batch_size: int) -> Tensor:
        """Return learned null action tokens ``(B, T_act, D_pred)`` for Game ②."""
        return self.null_tokens.expand(batch_size, -1, -1)

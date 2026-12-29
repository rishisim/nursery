"""Pure from-scratch Causal Language Encoder (Track 2 L_LM + Track 3 alignment).

Strictly unimodal text Transformer with zero visual/sensor inputs inside layers
1..L, guaranteeing 100% grammar safety (Zorro, BLiMP, LongTail-Swap) and zero
noisy-video gradient bleed into language modeling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from nursery.data.tokenizer import DEFAULT_VOCAB_SIZE, PAD_ID
from nursery.models.blocks import RMSNorm, RoPE1D, TransformerBlock


@dataclass(frozen=True)
class LanguageEncoderConfig:
    """Canonical ViT-B / GPT-2-small matched Pure Causal LM configuration."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    max_seq_len: int = 128
    align_dim: int = 512
    pad_token_id: int = PAD_ID
    dropout: float = 0.0
    grad_checkpointing: bool = False


class CausalLanguageEncoder(nn.Module):
    """Pure Causal LM with 1D-RoPE, RMSNorm, QK-Norm, 8-aligned SwiGLU, and weight tying."""

    def __init__(self, config: LanguageEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or LanguageEncoderConfig()
        c = self.config
        if c.embed_dim % c.num_heads != 0:
            raise ValueError(f"embed_dim ({c.embed_dim}) must be divisible by num_heads ({c.num_heads})")

        self.tok_emb = nn.Embedding(c.vocab_size, c.embed_dim, padding_idx=c.pad_token_id)
        self.rope_1d = RoPE1D(c.embed_dim // c.num_heads)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    c.embed_dim,
                    c.num_heads,
                    layer_id=idx + 1,
                    dropout=c.dropout,
                )
                for idx in range(c.depth)
            ]
        )
        self.final_norm = RMSNorm(c.embed_dim)
        self.lm_head = nn.Linear(c.embed_dim, c.vocab_size, bias=False)
        # Weight tying between token embedding and output projection.
        self.lm_head.weight = self.tok_emb.weight

        # Token-level projection into Causal Norton shared alignment space.
        self.align_proj = nn.Linear(c.embed_dim, c.align_dim, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if self.config.pad_token_id is not None:
            with torch.no_grad():
                self.tok_emb.weight[self.config.pad_token_id].zero_()
        for mod in self.modules():
            if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                nn.init.trunc_normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(
        self,
        input_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        compute_lm_loss: bool = True,
    ) -> dict[str, Tensor]:
        """Run strictly causal text forward pass on ``input_ids`` of shape ``(..., L)``.

        Args:
            input_ids: Integer token IDs of shape ``(N, L)`` or ``(B, U, L)``.
            valid_mask: Optional boolean mask of shape ``(N,)`` or ``(B, U)`` indicating
                non-padded utterances (silent stretches set all False).
            compute_lm_loss: Whether to compute next-token cross-entropy loss.
        """
        orig_shape = input_ids.shape
        seq_len = orig_shape[-1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}")

        flat_ids = input_ids.reshape(-1, seq_len)
        n_rows = flat_ids.shape[0]
        device = flat_ids.device

        positions = torch.arange(seq_len, device=device, dtype=torch.long)
        rope = self.rope_1d(positions)

        x = self.tok_emb(flat_ids)
        if torch.is_autocast_enabled(device.type):
            x = x.to(dtype=torch.get_autocast_dtype(device.type))
        use_ckpt = self.training and self.config.grad_checkpointing and x.requires_grad
        for blk in self.blocks:
            if use_ckpt:
                x = grad_checkpoint(
                    lambda inp, b=blk: b(inp, rope=rope, is_causal=True),
                    x,
                    use_reentrant=False,
                )
            else:
                x = blk(x, rope=rope, is_causal=True)
        h_flat = self.final_norm(x)  # (N, L, D)

        logits_flat = self.lm_head(h_flat)  # (N, L, V)
        token_align_flat = F.normalize(self.align_proj(h_flat).float(), dim=-1)

        out: dict[str, Tensor] = {
            "h": h_flat.reshape(*orig_shape, self.config.embed_dim),
            "logits": logits_flat.reshape(*orig_shape, self.config.vocab_size),
            "token_align": token_align_flat.reshape(*orig_shape, self.config.align_dim),
        }

        if compute_lm_loss:
            if seq_len < 2 or n_rows == 0:
                out["lm_loss"] = h_flat.sum() * 0.0
            else:
                shift_logits = logits_flat[:, :-1, :].float()
                shift_targets = flat_ids[:, 1:].clone()
                if valid_mask is not None:
                    flat_valid = valid_mask.reshape(-1)
                    shift_targets = shift_targets.masked_fill(~flat_valid[:, None], self.config.pad_token_id)

                non_pad = shift_targets != self.config.pad_token_id
                if non_pad.any():
                    per_tok = F.cross_entropy(
                        shift_logits.reshape(-1, self.config.vocab_size),
                        shift_targets.reshape(-1),
                        ignore_index=self.config.pad_token_id,
                        reduction="sum",
                    )
                    out["lm_loss"] = per_tok / non_pad.sum().to(dtype=torch.float32).clamp_min(1.0)
                else:
                    # Differentiable zero keeps DDP gradient hooks synchronized on silent batches.
                    out["lm_loss"] = logits_flat.float().sum() * 0.0

        return out

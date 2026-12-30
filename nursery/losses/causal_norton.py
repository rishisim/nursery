"""Causal Norton Partial Optimal Transport Loss (ICLR 2024 + strict causal mask).

Key invariants:
1. Hard ``fp32`` throughout.
2. Rectangular ``(M, U)`` stretch-level matching with length-debiased masked
   ``logsumexp`` fine-grained token picking (zero diagonal clip-level InfoNCE).
3. Hard causal mask forbidding any clip ending after utterance onset
   (``clip_end_sec > utt_onset_sec``) plus configurable ``max_lookback_sec = 15.0``
   to keep 100% of parent follow-in labeling while blocking reactive-gaze leaks.
4. Quantile dustbin threshold ``tau`` computed over causally valid ``s_best(u)``
   so Step-1 random vectors never cold-start collapse into 100% dustbin.
5. SuperGlue log-space Sinkhorn on ``(M + 1, U_v + 1)`` with safe
   ``mass.clamp_min(1e-6)`` NaN guard (gracefully handles silent stretches).
6. Built-in Pilot Check 3 word-frequency bucket dustbin rejection telemetry.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nursery.data.tokenizer import (
    BOS_ID,
    FREQ_BUCKET_FREQUENT,
    FREQ_BUCKET_MEDIUM,
    FREQ_BUCKET_RARE,
    PAD_ID,
)
from nursery.training.distributed import (
    all_gather_no_grad,
    all_gather_with_grad,
    get_rank,
)

_NEG_INF_SINKHORN = -1e4


def log_space_sinkhorn_dustbin(
    scores: Tensor,
    *,
    tau: Tensor,
    eps: float = 0.05,
    n_iters: int = 50,
) -> Tensor:
    """Solve rectangular ``(M, U)`` Partial OT with dustbin row/col via log-space Sinkhorn.

    Augments ``scores`` ``(M, U)`` into ``(M + 1, U + 1)`` with dustbin threshold ``tau``
    and balanced SuperGlue marginals:
    - Real clip rows: supply ``1``; dustbin row: supply ``U``.
    - Real utterance cols: demand ``1``; dustbin col: demand ``M``.
    """
    m_clips, u_utts = scores.shape
    device = scores.device
    tau_val = tau.reshape(1, 1)

    aug = torch.full((m_clips + 1, u_utts + 1), _NEG_INF_SINKHORN, device=device, dtype=torch.float32)
    aug[:m_clips, :u_utts] = scores
    aug[:m_clips, u_utts] = tau_val.squeeze()
    aug[m_clips, :u_utts] = tau_val.squeeze()
    aug[m_clips, u_utts] = tau_val.squeeze()

    log_alpha = aug / max(float(eps), 1e-4)

    log_mu = torch.zeros(m_clips + 1, device=device, dtype=torch.float32)
    log_mu[m_clips] = math.log(float(u_utts))
    log_nu = torch.zeros(u_utts + 1, device=device, dtype=torch.float32)
    log_nu[u_utts] = math.log(float(m_clips))

    log_u = torch.zeros_like(log_mu)
    log_v = torch.zeros_like(log_nu)
    for _ in range(n_iters):
        log_u = log_mu - torch.logsumexp(log_alpha + log_v[None, :], dim=1)
        log_v = log_nu - torch.logsumexp(log_alpha + log_u[:, None], dim=0)

    log_plan = log_alpha + log_u[:, None] + log_v[None, :]
    return torch.exp(log_plan.clamp(max=20.0))


class CausalNortonLoss(nn.Module):
    """Selective Causal Partial OT alignment over 60-second stretches."""

    def __init__(
        self,
        *,
        align_fraction: float = 0.15,
        max_lookback_sec: float | None = 15.0,
        lse_temp: float = 0.1,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 50,
        use_dustbin: bool = True,
        init_logit_scale: float = 14.0,
        max_logit_scale: float = 50.0,
        pad_token_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        if not (0.0 < align_fraction < 1.0):
            raise ValueError(f"align_fraction must be in (0, 1), got {align_fraction}")
        self.align_fraction = float(align_fraction)
        self.max_lookback_sec = float(max_lookback_sec) if max_lookback_sec is not None else None
        self.lse_temp = float(lse_temp)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.use_dustbin = bool(use_dustbin)
        self.max_logit_scale = float(max_logit_scale)
        self.pad_token_id = int(pad_token_id)

        self.log_scale = nn.Parameter(torch.tensor(math.log(init_logit_scale), dtype=torch.float32))

    def compute_fine_grained_similarity(
        self,
        v_clip: Tensor,
        u_tok: Tensor,
        tok_mask: Tensor,
    ) -> Tensor:
        """Compute length-debiased masked ``logsumexp`` similarity ``(B, M, U)`` in fp32.

        Args:
            v_clip: ``(B, M, D)`` L2-normalized clip embeddings.
            u_tok: ``(B, U, L, D)`` L2-normalized token embeddings.
            tok_mask: ``(B, U, L)`` bool mask (True for non-padding tokens).
        """
        v = F.normalize(v_clip.float(), dim=-1)
        u = F.normalize(u_tok.float(), dim=-1)
        # (B, M, U, L)
        sim_tok = torch.einsum("bmd,buld->bmul", v, u)
        scaled = sim_tok / max(self.lse_temp, 1e-4)

        mask_exp = tok_mask[:, None, :, :]  # (B, 1, U, L)
        has_tok = tok_mask.any(dim=-1)  # (B, U)
        # Prevent -inf all-masked rows from generating NaN during logsumexp.
        safe_mask = mask_exp | (~has_tok[:, None, :, None])
        scaled_masked = scaled.masked_fill(~safe_mask, -1e4)

        tok_counts = tok_mask.sum(dim=-1).clamp_min(1).to(dtype=torch.float32)  # (B, U)
        lse = torch.logsumexp(scaled_masked, dim=-1) - torch.log(tok_counts[:, None, :])
        sim = self.lse_temp * lse
        return sim.masked_fill(~has_tok[:, None, :], 0.0)

    def build_causal_pair_mask(
        self,
        clip_end_sec: Tensor,
        utt_onset_sec: Tensor,
        utt_valid: Tensor,
    ) -> Tensor:
        """Return ``(B, M, U)`` bool mask True iff clip precedes utterance within lookback."""
        # Hard causal rule: clip_end <= utt_onset (strictly blocks post-word reactive gaze).
        lag = utt_onset_sec[:, None, :] - clip_end_sec[:, :, None]
        causal = lag >= 0.0
        if self.max_lookback_sec is not None:
            causal = causal & (lag <= self.max_lookback_sec)
        return causal & utt_valid[:, None, :]

    def forward(
        self,
        *,
        clip_embed: Tensor,
        token_align: Tensor,
        utt_tokens: Tensor,
        clip_end_sec: Tensor,
        utt_onset_sec: Tensor,
        utt_valid: Tensor,
        utt_freq_bucket: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute Causal Norton loss and Pilot Check 3 word-frequency bucket telemetry.

        Args:
            clip_embed: ``(B, M, D)`` clip embeddings.
            token_align: ``(B, U, L, D)`` utterance token embeddings.
            utt_tokens: ``(B, U, L)`` token IDs (used to derive non-pad mask).
            clip_end_sec: ``(B, M)`` clip end timestamps (sec, relative to stretch).
            utt_onset_sec: ``(B, U)`` utterance onset timestamps (sec, relative to stretch).
            utt_valid: ``(B, U)`` bool validity mask (False for padding / silent stretches).
            utt_freq_bucket: optional ``(B, U)`` int64 frequency buckets (0=freq, 1=med, 2=rare).
        """
        device = clip_embed.device
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            v_clip = F.normalize(clip_embed.float(), dim=-1)
            u_tok = F.normalize(token_align.float(), dim=-1)
            raw_tok_mask = (utt_tokens != self.pad_token_id) & utt_valid.bool()[:, :, None]
            # Exclude constant position-0 <bos> token whenever real content/EOS tokens exist.
            non_bos_mask = raw_tok_mask & (utt_tokens != BOS_ID)
            tok_mask = torch.where(non_bos_mask.any(dim=-1, keepdim=True), non_bos_mask, raw_tok_mask)
            effective_valid = utt_valid.bool() & tok_mask.any(dim=-1)

            bsz, m_clips, dim = v_clip.shape

            sim_within = self.compute_fine_grained_similarity(v_clip, u_tok, tok_mask)  # (B, M, U)
            causal_mask = self.build_causal_pair_mask(
                clip_end_sec.float(), utt_onset_sec.float(), effective_valid
            )  # (B, M, U)
            u_has_valid = causal_mask.any(dim=1)  # (B, U)

            # Gather fixed-shape (B, U) stats and global clip pool BEFORE any early return
            # so all DDP ranks participate identically in forward & backward collectives.
            sim_for_best = sim_within.masked_fill(~causal_mask, -1e4)
            s_best = sim_for_best.max(dim=1).values  # (B, U)
            global_s_best = all_gather_no_grad(s_best.detach())
            global_u_valid = all_gather_no_grad(u_has_valid.to(dtype=torch.int64)).bool()

            clips_flat = v_clip.reshape(bsz * m_clips, dim)  # (B*M, D)
            clips_global = all_gather_with_grad(clips_flat)  # (W*B*M, D)
            u_tok_global = all_gather_with_grad(u_tok)  # (W*B, U, L, D)
            tok_mask_global = all_gather_no_grad(tok_mask.to(dtype=torch.uint8)).bool()  # (W*B, U, L)
            total_clips_global = clips_global.shape[0]
            rank_clip_offset = get_rank() * bsz * m_clips

            # Handle completely silent / zero-valid-utterance global batches cleanly without NaNs.
            if not global_u_valid.any():
                zero = (clips_global.sum() + u_tok_global.sum() + self.log_scale) * 0.0
                return {
                    "loss": zero,
                    "tau": torch.tensor(0.0, device=device),
                    "mean_align_mass": torch.tensor(0.0, device=device),
                    "n_valid_utts": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_frequent": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_medium": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_rare": torch.tensor(0, device=device, dtype=torch.long),
                    "dustbin_reject_rate_overall": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_frequent": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_medium": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_rare": torch.tensor(float("nan"), device=device),
                }

            # Compute quantile dustbin threshold tau over causally valid s_best(u) when enabled.
            if self.use_dustbin:
                valid_s_best_global = global_s_best[global_u_valid]
                q = max(0.0, min(1.0, 1.0 - self.align_fraction))
                tau = torch.quantile(valid_s_best_global.float(), q).detach()
            else:
                tau = torch.tensor(0.0, device=device)

            if not u_has_valid.any():
                zero = (clips_global.sum() + u_tok_global.sum() + self.log_scale) * 0.0
                return {
                    "loss": zero,
                    "tau": tau,
                    "mean_align_mass": torch.tensor(0.0, device=device),
                    "n_valid_utts": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_frequent": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_medium": torch.tensor(0, device=device, dtype=torch.long),
                    "n_valid_utts_rare": torch.tensor(0, device=device, dtype=torch.long),
                    "dustbin_reject_rate_overall": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_frequent": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_medium": torch.tensor(float("nan"), device=device),
                    "dustbin_reject_rate_rare": torch.tensor(float("nan"), device=device),
                }

            # Compute cross-stretch (and cross-GPU) clip-to-utterance similarity for negative contrast.
            scale = self.log_scale.exp().clamp(min=1.0, max=self.max_logit_scale)

            # Compact global valid utterance pool for memory-safe cross-stretch loss_v2u.
            w_bsz, u_max, seq_len, _ = u_tok_global.shape
            valid_global_flat = global_u_valid.reshape(-1)  # (W*B*U,)
            u_valid_global = u_tok_global.reshape(w_bsz * u_max, seq_len, dim)[valid_global_flat]  # (N_u_global, L, D)
            mask_valid_global = tok_mask_global.reshape(w_bsz * u_max, seq_len)[valid_global_flat]  # (N_u_global, L)
            n_u_global = int(u_valid_global.shape[0])
            flat_to_compact = torch.cumsum(valid_global_flat.to(dtype=torch.long), dim=0) - 1
            rank_utt_offset = get_rank() * bsz * u_max
            has_tok_u = mask_valid_global.any(dim=-1)  # (N_u_global,)
            safe_mask_u = mask_valid_global.unsqueeze(0) | (~has_tok_u[None, :, None])
            tok_counts_u = mask_valid_global.sum(dim=-1).clamp_min(1).to(dtype=torch.float32)
            log_tok_counts_u = torch.log(tok_counts_u)[None, :]

            stretch_losses: list[Tensor] = []
            dustbin_probs_all: list[Tensor] = []
            buckets_all: list[Tensor] = []
            total_align_mass = torch.tensor(0.0, device=device, dtype=torch.float32)
            total_valid_utts = 0

            for b in range(bsz):
                valid_u_idx = torch.nonzero(u_has_valid[b], as_tuple=False).squeeze(-1)
                if valid_u_idx.numel() == 0:
                    continue
                u_v = int(valid_u_idx.numel())
                total_valid_utts += u_v

                scores_b = sim_within[b][:, valid_u_idx]  # (M, U_v)
                cmask_b = causal_mask[b][:, valid_u_idx]  # (M, U_v)

                if self.use_dustbin:
                    scores_ot = scores_b.masked_fill(~cmask_b, _NEG_INF_SINKHORN)
                    plan_aug = log_space_sinkhorn_dustbin(
                        scores_ot.detach(),
                        tau=tau,
                        eps=self.sinkhorn_eps,
                        n_iters=self.sinkhorn_iters,
                    )
                    plan_real = plan_aug[:m_clips, :u_v] * cmask_b.to(dtype=torch.float32)
                    dustbin_u = plan_aug[m_clips, :u_v]  # (U_v,) in [0, 1]
                else:
                    # Uniform causal InfoNCE ablation: 100% alignment mass per valid utterance,
                    # split equally across its causally valid preceding clips (zero dustbin).
                    cmask_f = cmask_b.to(dtype=torch.float32)
                    plan_real = cmask_f / cmask_f.sum(dim=0, keepdim=True).clamp_min(1.0)
                    dustbin_u = torch.zeros(u_v, device=device, dtype=torch.float32)

                dustbin_probs_all.append(dustbin_u.detach())
                if utt_freq_bucket is not None:
                    buckets_all.append(utt_freq_bucket[b, valid_u_idx].detach())

                mass = plan_real.sum().clamp_min(1e-6)
                total_align_mass = total_align_mass + plan_real.sum().detach()

                # Contrast each valid utterance against all global other-stretch clips + causally
                # valid same-stretch clips (plus dustbin score tau when use_dustbin=True).
                u_tok_b = u_tok[b, valid_u_idx]  # (U_v, L, D)
                tok_mask_b = tok_mask[b, valid_u_idx]  # (U_v, L)
                sim_all_clips = self.compute_fine_grained_similarity(
                    clips_global.unsqueeze(0),
                    u_tok_b.unsqueeze(0),
                    tok_mask_b.unsqueeze(0),
                ).squeeze(0)  # (W*B*M, U_v)

                # Mask out causally invalid same-stretch clips (including ALL future clips!).
                same_slice_start = rank_clip_offset + b * m_clips
                same_slice_end = same_slice_start + m_clips
                neg_mask = torch.ones((total_clips_global, u_v), device=device, dtype=torch.bool)
                neg_mask[same_slice_start:same_slice_end] = cmask_b

                logits_clips = (sim_all_clips * scale).masked_fill(~neg_mask, -1e4)
                if self.use_dustbin:
                    dustbin_col = (tau * scale).reshape(1, 1).expand(1, u_v)
                    logits_u2v = torch.cat([logits_clips, dustbin_col], dim=0)  # (W*B*M + 1, U_v)
                else:
                    logits_u2v = logits_clips  # (W*B*M, U_v)
                log_probs_all = F.log_softmax(logits_u2v, dim=0)
                log_probs_same = log_probs_all[same_slice_start:same_slice_end]  # (M, U_v)

                loss_u2v = -(plan_real.detach() * log_probs_same).sum() / mass

                # Global cross-stretch clip->utterance over all valid utterances (memory-safe matmul).
                # Only causally invalid same-stretch utterances (including future) are masked out.
                sim_tok_u = (v_clip[b] @ u_valid_global.reshape(-1, dim).T).reshape(m_clips, n_u_global, seq_len)
                scaled_u = sim_tok_u / max(self.lse_temp, 1e-4)
                scaled_u_masked = scaled_u.masked_fill(~safe_mask_u, -1e4)
                lse_u = torch.logsumexp(scaled_u_masked, dim=-1) - log_tok_counts_u
                sim_all_utts = (self.lse_temp * lse_u).masked_fill(~has_tok_u[None, :], 0.0)  # (M, N_u_global)

                same_u_cols = flat_to_compact[rank_utt_offset + b * u_max + valid_u_idx]
                neg_u_mask = torch.ones((m_clips, n_u_global), device=device, dtype=torch.bool)
                neg_u_mask[:, same_u_cols] = cmask_b

                logits_utts_all = (sim_all_utts * scale).masked_fill(~neg_u_mask, -1e4)
                if self.use_dustbin:
                    dustbin_row = (tau * scale).reshape(1, 1).expand(m_clips, 1)
                    log_probs_u = F.log_softmax(
                        torch.cat([logits_utts_all, dustbin_row], dim=1), dim=1
                    )[:, same_u_cols]
                else:
                    log_probs_u = F.log_softmax(logits_utts_all, dim=1)[:, same_u_cols]
                loss_v2u = -(plan_real.detach() * log_probs_u).sum() / mass

                stretch_losses.append(0.5 * (loss_u2v + loss_v2u))

            loss = (
                torch.stack(stretch_losses).mean()
                if stretch_losses
                else (clips_global.sum() + u_tok_global.sum() + self.log_scale) * 0.0
            )

            # Pilot Check 3: Dustbin rejection rates split by word-frequency bucket.
            dustbin_cat = torch.cat(dustbin_probs_all, dim=0)
            reject_overall = dustbin_cat.mean()
            b_cat = torch.cat(buckets_all, dim=0) if buckets_all else None

            def _bucket_stats(bucket_id: int) -> tuple[Tensor, Tensor]:
                if b_cat is None:
                    return (
                        torch.tensor(float("nan"), device=device),
                        torch.tensor(0, device=device, dtype=torch.long),
                    )
                sel = b_cat == bucket_id
                cnt = sel.sum().to(dtype=torch.long)
                if int(cnt.item()) == 0:
                    return torch.tensor(float("nan"), device=device), cnt
                return dustbin_cat[sel].mean(), cnt

            rate_freq, cnt_freq = _bucket_stats(FREQ_BUCKET_FREQUENT)
            rate_med, cnt_med = _bucket_stats(FREQ_BUCKET_MEDIUM)
            rate_rare, cnt_rare = _bucket_stats(FREQ_BUCKET_RARE)

            return {
                "loss": loss,
                "tau": tau,
                "mean_align_mass": total_align_mass / float(max(total_valid_utts, 1)),
                "n_valid_utts": torch.tensor(total_valid_utts, device=device, dtype=torch.long),
                "n_valid_utts_frequent": cnt_freq,
                "n_valid_utts_medium": cnt_med,
                "n_valid_utts_rare": cnt_rare,
                "dustbin_reject_rate_overall": reject_overall,
                "dustbin_reject_rate_frequent": rate_freq,
                "dustbin_reject_rate_medium": rate_med,
                "dustbin_reject_rate_rare": rate_rare,
            }

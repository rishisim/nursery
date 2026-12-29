"""Unit tests for CausalNortonLoss (hard causal mask, silent batches, dustbin, Pilot Check 3)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nursery.data.tokenizer import (
    FREQ_BUCKET_FREQUENT,
    FREQ_BUCKET_MEDIUM,
    FREQ_BUCKET_RARE,
)
from nursery.losses.causal_norton import CausalNortonLoss, log_space_sinkhorn_dustbin


def test_causal_norton_hard_causal_mask_zero_future_leakage():
    torch.manual_seed(0)
    loss_fn = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0)

    # 1 stretch, M=4 clips ending at [5, 15, 25, 35] s.
    # 2 utterances starting at [18.0, 20.0] s -> ONLY clips 0 (lag 13/15s) and 1 (lag 3/5s) are valid.
    # Clips 2 and 3 (end 25s, 35s > onset 18/20s) are STRICTLY FUTURE and must have ZERO effect!
    clip_a = torch.randn(1, 4, 16, requires_grad=True)
    tok_a = torch.randn(1, 2, 5, 16, requires_grad=True)
    utt_tokens = torch.tensor([[[1, 4, 5, 2, 0], [1, 6, 7, 8, 2]]], dtype=torch.long)
    clip_end = torch.tensor([[5.0, 15.0, 25.0, 35.0]])
    utt_onset = torch.tensor([[18.0, 20.0]])
    utt_valid = torch.tensor([[True, True]])

    out_a = loss_fn(
        clip_embed=clip_a,
        token_align=tok_a,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    out_a["loss"].backward()
    # Future clips 2 & 3 MUST receive ZERO gradient!
    assert torch.allclose(clip_a.grad[:, 2:], torch.zeros_like(clip_a.grad[:, 2:]), atol=1e-6)

    # Replacing future clips 2 & 3 with totally different vectors must yield IDENTICAL loss!
    clip_b = clip_a.detach().clone()
    clip_b[:, 2:] = torch.randn_like(clip_b[:, 2:]) * 50.0
    out_b = loss_fn(
        clip_embed=clip_b,
        token_align=tok_a.detach(),
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    assert torch.allclose(out_a["loss"].detach(), out_b["loss"].detach(), atol=1e-5)


def test_causal_norton_max_lookback_and_silent_stretch_nan_safety():
    loss_fn = CausalNortonLoss(align_fraction=0.2, max_lookback_sec=10.0)
    clip = torch.randn(2, 4, 16, requires_grad=True)
    tok = torch.randn(2, 3, 4, 16, requires_grad=True)
    utt_tokens = torch.ones(2, 3, 4, dtype=torch.long)
    clip_end = torch.tensor([[5.0, 10.0, 20.0, 30.0], [5.0, 10.0, 20.0, 30.0]])

    # Case 1: completely silent batch (utt_valid all False) -> differentiable exact 0.0, zero NaNs.
    out_silent = loss_fn(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=torch.tensor([[12.0, 22.0, 32.0], [12.0, 22.0, 32.0]]),
        utt_valid=torch.zeros(2, 3, dtype=torch.bool),
    )
    assert out_silent["loss"].item() == 0.0
    assert int(out_silent["n_valid_utts"].item()) == 0
    out_silent["loss"].backward()
    assert torch.isfinite(clip.grad).all()

    # Case 2: utterances exist, but all occur BEFORE clip_end[0] (or beyond max_lookback=10 s).
    out_no_causal = loss_fn(
        clip_embed=clip.detach().requires_grad_(True),
        token_align=tok.detach().requires_grad_(True),
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=torch.tensor([[2.0, 3.0, 50.0], [1.0, 4.0, 60.0]]),
        utt_valid=torch.ones(2, 3, dtype=torch.bool),
    )
    assert out_no_causal["loss"].item() == 0.0
    assert int(out_no_causal["n_valid_utts"].item()) == 0


def test_causal_norton_dustbin_rejection_rate_pilot3_buckets_and_bf16():
    torch.manual_seed(2)
    loss_fn = CausalNortonLoss(align_fraction=0.15, max_lookback_sec=15.0)
    bsz, m_clips, u_max, seq_len, dim = 4, 8, 12, 8, 32

    clip = torch.randn(bsz, m_clips, dim, dtype=torch.bfloat16, requires_grad=True)
    tok = torch.randn(bsz, u_max, seq_len, dim, dtype=torch.bfloat16, requires_grad=True)
    utt_tokens = torch.randint(1, 50, (bsz, u_max, seq_len))
    utt_tokens[:, :, -2:] = 0  # padding
    clip_end = torch.linspace(3.0, 55.0, m_clips).unsqueeze(0).expand(bsz, -1)
    utt_onset = torch.linspace(6.0, 59.0, u_max).unsqueeze(0).expand(bsz, -1)
    utt_valid = torch.ones(bsz, u_max, dtype=torch.bool)
    # Make stretch 3 completely silent to test mixed silent + active batch.
    utt_valid[3] = False
    buckets = torch.tensor([FREQ_BUCKET_FREQUENT, FREQ_BUCKET_MEDIUM, FREQ_BUCKET_RARE] * 4).unsqueeze(0).expand(bsz, -1)

    out = loss_fn(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
        utt_freq_bucket=buckets,
    )
    assert out["loss"].dtype == torch.float32
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0
    # Quantile dustbin at align_fraction=0.15 should reject majority (roughly 65-95%), not 0% or 100%.
    rej = out["dustbin_reject_rate_overall"].item()
    assert 0.55 <= rej <= 0.98
    for key in ("dustbin_reject_rate_frequent", "dustbin_reject_rate_medium", "dustbin_reject_rate_rare"):
        val = out[key].item()
        assert 0.0 <= val <= 1.0

    out["loss"].backward()
    assert clip.grad is not None and torch.isfinite(clip.grad).all()
    assert tok.grad is not None and torch.isfinite(tok.grad).all()


def test_log_space_sinkhorn_dustbin_rectangular_marginals():
    scores = torch.tensor([[0.9, -0.5, 0.1], [-0.2, 0.85, -0.3]], dtype=torch.float32)
    plan = log_space_sinkhorn_dustbin(scores, tau=torch.tensor(0.4), eps=0.05, n_iters=60)
    assert plan.shape == (3, 4)
    # Row sums ~ [1, 1, 3], col sums ~ [1, 1, 1, 2].
    assert torch.allclose(plan.sum(dim=1), torch.tensor([1.0, 1.0, 3.0]), atol=1e-2)
    assert torch.allclose(plan.sum(dim=0), torch.tensor([1.0, 1.0, 1.0, 2.0]), atol=1e-2)
    # High-score (0,0) and (1,1) match strongly; low-score col 2 goes to dustbin row 2!
    assert plan[0, 0] > 0.8
    assert plan[1, 1] > 0.8
    assert plan[2, 2] > 0.8


def test_causal_norton_excludes_bos_and_guards_all_pad_utterances():
    torch.manual_seed(5)
    loss_fn = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0)
    clip = torch.randn(1, 3, 16)
    tok_a = torch.randn(1, 2, 5, 16)
    tok_b = tok_a.clone()
    # Perturb position 0 (BOS_ID=1) massively; similarity & loss must be identical!
    tok_b[:, :, 0, :] = tok_b[:, :, 0, :] + 100.0
    utt_tokens = torch.tensor([[[1, 10, 11, 2, 0], [1, 20, 21, 2, 0]]], dtype=torch.long)
    clip_end = torch.tensor([[5.0, 15.0, 25.0]])
    utt_onset = torch.tensor([[10.0, 20.0]])
    utt_valid = torch.tensor([[True, True]])

    out_a = loss_fn(
        clip_embed=clip,
        token_align=tok_a,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    out_b = loss_fn(
        clip_embed=clip,
        token_align=tok_b,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    assert torch.allclose(out_a["loss"], out_b["loss"], atol=1e-6)

    # All-PAD utterances with utt_valid=True must be safely ignored with zero loss & zero NaNs.
    all_pad = torch.zeros_like(utt_tokens)
    out_pad = loss_fn(
        clip_embed=clip.clone().requires_grad_(True),
        token_align=tok_a.clone().requires_grad_(True),
        utt_tokens=all_pad,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    assert int(out_pad["n_valid_utts"].item()) == 0
    assert out_pad["loss"].item() == 0.0
    out_pad["loss"].backward()


def test_causal_norton_use_dustbin_ablation_toggle_uniform_infonce():
    torch.manual_seed(9)
    bsz, m_clips, u_max, seq_len, dim = 3, 6, 8, 6, 24
    clip_base = torch.randn(bsz, m_clips, dim, dtype=torch.bfloat16)
    tok_base = torch.randn(bsz, u_max, seq_len, dim, dtype=torch.bfloat16)
    utt_tokens = torch.randint(3, 40, (bsz, u_max, seq_len))
    utt_tokens[:, :, 0] = 1
    utt_tokens[:, :, -1] = 0
    clip_end = torch.linspace(4.0, 44.0, m_clips).unsqueeze(0).expand(bsz, -1)
    utt_onset = torch.linspace(6.0, 48.0, u_max).unsqueeze(0).expand(bsz, -1)
    utt_valid = torch.ones(bsz, u_max, dtype=torch.bool)
    utt_valid[2] = False  # Silent stretch in mixed batch.
    buckets = (
        torch.tensor([FREQ_BUCKET_FREQUENT, FREQ_BUCKET_MEDIUM, FREQ_BUCKET_RARE, 0, 1, 2, 0, 1])
        .unsqueeze(0)
        .expand(bsz, -1)
    )

    for use_dustbin in (True, False):
        loss_fn = CausalNortonLoss(align_fraction=0.2, max_lookback_sec=15.0, use_dustbin=use_dustbin)
        c = clip_base.clone().detach().requires_grad_(True)
        t = tok_base.clone().detach().requires_grad_(True)
        out = loss_fn(
            clip_embed=c,
            token_align=t,
            utt_tokens=utt_tokens,
            clip_end_sec=clip_end,
            utt_onset_sec=utt_onset,
            utt_valid=utt_valid,
            utt_freq_bucket=buckets,
        )
        assert out["loss"].dtype == torch.float32
        assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0
        out["loss"].backward()
        assert c.grad is not None and torch.isfinite(c.grad).all() and c.grad.abs().sum() > 0.0
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0.0
        assert loss_fn.log_scale.grad is not None and torch.isfinite(loss_fn.log_scale.grad).all()

        if use_dustbin:
            assert out["dustbin_reject_rate_overall"].item() > 0.4
            assert out["mean_align_mass"].item() < 0.7
        else:
            assert out["dustbin_reject_rate_overall"].item() == pytest.approx(0.0)
            assert out["mean_align_mass"].item() == pytest.approx(1.0)
            assert out["tau"].item() == pytest.approx(0.0)

        # Completely silent batch must return exact 0.0 with zero NaNs and finite grads.
        c_sil = clip_base.clone().detach().requires_grad_(True)
        t_sil = tok_base.clone().detach().requires_grad_(True)
        out_sil = loss_fn(
            clip_embed=c_sil,
            token_align=t_sil,
            utt_tokens=utt_tokens,
            clip_end_sec=clip_end,
            utt_onset_sec=utt_onset,
            utt_valid=torch.zeros_like(utt_valid),
        )
        assert out_sil["loss"].item() == 0.0
        assert int(out_sil["n_valid_utts"].item()) == 0
        out_sil["loss"].backward()
        assert torch.isfinite(c_sil.grad).all() and torch.isfinite(t_sil.grad).all()

    # Verify strict causal mask (zero future leakage) holds under use_dustbin=False too.
    loss_nodust = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)
    clip_c = torch.randn(1, 4, 16, requires_grad=True)
    tok_c = torch.randn(1, 2, 5, 16, requires_grad=True)
    ut_c = torch.tensor([[[1, 4, 5, 2, 0], [1, 6, 7, 8, 2]]], dtype=torch.long)
    ce_c = torch.tensor([[5.0, 15.0, 25.0, 35.0]])
    uo_c = torch.tensor([[18.0, 20.0]])
    uv_c = torch.tensor([[True, True]])
    out_c = loss_nodust(
        clip_embed=clip_c, token_align=tok_c, utt_tokens=ut_c, clip_end_sec=ce_c, utt_onset_sec=uo_c, utt_valid=uv_c
    )
    out_c["loss"].backward()
    assert torch.allclose(clip_c.grad[:, 2:], torch.zeros_like(clip_c.grad[:, 2:]), atol=1e-6)

    clip_c2 = clip_c.detach().clone()
    clip_c2[:, 2:] = torch.randn_like(clip_c2[:, 2:]) * 50.0
    out_c2 = loss_nodust(
        clip_embed=clip_c2,
        token_align=tok_c.detach(),
        utt_tokens=ut_c,
        clip_end_sec=ce_c,
        utt_onset_sec=uo_c,
        utt_valid=uv_c,
    )
    assert torch.allclose(out_c["loss"].detach(), out_c2["loss"].detach(), atol=1e-5)

    # Single valid utterance stretch edge case with use_dustbin=False.
    clip_1u = torch.randn(2, 4, 16, requires_grad=True)
    tok_1u = torch.randn(2, 1, 4, 16, requires_grad=True)
    out_1u = loss_nodust(
        clip_embed=clip_1u,
        token_align=tok_1u,
        utt_tokens=torch.tensor([[[1, 4, 2, 0]], [[1, 5, 2, 0]]], dtype=torch.long),
        clip_end_sec=torch.tensor([[5.0, 15.0, 25.0, 35.0]] * 2),
        utt_onset_sec=torch.tensor([[18.0], [18.0]]),
        utt_valid=torch.tensor([[True], [True]]),
    )
    assert torch.isfinite(out_1u["loss"]) and out_1u["loss"].item() > 0.0
    out_1u["loss"].backward()
    assert torch.isfinite(clip_1u.grad).all() and torch.isfinite(tok_1u.grad).all()


def test_causal_norton_cross_stretch_v2u_single_utterance_no_dustbin():
    torch.manual_seed(11)
    loss_fn = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)

    # Identical clip embeddings across stretches (M=1, B=2, U=1) make loss_u2v log_softmax
    # constant (-log 2) wrt tok, isolating non-zero gradients from cross-stretch loss_v2u!
    clip_shared = torch.randn(1, 1, 16)
    clip = clip_shared.expand(2, 1, 16).clone().detach().requires_grad_(True)
    tok = torch.randn(2, 1, 4, 16, requires_grad=True)
    utt_tokens = torch.tensor([[[1, 4, 5, 2]], [[1, 6, 7, 2]]], dtype=torch.long)
    clip_end = torch.tensor([[5.0], [5.0]])
    utt_onset = torch.tensor([[10.0], [10.0]])
    utt_valid = torch.tensor([[True], [True]])

    out = loss_fn(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0
    out["loss"].backward()
    assert tok.grad is not None and torch.isfinite(tok.grad).all()
    assert tok.grad.abs().sum().item() > 0.0
    assert clip.grad is not None and torch.isfinite(clip.grad).all()
    assert clip.grad.abs().sum().item() > 0.0

    # With global negatives active (B=2, M=4, U=1), future within-stretch clips remain masked.
    clip_m = torch.randn(2, 4, 16, requires_grad=True)
    tok_m = torch.randn(2, 1, 4, 16, requires_grad=True)
    clip_end_m = torch.tensor([[5.0, 15.0, 25.0, 35.0]] * 2)
    utt_onset_m = torch.tensor([[18.0], [18.0]])
    out_one_active = loss_fn(
        clip_embed=clip_m,
        token_align=tok_m,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end_m,
        utt_onset_sec=utt_onset_m,
        utt_valid=torch.tensor([[True], [False]]),
    )
    out_one_active["loss"].backward()
    assert torch.allclose(clip_m.grad[0, 2:], torch.zeros_like(clip_m.grad[0, 2:]), atol=1e-6)


def test_causal_norton_scale_lower_clamp():
    torch.manual_seed(13)
    clip = torch.randn(2, 3, 16)
    tok = torch.randn(2, 2, 4, 16)
    utt_tokens = torch.tensor(
        [[[1, 4, 5, 2], [1, 6, 7, 2]], [[1, 8, 9, 2], [1, 10, 11, 2]]],
        dtype=torch.long,
    )
    clip_end = torch.tensor([[5.0, 15.0, 25.0]] * 2)
    utt_onset = torch.tensor([[10.0, 20.0]] * 2)
    utt_valid = torch.ones(2, 2, dtype=torch.bool)

    loss_below = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)
    loss_at_one = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)
    loss_above = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)
    with torch.no_grad():
        loss_below.log_scale.fill_(-5.0)
        loss_at_one.log_scale.fill_(0.0)
        loss_above.log_scale.fill_(1.0)

    out_below = loss_below(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    out_at_one = loss_at_one(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    out_above = loss_above(
        clip_embed=clip,
        token_align=tok,
        utt_tokens=utt_tokens,
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset,
        utt_valid=utt_valid,
    )
    assert torch.allclose(out_below["loss"], out_at_one["loss"], atol=1e-6)
    assert not torch.allclose(out_below["loss"], out_above["loss"], atol=1e-4)

    out_below["loss"].backward()
    out_above["loss"].backward()
    assert loss_below.log_scale.grad is not None and loss_below.log_scale.grad.item() == 0.0
    assert loss_above.log_scale.grad is not None and loss_above.log_scale.grad.abs().item() > 0.0

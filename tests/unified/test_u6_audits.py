"""Focused unit tests for Step U6 audit fixes and gaze-mechanism ablations."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nursery.unified.baselines import BabyLLaVANursery, CLIPGlobal
from nursery.unified.evaluate import NoisyGaze
from nursery.unified.model import UnifiedEmbodiedLearner
from scripts.u6_devbench_transfer import (
    build_konkle_w2i_trials,
    score_images_against_words,
    score_konkle_both_directions,
    score_words_against_images,
)
from scripts.u6_wordbank_aoa import (
    CLIP_COUNTS,
    SEEDS,
    fisher_mde_r,
    fit_ols,
    normalized_auc,
    partial_spearman,
    summarize_censoring,
)


def _toy_items():
    cats = ["apple", "ball", "cup", "dog", "hat", "shoe"]
    items = [(Path(f"{c}_{i}.jpg"), c) for c in cats for i in range(2)]
    return items, cats


def test_konkle_w2i_trials_deterministic_and_distinct_distractors():
    items, cats = _toy_items()
    t1 = build_konkle_w2i_trials(items, cats, seed=1)
    t2 = build_konkle_w2i_trials(items, cats, seed=1)
    assert t1 == t2
    assert len(t1) == len(items)
    for target_idx, (word, img_idxs) in enumerate(t1):
        assert word == items[target_idx][1]
        assert img_idxs[0] == target_idx
        assert len(img_idxs) == 4
        distractor_cats = {items[j][1] for j in img_idxs[1:]}
        assert len(distractor_cats) == 3
        assert word not in distractor_cats


def test_konkle_w2i_and_i2w_scoring_consistent_and_tie_safe():
    torch.manual_seed(0)
    items, cats = _toy_items()
    vocab = {c: i + 1 for i, c in enumerate(cats)}
    embs = torch.randn(len(items), 17, 768)
    i2w_choices = [[cat, *[c for c in cats if c != cat][:3]] for _, cat in items]
    w2i_trials = build_konkle_w2i_trials(items, cats, seed=1)

    for cond, model in [
        ("V+G", UnifiedEmbodiedLearner(len(vocab), grid=4, condition="V+G")),
        ("CLIP-Global", CLIPGlobal(len(vocab))),
        ("BabyLLaVA-Nursery", BabyLLaVANursery(len(vocab))),
    ]:
        model.eval()
        i2w_s = score_images_against_words(model, cond, embs, i2w_choices, vocab, "cpu")
        w2i_s = score_words_against_images(model, cond, embs, w2i_trials, vocab, "cpu")
        assert i2w_s.shape == (len(items), 4)
        assert w2i_s.shape == (len(items), 4)
        assert torch.isfinite(i2w_s).all() and torch.isfinite(w2i_s).all()
        # Diagonal target pair (img i, word cat_i) must match exactly across both directions.
        assert torch.allclose(i2w_s[:, 0], w2i_s[:, 0], atol=1e-5)

        res = score_konkle_both_directions(model, cond, embs, i2w_choices, w2i_trials, vocab, "cpu")
        assert 0.0 <= res["konkle_acc"] <= 100.0
        assert 0.0 <= res["konkle_w2i_acc"] <= 100.0

    # Zeroed output head => tied scores must split credit to 25% rather than 100%.
    zero_model = UnifiedEmbodiedLearner(len(vocab), grid=4, condition="V").eval()
    with torch.no_grad():
        zero_model.static.project[-1].weight.zero_()
        zero_model.static.project[-1].bias.zero_()
    res_tie = score_konkle_both_directions(zero_model, "V", embs, i2w_choices, w2i_trials, vocab, "cpu")
    assert res_tie["konkle_acc"] == pytest.approx(25.0)
    assert res_tie["konkle_w2i_acc"] == pytest.approx(25.0)
    assert res_tie["konkle_i2w_ties"] == len(items)
    assert res_tie["konkle_w2i_ties"] == len(items)


def test_wordbank_audit_metrics_censoring_and_power():
    # Linear accuracy from 0.2 at 63 to 0.8 at 630 has exact normalized AUC = 0.5.
    linear = [0.2 + 0.6 * (n - CLIP_COUNTS[0]) / (CLIP_COUNTS[-1] - CLIP_COUNTS[0]) for n in CLIP_COUNTS]
    assert normalized_auc(linear, CLIP_COUNTS) == pytest.approx(0.5)

    # Purely frequency-mediated correlation vanishes after controlling frequency.
    z = np.arange(1, 31, dtype=float)
    x = 2.0 * z
    y = 3.0 * z + 5.0
    ps_zero = partial_spearman(x, y, z)
    assert np.isnan(ps_zero["partial_rho"]) or abs(ps_zero["partial_rho"]) < 1e-6

    rng = np.random.default_rng(7)
    noise = rng.normal(size=60)
    z2 = rng.normal(size=60)
    ps_pos = partial_spearman(z2 + noise, z2 + 0.8 * noise + 0.2 * rng.normal(size=60), z2)
    assert ps_pos["partial_rho"] > 0.7 and ps_pos["p"] < 1e-6

    # Power limits match analytical Fisher-z expectation.
    assert fisher_mde_r(19) == pytest.approx(0.605, abs=0.01)
    assert fisher_mde_r(49) == pytest.approx(0.391, abs=0.01)

    ols = fit_ols(np.column_stack([z2, noise]), 0.5 * z2 + 0.5 * noise)
    assert ols["r2"] == pytest.approx(1.0, abs=1e-6)
    assert ols["adj_r2"] == pytest.approx(1.0, abs=1e-6)
    assert ols["df"] == 57
    assert len(ols["beta_ci95_lo"]) == 2 and len(ols["beta_ci95_hi"]) == 2

    curves = {
        "V": {
            n: {
                s: {
                    "easy": 0.9 if n >= 315 else 0.4,
                    "hard": 0.6 if n == 630 else 0.3,
                }
                for s in SEEDS
            }
            for n in CLIP_COUNTS
        }
    }
    cens = summarize_censoring(["easy", "hard"], curves, "V")
    assert cens["n_total"] == 2
    assert cens["n_crossed_75"] == 1
    assert cens["n_right_censored_75"] == 1
    assert cens["pct_right_censored_75"] == pytest.approx(50.0)
    assert cens["n_crossed_50"] == 2


def test_gaze_mechanism_ablations_and_noisy_gaze():
    torch.manual_seed(0)
    video = torch.randn(2, 1, 17, 768)
    frame_valid = torch.ones(2, 1, dtype=torch.bool)
    p1 = torch.tensor([[[0.1, 0.1]], [[0.9, 0.9]]])
    p2 = torch.tensor([[[0.8, 0.2]], [[0.2, 0.8]]])
    c1 = torch.randn(2, 1, 768)
    c2 = torch.randn(2, 1, 768)
    valid = torch.ones(2, 1, dtype=torch.bool)
    keep = torch.ones(2, dtype=torch.bool)
    g1 = {"gaze_point": p1, "gaze_valid": valid, "closeup": c1, "keep": keep}
    g2 = {"gaze_point": p2, "gaze_valid": valid, "closeup": c2, "keep": keep}

    m_full = UnifiedEmbodiedLearner(10, grid=4, condition="V+G", gaze_ablation="full").eval()
    m_gauss = UnifiedEmbodiedLearner(10, grid=4, condition="V+G", gaze_ablation="gaussian_only").eval()
    m_close = UnifiedEmbodiedLearner(10, grid=4, condition="V+G", gaze_ablation="closeup_only").eval()
    m_gauss.load_state_dict(m_full.state_dict())
    m_close.load_state_dict(m_full.state_dict())

    # gaussian_only ignores close-up entirely and assigns -inf prior to close-up slot.
    _, _, lp_g1 = m_gauss.static(video, frame_valid, g1)
    s_g1, _, lp_g2 = m_gauss.static(video, frame_valid, {"gaze_point": p1, "gaze_valid": valid, "closeup": c2, "keep": keep})
    assert torch.allclose(lp_g1, lp_g2)
    assert torch.isneginf(lp_g1[:, -1]).all()
    assert torch.allclose(lp_g1[:, :-1].exp().sum(-1), torch.ones(2), atol=1e-6)
    s_g_c1, _, _ = m_gauss.static(video, frame_valid, g1)
    assert torch.allclose(s_g1, s_g_c1)

    # closeup_only gives uniform prior over main tokens and 0.5 mass to close-up; ignores gaze_point.
    s_c1, _, lp_c1 = m_close.static(video, frame_valid, g1)
    s_c2, _, lp_c2 = m_close.static(video, frame_valid, {"gaze_point": p2, "gaze_valid": valid, "closeup": c1, "keep": keep})
    assert torch.allclose(lp_c1, lp_c2)
    assert torch.allclose(s_c1, s_c2)
    assert torch.allclose(lp_c1[:, -1].exp(), torch.full((2,), 0.5), atol=1e-6)
    assert torch.allclose(lp_c1[:, :-1].exp(), torch.full((2, 17), 0.5 / 17), atol=1e-6)

    # temporal_frames matches the same component isolation.
    tokens = torch.randn(2, 1, 17, 768)
    same = torch.ones(2, 1, dtype=torch.bool)
    tf_g1 = m_gauss.temporal_frames(tokens, {"gaze_point": p1, "gaze_valid": valid, "closeup": c1, "keep": keep, "same": same})
    tf_g2 = m_gauss.temporal_frames(tokens, {"gaze_point": p1, "gaze_valid": valid, "closeup": c2, "keep": keep, "same": same})
    assert torch.allclose(tf_g1, tf_g2)
    tf_c1 = m_close.temporal_frames(tokens, {"gaze_point": p1, "gaze_valid": valid, "closeup": c1, "keep": keep, "same": same})
    tf_c2 = m_close.temporal_frames(tokens, {"gaze_point": p2, "gaze_valid": valid, "closeup": c1, "keep": keep, "same": same})
    assert torch.allclose(tf_c1, tf_c2)
    assert torch.allclose(tf_c1, 0.5 * (tokens.mean(dim=-2) + c1), atol=1e-6)

    # Gaze-free (remove_extras=True) outputs are identical across all three ablations.
    e_full = m_full.encode_sensory(video, frame_valid, gaze=g1, remove_extras=True)[0]
    e_gauss = m_gauss.encode_sensory(video, frame_valid, gaze=g1, remove_extras=True)[0]
    e_close = m_close.encode_sensory(video, frame_valid, gaze=g1, remove_extras=True)[0]
    assert torch.equal(e_full, e_gauss) and torch.equal(e_full, e_close)

    # NoisyGaze swaps point+closeup together when distractor_prob=1.0 and bounds jitter to [0, 1].
    pts_real = torch.full((4, 1, 2), 0.2)
    pts_shuf = torch.full((4, 1, 2), 0.8)
    cl_real = torch.zeros(4, 1, 4)
    cl_shuf = torch.ones(4, 1, 4)
    fake_base = SimpleNamespace(
        centers=["a", "b", "c", "d"],
        points=pts_real.numpy(),
        batch=lambda ids, gen=None, mode="real", dropout=0.0, device="cpu", keep=None: {
            "gaze_point": (pts_shuf if mode == "shuffled" else pts_real)[ids].clone(),
            "gaze_valid": torch.ones(len(ids), 1, dtype=torch.bool),
            "closeup": (cl_shuf if mode == "shuffled" else cl_real)[ids].clone(),
            "keep": torch.ones(len(ids), dtype=torch.bool) if keep is None else keep,
        },
    )
    ng_full_swap = NoisyGaze(fake_base, distractor_prob=1.0, jitter_std=0.0, seed=0)
    out_swap = ng_full_swap.batch([0, 1, 2, 3])
    assert torch.equal(out_swap["gaze_point"], pts_shuf)
    assert torch.equal(out_swap["closeup"], cl_shuf)

    ng_jitter = NoisyGaze(fake_base, distractor_prob=0.0, jitter_std=0.5, seed=0)
    out_jit = ng_jitter.batch([0, 1, 2, 3])
    assert (out_jit["gaze_point"] >= 0.0).all() and (out_jit["gaze_point"] <= 1.0).all()
    assert not torch.equal(out_jit["gaze_point"], pts_real)
    assert torch.equal(out_jit["closeup"], cl_real)

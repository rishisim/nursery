"""Unit tests for SADL Supply Regularizer (one-sided S=0, autograd scale_h, N>=2*D)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nursery.losses.sadl import SADLLoss


def test_sadl_one_sided_turns_off_when_healthy_and_penalizes_hidden_collapse():
    torch.manual_seed(0)
    sadl = SADLLoss(
        mode="reference_excitation_free_energy",
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        demand_alpha=0.5,
    )
    assert sum(p.numel() for p in sadl.parameters()) == 0

    # 1. Healthy isotropic H and faithful linear Z -> both penalties must be exactly 0.0!
    h_healthy = torch.randn(256, 32, requires_grad=True)
    w_orth, _ = torch.linalg.qr(torch.randn(32, 32))
    z_healthy = h_healthy @ w_orth
    out_healthy = sadl(h_healthy, z_healthy)
    assert out_healthy["output_penalty"].item() == 0.0
    assert out_healthy["bridge_penalty"].item() == 0.0
    assert out_healthy["loss"].item() == 0.0

    # 2. Collapsed rank-2 H behind a nonlinear/independent full-rank Z -> BOTH penalties active!
    latent = torch.randn(256, 2, requires_grad=True)
    basis = torch.randn(2, 32)
    h_collapsed = (latent @ basis).detach().requires_grad_(True)
    z_inflated = torch.randn(256, 32)  # full-rank projector output hiding collapsed H
    out_col = sadl(h_collapsed, z_inflated)
    assert out_col["output_penalty"].item() > 0.5
    assert out_col["bridge_penalty"].item() > 0.5
    assert out_col["loss"].item() > 0.0
    out_col["loss"].backward()
    assert h_collapsed.grad is not None
    assert torch.isfinite(h_collapsed.grad).all()
    assert h_collapsed.grad.abs().sum().item() > 0.0


def test_sadl_scale_invariance_prevents_norm_gaming_and_cholesky_isotropy_no_nan():
    torch.manual_seed(1)
    sadl = SADLLoss()

    # Low-rank H scaled by 100x must produce IDENTICAL loss (autograd-active scale_h!).
    h_small = (torch.randn(160, 2) @ torch.randn(2, 32)).requires_grad_(True)
    h_big = (h_small.detach() * 100.0).requires_grad_(True)
    z = torch.randn(160, 32)

    l_small = sadl(h_small, z)["loss"]
    l_big = sadl(h_big, z)["loss"]
    assert torch.allclose(l_small, l_big, atol=1e-5)
    l_small.backward()
    assert torch.isfinite(h_small.grad).all()

    # Exact isotropic degenerate spectrum (Q^T Q = I) must have finite NaN-free Cholesky backward!
    q, _ = torch.linalg.qr(torch.randn(128, 32))
    h_exact_iso = q.clone().detach().requires_grad_(True)
    z_exact_iso = q.clone().detach()
    out_iso = sadl(h_exact_iso, z_exact_iso)
    # Trigger gradient through supply_h even at exact isotropy by raising demand_alpha=1.0.
    sadl_strict = SADLLoss(demand_alpha=1.0)
    res = sadl_strict(h_exact_iso, z_exact_iso)
    res["loss"].backward()
    assert torch.isfinite(h_exact_iso.grad).all()
    assert out_iso["loss"].item() == 0.0


def test_sadl_spatial_patch_subsampling_guarantees_2x_dim_at_vit_b_on_1_gpu():
    """At D_v = D_z = 768 on 1 GPU with microbatch B=4 clips, N_sadl >= 2 * 768 = 1536."""
    sadl = SADLLoss()
    # 4 clips x 6 frames x 144 patches = 3456 available patches -> subsampled >= 1536!
    h = torch.randn(4, 6, 144, 768, dtype=torch.bfloat16)
    z = torch.randn(4, 6, 144, 768, dtype=torch.bfloat16)
    out = sadl(h, z)
    assert int(out["n_samples"].item()) >= 2 * 768
    assert out["loss"].dtype == torch.float32
    assert torch.isfinite(out["loss"])


def test_sadl_mean_collapse_and_zero_grad_on_projector_z():
    torch.manual_seed(2)
    sadl = SADLLoss()

    # Mean-dominated collapse: H = const + 1e-4 * eps must trigger output_penalty > 0
    # and propagate gradients to H while leaving projector Z completely detached (grad is None).
    h_mean = (5.0 * torch.ones(256, 32) + 1e-4 * torch.randn(256, 32)).detach().requires_grad_(True)
    z_proj = torch.randn(256, 32, requires_grad=True)
    out_mean = sadl(h_mean, z_proj)
    assert out_mean["output_penalty"].item() > 0.5
    assert out_mean["loss"].item() > 0.0
    assert out_mean["scale_h"].item() == pytest.approx(5.0, abs=0.05)

    out_mean["loss"].backward()
    assert h_mean.grad is not None and torch.isfinite(h_mean.grad).all()
    assert h_mean.grad.abs().sum().item() > 0.0
    assert z_proj.grad is None

    # Even when bridge_penalty is active with healthy H and misaligned Z, Z receives zero grad.
    h_rank8 = (torch.randn(256, 8) @ torch.randn(8, 32)).detach().requires_grad_(True)
    z_indep = torch.randn(256, 32, requires_grad=True)
    out_bridge = sadl(h_rank8, z_indep)
    assert out_bridge["bridge_penalty"].item() > 0.0
    out_bridge["loss"].backward()
    assert h_rank8.grad is not None and h_rank8.grad.abs().sum().item() > 0.0
    assert z_indep.grad is None


def test_sadl_external_sigreg_demand_coupling_and_collapse_reference():
    from nursery.losses.sigreg import SIGRegLoss

    torch.manual_seed(3)
    sigreg = SIGRegLoss(num_slices=64, chunk_slots=8)
    z_zero = torch.zeros(16, 4, 32)
    collapse_ref = sigreg.collapse_reference(z_zero)
    assert torch.allclose(sigreg(z_zero), collapse_ref, atol=1e-5)

    sadl = SADLLoss(demand_alpha=0.5)
    h_mid = (torch.randn(256, 8) @ torch.randn(8, 32)).detach().requires_grad_(True)
    z_ref = torch.randn(256, 32)
    ref_val = sigreg.collapse_reference(z_ref)

    out_healthy_sig = sadl(h_mid, z_ref, output_loss=torch.tensor(0.0), collapse_ref=ref_val)
    out_collapsed_sig = sadl(h_mid, z_ref, output_loss=0.95 * ref_val, collapse_ref=ref_val)
    assert out_healthy_sig["bridge_penalty"].item() > out_collapsed_sig["bridge_penalty"].item()
    expected_scale = h_mid.detach().pow(2).mean().sqrt().item()
    assert out_healthy_sig["scale_h"].item() == pytest.approx(expected_scale, rel=1e-5)

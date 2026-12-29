"""Unit tests for LeJEPA SIGReg (EppsPulley, per-spatial-slot invariance, fp32 safety)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nursery.losses.sigreg import SIGRegLoss


def test_sigreg_distinguishes_isotropic_gaussian_from_collapsed():
    torch.manual_seed(0)
    loss_fn = SIGRegLoss(num_slices=256, t_max=3.0, n_points=17, chunk_slots=8)

    z_iso = torch.randn(64, 4, 32, requires_grad=True)
    z_collapsed = torch.zeros(64, 4, 32, requires_grad=True)
    z_rank1 = torch.randn(64, 4, 1) * torch.ones(1, 1, 32)
    z_rank1.requires_grad_(True)

    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    g3 = torch.Generator().manual_seed(42)

    l_iso = loss_fn(z_iso, generator=g1)
    l_col = loss_fn(z_collapsed, generator=g2)
    l_r1 = loss_fn(z_rank1, generator=g3)

    assert torch.isfinite(l_iso) and torch.isfinite(l_col) and torch.isfinite(l_r1)
    assert l_col.item() > 5.0 * l_iso.item()
    assert l_r1.item() > 2.0 * l_iso.item()

    l_col.backward()
    assert z_collapsed.grad is not None
    assert torch.isfinite(z_collapsed.grad).all()


def test_sigreg_per_spatial_slot_preserves_within_frame_patch_coherence():
    """Copying the same Gaussian vector across spatial slots must NOT inflate SIGReg."""
    torch.manual_seed(1)
    loss_fn = SIGRegLoss(num_slices=128, t_max=3.0, n_points=17, chunk_slots=4)

    base = torch.randn(48, 1, 16)
    z_copied_slots = base.expand(48, 6, 16).clone()  # 100% correlated spatial patches on same object
    l_single = loss_fn(base, generator=torch.Generator().manual_seed(7))
    l_copied = loss_fn(z_copied_slots, generator=torch.Generator().manual_seed(7))
    assert torch.allclose(l_single, l_copied, atol=1e-5)


def test_sigreg_4d_input_and_bf16_hard_fp32_cast():
    loss_fn = SIGRegLoss(num_slices=64, t_max=3.0, n_points=17, chunk_slots=8)
    z = torch.randn(8, 2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    loss = loss_fn(z)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_sigreg_batch_scale_matches_accumulated_effective_batch_and_validates_inputs():
    loss_fn = SIGRegLoss(num_slices=128, t_max=3.0, n_points=17, chunk_slots=8)
    z = torch.randn(16, 3, 24, requires_grad=True)

    l_base = loss_fn(z, generator=torch.Generator().manual_seed(99), batch_scale=1.0)
    l_accum = loss_fn(z, generator=torch.Generator().manual_seed(99), batch_scale=8.0)
    ref_base = loss_fn.collapse_reference(z, batch_scale=1.0)
    ref_accum = loss_fn.collapse_reference(z, batch_scale=8.0)

    assert torch.allclose(l_accum, 8.0 * l_base, rtol=1e-6, atol=1e-6)
    assert torch.allclose(ref_accum, 8.0 * ref_base, rtol=1e-6, atol=1e-6)
    # SADL external_demand ratio loss / collapse_ref remains invariant across grad_accum scales.
    assert torch.allclose(l_accum / ref_accum, l_base / ref_base, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="batch_scale must be > 0"):
        loss_fn(z, batch_scale=0.0)
    with pytest.raises(ValueError, match="batch_scale must be > 0"):
        loss_fn.collapse_reference(z, batch_scale=-2.0)
    with pytest.raises(ValueError, match="non-empty batch"):
        loss_fn(torch.empty(0, 3, 24))
    with pytest.raises(ValueError, match="non-empty batch"):
        loss_fn.collapse_reference(torch.empty(0, 24))
    with pytest.raises(ValueError, match="2D/3D/4D"):
        loss_fn(torch.randn(16))

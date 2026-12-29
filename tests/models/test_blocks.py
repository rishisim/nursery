"""Unit tests for RMSNorm, QK-Norm, 8-aligned SwiGLU, residual scaling, and isotropic 3D-RoPE."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from nursery.models.blocks import (
    IsotropicRoPE3D,
    RMSNorm,
    RoPE1D,
    SwiGLUFFN,
    TransformerBlock,
    apply_rotary_emb,
)


def test_isotropic_rope_3d_orthogonality_relative_invariance_and_no_width_stretch():
    rope = IsotropicRoPE3D(head_dim=64)
    assert rope.d_h == rope.d_w == 24
    assert rope.d_t == 16
    assert rope.d_t + rope.d_h + rope.d_w == 64

    torch.manual_seed(0)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)

    # 1. Exact orthogonality (norm preservation) and relative offset invariance.
    # Catches any half-split vs repeat_interleave(2) mismatch (V-JEPA 2 PR #15).
    cos_a, sin_a = rope(torch.tensor([1]), torch.tensor([3]), torch.tensor([2]))
    cos_b, sin_b = rope(torch.tensor([4]), torch.tensor([7]), torch.tensor([5]))
    q_a = apply_rotary_emb(q, cos_a[None, None], sin_a[None, None])
    k_b = apply_rotary_emb(k, cos_b[None, None], sin_b[None, None])
    assert torch.allclose(q_a.norm(), q.norm(), atol=1e-5)
    assert torch.allclose(k_b.norm(), k.norm(), atol=1e-5)

    # Shift both positions by (+10, +5, +8): inner product must be identical!
    cos_a2, sin_a2 = rope(torch.tensor([11]), torch.tensor([8]), torch.tensor([10]))
    cos_b2, sin_b2 = rope(torch.tensor([14]), torch.tensor([12]), torch.tensor([13]))
    q_a2 = apply_rotary_emb(q, cos_a2[None, None], sin_a2[None, None])
    k_b2 = apply_rotary_emb(k, cos_b2[None, None], sin_b2[None, None])
    dot_1 = (q_a * k_b).sum()
    dot_2 = (q_a2 * k_b2).sum()
    assert torch.allclose(dot_1, dot_2, atol=1e-5)

    # 2. Exact spatial isotropy: (h=5, w=0) uses identical frequencies as (h=0, w=5).
    cos_h, sin_h = rope(torch.tensor([0]), torch.tensor([5]), torch.tensor([0]))
    cos_w, sin_w = rope(torch.tensor([0]), torch.tensor([0]), torch.tensor([5]))
    assert torch.allclose(cos_h[0, rope.d_t : rope.d_t + rope.d_h], cos_w[0, rope.d_t + rope.d_h :])
    assert torch.allclose(sin_h[0, rope.d_t : rope.d_t + rope.d_h], sin_w[0, rope.d_t + rope.d_h :])


def test_isotropic_rope_3d_non_spatial_mask_identity_spatial_and_temporal_rotation():
    rope = IsotropicRoPE3D(head_dim=64)
    pos_t = torch.tensor([[0.0, 2.5, 5.0]])
    pos_h_a = torch.tensor([[3, 0, 15]])
    pos_w_a = torch.tensor([[4, 0, 8]])
    pos_h_b = torch.tensor([[3, 12, 15]])
    pos_w_b = torch.tensor([[4, 7, 8]])
    ns_mask = torch.tensor([[False, True, False]])

    cos_a, sin_a = rope(pos_t, pos_h_a, pos_w_a, non_spatial_mask=ns_mask)
    cos_b, sin_b = rope(pos_t, pos_h_b, pos_w_b, non_spatial_mask=ns_mask)

    # Masked token (index 1) has exact identity spatial rotation regardless of pos_h/pos_w.
    assert torch.equal(cos_a[:, 1, rope.d_t :], torch.ones(1, rope.d_h + rope.d_w))
    assert torch.equal(sin_a[:, 1, rope.d_t :], torch.zeros(1, rope.d_h + rope.d_w))
    assert torch.equal(cos_a, cos_b)
    assert torch.equal(sin_a, sin_b)

    # Masked token still receives non-trivial temporal rotation for pos_t=2.5.
    assert not torch.allclose(cos_a[:, 1, : rope.d_t], torch.ones(1, rope.d_t))
    assert not torch.allclose(sin_a[:, 1, : rope.d_t], torch.zeros(1, rope.d_t))

    # Unmasked tokens match non_spatial_mask=None identically.
    cos_plain, sin_plain = rope(pos_t, pos_h_a, pos_w_a)
    assert torch.equal(cos_a[:, [0, 2]], cos_plain[:, [0, 2]])
    assert torch.equal(sin_a[:, [0, 2]], sin_plain[:, [0, 2]])

    # Applying rotary embedding preserves the spatial sub-vector bit-exactly on masked tokens.
    x = torch.randn(1, 1, 3, 64)
    x_rot = apply_rotary_emb(x, cos_a[:, None], sin_a[:, None])
    assert torch.allclose(x_rot[:, :, 1, rope.d_t :], x[:, :, 1, rope.d_t :], atol=1e-6)

    # 1D non_spatial_mask broadcasts cleanly across batched (B, L) coordinates.
    cos_1d, sin_1d = rope(pos_t.expand(2, -1), pos_h_b.expand(2, -1), pos_w_b.expand(2, -1), non_spatial_mask=ns_mask[0])
    assert torch.equal(cos_1d[0], cos_a[0]) and torch.equal(cos_1d[1], cos_a[0])
    assert torch.equal(sin_1d[0], sin_a[0]) and torch.equal(sin_1d[1], sin_a[0])

    # Higher-rank non_spatial_mask incompatible with pos_t.shape raises clearly.
    with pytest.raises(RuntimeError):
        rope(pos_t[0], pos_h_a[0], pos_w_a[0], non_spatial_mask=ns_mask.expand(2, -1))


def test_rope_1d_relative_invariance():
    rope = RoPE1D(head_dim=64)
    torch.manual_seed(1)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)
    c1, s1 = rope(torch.tensor([2]))
    c2, s2 = rope(torch.tensor([9]))
    c1s, s1s = rope(torch.tensor([22]))
    c2s, s2s = rope(torch.tensor([29]))
    d1 = (
        apply_rotary_emb(q, c1[None, None], s1[None, None]) * apply_rotary_emb(k, c2[None, None], s2[None, None])
    ).sum()
    d2 = (
        apply_rotary_emb(q, c1s[None, None], s1s[None, None]) * apply_rotary_emb(k, c2s[None, None], s2s[None, None])
    ).sum()
    assert torch.allclose(d1, d2, atol=1e-5)


def test_swiglu_8_aligned_and_transformer_block_residual_scaling():
    assert SwiGLUFFN(768).hidden_dim == 2048
    for dim in (64, 96, 128, 384, 768):
        ffn = SwiGLUFFN(dim)
        assert ffn.hidden_dim % 8 == 0

    blk1 = TransformerBlock(dim=64, num_heads=4, layer_id=1)
    blk8 = TransformerBlock(dim=64, num_heads=4, layer_id=8)
    assert math.isclose(blk1.residual_scale, 1.0 / math.sqrt(2.0), rel_tol=1e-6)
    assert math.isclose(blk8.residual_scale, 1.0 / math.sqrt(16.0), rel_tol=1e-6)
    assert isinstance(blk1.q_norm, RMSNorm)
    assert isinstance(blk1.k_norm, RMSNorm)

    x = torch.randn(2, 10, 64)
    y = blk1(x, is_causal=True)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_rmsnorm_and_transformer_block_bfloat16_autocast():
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device_type in devices:
        device = torch.device(device_type)

        norm = RMSNorm(64).to(device)
        x_norm = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast(device_type, dtype=torch.bfloat16):
            y_norm = norm(x_norm)
        assert y_norm.dtype == torch.bfloat16
        assert torch.isfinite(y_norm).all()
        y_norm.float().pow(2).mean().backward()
        assert x_norm.grad is not None and torch.isfinite(x_norm.grad).all()
        assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()

        blk = TransformerBlock(dim=64, num_heads=4, layer_id=1).to(device)
        rope = RoPE1D(16).to(device)(torch.arange(8, device=device))

        # Pure bf16 residual stream preserves bf16 output and avoids SDPA q/k vs v mismatch.
        x_blk = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast(device_type, dtype=torch.bfloat16):
            y_blk = blk(x_blk, rope=rope, is_causal=True)
        assert y_blk.dtype == torch.bfloat16
        assert torch.isfinite(y_blk).all()
        y_blk.float().pow(2).mean().backward()
        assert x_blk.grad is not None and torch.isfinite(x_blk.grad).all()
        for param in blk.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()

        # fp32 residual stream also runs SDPA cleanly under bf16 autocast and preserves fp32 output.
        blk.zero_grad(set_to_none=True)
        x_blk_fp32 = torch.randn(2, 8, 64, device=device, dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast(device_type, dtype=torch.bfloat16):
            y_blk_fp32 = blk(x_blk_fp32, rope=rope, is_causal=True)
        assert y_blk_fp32.dtype == torch.float32
        assert torch.isfinite(y_blk_fp32).all()
        y_blk_fp32.pow(2).mean().backward()
        assert x_blk_fp32.grad is not None and torch.isfinite(x_blk_fp32.grad).all()

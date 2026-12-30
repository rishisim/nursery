"""Multi-rank (world_size=2) DDP tests for Stage 1, Stage 2, SADL, SIGReg, and Causal Norton.

Runs all distributed scenarios inside a single 2-rank worker pool to avoid paying
repeated Python/PyTorch process startup overhead in CI/HPC environments:
1. Stage 1 (world_carving) runs 2 optimizer steps for both ``real_imu`` and
   ``video_only`` without unused-parameter DDP errors.
2. Stage 2 (developmental_joint) runs 2 optimizer steps with rank 0 receiving
   an all-silent stretch batch and rank 1 receiving active utterances, keeping
   ``norton.log_scale`` and model parameters bit-identical across ranks with
   zero collective deadlocks.
3. Exact 1-GPU vs 2-GPU DDP gradient parity for ``SADLLoss`` (``_AllGatherWithGrad``),
   ``SIGRegLoss`` (``_AllReduceMean``), and ``CausalNortonLoss`` (global clip pool).
"""

from __future__ import annotations

import datetime
import os
import socket
from typing import Any

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
mp = pytest.importorskip("torch.multiprocessing")

from nursery.common import REPO
from nursery.losses.causal_norton import CausalNortonLoss
from nursery.losses.sadl import SADLLoss
from nursery.losses.sigreg import SIGRegLoss
from nursery.training.config import load_experiment_config
from nursery.training.trainer import Trainer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tiny_overrides(extra_model: dict[str, Any] | None = None, extra_loss: dict[str, Any] | None = None) -> dict[str, Any]:
    model = {
        "vision_dim": 64,
        "vision_depth": 2,
        "vision_heads": 4,
        "proj_dim": 64,
        "align_dim": 32,
        "pred_dim": 48,
        "pred_depth": 2,
        "pred_heads": 4,
        "action_conv_dim": 32,
        "action_tokens": 4,
        "vocab_size": 128,
        "lang_dim": 64,
        "lang_depth": 2,
        "lang_heads": 4,
    }
    if extra_model:
        model.update(extra_model)
    loss = {"sigreg_num_slices": 32}
    if extra_loss:
        loss.update(extra_loss)
    return {
        "data": {"height": 48, "width": 32, "clips_per_stretch": 2, "frames_per_clip": 3},
        "model": model,
        "loss": loss,
        "optim": {"precision": "fp32", "warmup_steps": 1, "lr": 1e-2},
        "train": {"target_stretches_per_step": 4, "micro_stretches_per_gpu": 2},
    }


def _ddp_suite_worker(
    rank: int,
    world_size: int,
    port: int,
    h_full: torch.Tensor,
    z_full: torch.Tensor,
    clip_full: torch.Tensor,
    tok_full: torch.Tensor,
    utt_tokens_full: torch.Tensor,
    clip_end_full: torch.Tensor,
    utt_onset_full: torch.Tensor,
    utt_valid_full: torch.Tensor,
    out_dict: Any,
) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    ifnames = {name for _, name in socket.if_nameindex()}
    loopback = "lo" if "lo" in ifnames else ("lo0" if "lo0" in ifnames else "")
    if loopback:
        os.environ.setdefault("GLOO_SOCKET_IFNAME", loopback)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        # 1. Stage 1 DDP across 2 steps for real_imu and video_only.
        for arm in ("real_imu", "video_only"):
            overrides = _tiny_overrides()
            overrides["data"]["control_arm"] = arm
            cfg = load_experiment_config(REPO / "configs" / "stage1_world_carving.yaml", overrides=overrides)
            tr = Trainer(cfg, device=torch.device("cpu"), local_rank=rank)
            torch.manual_seed(100 + rank)
            for _ in range(2):
                action = (
                    torch.zeros(2, 2, 9, 120)
                    if arm == "video_only"
                    else torch.randn(2, 2, 9, 120)
                )
                batch = {"frames": torch.randn(2, 2, 3, 3, 48, 32), "action": action}
                stats = tr.train_step(iter([batch]))
                assert stats["loss_total"] is not None
            out_dict[f"s1_{arm}_step_{rank}"] = tr.step
            out_dict[f"s1_{arm}_w_{rank}"] = tr.raw_model.vision.patch_embed.weight.detach().clone()

        # 2. Stage 2 DDP with rank 0 all-silent on step 0 and rank 1 active,
        # tested for BOTH use_dustbin=True (Causal Norton) and use_dustbin=False (uniform InfoNCE).
        for use_dustbin in (True, False):
            tag = "dust" if use_dustbin else "nodust"
            overrides2 = _tiny_overrides(
                extra_loss={
                    "norton_ramp_start_step": 0,
                    "norton_ramp_end_step": 0,
                    "norton_use_dustbin": use_dustbin,
                }
            )
            cfg2 = load_experiment_config(REPO / "configs" / "stage2_joint.yaml", overrides=overrides2)
            tr2 = Trainer(cfg2, device=torch.device("cpu"), local_rank=rank)
            torch.manual_seed(200 + rank)
            for step_i in range(2):
                utt_valid = (
                    torch.zeros(2, 4, dtype=torch.bool)
                    if (step_i == 0 and rank == 0)
                    else torch.ones(2, 4, dtype=torch.bool)
                )
                utt_tokens = torch.randint(3, 100, (2, 4, 8))
                utt_tokens[:, :, 0] = 1  # BOS
                utt_tokens[:, :, -1] = 2  # EOS
                batch2 = {
                    "frames": torch.randn(2, 2, 3, 3, 48, 32),
                    "action": torch.randn(2, 2, 9, 120),
                    "clip_start_sec": torch.tensor([[0.0, 20.0], [0.0, 20.0]]),
                    "clip_end_sec": torch.tensor([[3.0, 23.0], [3.0, 23.0]]),
                    "utt_tokens": utt_tokens,
                    "utt_lengths": torch.full((2, 4), 8, dtype=torch.long),
                    "utt_onset_sec": torch.tensor([[5.0, 10.0, 25.0, 30.0]] * 2),
                    "utt_valid": utt_valid,
                    "utt_freq_bucket": torch.tensor([[0, 1, 2, 0]] * 2),
                }
                stats2 = tr2.train_step(iter([batch2]))
                assert stats2["loss_total"] is not None
            assert tr2.norton is not None
            out_dict[f"s2_{tag}_log_scale_{rank}"] = float(tr2.norton.log_scale.detach().item())
            out_dict[f"s2_{tag}_align_w_{rank}"] = tr2.raw_model.vision.align_proj.weight.detach().clone()

        # 3. Exact 1-GPU vs 2-GPU DDP gradient parity for SADL (including SIGReg coupling),
        # SIGReg, and CausalNorton (multi-utterance, single-utterance v2u, and asymmetric silent rank).
        n_chunk = h_full.shape[0] // world_size
        h_loc = h_full[rank * n_chunk : (rank + 1) * n_chunk].clone().detach().requires_grad_(True)
        z_loc = z_full[rank * n_chunk : (rank + 1) * n_chunk].clone().detach().requires_grad_(True)
        SADLLoss()(h_loc, z_loc)["loss"].backward()
        assert z_loc.grad is None
        out_dict[f"sadl_grad_{rank}"] = h_loc.grad.detach().clone() / float(world_size)

        z_sig = z_full[rank * n_chunk : (rank + 1) * n_chunk].clone().detach().requires_grad_(True)
        sig_mod = SIGRegLoss(num_slices=64, chunk_slots=4)
        sig_loss = sig_mod(z_sig, generator=torch.Generator().manual_seed(999))
        sig_loss.backward()
        out_dict[f"sig_grad_{rank}"] = z_sig.grad.detach().clone() / float(world_size)

        h_coup = h_full[rank * n_chunk : (rank + 1) * n_chunk].clone().detach().requires_grad_(True)
        z_coup = z_full[rank * n_chunk : (rank + 1) * n_chunk].clone().detach().requires_grad_(True)
        SADLLoss()(
            h_coup,
            z_coup,
            output_loss=sig_loss.detach(),
            collapse_ref=sig_mod.collapse_reference(z_coup),
        )["loss"].backward()
        assert z_coup.grad is None
        out_dict[f"sadl_coup_grad_{rank}"] = h_coup.grad.detach().clone() / float(world_size)

        b_chunk = clip_full.shape[0] // world_size
        sl = slice(rank * b_chunk, (rank + 1) * b_chunk)
        for use_dustbin in (True, False):
            tag = "dust" if use_dustbin else "nodust"
            c_loc = clip_full[sl].clone().detach().requires_grad_(True)
            t_loc = tok_full[sl].clone().detach().requires_grad_(True)
            n_out = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=use_dustbin)(
                clip_embed=c_loc,
                token_align=t_loc,
                utt_tokens=utt_tokens_full[sl],
                clip_end_sec=clip_end_full[sl],
                utt_onset_sec=utt_onset_full[sl],
                utt_valid=utt_valid_full[sl],
            )
            n_out["loss"].backward()
            out_dict[f"norton_{tag}_clip_grad_{rank}"] = c_loc.grad.detach().clone() / float(world_size)
            out_dict[f"norton_{tag}_tok_grad_{rank}"] = t_loc.grad.detach().clone() / float(world_size)
            out_dict[f"norton_{tag}_tau_{rank}"] = float(n_out["tau"].item())

        # Single-utterance (u_v == 1) global loss_v2u parity with use_dustbin=False.
        c_1u = clip_full[sl].clone().detach().requires_grad_(True)
        t_1u = tok_full[sl, :1].clone().detach().requires_grad_(True)
        n_1u = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)(
            clip_embed=c_1u,
            token_align=t_1u,
            utt_tokens=utt_tokens_full[sl, :1],
            clip_end_sec=clip_end_full[sl],
            utt_onset_sec=utt_onset_full[sl, :1],
            utt_valid=utt_valid_full[sl, :1],
        )
        n_1u["loss"].backward()
        out_dict[f"norton_1u_clip_grad_{rank}"] = c_1u.grad.detach().clone() / float(world_size)
        out_dict[f"norton_1u_tok_grad_{rank}"] = t_1u.grad.detach().clone() / float(world_size)

        # Asymmetric batch: Rank 0 has ZERO valid utterances, Rank 1 has valid utterances.
        utt_valid_asym = torch.zeros_like(utt_valid_full)
        utt_valid_asym[b_chunk:] = True
        for use_dustbin in (True, False):
            tag = "dust" if use_dustbin else "nodust"
            c_asym = clip_full[sl].clone().detach().requires_grad_(True)
            t_asym = tok_full[sl].clone().detach().requires_grad_(True)
            n_asym = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=use_dustbin)(
                clip_embed=c_asym,
                token_align=t_asym,
                utt_tokens=utt_tokens_full[sl],
                clip_end_sec=clip_end_full[sl],
                utt_onset_sec=utt_onset_full[sl],
                utt_valid=utt_valid_asym[sl],
            )
            n_asym["loss"].backward()
            out_dict[f"norton_asym_{tag}_clip_grad_{rank}"] = c_asym.grad.detach().clone()
            out_dict[f"norton_asym_{tag}_tok_grad_{rank}"] = t_asym.grad.detach().clone()
            out_dict[f"norton_asym_{tag}_tau_{rank}"] = float(n_asym["tau"].item())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo backend required for CPU DDP tests")
def test_two_rank_ddp_stage1_stage2_and_loss_gradient_parity():
    torch.manual_seed(0)
    h_full = (torch.randn(128, 2) @ torch.randn(2, 16)).detach()
    z_full = torch.randn(128, 16)

    h_1 = h_full.clone().requires_grad_(True)
    SADLLoss()(h_1, z_full)["loss"].backward()

    z_1 = z_full.clone().requires_grad_(True)
    sig_1 = SIGRegLoss(num_slices=64, chunk_slots=4)
    sig_1_loss = sig_1(z_1, generator=torch.Generator().manual_seed(999))
    sig_1_loss.backward()

    h_1_coup = h_full.clone().requires_grad_(True)
    z_1_coup = z_full.clone().requires_grad_(True)
    SADLLoss()(
        h_1_coup,
        z_1_coup,
        output_loss=sig_1_loss.detach(),
        collapse_ref=sig_1.collapse_reference(z_1_coup),
    )["loss"].backward()
    assert z_1_coup.grad is None

    clip_full = torch.randn(4, 4, 16)
    tok_full = torch.randn(4, 3, 6, 16)
    utt_tokens = torch.randint(3, 50, (4, 3, 6))
    utt_tokens[:, :, 0] = 1
    utt_tokens[:, :, -1] = 2
    clip_end = torch.tensor([[5.0, 15.0, 25.0, 35.0]] * 4)
    utt_onset = torch.tensor([[10.0, 20.0, 30.0]] * 4)
    utt_valid = torch.ones(4, 3, dtype=torch.bool)

    n1_ref: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for use_dustbin in (True, False):
        tag = "dust" if use_dustbin else "nodust"
        c_1 = clip_full.clone().requires_grad_(True)
        t_1 = tok_full.clone().requires_grad_(True)
        n1 = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=use_dustbin)(
            clip_embed=c_1,
            token_align=t_1,
            utt_tokens=utt_tokens,
            clip_end_sec=clip_end,
            utt_onset_sec=utt_onset,
            utt_valid=utt_valid,
        )
        n1["loss"].backward()
        n1_ref[tag] = (c_1.grad.detach().clone(), t_1.grad.detach().clone(), float(n1["tau"].item()))

    c_1u_ref = clip_full.clone().requires_grad_(True)
    t_1u_ref = tok_full[:, :1].clone().requires_grad_(True)
    CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=False)(
        clip_embed=c_1u_ref,
        token_align=t_1u_ref,
        utt_tokens=utt_tokens[:, :1],
        clip_end_sec=clip_end,
        utt_onset_sec=utt_onset[:, :1],
        utt_valid=utt_valid[:, :1],
    )["loss"].backward()

    utt_valid_asym = torch.zeros_like(utt_valid)
    utt_valid_asym[2:] = True
    n_asym_ref: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for use_dustbin in (True, False):
        tag = "dust" if use_dustbin else "nodust"
        c_a = clip_full.clone().requires_grad_(True)
        t_a = tok_full.clone().requires_grad_(True)
        na = CausalNortonLoss(align_fraction=0.5, max_lookback_sec=15.0, use_dustbin=use_dustbin)(
            clip_embed=c_a,
            token_align=t_a,
            utt_tokens=utt_tokens,
            clip_end_sec=clip_end,
            utt_onset_sec=utt_onset,
            utt_valid=utt_valid_asym,
        )
        na["loss"].backward()
        n_asym_ref[tag] = (c_a.grad.detach().clone(), t_a.grad.detach().clone(), float(na["tau"].item()))

    mgr = mp.get_context("spawn").Manager()
    od = mgr.dict()
    mp.spawn(
        _ddp_suite_worker,
        args=(2, _free_port(), h_full, z_full, clip_full, tok_full, utt_tokens, clip_end, utt_onset, utt_valid, od),
        nprocs=2,
        join=True,
    )

    # 1. Stage 1 real_imu and video_only synchronized cleanly across 2 steps.
    for arm in ("real_imu", "video_only"):
        assert od[f"s1_{arm}_step_0"] == 2 and od[f"s1_{arm}_step_1"] == 2
        assert torch.allclose(od[f"s1_{arm}_w_0"], od[f"s1_{arm}_w_1"], atol=1e-6)

    # 2. Stage 2 asymmetric silent rank synchronized norton.log_scale and model weights identically
    # for both use_dustbin=True and use_dustbin=False.
    for tag in ("dust", "nodust"):
        assert od[f"s2_{tag}_log_scale_0"] == pytest.approx(od[f"s2_{tag}_log_scale_1"], abs=1e-7)
        assert torch.allclose(od[f"s2_{tag}_align_w_0"], od[f"s2_{tag}_align_w_1"], atol=1e-6)

    # 3. Exact 1-GPU vs 2-GPU gradient parity for SADL (plain & SIGReg-coupled), SIGReg,
    # and CausalNorton (dustbin, uniform, single-utterance v2u, and asymmetric all-silent rank 0).
    sadl_2 = torch.cat([od["sadl_grad_0"], od["sadl_grad_1"]], dim=0)
    sadl_coup_2 = torch.cat([od["sadl_coup_grad_0"], od["sadl_coup_grad_1"]], dim=0)
    sig_2 = torch.cat([od["sig_grad_0"], od["sig_grad_1"]], dim=0)
    assert torch.allclose(sadl_2, h_1.grad, atol=1e-6, rtol=1e-4)
    assert torch.allclose(sadl_coup_2, h_1_coup.grad, atol=1e-6, rtol=1e-4)
    assert torch.allclose(sig_2, z_1.grad, atol=1e-6, rtol=1e-4)

    for tag in ("dust", "nodust"):
        c_ref, t_ref, tau_ref = n1_ref[tag]
        norton_c2 = torch.cat([od[f"norton_{tag}_clip_grad_0"], od[f"norton_{tag}_clip_grad_1"]], dim=0)
        norton_t2 = torch.cat([od[f"norton_{tag}_tok_grad_0"], od[f"norton_{tag}_tok_grad_1"]], dim=0)
        assert od[f"norton_{tag}_tau_0"] == pytest.approx(tau_ref, abs=1e-6)
        assert torch.allclose(norton_c2, c_ref, atol=1e-5, rtol=1e-4)
        assert torch.allclose(norton_t2, t_ref, atol=1e-5, rtol=1e-4)

    assert torch.allclose(
        torch.cat([od["norton_1u_clip_grad_0"], od["norton_1u_clip_grad_1"]], dim=0),
        c_1u_ref.grad,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.allclose(
        torch.cat([od["norton_1u_tok_grad_0"], od["norton_1u_tok_grad_1"]], dim=0),
        t_1u_ref.grad,
        atol=1e-5,
        rtol=1e-4,
    )

    for tag in ("dust", "nodust"):
        ca_ref, ta_ref, tau_a_ref = n_asym_ref[tag]
        asym_c2 = torch.cat([od[f"norton_asym_{tag}_clip_grad_0"], od[f"norton_asym_{tag}_clip_grad_1"]], dim=0)
        asym_t2 = torch.cat([od[f"norton_asym_{tag}_tok_grad_0"], od[f"norton_asym_{tag}_tok_grad_1"]], dim=0)
        assert od[f"norton_asym_{tag}_tau_0"] == pytest.approx(tau_a_ref, abs=1e-6)
        assert od[f"norton_asym_{tag}_tau_1"] == pytest.approx(tau_a_ref, abs=1e-6)
        assert torch.allclose(asym_c2, ca_ref, atol=1e-5, rtol=1e-4)
        assert torch.allclose(asym_t2, ta_ref, atol=1e-5, rtol=1e-4)

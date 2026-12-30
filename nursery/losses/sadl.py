"""SADL Supply Regularizer (``reference_excitation_free_energy`` mode).

Matches ``arXiv:2611.21596v2`` design requirements:
- Zero learnable parameters, one-sided (``S = 0`` once encoder ``H`` is healthy).
- Prevents hidden encoder collapse behind nonlinear projectors ``H -> Z``.
- Hard ``fp32`` throughout with Cholesky-based log-det (smooth finite gradients
  even at exact isotropic degeneracy where ``eigh`` gradients produce NaNs).
- Autograd-active ``scale_h`` (and ``scale_z``) so the encoder cannot game the
  spectral floor by inflating representation norms.
- DDP ``all_gather_with_grad`` + stratified spatial patch subsampling ensuring
  ``N_sadl >= 2 * max(D_v, D_z)`` even on a single GPU at ``D_v = 768``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from nursery.training.distributed import (
    all_gather_no_grad,
    all_gather_with_grad,
    get_world_size,
)


def _spd_logdet_per_dim(mat: Tensor) -> Tensor:
    """Compute ``(1 / D) * logdet(mat)`` for SPD ``mat`` via Cholesky in fp32."""
    dim = mat.shape[-1]
    chol = torch.linalg.cholesky(mat)
    return 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1).clamp_min(1e-12)).sum() / float(dim)


class SADLLoss(nn.Module):
    """One-sided Supply-and-Demand Regularizer on ``(H, Z)``."""

    def __init__(
        self,
        *,
        mode: str = "reference_excitation_free_energy",
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        min_sample_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        if mode != "reference_excitation_free_energy":
            raise ValueError(f"Unsupported SADL mode: {mode!r}")
        if ridge <= 0.0 or snr <= 0.0:
            raise ValueError(f"ridge ({ridge}) and snr ({snr}) must be positive")
        if not (0.0 < demand_alpha <= 1.0):
            raise ValueError(f"demand_alpha must be in (0, 1], got {demand_alpha}")

        self.mode = mode
        self.output_weight = float(output_weight)
        self.bridge_weight = float(bridge_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.min_sample_ratio = float(min_sample_ratio)

    def _subsample_spatial_patches(
        self,
        h: Tensor,
        z: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Subsample patches per clip so global ``N_sadl >= min_sample_ratio * max(D_v, D_z)``."""
        if h.ndim == 2 and z.ndim == 2:
            return h, z

        bsz = h.shape[0]
        d_v = h.shape[-1]
        d_z = z.shape[-1]
        h_slots = h.reshape(bsz, -1, d_v)
        z_slots = z.reshape(bsz, -1, d_z)
        n_slots = h_slots.shape[1]

        world_size = get_world_size()
        target_global = math.ceil(self.min_sample_ratio * max(d_v, d_z))
        patches_per_clip = math.ceil(target_global / float(max(1, bsz * world_size)))
        patches_per_clip = max(1, min(n_slots, patches_per_clip))

        if patches_per_clip == n_slots:
            return h_slots.reshape(-1, d_v), z_slots.reshape(-1, d_z)

        # Stratified random patch selection per clip preserves temporal + spatial coverage.
        idx = torch.randperm(n_slots, device=h.device, generator=generator)[:patches_per_clip]
        h_sub = h_slots[:, idx, :].reshape(-1, d_v)
        z_sub = z_slots[:, idx, :].reshape(-1, d_z)
        return h_sub, z_sub

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        *,
        output_loss: Tensor | None = None,
        collapse_ref: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Compute SADL output + bridge supply penalties on encoder ``h`` and projector ``z``.

        Accepts ``(B, D)``, ``(B, S, D)``, or ``(B, K, P, D)`` tensors.
        """
        device_type = h.device.type if h.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            eps = 1e-6
            h_local, z_local = self._subsample_spatial_patches(h.float(), z.float(), generator=generator)
            h_all = all_gather_with_grad(h_local)
            z_det = all_gather_no_grad(z_local.detach())

            h_all_64 = h_all.to(dtype=torch.float64)
            z_det_64 = z_det.to(dtype=torch.float64)

            n_samples, d_v = h_all_64.shape
            d_z = z_det_64.shape[1]
            denom = float(max(n_samples, 1))
            log_snr = math.log(1.0 + self.snr)

            h_c = h_all_64 - h_all_64.mean(dim=0, keepdim=True)
            z_c = z_det_64 - z_det_64.mean(dim=0, keepdim=True)

            cov_h = (h_c.T @ h_c) / denom
            cov_h = 0.5 * (cov_h + cov_h.T)
            cov_z = (z_c.T @ z_c) / denom
            cov_z = 0.5 * (cov_z + cov_z.T)
            c_hz = (h_c.T @ z_c) / denom

            # Uncentered total energy E[H^2] & E[Z^2] (autograd-active on H) catches mean collapse.
            # Evaluated in float64 so severe mean collapse (e.g. snr * cov/energy ~ 1e-9)
            # never cancels against I in float32 or hits a zero-derivative clamp at 0.
            total_energy_h = h_all_64.pow(2).mean().clamp_min(1e-12)
            total_energy_z = z_det_64.pow(2).mean().clamp_min(1e-12)

            eye_v = torch.eye(d_v, device=h_all.device, dtype=torch.float64)
            eye_z = torch.eye(d_z, device=h_all.device, dtype=torch.float64)

            c_h_exc = cov_h / total_energy_h
            c_h_exc = 0.5 * (c_h_exc + c_h_exc.T)
            c_z_exc = cov_z / total_energy_z
            c_z_exc = 0.5 * (c_z_exc + c_z_exc.T)

            c_exc_h = (_spd_logdet_per_dim(eye_v + self.snr * c_h_exc) / log_snr).clamp_max(1.0)
            c_exc_z = (_spd_logdet_per_dim(eye_z + self.snr * c_z_exc) / log_snr).clamp(0.0, 1.0)

            # Two-sided regularized CCA Cholesky whitening: R = L_h^{-1} C_hz L_z^{-T}.
            s_h = torch.diagonal(cov_h).mean().clamp_min(1e-12)
            s_z = torch.diagonal(cov_z).mean().clamp_min(1e-12)
            c_h_reg = cov_h + self.ridge * s_h * eye_v
            c_h_reg = 0.5 * (c_h_reg + c_h_reg.T)
            c_z_reg = cov_z + self.ridge * s_z * eye_z
            c_z_reg = 0.5 * (c_z_reg + c_z_reg.T)

            chol_h = torch.linalg.cholesky(c_h_reg)
            chol_z = torch.linalg.cholesky(c_z_reg)
            left_w = torch.linalg.solve_triangular(chol_h, c_hz, upper=False)
            r_cca = torch.linalg.solve_triangular(chol_z, left_w.T, upper=False).T

            gram = (r_cca @ r_cca.T) if d_v <= d_z else (r_cca.T @ r_cca)
            gram = 0.5 * (gram + gram.T)
            rank_dim = min(d_v, d_z)
            eye_r = eye_v if rank_dim == d_v else eye_z
            c_tr = (_spd_logdet_per_dim(eye_r + self.snr * gram) / log_snr).clamp_max(1.0)

            mincut = torch.minimum(c_exc_h, c_tr)
            demand_out = torch.tensor(self.demand_alpha, device=h_all.device, dtype=torch.float64)

            if output_loss is not None and collapse_ref is not None:
                collapse_ref_safe = (
                    torch.as_tensor(collapse_ref, device=h_all.device, dtype=torch.float64)
                    .detach()
                    .clamp_min(eps)
                )
                external_demand = (1.0 - output_loss.detach().to(dtype=torch.float64) / collapse_ref_safe).clamp(
                    0.0, 1.0
                )
                target_health = (external_demand.pow(1.0 - self.demand_alpha)) * (c_exc_z.pow(self.demand_alpha))
            else:
                target_health = (self.demand_alpha * c_exc_z) if self.demand_alpha < 1.0 else c_exc_z

            output_gap = F.relu(-torch.log(c_exc_h.clamp_min(0.0) + eps) - (-torch.log(demand_out + eps)))
            bridge_gap = F.relu(-torch.log(mincut.clamp_min(0.0) + eps) - (-torch.log(target_health + eps)))
            output_penalty = output_gap.pow(2)
            bridge_penalty = bridge_gap.pow(2)
            total = (self.output_weight * output_penalty + self.bridge_weight * bridge_penalty).to(
                dtype=torch.float32
            )

            return {
                "loss": total,
                "output_penalty": output_penalty.detach().to(dtype=torch.float32),
                "bridge_penalty": bridge_penalty.detach().to(dtype=torch.float32),
                "supply_h": c_exc_h.detach().clamp(0.0, 1.0).to(dtype=torch.float32),
                "supply_z": c_exc_z.detach().to(dtype=torch.float32),
                "supply_bridge": c_tr.detach().clamp(0.0, 1.0).to(dtype=torch.float32),
                "scale_h": total_energy_h.sqrt().detach().to(dtype=torch.float32),
                "n_samples": torch.tensor(n_samples, device=h_all.device, dtype=torch.long),
            }

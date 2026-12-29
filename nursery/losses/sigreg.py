"""LeJEPA SIGReg: Sliced Isotropic Gaussian Regularizer (Epps-Pulley test).

Matches ``arXiv:2511.08544v3``:
- ``EppsPulley(t_max=3.0, n_points=17)`` characteristic-function L2 discrepancy
  against ``N(0, I)`` across ``num_slices = 1024`` random unit projections.
- Evaluated independently **per spatial-temporal patch slot** across the global
  batch ``N_global = B_local * world_size`` so neighboring patches on the same
  object are never forced apart.
- Scaled by the effective accumulated step batch
  ``N_effective = B_local * world_size * batch_scale`` (where ``batch_scale = grad_accum``
  in gradient-accumulated training) and computed strictly in ``fp32``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from nursery.training.distributed import (
    all_reduce_mean,
    broadcast_tensor,
    get_world_size,
)


class EppsPulley(nn.Module):
    """1D Epps-Pulley Gaussianity statistic integrated over ``[-t_max, t_max]``."""

    def __init__(self, t_max: float = 3.0, n_points: int = 17) -> None:
        super().__init__()
        if n_points < 3 or t_max <= 0.0:
            raise ValueError(f"Invalid EppsPulley grid: t_max={t_max}, n_points={n_points}")
        self.t_max = float(t_max)
        self.n_points = int(n_points)

        t = torch.linspace(0.0, self.t_max, self.n_points, dtype=torch.float32)
        dt = self.t_max / float(self.n_points - 1)
        # Even integrand on [-t_max, +t_max]: double [0, t_max], keep t=0 counted once.
        weights = torch.full((self.n_points,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t * t)

        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", weights * phi, persistent=False)

    def forward(self, x_proj: Tensor, *, batch_scale: float = 1.0) -> Tensor:
        """Compute Epps-Pulley statistic on ``x_proj`` of shape ``(B_local, ..., M)``.

        Returns tensor of shape ``(..., M)`` scaled by
        ``N_effective = B_local * world_size * batch_scale``.
        """
        if batch_scale <= 0.0:
            raise ValueError(f"batch_scale must be > 0, got {batch_scale}")
        device_type = x_proj.device.type if x_proj.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x = x_proj.float()
            n_local = x.shape[0]
            if n_local < 1:
                raise ValueError(f"EppsPulley requires non-empty batch dim, got shape {tuple(x.shape)}")
            world_size = get_world_size()
            n_effective = float(n_local * world_size) * float(batch_scale)

            # (B_local, ..., M, n_points)
            angles = x.unsqueeze(-1) * self.t
            cos_mean = all_reduce_mean(torch.cos(angles).mean(dim=0))
            sin_mean = all_reduce_mean(torch.sin(angles).mean(dim=0))

            err = (cos_mean - self.phi).pow(2) + sin_mean.pow(2)
            integral = (err * self.weights).sum(dim=-1)
            return integral * n_effective

    def collapse_reference(self, n_global: float) -> Tensor:
        """Return exact collapsed-representation Epps-Pulley value ``D(0)``."""
        err = (1.0 - self.phi).pow(2)
        return (err * self.weights).sum() * float(n_global)


class SIGRegLoss(nn.Module):
    """Per-spatial-slot Sliced Isotropic Gaussian Regularizer (LeJEPA)."""

    def __init__(
        self,
        *,
        num_slices: int = 1024,
        t_max: float = 3.0,
        n_points: int = 17,
        chunk_slots: int = 64,
    ) -> None:
        super().__init__()
        if num_slices < 1:
            raise ValueError(f"num_slices must be >= 1, got {num_slices}")
        self.num_slices = int(num_slices)
        self.chunk_slots = max(1, int(chunk_slots))
        self.epps_pulley = EppsPulley(t_max=t_max, n_points=n_points)

    def _sample_unit_directions(
        self,
        dim: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        dirs = torch.randn(dim, self.num_slices, device=device, dtype=torch.float32, generator=generator)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
        return broadcast_tensor(dirs, src=0)

    def forward(
        self,
        z: Tensor,
        *,
        generator: torch.Generator | None = None,
        batch_scale: float = 1.0,
    ) -> Tensor:
        """Compute SIGReg across batch dimension 0 independently per spatial-temporal slot.

        Accepts ``z`` of shape ``(B, D)``, ``(B, S, D)``, or ``(B, K, P, D)``.
        ``batch_scale`` scales the Epps-Pulley statistic to the full accumulated
        step batch size (e.g. ``batch_scale = grad_accum``).
        """
        if batch_scale <= 0.0:
            raise ValueError(f"batch_scale must be > 0, got {batch_scale}")
        device_type = z.device.type if z.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            z_f = z.float()
            if z_f.ndim == 2:
                z_slots = z_f.unsqueeze(1)  # (B, 1, D)
            elif z_f.ndim == 3:
                z_slots = z_f
            elif z_f.ndim == 4:
                bsz, k_frames, num_patches, dim = z_f.shape
                z_slots = z_f.reshape(bsz, k_frames * num_patches, dim)
            else:
                raise ValueError(f"Expected 2D/3D/4D z tensor, got {tuple(z_f.shape)}")
            if z_slots.shape[0] < 1:
                raise ValueError(f"SIGRegLoss requires non-empty batch dim, got shape {tuple(z.shape)}")

            _, num_slots, dim = z_slots.shape
            dirs = self._sample_unit_directions(dim, z_slots.device, generator=generator)

            # Chunk across slots to cap intermediate (B, chunk, 1024, 17) memory cleanly.
            slot_losses: list[Tensor] = []
            for start in range(0, num_slots, self.chunk_slots):
                chunk = z_slots[:, start : start + self.chunk_slots, :]  # (B, C_s, D)
                proj = torch.matmul(chunk, dirs)  # (B, C_s, M)
                stat = self.epps_pulley(proj, batch_scale=batch_scale)  # (C_s, M)
                slot_losses.append(stat.mean(dim=-1))  # (C_s,)

            return torch.cat(slot_losses, dim=0).mean()

    def collapse_reference(self, z: Tensor, *, batch_scale: float = 1.0) -> Tensor:
        """Return exact collapsed-representation SIGReg value ``D(0)`` matching ``z``'s effective batch."""
        if z.ndim not in (2, 3, 4):
            raise ValueError(f"Expected 2D/3D/4D z tensor, got {tuple(z.shape)}")
        if z.shape[0] < 1:
            raise ValueError(f"SIGRegLoss requires non-empty batch dim, got shape {tuple(z.shape)}")
        if batch_scale <= 0.0:
            raise ValueError(f"batch_scale must be > 0, got {batch_scale}")
        n_effective = float(z.shape[0] * get_world_size()) * float(batch_scale)
        return self.epps_pulley.collapse_reference(n_effective)

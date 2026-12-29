"""Distributed training helpers, differentiable collectives, and HPC thread guards."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed(backend: str | None = None) -> tuple[int, int, int]:
    """Initialize DDP when launched under ``torchrun``; otherwise run single-process.

    Returns ``(rank, world_size, local_rank)``.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not is_distributed():
        chosen = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        dist.init_process_group(backend=chosen, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def destroy_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


class _AllReduceMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        world = float(dist.get_world_size())
        out.div_(world)
        ctx.world = world
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        grad = grad_output.clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        grad.div_(ctx.world)
        return grad


def all_reduce_mean(x: Tensor) -> Tensor:
    """Differentiable mean all-reduce across DDP ranks (no-op on 1 GPU)."""
    if not is_distributed() or get_world_size() == 1:
        return x
    return _AllReduceMean.apply(x)


class _AllGatherWithGrad(torch.autograd.Function):
    """Gather ``(N_local, ...)`` across ranks with exact 1-GPU DDP gradient parity.

    Forward gathers every rank's local slice into ``(W * N_local, ...)``.
    Backward sums ``grad_output`` across all ranks and slices out the local
    rank's rows so that DDP's subsequent ``1 / W`` gradient averaging matches
    single-GPU full-batch gradients exactly (both for symmetric global losses
    like SADL and cross-rank contrastive losses like Causal Norton).
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        x_contig = x.contiguous()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        gathered = [torch.empty_like(x_contig) for _ in range(world_size)]
        dist.all_gather(gathered, x_contig)
        ctx.rank = rank
        ctx.local_size = x_contig.shape[0]
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        grad_buf = grad_output.contiguous().clone()
        dist.all_reduce(grad_buf, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.local_size
        end = start + ctx.local_size
        return grad_buf[start:end]


def all_gather_with_grad(x: Tensor) -> Tensor:
    """Gather ``(N_local, ...)`` tensors across DDP ranks with exact gradient parity."""
    world_size = get_world_size()
    if not is_distributed() or world_size == 1:
        return x
    return _AllGatherWithGrad.apply(x)


def all_gather_no_grad(x: Tensor) -> Tensor:
    """Gather ``(N_local, ...)`` tensors across DDP ranks without autograd tracking."""
    world_size = get_world_size()
    if not is_distributed() or world_size == 1:
        return x.detach()
    x_contig = x.detach().contiguous()
    gathered = [torch.empty_like(x_contig) for _ in range(world_size)]
    dist.all_gather(gathered, x_contig)
    return torch.cat(gathered, dim=0)


def broadcast_tensor(x: Tensor, src: int = 0) -> Tensor:
    """Broadcast a tensor from ``src`` rank in-place (no-op on 1 GPU)."""
    if is_distributed() and get_world_size() > 1:
        dist.broadcast(x, src=src)
    return x


def broadcast_module_params(module: torch.nn.Module, src: int = 0) -> None:
    """Synchronize all parameters and buffers of a non-DDP module from ``src``."""
    if not is_distributed() or get_world_size() == 1:
        return
    with torch.no_grad():
        for param in module.parameters():
            dist.broadcast(param.data, src=src)
        for buf in module.buffers():
            dist.broadcast(buf.data, src=src)


def all_reduce_module_grads(module: torch.nn.Module) -> None:
    """Average parameter gradients across DDP ranks for a standalone loss module."""
    world_size = get_world_size()
    if not is_distributed() or world_size == 1:
        return
    for param in module.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(float(world_size))


def barrier() -> None:
    """Synchronize all DDP ranks (no-op on 1 GPU)."""
    if is_distributed() and get_world_size() > 1:
        dist.barrier()

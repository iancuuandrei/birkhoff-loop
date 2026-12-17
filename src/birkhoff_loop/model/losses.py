"""Chunked linear cross-entropy with optional log-partition penalty."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def token_losses(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int, z_loss_weight: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unreduced CE and the summed penalty, separately for exit supervision."""
    logits = logits.reshape(-1, logits.size(-1)).float()
    ce = F.cross_entropy(logits, targets.reshape(-1), ignore_index=ignore_index, reduction="none")
    penalty = logits.new_zeros(())
    if z_loss_weight > 0.0:
        lse = torch.logsumexp(logits, dim=-1).masked_fill(targets.reshape(-1) == ignore_index, 0)
        penalty = z_loss_weight * lse.square().sum()
    return ce.view_as(targets), penalty


def _chunk_losses(h, weight, targets, ignore_index, z_loss_weight):
    return token_losses(F.linear(h, weight.to(h.dtype)), targets, ignore_index, z_loss_weight)


def chunked_token_losses(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep one scalar per token without retaining every chunk's vocabulary logits."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    h = hidden.reshape(-1, hidden.shape[-1])
    t = targets.reshape(-1)
    if h.size(0) != t.numel():
        raise ValueError("Expected one target per hidden state")
    if t.numel() <= chunk_size:
        ce, penalty = _chunk_losses(h, weight, t, ignore_index, z_loss_weight)
        return ce.view_as(targets), penalty

    use_ckpt = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
    chunks = []
    penalty = h.new_zeros((), dtype=torch.float32)
    for start in range(0, t.numel(), chunk_size):
        sl = slice(start, start + chunk_size)
        args = (h[sl], weight, t[sl], ignore_index, z_loss_weight)
        if use_ckpt:
            ce, z = checkpoint(_chunk_losses, *args, use_reentrant=False)
        else:
            ce, z = _chunk_losses(*args)
        chunks.append(ce)
        penalty = penalty + z
    return torch.cat(chunks).view_as(targets), penalty


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    """Mean over supervised tokens, with a differentiable zero for an empty mask."""
    ce, penalty = chunked_token_losses(hidden, weight, targets, chunk_size, ignore_index, z_loss_weight)
    return (ce.sum() + penalty) / (targets != ignore_index).sum().clamp_min(1)

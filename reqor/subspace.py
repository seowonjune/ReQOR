"""Numerical row span and factorized residuals (paper, Section 4)."""

from __future__ import annotations

import torch


def parse_rank(rank):
    if rank == "full":
        return rank
    if isinstance(rank, (str, int)) and str(rank).isdecimal() and int(rank) > 0:
        return int(rank)
    raise ValueError("rank must be 'full' or a positive integer")


@torch.inference_mode()
def basis(discrepancies, rank, rtol=1e-6, atol=1e-10):
    """Return the leading right singular subspace and the untruncated numerical rank.

    The cutoffs apply to Gram eigenvalues (squared singular values).
    """
    rank = parse_rank(rank)
    c = discrepancies.float()
    if c.ndim != 2 or not c.numel() or not torch.isfinite(c).all():
        raise ValueError("Expected a finite, nonempty discrepancy matrix")
    left = c.shape[0] <= c.shape[1]
    gram = c @ c.T if left else c.T @ c
    values, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
    threshold = max(atol, rtol * values[-1].item())
    available = int((values > threshold).sum().item())
    k = available if rank == "full" else min(rank, available)
    if not k:
        return c.new_empty((c.shape[1], 0)), 0
    v = vectors[:, -k:].flip(1)
    if left:
        v = (c.T @ v) / values[-k:].flip(0).sqrt()
    return torch.linalg.qr(v, mode="reduced").Q.contiguous(), available


@torch.inference_mode()
def factors(fp_weight, q_weight, fp_bias, q_bias, B):
    if fp_weight.shape != q_weight.shape:
        raise ValueError("Quantized and reference weight shapes differ")
    beta = B.new_zeros(B.size(0))
    if fp_bias is not None:
        beta += fp_bias.float()
    if q_bias is not None:
        beta -= q_bias.float()
    return {"B": B, "K": (fp_weight.float() - q_weight.float()).T @ B, "beta": beta @ B}

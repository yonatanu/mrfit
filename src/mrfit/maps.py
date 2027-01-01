from dataclasses import dataclass

import torch
from torch import Tensor

from .pd import normalize_pd


@dataclass
class Maps:
    t1: Tensor
    t2: Tensor
    pd: Tensor


def check_b1(b1):
    if b1.is_complex() or not b1.isfinite().all():
        raise ValueError("Expected finite, real b1 values in the fitted region")
    if (b1 > 2).any():
        median = b1[b1 > 0].median()
        if median > 2:
            raise ValueError(
                "B1 must be relative, with 1 for the nominal flip angle "
                f"(median of the supplied map: {median.item():.4g})"
            )


@torch.inference_mode()
def fit_volume(fit_batch, coefficients, b1, mask, rank, batch_size, device):
    """Check the inputs, fit selected voxels in batches and return CPU maps."""
    coefficients = torch.as_tensor(coefficients)
    if (
        coefficients.ndim < 2
        or coefficients.shape[0] != rank
        or not coefficients.is_complex()
    ):
        raise ValueError(
            f"Expected complex coefficients of shape ({rank}, X, Y, Z), got {tuple(coefficients.shape)}"
        )
    spatial = coefficients.shape[1:]
    coefficients = coefficients.reshape(rank, -1).T
    if b1 is not None:
        b1 = torch.as_tensor(b1, device=coefficients.device)
        if b1.shape != spatial:
            raise ValueError("B1 shape must match the spatial dimensions")
        b1 = b1.flatten()
    if mask is not None:
        mask = torch.as_tensor(mask, device=coefficients.device)
        if mask.shape != spatial or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean mask with the spatial dimensions")
        keep = mask.flatten()
        coefficients = coefficients[keep]
        if b1 is not None:
            b1 = b1[keep]
    if b1 is not None:
        check_b1(b1)
    result = torch.empty((len(coefficients), 3), dtype=torch.float32, device="cpu")
    for start in range(0, len(result), batch_size):
        sl = slice(start, start + batch_size)
        c = coefficients[sl].to(device, dtype=torch.complex64)
        values = (
            c.real.new_ones(len(c))
            if b1 is None
            else b1[sl].to(device, dtype=torch.float32)
        )
        prediction = fit_batch(c, values)
        # A nonzero background signal can have a zero norm in single precision.
        prediction[prediction[:, 2] == 0] = 0
        result[sl] = prediction.cpu()
    normalize_pd(result[:, 2])
    if mask is not None:
        full = result.new_zeros((*spatial, 3))
        full[mask.cpu()] = result
    else:
        full = result.reshape(*spatial, 3)
    return Maps(*full.unbind(-1))

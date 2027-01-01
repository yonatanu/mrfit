"""EPG simulation of an inversion-prepared FISP acquisition with gradient spoiling."""

import math

import torch
from torch import Tensor

INVERSION_TIME_MS = 15.0  # TI between the 180 deg inversion and the first TR


def rf_rotation(fa: Tensor) -> Tensor:
    """EPG RF rotation for flip angles in radians."""
    half_sq_cos = torch.cos(fa / 2) ** 2
    half_sq_sin = torch.sin(fa / 2) ** 2
    sin_fa = torch.sin(fa)
    cos_fa = torch.cos(fa)
    rows = [
        [half_sq_cos + 0j, half_sq_sin, -1j * sin_fa],
        [half_sq_sin, half_sq_cos + 0j, +1j * sin_fa],
        [-0.5j * sin_fa, +0.5j * sin_fa, cos_fa + 0j],
    ]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _apply_rf(omega: Tensor, T: Tensor) -> Tensor:
    """Apply a 3 × 3 RF rotation to each atom’s coherence states."""
    f_plus, f_minus, z = omega[:, 0], omega[:, 1], omega[:, 2]
    rows = [
        T[:, r, 0, None] * f_plus + T[:, r, 1, None] * f_minus + T[:, r, 2, None] * z
        for r in range(3)
    ]
    return torch.stack(rows, dim=1)


def _relax(omega: Tensor, e1: Tensor, e2: Tensor) -> None:
    """T1 and T2 relaxation, with recovery of Mz in the zero-order state."""
    omega[:, :2] *= e2[:, None, None]
    omega[:, 2] *= e1[:, None]
    omega[:, 2, 0] += 1 - e1


def simulate_acquisition(
    fa: Tensor,
    tr: Tensor,
    te: Tensor,
    t1: Tensor,
    t2: Tensor,
    z_ini: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return transverse echoes and final Mz. Relaxation times, TR and TE are in ms."""
    B, N = fa.shape
    omega = torch.zeros(B, 3, N + 1, dtype=torch.complex128, device=fa.device)
    echoes = torch.zeros(B, N, dtype=torch.complex128, device=fa.device)

    e1_inv = torch.exp(-INVERSION_TIME_MS / t1)
    omega[:, 2, 0] = -z_ini * e1_inv + (1 - e1_inv)

    for pn in range(N):
        e1_te = torch.exp(-te[pn] / t1)
        e2_te = torch.exp(-te[pn] / t2)
        e1_rest = torch.exp(-(tr[pn] - te[pn]) / t1)
        e2_rest = torch.exp(-(tr[pn] - te[pn]) / t2)

        # Each spoiler adds one coherence order. Only populated orders are computed.
        K = pn + 2
        w = _apply_rf(omega[:, :, :K], rf_rotation(fa[:, pn]))
        _relax(w, e1_te, e2_te)
        echoes[:, pn] = w[:, 0, 0]
        _relax(w, e1_rest, e2_rest)

        omega[:, 0, 1:K] = w[:, 0, : K - 1]
        omega[:, 1, : K - 1] = w[:, 1, 1:K]
        omega[:, 1, K - 1] = 0
        omega[:, 0, 0] = omega[:, 1, 0].conj()
        omega[:, 2, :K] = w[:, 2]

    return echoes, omega[:, 2, 0]


def simulate_fisp(
    fa_deg: Tensor,
    tr: Tensor,
    te: Tensor,
    t1: Tensor,
    t2: Tensor,
    b1: Tensor,
) -> tuple[Tensor, Tensor]:
    """Simulate both acquisitions using flip angles in degrees and relative B1."""
    fa = (fa_deg[None, :] * b1[:, None]) / 180.0 * math.pi
    ones = torch.ones(t1.shape[0], dtype=torch.complex128, device=t1.device)
    echoes_a, z_end = simulate_acquisition(fa, tr, te, t1, t2, ones)
    echoes_b, _ = simulate_acquisition(fa, tr, te, t1, t2, z_end)
    return echoes_a, echoes_b

from pathlib import Path

import torch
import triton
import triton.language as tl

from .maps import Maps, fit_volume


@triton.jit
def _match_kernel(
    x,
    atoms,
    b1_index,
    winners,
    count: tl.constexpr,
    rank: tl.constexpr,
    width: tl.constexpr,
    tile: tl.constexpr,
):
    voxel = tl.program_id(0)
    b1_row = tl.load(b1_index + voxel).to(tl.int64)
    k = tl.arange(0, width)
    signal = x + voxel * rank * 2
    xr = tl.load(signal + 2 * k, k < rank, 0)
    xi = tl.load(signal + 2 * k + 1, k < rank, 0)
    best = -1.0
    index = 0
    for offset in range(0, count, tile):
        rows = offset + tl.arange(0, tile)
        p = atoms + ((b1_row * count + rows[:, None]) * rank + k[None, :]) * 2
        inside = (rows[:, None] < count) & (k[None, :] < rank)
        ar = tl.load(p, inside, 0)
        ai = tl.load(p + 1, inside, 0)
        re = tl.sum(xr[None, :] * ar + xi[None, :] * ai, 1)
        im = tl.sum(xi[None, :] * ar - xr[None, :] * ai, 1)
        scores = tl.where(rows < count, re * re + im * im, -1.0)
        value = tl.max(scores, 0)
        index = tl.where(value > best, offset + tl.argmax(scores, 0), index)
        best = tl.maximum(value, best)
    tl.store(winners + voxel, index)


def nearest(grid, values):
    right = torch.searchsorted(grid, values.contiguous()).clamp_max(len(grid) - 1)
    left = (right - 1).clamp_min(0)
    return torch.where(
        (values - grid[left]).abs() <= (grid[right] - values).abs(), left, right
    )


class Dictionary:
    """MRF dictionary in the temporal subspace on a T1 (ms), T2 (ms), B1 grid."""

    def __init__(self, path: Path | str, device="cuda", batch_size=200000):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.basis = data.get("basis")
        grids = []
        for key in ("t1_ms", "t2_ms", "b1"):
            g = data[key].float()
            if (
                g.ndim != 1
                or not len(g)
                or not g.isfinite().all()
                or not (g.diff() > 0).all()
            ):
                raise ValueError(f"{key} must be a finite, increasing grid")
            grids.append(g.to(device))
        self.t1, self.t2, self.b1 = grids
        if self.t1.min() <= 0 or self.t2.min() <= 0 or self.b1.min() < 0:
            raise ValueError("Relaxation times must be positive and B1 nonnegative")
        atoms = data["atoms"]
        if (
            atoms.ndim != 4
            or atoms.shape[:3] != tuple(map(len, grids))
            or not atoms.is_complex()
            or not atoms.shape[-1]
        ):
            raise ValueError(
                "atoms must be complex with shape (len(t1_ms), len(t2_ms), len(b1), rank)"
            )
        self.rank = atoms.shape[-1]
        i, j = torch.where(self.t1[:, None] >= self.t2)
        if not len(i):
            raise ValueError("Dictionary has no T1 >= T2 pairs")
        self.t1, self.t2 = self.t1[i], self.t2[j]
        self.atoms = (
            atoms.to(device, torch.complex64)[i, j].transpose(0, 1).contiguous()
        )
        norms = self.atoms.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Expected finite atoms with nonzero norm for T1 >= T2")
        self.unit_atoms = self.atoms / norms

    def match_batch(self, coefficients, b1_index):
        """Return T1, T2 and PD of the best-matching atoms."""
        unit = coefficients / coefficients.norm(dim=1, keepdim=True).clamp_min(1e-20)
        idx = torch.empty(
            len(coefficients), device=coefficients.device, dtype=torch.int32
        )
        _match_kernel[(len(coefficients),)](
            torch.view_as_real(unit.contiguous()),
            torch.view_as_real(self.unit_atoms),
            b1_index.contiguous(),
            idx,
            self.unit_atoms.shape[1],
            self.rank,
            triton.next_power_of_2(self.rank),
            64,
        )
        atom = self.atoms[b1_index, idx.long()]
        pd = torch.linalg.vecdot(atom, coefficients).abs() / atom.abs().square().sum(
            dim=1
        )
        return torch.stack((self.t1[idx], self.t2[idx], pd), dim=1)

    def _fit_batch(self, coefficients, b1):
        return self.match_batch(coefficients, nearest(self.b1, b1))

    def match(self, coefficients, b1=None, mask=None) -> Maps:
        """Fit a volume in one call. PD uses the 99.9th percentile of positive fits."""
        return fit_volume(
            self._fit_batch,
            coefficients,
            b1,
            mask,
            self.rank,
            self.batch_size,
            self.atoms.device,
        )

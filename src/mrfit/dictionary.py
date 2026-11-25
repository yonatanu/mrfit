from pathlib import Path

import torch
import triton
import triton.language as tl

from .data import load_dictionary


@triton.jit
def _match_kernel(
    x,
    atoms,
    bins,
    valid,
    winners,
    count: tl.constexpr,
    rank: tl.constexpr,
    width: tl.constexpr,
    tile: tl.constexpr,
):
    voxel = tl.program_id(0)
    slab = tl.load(bins + voxel).to(tl.int64)
    k = tl.arange(0, width)
    signal = x + voxel * rank * 2
    xr = tl.load(signal + 2 * k, k < rank, 0)
    xi = tl.load(signal + 2 * k + 1, k < rank, 0)
    best = -1.0
    index = 0
    for offset in range(0, count, tile):
        rows = offset + tl.arange(0, tile)
        p = atoms + ((slab * count + rows[:, None]) * rank + k[None, :]) * 2
        inside = (rows[:, None] < count) & (k[None, :] < rank)
        ar = tl.load(p, inside, 0)
        ai = tl.load(p + 1, inside, 0)
        re = tl.sum(xr[None, :] * ar + xi[None, :] * ai, 1)
        im = tl.sum(xi[None, :] * ar - xr[None, :] * ai, 1)
        ok = tl.load(valid + rows, rows < count, 0)
        scores = tl.where(ok, re * re + im * im, -1.0)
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
    """Complex atoms on a T1 (ms), T2 (ms), relative B1 grid."""

    def __init__(self, path: Path | str, device="cuda", fixed_b1=None):
        data = load_dictionary(path)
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
        if fixed_b1 is not None:
            i = int(nearest(self.b1, self.b1.new_tensor([fixed_b1])).item())
            self.b1 = self.b1[i : i + 1]
            atoms = atoms[:, :, i : i + 1, :].contiguous()
        self.rank = atoms.shape[-1]
        self.valid = (self.t1[:, None] >= self.t2).flatten()
        if not self.valid.any():
            raise ValueError("Dictionary has no T1 >= T2 pairs")
        self.atoms = (
            atoms.permute(2, 0, 1, 3)
            .to(device, torch.complex64)
            .contiguous()
            .reshape(len(self.b1), -1, self.rank)
        )
        norms = self.atoms.norm(dim=-1, keepdim=True)
        if (
            not torch.isfinite(norms).all()
            or (norms[:, :, 0][:, self.valid] == 0).any()
        ):
            raise ValueError("Expected finite atoms with nonzero norm for T1 >= T2")
        self.unit_atoms = self.atoms / torch.where(norms > 0, norms, 1)

    def labels(self, signal, bins):
        """Return matched T1, T2 and unnormalized projection magnitude."""
        unit = signal / signal.norm(dim=1, keepdim=True).clamp_min(1e-20)
        idx = torch.empty(len(signal), device=signal.device, dtype=torch.int32)
        _match_kernel[(len(signal),)](
            torch.view_as_real(unit.contiguous()),
            torch.view_as_real(self.unit_atoms),
            bins.contiguous(),
            self.valid,
            idx,
            self.unit_atoms.shape[1],
            self.rank,
            triton.next_power_of_2(self.rank),
            64,
        )
        atom = self.atoms[bins, idx.long()]
        pd = torch.linalg.vecdot(atom, signal).abs() / atom.abs().square().sum(dim=1)
        return torch.stack(
            (self.t1[idx // len(self.t2)], self.t2[idx % len(self.t2)], pd), dim=1
        )

    @torch.inference_mode()
    def match(self, coeffs, b1=1.0, batch_size=200000):
        """Match (rank, voxels) coefficients. Return CPU maps over those voxels."""
        from .model import Maps, normalize_pd

        if coeffs.ndim != 2 or coeffs.shape[0] != self.rank or not coeffs.is_complex():
            raise ValueError(f"Expected complex ({self.rank}, voxels) coefficients")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        field = torch.as_tensor(b1).expand(coeffs.shape[1])
        if field.is_complex() or not field.isfinite().all():
            raise ValueError("Expected finite, real b1 values in the fitted region")
        out = torch.empty((coeffs.shape[1], 3))
        for start in range(0, len(out), batch_size):
            sl = slice(start, start + batch_size)
            signal = coeffs[:, sl].T.to(self.atoms.device, torch.complex64)
            bins = nearest(self.b1, field[sl].to(self.b1))
            values = self.labels(signal, bins)
            values[signal.abs().sum(1) == 0] = 0
            out[sl] = values.cpu()
        normalize_pd(out[:, 2])
        return Maps(*out.unbind(-1))

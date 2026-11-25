import argparse
from pathlib import Path

import torch

from mrfit.data import load_sequence
from mrfit.epg import simulate_atoms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", type=Path, default=Path("data/fisp-3t-sequence.pt"))
    p.add_argument(
        "--grid", choices=["native", "training", "reference"], default="native"
    )
    p.add_argument("--out", type=Path, default=Path("results/simulated.pt"))
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.chunk < 1:
        p.error("--chunk must be positive")
    data = load_sequence(args.sequence)
    schedule = [
        data[key].to(args.device, torch.float64)
        for key in ("flip_angles_deg", "interleaved_flip_angles_deg", "tr_ms", "te_ms")
    ]
    basis = data["basis"].to(args.device, torch.complex128)
    grid = data[args.grid]
    t1, t2, b1 = [
        grid[key].to(args.device, torch.float64) for key in ("t1_ms", "t2_ms", "b1")
    ]
    shape = (len(t1), len(t2), len(b1))
    atoms = torch.empty((*shape, basis.shape[1]), dtype=torch.complex64)
    rows = atoms.flatten(0, 2)
    for start in range(0, len(rows), args.chunk):
        stop = min(len(rows), start + args.chunk)
        idx = torch.arange(start, stop, device=args.device)
        i, j, k = torch.unravel_index(idx, shape)
        _, echoes = simulate_atoms(*schedule, t1[i], t2[j], b1[k])
        rows[start:stop] = (echoes @ basis.conj()).to(
            device="cpu", dtype=torch.complex64
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"atoms": atoms, **grid}, args.out)


if __name__ == "__main__":
    main()

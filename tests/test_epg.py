from pathlib import Path

import pytest
import torch

from mrfit import Matcher
from mrfit.epg import simulate_fisp


def test_bloch_isochromats():
    # Each isochromat accumulates the same spoiler phase after every TR.
    n = 50
    fa = torch.linspace(5, 75, n, dtype=torch.float64)
    tr, te = torch.full_like(fa, 12.5), torch.full_like(fa, 1.75)
    t1, t2, b1 = (
        torch.tensor(v, dtype=torch.float64)
        for v in ([650, 1150, 2800], [50, 90, 700], [0.75, 1.0, 1.13])
    )
    phase = torch.arange(256, dtype=torch.float64) * (2 * torch.pi / 256)
    spoiler = torch.exp(1j * phase)
    mz = torch.ones_like(t1[:, None])
    for echoes in simulate_fisp(fa, tr, te, t1, t2, b1):
        mz = 1 - (1 + mz) * (-15 / t1[:, None]).exp()
        xy = torch.zeros_like(mz, dtype=torch.complex128)
        for angle, duration, delay, echo in zip(fa, tr, te, echoes.T):
            a = torch.deg2rad(angle * b1[:, None])
            y = xy.imag * a.cos() - mz * a.sin()
            mz = xy.imag * a.sin() + mz * a.cos()
            xy = xy.real + 1j * y
            expected = xy.mean(1) * (-delay / t2).exp()
            torch.testing.assert_close(echo, expected, rtol=0, atol=1e-13)
            xy = xy * (-duration / t2[:, None]).exp() * spoiler
            mz = 1 + (mz - 1) * (-duration / t1[:, None]).exp()
        mz = mz.mean(1, keepdim=True)


def test_b1_scales_excitations():
    fa = torch.linspace(5, 70, 50, dtype=torch.float64)
    args = (
        torch.full_like(fa, 12.5),
        torch.full_like(fa, 1.75),
        fa[:2] + 800,
        fa[:2] + 50,
    )
    ones = torch.ones_like(fa[:2])
    torch.testing.assert_close(
        simulate_fisp(fa, *args, 0.8 * ones), simulate_fisp(fa * 0.8, *args, ones)
    )


@pytest.mark.parametrize("strength", ["3t", "7t"])
def test_network_accuracy(strength):
    trains = torch.load(
        Path(__file__).with_name("flip_angles_deg.pt"), weights_only=True
    )
    fa = trains[strength]
    tr = torch.full_like(fa, 12.5)
    tr[-1] += 1200
    rng = torch.Generator().manual_seed(0)
    t1, t2, b1 = (
        torch.empty(100, dtype=torch.float64).uniform_(lo, hi, generator=rng)
        for lo, hi in [(600, 2000), (35, 150), (0.75, 1.18)]
    )
    _, echoes = simulate_fisp(fa, tr, torch.full_like(fa, 1.75), t1, t2, b1)
    for size in ("small", "large"):
        matcher = Matcher(f"fisp-{strength}-{size}", device="cpu")
        coefficients = matcher.basis.cdouble().mH @ echoes.T
        maps = matcher.match(coefficients, b1)
        torch.testing.assert_close(maps.t1, t1.float(), atol=0, rtol=0.005)
        torch.testing.assert_close(maps.t2, t2.float(), atol=0, rtol=0.005)


def test_inversion_prepared_echo():
    fa, tr, te, t1, t2 = (
        torch.tensor([x], dtype=torch.float64) for x in (90, 12.5, 1.75, 830, 80)
    )
    echo, _ = simulate_fisp(fa, tr, te, t1, t2, torch.ones_like(t1))
    expected = -1j * (1 - 2 * torch.exp(-15 / t1)) * torch.exp(-te / t2)
    torch.testing.assert_close(echo[0], expected, rtol=0, atol=1e-14)

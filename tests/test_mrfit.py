import pytest
import torch

from mrfit import Matcher
from mrfit.model import features


@pytest.mark.parametrize("name", ["small", "large"])
def test_volume_and_flat_maps(name):
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(5, 3, 4, dtype=torch.complex64, generator=gen)
    mask = torch.rand(3, 4, generator=gen) > 0.4
    m = Matcher(name, device="cpu", batch_size=2)
    vol = m.match(x, b1=torch.full(mask.shape, 1.0), mask=mask)
    flat = m.match(x[:, mask] * torch.polar(torch.tensor(3.0), torch.tensor(0.7)))
    for key in vars(vol):
        actual = getattr(vol, key)
        assert not actual[~mask].any()
        torch.testing.assert_close(
            actual[mask], getattr(flat, key), rtol=2e-5, atol=1e-4
        )
    assert vol.pd.max() == 1


def test_empty_and_zero():
    x = torch.zeros(5, 2, dtype=torch.complex64)
    m = Matcher(device="cpu")
    assert not m.match(x).pd.any()
    assert not m.match(x, mask=torch.zeros(2, dtype=torch.bool)).t1.any()
    with pytest.raises(ValueError, match="complex"):
        m.match(x.real)


def test_features():
    x = torch.tensor([[1j, -2, 3j]])
    sig, amp = features(x)
    torch.testing.assert_close(amp, torch.tensor([14.0]).sqrt())
    torch.testing.assert_close(
        sig * amp, torch.tensor([[1.0, 0.0, 3.0, 0.0, 2.0, 0.0]])
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA matcher")
def test_classical_match(tmp_path):
    from mrfit.dictionary import Dictionary, nearest

    torch.manual_seed(21)
    atoms = torch.randn(3, 2, 3, 5, dtype=torch.complex64)
    t1 = torch.tensor([15.0, 55.0, 123.5])
    t2 = torch.tensor([10.0, 20.0])
    b1 = torch.tensor([0.7, 1.0, 1.15])
    path = tmp_path / "dict.pt"
    data = {"t1_ms": t1, "t2_ms": t2, "b1": b1, "atoms": atoms}
    torch.save(data, path)
    d = Dictionary(path)
    x = torch.randn(7, 5, dtype=torch.complex64)
    field = torch.tensor([0.2, 0.88, 0.99, 1.08, 1.5, 1.0, 0.9])
    with pytest.raises(ValueError, match="finite, real b1"):
        d.match(x.T, b1=torch.full((len(x),), float("nan")))
    invalid = x.clone()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="coefficients"):
        d.match(invalid.T)
    bins = nearest(b1, field)
    values = d.labels(x.cuda(), bins.cuda()).cpu()
    for i, (s, b) in enumerate(zip(x, bins)):
        slab = atoms[:, :, b]
        proj = (slab.conj() * s).sum(-1)
        scores = proj.abs() / slab.norm(dim=-1)
        scores[t1[:, None] < t2] = -1
        j, k = torch.unravel_index(scores.argmax(), scores.shape)
        expected = torch.stack(
            (t1[j], t2[k], proj[j, k].abs() / slab[j, k].norm().square())
        )
        torch.testing.assert_close(values[i], expected)
    torch.testing.assert_close(
        nearest(torch.tensor([0.0, 2.0]), torch.tensor([1.0])), torch.tensor([0])
    )


def test_inversion_prepared_echo():
    from mrfit.epg import simulate_atoms

    fa, tr, te, t1, t2 = (
        torch.tensor([x], dtype=torch.float64) for x in (90, 12.5, 1.75, 830, 80)
    )
    echo, _ = simulate_atoms(
        fa, torch.zeros_like(fa), tr, te, t1, t2, torch.ones_like(t1)
    )
    expected = -1j * (1 - 2 * torch.exp(-15 / t1)) * torch.exp(-te / t2)
    torch.testing.assert_close(echo[0], expected, rtol=0, atol=1e-14)


def test_pd_correction_input():
    from mrfit import correct_pd

    empty = torch.zeros(6, 7, 8)
    torch.testing.assert_close(correct_pd(empty), empty)
    with pytest.raises(ValueError, match="positive integer"):
        correct_pd(empty, 0)
    with pytest.raises(ValueError, match="2D or 3D"):
        correct_pd(torch.zeros(100))


def test_pd_correction_foreground_gain():
    pytest.importorskip("antstorch")
    from mrfit import correct_pd

    axis = torch.linspace(-1, 1, 24)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    pd = torch.where(x.square() + y.square() < 0.8, 0.5 * x.exp(), 0)
    corrected = correct_pd(pd)
    foreground = pd > 0.05
    assert corrected.isfinite().all()
    assert not corrected[~foreground].any()
    gain = pd[foreground] / corrected[foreground]
    torch.testing.assert_close(gain.median(), torch.tensor(1.0))
    assert corrected[foreground].log().std() < pd[foreground].log().std()


def test_match_with_pd_correction():
    pytest.importorskip("antstorch")
    from mrfit import correct_pd

    generator = torch.Generator().manual_seed(12)
    recon = torch.randn(5, 12, 15, dtype=torch.complex64, generator=generator)
    mask = torch.ones(12, 15, dtype=torch.bool)
    mask[:, 0] = False
    matcher = Matcher("fisp-3t-small", device="cpu")
    raw = matcher.match(recon, mask=mask)
    corrected = matcher.match(recon, mask=mask, correct_pd=True, shrink_factor=2)
    assert torch.equal(corrected.t1, raw.t1)
    assert torch.equal(corrected.t2, raw.t2)
    assert not corrected.pd[~mask].any()
    torch.testing.assert_close(corrected.pd, correct_pd(raw.pd, shrink_factor=2))


def test_phase_with_zero_first_coefficient():
    x = torch.tensor([[0, 2j, -1], [0, 0, 0]], dtype=torch.complex64)
    rotated = x * torch.polar(torch.tensor(2.0), torch.tensor(1.1))
    sig, norm = features(x)
    other, amplitude = features(rotated)
    torch.testing.assert_close(sig, other)
    torch.testing.assert_close(amplitude, 2 * norm)


def test_nonfinite_match_inputs():
    m = Matcher(device="cpu", batch_size=2)
    x = torch.ones(5, 3, dtype=torch.complex64)
    field = torch.tensor([1.0, 1.1, float("nan")])
    mask = torch.tensor([True, True, False])
    with pytest.raises(ValueError, match="finite, real b1"):
        m.match(x, field)
    x[0, 2] = float("nan")
    with pytest.raises(ValueError, match="coefficients"):
        m.match(x)
    assert m.match(x, field, mask=mask).pd.max() == 1


def test_interleaved_flip_angle_uses_b1():
    from mrfit.epg import simulate_atoms

    fa, interleaved, tr, te = (torch.tensor([v]) for v in (0.0, 90.0, 12.5, 1.75))
    t1, t2 = torch.full((2,), 830.0), torch.full((2,), 80.0)
    echoes, _ = simulate_atoms(
        fa, interleaved, tr, te, t1, t2, torch.tensor([0.0, 1.0])
    )
    assert echoes[0, 0] == 0
    assert echoes[1, 0].abs() > 0.9


def test_pd_score_without_signal():
    from mrfit import Maps
    from scripts.benchmark import score

    zero = torch.zeros(3)
    empty = Maps(zero, zero, zero)
    positive = Maps(zero, zero, torch.ones_like(zero))
    for prediction, reference, expected in (
        (empty, positive, 100.0),
        (positive, empty, None),
    ):
        metrics = score(prediction, reference)
        assert metrics["pd_relative_mae_percent"] == expected
        assert metrics["pd_relative_p99_9_percent"] == expected


def test_regional_benchmark_errors_use_full_volume_pd_scale():
    from mrfit import Maps
    from scripts.benchmark import score

    timing_ref = torch.zeros(4)
    timing_pred = torch.tensor([10.0, 20.0, 30.0, 40.0])
    pd = torch.tensor([0.0, 0.05, 0.5, 1.0])
    reference = Maps(timing_ref, timing_ref, pd)
    prediction = Maps(timing_pred, timing_pred, torch.ones(4))
    brain = torch.tensor([True, False, True, False])
    regions = {"brain": brain, "pd_foreground": pd > 0.05}
    result = score(prediction, reference, regions)

    assert result["brain"]["t1_mae_ms"] == 20
    assert result["brain"]["t1_p50_ms"] == 10
    assert result["pd_foreground"]["t2_p90_ms"] == 40
    scale = pd.double().mean().item()
    expected = 100 * abs(scale - 0.5) / 0.5
    assert result["brain"]["pd_relative_mae_percent"] == pytest.approx(expected)
    assert result["pd_foreground"]["pd_relative_p90_percent"] == pytest.approx(
        100 * abs(scale - 1)
    )

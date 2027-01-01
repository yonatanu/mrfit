import pytest
import torch

from mrfit import Matcher, correct_pd


def test_pd_correction_input():
    empty = torch.zeros(6, 7, 8)
    torch.testing.assert_close(correct_pd(empty), empty)
    with pytest.raises(ValueError, match="positive integer"):
        correct_pd(empty, 0)
    with pytest.raises(ValueError, match="2D or 3D"):
        correct_pd(torch.zeros(100))


def test_pd_correction_foreground_gain():
    pytest.importorskip("antstorch")

    axis = torch.linspace(-1, 1, 24)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    pd = torch.where(x.square() + y.square() < 0.8, 0.5 * x.exp(), 0)
    corrected = correct_pd(pd)
    foreground = pd > 0.08
    assert corrected.isfinite().all()
    assert not corrected[~foreground].any()
    gain = pd[foreground] / corrected[foreground]
    torch.testing.assert_close(gain.median(), torch.tensor(1.0))
    assert corrected[foreground].log().std() < pd[foreground].log().std()


def test_match_with_pd_correction():
    pytest.importorskip("antstorch")

    generator = torch.Generator().manual_seed(12)
    coefficients = torch.randn(5, 12, 15, dtype=torch.complex64, generator=generator)
    mask = torch.ones(12, 15, dtype=torch.bool)
    mask[:, 0] = False
    matcher = Matcher("fisp-3t-small", device="cpu")
    raw = matcher.match(coefficients, mask=mask)
    corrected = matcher.match(coefficients, mask=mask, correct_pd=True, shrink_factor=2)
    assert torch.equal(corrected.t1, raw.t1)
    assert torch.equal(corrected.t2, raw.t2)
    assert not corrected.pd[~mask].any()
    torch.testing.assert_close(corrected.pd, correct_pd(raw.pd, shrink_factor=2))


def test_pd_outlier():
    m = Matcher("fisp-3t-small", device="cpu", batch_size=256)
    c = torch.ones(5, 2500, dtype=torch.complex64)
    c[:, :1400] = 0
    c[:, -1] *= 2
    pd = m.match(c).pd
    c[:, -1] *= 100
    brighter = m.match(c).pd
    torch.testing.assert_close(pd[:-1], brighter[:-1])
    assert brighter[-1] > 100
    assert brighter[brighter > 0].kthvalue(1099).values == 1


def test_pd_threshold():
    pd = torch.full((3, 4), 0.08)
    torch.testing.assert_close(correct_pd(pd), pd)

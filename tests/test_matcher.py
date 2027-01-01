import pytest
import torch

from mrfit import Matcher


@pytest.mark.parametrize(
    "name",
    [
        "fisp-3t-small",
        "fisp-3t-large",
        "fisp-7t-small",
        "fisp-7t-large",
    ],
)
def test_volume_and_flat_maps(name):
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(5, 3, 4, dtype=torch.complex64, generator=gen)
    mask = torch.rand(3, 4, generator=gen) > 0.4
    m = Matcher(name, device="cpu", batch_size=2)
    assert m.basis.shape == (500, 5)
    torch.testing.assert_close(m.basis.mH @ m.basis, torch.eye(5, dtype=m.basis.dtype))
    b1 = torch.linspace(0.75, 1.15, 12).reshape(3, 4)
    vol = m.match(x, b1, mask)
    flat = m.match(
        x[:, mask] * torch.polar(torch.tensor(3.0), torch.tensor(0.7)), b1[mask]
    )
    for key in vars(vol):
        actual = getattr(vol, key)
        assert not actual[~mask].any()
        torch.testing.assert_close(
            actual[mask], getattr(flat, key), rtol=2e-5, atol=1e-4
        )
    assert vol.pd.max() == 1


def test_empty_and_zero():
    x = torch.zeros(5, 2, dtype=torch.complex64)
    m = Matcher("fisp-3t-small", device="cpu")
    assert not m.match(x).pd.any()
    tiny = m.match(x + 1e-30)
    assert not tiny.t1.any()
    assert not tiny.t2.any()
    assert not tiny.pd.any()
    assert not m.match(x, mask=torch.zeros(2, dtype=torch.bool)).t1.any()
    with pytest.raises(ValueError, match="complex"):
        m.match(x.real)


def test_nonfinite_match_inputs():
    m = Matcher("fisp-3t-small", device="cpu", batch_size=2)
    x = torch.ones(5, 3, dtype=torch.complex64)
    b1_map = torch.tensor([1.0, 1.1, float("nan")])
    mask = torch.tensor([True, True, False])
    with pytest.raises(ValueError, match="finite, real b1"):
        m.match(x, b1_map)
    x[0, 2] = float("nan")
    with pytest.raises(ValueError, match="coefficients"):
        m.match(x)
    assert m.match(x, b1_map, mask=mask).pd.max() == 1


def test_invalid_network_and_units():
    with pytest.raises(TypeError):
        Matcher()
    for name in ("small", "large", "fisp-3t-smal"):
        with pytest.raises(ValueError, match="Unknown network.*fisp-7t-large"):
            Matcher(name)
    m = Matcher("fisp-3t-small", device="cpu")
    c = torch.ones(5, 4, dtype=torch.complex64)
    b1 = torch.tensor([0, 1.0, 93.7, 95.0])
    with pytest.raises(ValueError, match="B1 must be relative"):
        m.match(c, b1)
    m.match(c, b1, mask=b1 <= 1)

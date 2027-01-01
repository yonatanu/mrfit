import pytest
import torch

from mrfit.dictionary import Dictionary, nearest


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA matcher")
def test_dictionary_match(tmp_path):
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
    b1_map = torch.tensor([0.2, 0.88, 0.99, 1.08, 1.5, 1.0, 0.9])
    with pytest.raises(ValueError, match="finite, real b1"):
        d.match(x.T, b1=torch.full((len(x),), float("nan")))
    invalid = x.clone()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="coefficients"):
        d.match(invalid.T)
    b1_index = nearest(b1, b1_map)
    values = d.match_batch(x.cuda(), b1_index.cuda()).cpu()
    for i, (s, b) in enumerate(zip(x, b1_index)):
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
    assert d.atoms.shape == (3, 5, 5)
    mask = torch.tensor([[True, False, True, True], [True, True, True, True]])
    coefficients = torch.zeros(5, 2, 4, dtype=x.dtype)
    coefficients[:, mask] = x.T
    b1_volume = torch.full(mask.shape, float("nan"))
    b1_volume[mask] = b1_map
    maps = d.match(coefficients, b1=b1_volume, mask=mask)
    for predicted, expected in zip((maps.t1, maps.t2, maps.pd), values.T):
        assert not predicted[~mask].any()
        if predicted is maps.pd:
            expected = expected / expected.max()
        torch.testing.assert_close(predicted[mask], expected)

import sys

import numpy as np
import pytest
import torch

from mrfit import Matcher
from scripts.fit_maps import load_inputs, main


@pytest.mark.parametrize("suffix", ["pt", "npy"])
def test_fit_maps(tmp_path, monkeypatch, suffix):
    coefficients = torch.ones(5, 2, 3, 4, dtype=torch.complex64)
    b1 = torch.full((2, 3, 4), 0.8)
    mask = torch.ones_like(b1, dtype=torch.bool)
    mask[0] = False
    path = tmp_path / f"scan.{suffix}"
    out = tmp_path / "maps"
    np.save(tmp_path / "mask.npy", mask.numpy())
    args = [
        "fit_maps.py",
        "--network",
        "fisp-3t-small",
        "--coefficients",
        str(path),
        "--out",
        str(out),
        "--mask",
        str(tmp_path / "mask.npy"),
        "--figure",
        str(tmp_path / "maps.png"),
    ]
    if suffix == "pt":
        torch.save({"coeffs": coefficients, "b1": b1}, path)
    else:
        np.save(path, coefficients.numpy())
        np.save(tmp_path / "b1.npy", b1.numpy())
        args.extend(["--b1", str(tmp_path / "b1.npy")])
    monkeypatch.setattr(sys, "argv", args)
    main()
    expected = Matcher("fisp-3t-small").match(coefficients, b1, mask)
    for key, value in vars(expected).items():
        np.testing.assert_allclose(np.load(out / f"{key}.npy"), value.numpy())
    assert (tmp_path / "maps.png").is_file()


@pytest.mark.parametrize("scan", [{"b1": torch.ones(2)}, torch.ones(5, 2)])
def test_missing_coefficients(tmp_path, scan):
    path = tmp_path / "scan.pt"
    torch.save(scan, path)
    with pytest.raises(ValueError) as error:
        load_inputs(path, None, None)
    assert str(error.value) == f"{path} does not contain the key coeffs"

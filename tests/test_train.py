import json
import sys

import pytest
import torch

from mrfit import Matcher
from scripts.train import main


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training")
def test_training_checkpoint(tmp_path, monkeypatch):
    basis = torch.eye(2, dtype=torch.complex64)
    dictionary = tmp_path / "dictionary.pt"
    out = tmp_path / "run"
    torch.save(
        {
            "atoms": basis.reshape(2, 1, 1, 2),
            "t1_ms": torch.tensor([500.0, 1200.0]),
            "t2_ms": torch.tensor([80.0]),
            "b1": torch.tensor([1.0]),
            "basis": basis,
        },
        dictionary,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--dictionary",
            str(dictionary),
            "--out",
            str(out),
            "--preset",
            "test",
            "--samples",
            "16",
            "--epochs",
            "1",
            "--seed",
            "17",
            "--eager",
        ],
    )
    main()
    path = out / "model.pt"
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["seed"] == 17 and cfg["preset"] == "test"
    assert cfg["dictionary"] == str(dictionary)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert json.loads(json.dumps(checkpoint["training"])) == cfg
    matcher = Matcher(path, device="cpu")
    torch.testing.assert_close(matcher.basis, basis)
    torch.testing.assert_close(matcher.match(basis).t2, torch.full((2,), 80.0))

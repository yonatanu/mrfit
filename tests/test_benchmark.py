import pytest
import torch

from mrfit import Maps
from scripts.benchmark import load_scan, score


def test_pd_score_without_signal():
    zero = torch.zeros(3)
    empty = Maps(zero, zero, zero)
    positive = Maps(zero, zero, torch.ones_like(zero))
    for prediction, reference, expected in (
        (empty, positive, 100.0),
        (positive, empty, None),
    ):
        metrics = score(prediction, reference)
        assert metrics["pd_mae_percent"] == expected
        assert metrics["pd_p99_9_percent"] == expected


def test_regional_benchmark_errors_use_full_volume_pd_scale():
    timing_ref = torch.zeros(4)
    timing_pred = torch.tensor([10.0, 20.0, 30.0, 40.0])
    pd = torch.tensor([0.0, 0.08, 0.5, 1.0])
    reference = Maps(timing_ref, timing_ref, pd)
    prediction = Maps(timing_pred, timing_pred, torch.ones(4))
    brain = torch.tensor([True, False, True, False])
    regions = {"brain": brain, "pd_foreground": pd > 0.08}
    result = score(prediction, reference, regions)

    assert result["brain"]["t1_mae_ms"] == 20
    assert result["brain"]["t1_p50_ms"] == 10
    assert result["pd_foreground"]["t2_p90_ms"] == 40
    scale = pd.double().mean().item()
    expected = 100 * abs(scale - 0.5) / 0.5
    assert result["brain"]["pd_mae_percent"] == pytest.approx(expected)
    assert result["pd_foreground"]["pd_p90_percent"] == pytest.approx(
        100 * abs(scale - 1)
    )


def test_benchmark_limits_measured_b1(tmp_path):
    scan = {
        "coeffs": torch.ones(5, 1, 1, 3, dtype=torch.complex64),
        "b1": torch.tensor([[[0.5, 1.0, 1.3]]]),
    }
    path = tmp_path / "fisp-3t-case.pt"
    torch.save(scan, path)
    _, b1, _ = load_scan(tmp_path, "fisp-3t", (0.7, 1.2))
    torch.testing.assert_close(b1, torch.tensor([[[0.7, 1.0, 1.2]]]))
    scan["b1"] *= 100
    torch.save(scan, path)
    with pytest.raises(ValueError, match="relative"):
        load_scan(tmp_path, "fisp-3t", (0.7, 1.2))

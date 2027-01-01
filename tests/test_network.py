import torch

from mrfit.network import LogScale, network_inputs


def test_network_inputs():
    x = torch.tensor([[1j, -2, 3j]])
    inputs, amp = network_inputs(x)
    torch.testing.assert_close(amp, torch.tensor([14.0]).sqrt())
    torch.testing.assert_close(
        inputs * amp, torch.tensor([[1.0, 0.0, 3.0, 0.0, 2.0, 0.0]])
    )


def test_phase_with_zero_first_coefficient():
    x = torch.tensor([[0, 2j, -1], [0, 0, 0]], dtype=torch.complex64)
    rotated = x * torch.polar(torch.tensor(2.0), torch.tensor(1.1))
    inputs, norm = network_inputs(x)
    other, amplitude = network_inputs(rotated)
    torch.testing.assert_close(inputs, other)
    torch.testing.assert_close(amplitude, 2 * norm)


def test_log_scale_uses_all_valid_pairs():
    # After discarding T1 < T2 pairs, T2 restarts at the minimum for every T1.
    targets = torch.tensor([[20.0, 10.0, 0.01], [30.0, 20.0, 0.1], [30.0, 30.0, 1.0]])
    scale = LogScale.from_targets(
        targets, torch.tensor([20.0, 30.0, 30.0]), torch.tensor([10.0, 30.0, 20.0])
    )
    torch.testing.assert_close(scale.decode(scale.encode(targets)), targets)
    torch.testing.assert_close(scale.encode(targets)[-1], torch.ones(3))

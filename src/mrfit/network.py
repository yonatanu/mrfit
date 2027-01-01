import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x):
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class ResMLP(nn.Module):
    def __init__(self, input_dim, hidden, depth, output_dim=3):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden)
        self.blocks = nn.ModuleList(ResidualBlock(hidden) for _ in range(depth))
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, output_dim)

    def forward(self, inputs, b1):
        x = self.in_proj(torch.cat((inputs, b1), dim=1))
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(self.out_norm(x)))


def network_inputs(coefficients):
    """Rotate the first coefficient to zero phase and scale to unit norm."""
    first = coefficients[:, :1]
    strongest = coefficients.gather(1, coefficients.abs().argmax(dim=1, keepdim=True))
    anchor = torch.where(first == 0, strongest, first)
    rotated = coefficients * torch.exp(-1j * torch.angle(anchor))
    norm = rotated.norm(dim=1, keepdim=True)
    unit = rotated / torch.where(norm > 0, norm, 1)
    return torch.cat((unit.real, unit.imag), dim=1).float(), norm[:, 0]


class LogScale:
    def __init__(self, ranges, device):
        bounds = torch.tensor(
            [ranges[k] for k in ("t1_range", "t2_range", "pd_ratio_range")],
            dtype=torch.float32,
            device=device,
        )
        if (
            not torch.isfinite(bounds).all()
            or (bounds[:, 0] <= 0).any()
            or (bounds[:, 1] < bounds[:, 0]).any()
        ):
            raise ValueError("Target ranges must be finite, positive and ordered")
        self.ranges = ranges
        self.low = bounds[:, 0]
        self.span = (bounds[:, 1] / self.low).log()

    @classmethod
    def from_targets(cls, targets, t1, t2):
        """Use the dictionary limits and trim the outer 0.001% at each end of PD ratios."""
        ratios = targets[:, 2].sort().values
        n = len(ratios)
        ranges = {
            "t1_range": (t1.min().item(), t1.max().item()),
            "t2_range": (t2.min().item(), t2.max().item()),
            "pd_ratio_range": (
                max(ratios[int(n * 1e-5)].item(), torch.finfo(ratios.dtype).tiny),
                ratios[min(n - 1, int(n * (1 - 1e-5)))].item(),
            ),
        }
        return cls(ranges, targets.device)

    def encode(self, x):
        return (
            (x.clamp_min(self.low) / self.low).log()
            / torch.where(self.span > 0, self.span, 1)
        ).clamp(0, 1)

    def decode(self, y):
        return self.low * (y * self.span).exp()

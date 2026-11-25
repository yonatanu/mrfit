from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pd import correct_pd as correct_pd_map


@dataclass
class Maps:
    t1: Tensor
    t2: Tensor
    pd: Tensor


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

    def forward(self, signature, b1):
        x = self.in_proj(torch.cat((signature, b1), dim=1))
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(self.out_norm(x)))


def features(x):
    """Remove receive phase and amplitude, retaining both quadratures."""
    first = x[:, :1]
    strongest = x.gather(1, x.abs().argmax(dim=1, keepdim=True))
    anchor = torch.where(first == 0, strongest, first)
    rotated = x * torch.exp(-1j * torch.angle(anchor))
    norm = rotated.norm(dim=1, keepdim=True)
    unit = rotated / torch.where(norm > 0, norm, 1)
    return torch.cat((unit.real, unit.imag), dim=1).float(), norm[:, 0]


def normalize_pd(pd):
    if pd.numel():
        peak = pd.max()
        if not peak.isfinite():
            raise ValueError(
                "Nonfinite fit; check the coefficients in the fitted region"
            )
        if peak > 0:
            pd.div_(peak)


class TargetScale:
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
        self.low = bounds[:, 0]
        self.span = (bounds[:, 1] / self.low).log()

    def encode(self, x):
        return (
            (x.clamp_min(self.low) / self.low).log()
            / torch.where(self.span > 0, self.span, 1)
        ).clamp(0, 1)

    def decode(self, y):
        return self.low * (y * self.span).exp()


class Matcher:
    """Predict T1 and T2 in ms and volume-normalized proton density."""

    def __init__(self, model="small", device=None, batch_size=262144, compile=False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        path = Path(model)
        name = str(model)
        if name in ("small", "large"):
            name = f"fisp-3t-{name}"
        if name in ("fisp-3t-small", "fisp-3t-large"):
            path = Path(__file__).parent / "weights" / f"{name}.pt"
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.network = ResMLP(**ck["model_kwargs"]).to(self.device).eval()
        self.network.load_state_dict(ck["model_state"])
        self.rank = (self.network.in_proj.in_features - 1) // 2
        if compile:
            self.network = torch.compile(self.network)
        self.scale = TargetScale(ck["transform"], self.device)
        self.b1_range = ck["b1_range"]
        self.batch_size = batch_size

    @torch.inference_mode()
    def match(self, recon, b1=None, mask=None, *, correct_pd=False, shrink_factor=3):
        """Fit (rank, *spatial) coefficients and return CPU maps.

        Set correct_pd=True to apply N4 to a 2D or 3D relative PD map.
        shrink_factor controls spatial sampling during the N4 fit.
        """
        recon = torch.as_tensor(recon)
        if recon.ndim < 2 or recon.shape[0] != self.rank or not recon.is_complex():
            raise ValueError(
                f"Expected complex coefficients shaped ({self.rank}, *spatial)"
            )
        spatial = recon.shape[1:]
        x = recon.reshape(self.rank, -1).T
        if b1 is not None:
            b1 = torch.as_tensor(b1, device=x.device)
            if b1.shape != spatial:
                raise ValueError("B1 shape must match the spatial dimensions")
            b1 = b1.flatten()
        if mask is not None:
            mask = torch.as_tensor(mask, device=x.device)
            if mask.shape != spatial or mask.dtype != torch.bool:
                raise ValueError("Expected a boolean mask with the spatial dimensions")
            keep = mask.flatten()
            x = x[keep]
            if b1 is not None:
                b1 = b1[keep]
        if b1 is not None and (b1.is_complex() or not b1.isfinite().all()):
            raise ValueError("Expected finite, real b1 values in the fitted region")
        result = torch.empty((len(x), 3), dtype=torch.float32)
        for start in range(0, len(x), self.batch_size):
            sl = slice(start, start + self.batch_size)
            sig, norm = features(x[sl].to(self.device, dtype=torch.complex64))
            field = (
                sig.new_ones(len(sig), 1)
                if b1 is None
                else b1[sl].to(self.device, dtype=torch.float32).reshape(-1, 1)
            )
            prediction = self.scale.decode(
                self.network(sig, field.clamp(*self.b1_range))
            )
            prediction[:, 2] *= norm
            prediction[norm == 0] = 0
            result[sl] = prediction.cpu()
        normalize_pd(result[:, 2])
        if mask is not None:
            full = result.new_zeros((*spatial, 3))
            full[mask.cpu()] = result
        else:
            full = result.reshape(*spatial, 3)
        maps = Maps(*full.unbind(-1))
        if correct_pd:
            maps.pd = correct_pd_map(maps.pd, shrink_factor, device=self.device)
        return maps

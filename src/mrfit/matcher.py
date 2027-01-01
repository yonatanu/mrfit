from pathlib import Path

import torch

from .maps import Maps, fit_volume
from .network import LogScale, ResMLP, network_inputs
from .pd import correct_pd as correct_pd_map

NETWORKS = ("fisp-3t-small", "fisp-3t-large", "fisp-7t-small", "fisp-7t-large")


class Matcher:
    """Fit T1, T2 and PD maps with a pretrained network."""

    def __init__(self, network, device=None, batch_size=262144, compile=False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        path = Path(network)
        if str(network) in NETWORKS:
            path = Path(__file__).parent / "weights" / f"{network}.pt"
        elif not path.is_file():
            names = ", ".join(NETWORKS[:-1]) + " or " + NETWORKS[-1]
            raise ValueError(
                f"Unknown network '{network}'. Choose {names}, or pass the path of a trained network."
            )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.network = ResMLP(**ck["model_kwargs"]).to(self.device).eval()
        self.network.load_state_dict(ck["model_state"])
        self.rank = (self.network.in_proj.in_features - 1) // 2
        if compile:
            self.network = torch.compile(self.network)
        self.scale = LogScale(ck["transform"], self.device)
        self.basis = ck.get("basis")
        self.b1_range = ck["b1_range"]
        self.batch_size = batch_size

    def _fit_batch(self, coefficients, b1):
        inputs, norm = network_inputs(coefficients)
        prediction = self.scale.decode(
            self.network(inputs, b1.clamp(*self.b1_range)[:, None])
        )
        prediction[:, 2] *= norm
        return prediction

    def match(
        self, coefficients, b1=None, mask=None, *, correct_pd=False, shrink_factor=3
    ) -> Maps:
        """Fit complex subspace coefficients of shape (rank, *spatial).

        B1 is relative (1 is nominal) and defaults to 1. Fit a volume in one
        call because PD is scaled by its 99.9th percentile across all positive
        fitted voxels. With correct_pd, N4 then corrects for receive shading.
        """
        maps = fit_volume(
            self._fit_batch,
            coefficients,
            b1,
            mask,
            self.rank,
            self.batch_size,
            self.device,
        )
        if correct_pd:
            maps.pd = correct_pd_map(maps.pd, shrink_factor, device=self.device)
        return maps

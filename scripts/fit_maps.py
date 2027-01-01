import argparse
from pathlib import Path

import numpy as np
import torch

from mrfit import Matcher
from mrfit.pd import PD_THRESHOLD


def load_inputs(path, b1_path, mask_path):
    b1 = None
    if path.suffix == ".pt":
        scan = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(scan, dict) or "coeffs" not in scan:
            raise ValueError(f"{path} does not contain the key coeffs")
        coefficients = scan["coeffs"]
        b1 = scan.get("b1")
    elif path.suffix == ".npy":
        coefficients = np.load(path)
    else:
        raise ValueError("Supply a .npy array or a .pt file with the key coeffs")
    if b1_path is not None:
        b1 = np.load(b1_path)
    mask = np.load(mask_path) if mask_path is not None else None
    return coefficients, b1, mask


def save_figure(volume, path, pd_threshold=PD_THRESHOLD):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    # Slice axes in the supplied array are axial, coronal, sagittal.
    axial, coronal, sagittal = (size // 2 for size in volume["t1"].shape)
    fig = plt.figure(figsize=(9, 7.8), facecolor="black")
    grid = fig.add_gridspec(
        3, 3, left=0.076, right=0.89, bottom=0.02, top=0.96, hspace=0, wspace=0
    )
    pd = volume["pd"].numpy()
    # N4 lowers the brightest PD values, so the display range follows the map.
    shown = pd[pd > pd_threshold]
    pd_max = round(float(np.percentile(shown, 99.9)), 1) if shown.size else 1.0
    planes = (
        ("Axial", np.s_[axial, ::-1, ::-1]),
        ("Sagittal", np.s_[:, ::-1, sagittal]),
        ("Coronal", np.s_[:, coronal, :]),
    )
    for row, (key, label, cmap, limit) in enumerate(
        (
            ("t1", "T1 (ms)", "jet", 5000),
            ("t2", "T2 (ms)", "jet", 250),
            ("pd", "PD (a.u.)", "gray", pd_max),
        )
    ):
        a = volume[key].numpy()
        for col, (title, plane) in enumerate(planes):
            ax = fig.add_subplot(grid[row, col])
            im = ax.imshow(
                np.ma.masked_where(pd[plane] <= pd_threshold, a[plane]),
                cmap=plt.get_cmap(cmap).with_extremes(bad="black"),
                norm=Normalize(0, limit),
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_axis_off()
            if row == 0:
                ax.set_title(title, color="white", fontsize=13, pad=5)
            if col == 0:
                ax.text(
                    -0.065,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="white",
                )
            if col == 2:
                cax = ax.inset_axes([1.04, 0.15, 0.035, 0.7])
                bar = fig.colorbar(im, cax=cax, ticks=[0, limit / 2, limit])
                bar.outline.set_visible(False)
                bar.ax.tick_params(colors="white", labelsize=10, length=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="black")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Fit T1, T2 and PD maps from subspace coefficients."
    )
    parser.add_argument(
        "--network",
        required=True,
        help="Included network name or path to a trained network",
    )
    parser.add_argument(
        "--coefficients",
        type=Path,
        required=True,
        help="Subspace coefficients, 5 × X × Y × Z (NPY or PT)",
    )
    parser.add_argument(
        "--b1", type=Path, help="Relative B1 map (NPY), overrides B1 from the PT file"
    )
    parser.add_argument(
        "--mask", type=Path, help="Boolean array of voxels to fit (NPY)"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Folder for t1.npy, t2.npy and pd.npy"
    )
    parser.add_argument(
        "--figure", type=Path, help="Save three orthogonal views of the maps"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the network for repeated fitting",
    )
    parser.add_argument("--batch-size", type=int, default=262144)
    parser.add_argument(
        "--pd-threshold",
        type=float,
        default=PD_THRESHOLD,
        help="Mask the figure at or below this PD (default 0.08)",
    )
    parser.add_argument(
        "--n4", action="store_true", help="Correct PD for receive shading with N4"
    )
    args = parser.parse_args()
    if not 0 <= args.pd_threshold <= 1:
        parser.error("--pd-threshold must lie between 0 and 1")
    try:
        matcher = Matcher(
            args.network, compile=args.compile, batch_size=args.batch_size
        )
        coefficients, b1, mask = load_inputs(args.coefficients, args.b1, args.mask)
        if args.figure and coefficients.ndim != 4:
            parser.error("--figure requires a 3D scan")
        maps = matcher.match(coefficients, b1=b1, mask=mask, correct_pd=args.n4)
    except (FileNotFoundError, ValueError, ImportError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, values in vars(maps).items():
        np.save(args.out / f"{key}.npy", values.numpy())
    if args.figure:
        save_figure(vars(maps), args.figure, args.pd_threshold)
    print(f"Saved {tuple(maps.t1.shape)} T1, T2 and PD maps to {args.out}")


if __name__ == "__main__":
    main()

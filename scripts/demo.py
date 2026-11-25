import argparse
from pathlib import Path

import torch

from mrfit import Matcher, correct_pd


def save_figure(volume, path, pd_threshold=0.05, *, mask_pd=None):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize

    shape = volume["t1"].shape
    # Slice axes in the supplied array are axial, coronal, sagittal.
    axial, coronal, sagittal = (
        round(0.41 * (shape[0] - 1)),
        shape[1] // 2,
        shape[2] // 2,
    )
    fig = plt.figure(figsize=(9, 7.8), facecolor="black")
    grid = fig.add_gridspec(
        3, 3, left=0.076, right=0.89, bottom=0.02, top=0.96, hspace=0, wspace=0
    )
    cmap = plt.get_cmap("jet").with_extremes(bad="black")
    pd = (volume["pd"] if mask_pd is None else mask_pd).numpy()
    planes = (
        ("Axial", np.s_[axial, ::-1, ::-1]),
        ("Sagittal", np.s_[:, ::-1, sagittal]),
        ("Coronal", np.s_[:, coronal, :]),
    )
    for row, (key, label, limit, ticks) in enumerate(
        (
            ("t1", "T1 (ms)", 5000, [0, 2500, 5000]),
            ("t2", "T2 (ms)", 250, [0, 125, 250]),
            ("pd", "Relative PD", 1, [0, 0.5, 1]),
        )
    ):
        a = volume[key].numpy()
        for col, (title, plane) in enumerate(planes):
            ax = fig.add_subplot(grid[row, col])
            im = ax.imshow(
                np.ma.masked_where(pd[plane] <= pd_threshold, a[plane]),
                cmap=cmap,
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
                bar = fig.colorbar(im, cax=cax, ticks=ticks)
                bar.outline.set_visible(False)
                bar.ax.tick_params(colors="white", labelsize=10, length=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="black")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=Path("data/fisp-3t-case.pt"))
    parser.add_argument("--model", default="small")
    parser.add_argument("--out", type=Path, default=Path("results/maps.pt"))
    parser.add_argument(
        "--figure", type=Path, help="Save three orthogonal views of the maps"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the network for repeated inference",
    )
    parser.add_argument("--batch-size", type=int, default=262144)
    parser.add_argument(
        "--pd-threshold",
        type=float,
        default=0.05,
        help="Blank all three maps in the figure at or below this relative PD",
    )
    parser.add_argument(
        "--correct-pd", action="store_true", help="Apply N4 bias correction to PD"
    )
    parser.add_argument(
        "--shrink-factor",
        type=int,
        default=3,
        help="Spatial shrink factor for the N4 fit",
    )
    args = parser.parse_args()
    if not 0 <= args.pd_threshold <= 1:
        parser.error("--pd-threshold must lie between 0 and 1")
    case = torch.load(args.case, map_location="cpu", weights_only=True)
    matcher = Matcher(args.model, compile=args.compile, batch_size=args.batch_size)
    volume = vars(matcher.match(case["coeffs"], b1=case.get("b1")))
    if case["coeffs"].ndim == 2 and "mask" in case:
        mask = case["mask"]
        volume = {
            key: values.new_zeros(mask.shape).masked_scatter_(mask, values)
            for key, values in volume.items()
        }
    raw_pd = volume["pd"]
    if args.correct_pd:
        volume["pd"] = correct_pd(raw_pd, args.shrink_factor, device=matcher.device)
        volume = {key: values.contiguous() for key, values in volume.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(volume, args.out)
    if args.figure:
        save_figure(volume, args.figure, args.pd_threshold, mask_pd=raw_pd)
    print(f"Saved {tuple(volume['t1'].shape)} T1, T2 and PD maps to {args.out}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def plot(result, path):
    methods = result["methods"]
    suffix = "-compiled" if "small-compiled" in methods else ""
    names = ("native", "small" + suffix, "large" + suffix)
    brain = "brain" in result.get("scoring_voxels", {})
    errors = {
        name: methods[name]["brain"] if brain else methods[name] for name in names
    }
    metrics = [("t1", "ms"), ("t2", "ms")]
    if all(errors[name].get("pd_relative_mae_percent") is not None for name in names):
        metrics.append(("pd_relative", "percent"))
    p90_available = {
        key: all(errors[name].get(f"{key}_p90_{unit}") is not None for name in names)
        for key, unit in metrics
    }
    labels = ("Native", "Small", "Large")
    colors = ("#a2adbb", "#58d7c2", "#e9b862")
    runs = [methods[name]["wall_seconds"] for name in names]
    baseline = median(runs[0])
    speed = [baseline / median(run) for run in runs]
    x = np.arange(len(names))

    fig, axes = plt.subplots(
        1, len(metrics) + 1, figsize=(3.3 * (len(metrics) + 1), 3.45), facecolor="black"
    )
    fig.subplots_adjust(left=0.039, right=0.985, top=0.73, bottom=0.11, wspace=0.24)
    title = (
        "Full-volume speedup and brain-only errors" if brain else "Full-volume fitting"
    )
    fig.text(0.03, 0.89, title, color="white", fontsize=17)
    handles = [Patch(facecolor="#cbd2da", label="Mean absolute error")]
    if any(p90_available.values()):
        handles.append(
            Patch(
                facecolor="none",
                edgecolor="#cbd2da",
                linestyle="--",
                label="90th percentile",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.985),
        ncol=2,
        labelcolor="white",
        frameon=False,
        handlelength=1.25,
        columnspacing=1.4,
    )

    for ax, title in zip(
        axes,
        (
            "Speedup (× native)",
            "T1 error (ms)",
            "T2 error (ms)",
            "Relative PD error (%)",
        ),
    ):
        ax.set_title(title, loc="left", fontsize=12, color="white")
        ax.set_facecolor("black")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#2c3138", lw=0.6)
        ax.set_xticks(x, labels)
        ax.tick_params(axis="both", length=0, colors="#cbd2da", labelsize=10, pad=4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        for spine in ax.spines.values():
            spine.set_visible(False)

    ax = axes[0]
    ax.bar(x, speed, width=0.53, color=colors)
    for i, (value, run) in enumerate(zip(speed, runs)):
        top = value
        if i > 0:
            lo, top = baseline / max(run), baseline / min(run)
            ax.vlines(i, lo, top, color="white", lw=1.2)
            ax.plot([i, i], [lo, top], "_", color="white", markersize=7)
        ax.annotate(
            f"{value:.1f}×",
            (i, top),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color="white",
            fontsize=10,
        )
    ax.set_ylim(0, max(speed) * 1.19)

    for ax, (key, unit) in zip(axes[1:], metrics):
        fmt = "%.2f" if key == "t1" else "%.3f"
        has_p90 = p90_available[key]
        means = [errors[name][f"{key}_mae_{unit}"] for name in names]
        bars = ax.bar(
            x - 0.19 if has_p90 else x,
            means,
            width=0.33 if has_p90 else 0.53,
            color=colors,
        )
        ax.bar_label(bars, fmt=fmt, padding=4, color="white", fontsize=8)
        if has_p90:
            percentiles = [errors[name][f"{key}_p90_{unit}"] for name in names]
            outlines = ax.bar(
                x + 0.19,
                percentiles,
                width=0.33,
                facecolor="none",
                edgecolor=colors,
                linestyle="--",
                linewidth=1.3,
            )
            ax.bar_label(outlines, fmt=fmt, padding=4, color="white", fontsize=8)
        ax.set_ylim(0, ax.dataLim.ymax * 1.2 or 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="black")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--out", type=Path, default=Path("results/speed-accuracy.png"))
    args = p.parse_args()
    plot(json.loads(args.results.read_text()), args.out)

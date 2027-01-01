import argparse
import gc
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from mrfit import Matcher
from mrfit.epg import simulate_fisp
from mrfit.maps import check_b1
from mrfit.pd import PD_THRESHOLD


def time_method(matcher, coefficients, b1, repeats):
    matcher.match(coefficients, b1=b1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        maps = matcher.match(coefficients, b1=b1)
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        print(f"Run {len(times)}/{repeats} took {times[-1]:.3f} s", flush=True)
    return maps, {
        "wall_seconds": times,
        "median_seconds": median(times),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def score(maps, reference, regions=None):
    pred, target = maps.pd.flatten().double(), reference.pd.flatten().double()
    positive = target > 0
    # Use the same full-volume PD scale for every scoring region.
    energy = pred.dot(pred)
    scale = pred.dot(target) / energy if energy > 0 else 0.0
    pd_error = (scale * pred[positive] - target[positive]).abs() / target[positive]
    regions = regions or {}
    errors = {region: {} for region in regions}
    for name, unit, absolute in (
        ("t1", "ms", (maps.t1 - reference.t1).abs().flatten()),
        ("t2", "ms", (maps.t2 - reference.t2).abs().flatten()),
        ("pd", "percent", pd_error),
    ):
        multiplier = 100 if name == "pd" else 1
        summarize(errors, name, unit, absolute, multiplier)
        for region, mask in regions.items():
            selected = mask[positive] if name == "pd" else mask
            summarize(errors[region], name, unit, absolute[selected], multiplier)
    return errors


def summarize(result, name, unit, absolute, multiplier):
    result[f"{name}_mae_{unit}"] = (
        multiplier * absolute.mean().item() if absolute.numel() else None
    )
    ordered = absolute.sort().values
    for label, permille in (("p50", 500), ("p90", 900), ("p99", 990), ("p99_9", 999)):
        rank = (permille * ordered.numel() + 999) // 1000
        result[f"{name}_{label}_{unit}"] = (
            multiplier * ordered[rank - 1].item() if rank else None
        )


def load_brain_mask(path, shape):
    import nibabel as nib
    import numpy as np

    values = np.asarray(nib.load(path).dataobj)
    if values.shape != tuple(shape) or not np.all((values == 0) | (values == 1)):
        raise ValueError("Expected a binary brain mask on the case grid")
    mask = torch.from_numpy((values != 0).ravel())
    if not mask.any():
        raise ValueError("The brain mask is empty")
    return mask


def load_scan(data, sequence, b1_range):
    path = data / f"{sequence}-case.pt"
    if not path.is_file():
        hint = (
            f"The 7T scan is not public. Save your own scan as {path}, with the keys coeffs and b1."
            if sequence == "fisp-7t"
            else "Extract the 3T example archive into the repository root."
        )
        raise FileNotFoundError(f"Missing {path}. {hint}")
    scan = torch.load(path, weights_only=True, map_location="cpu")
    coefficients = scan["coeffs"]
    if (
        coefficients.ndim != 4
        or not coefficients.is_complex()
        or coefficients.shape[0] != 5
    ):
        raise ValueError("Expected complex coefficients of shape (5, X, Y, Z)")
    b1 = scan.get("b1")
    if b1 is not None:
        if b1.shape != coefficients.shape[1:]:
            raise ValueError("B1 shape must match the spatial dimensions")
        check_b1(b1.flatten())
        b1 = b1.clamp(*b1_range)
    mask_path = data / f"{sequence}-brain-mask.nii.gz"
    brain = (
        load_brain_mask(mask_path, coefficients.shape[1:])
        if mask_path.exists()
        else None
    )
    return coefficients, b1, brain


SIMULATION = {
    "seed": 0,
    "signals": 30000,
    "t1_ms": [600, 2000],
    "t2_ms": [35, 150],
    "b1": [0.75, 1.18],
    "noise_percent": [0, 2, 5],
}


def simulate_signals(path, settings):
    sequence = torch.load(path, weights_only=True, map_location="cpu")
    schedule = [
        sequence[k].to("cuda", torch.float64)
        for k in ("flip_angles_deg", "tr_ms", "te_ms")
    ]
    basis = sequence["basis"].to("cuda", torch.complex128)
    generator = torch.Generator().manual_seed(settings["seed"])
    t1, t2, b1 = (
        torch.empty(settings["signals"], dtype=torch.float64).uniform_(
            *settings[key], generator=generator
        )
        for key in ("t1_ms", "t2_ms", "b1")
    )
    chunks = []
    for start in range(0, len(t1), 4096):
        sl = slice(start, start + 4096)
        _, echoes = simulate_fisp(
            *schedule, t1[sl].cuda(), t2[sl].cuda(), b1[sl].cuda()
        )
        chunks.append((echoes @ basis.conj()).cpu())
    coefficients = torch.cat(chunks)
    noise = torch.randn(
        coefficients.shape, dtype=coefficients.dtype, generator=generator
    )
    noise *= coefficients.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True)
    signals = {
        str(level): (coefficients + noise * (level / 100)).T.cfloat()
        for level in settings["noise_percent"]
    }
    return signals, t1, t2, b1


def simulation_errors(matcher, simulation):
    signals, t1, t2, b1 = simulation
    errors = {}
    for level, coefficients in signals.items():
        maps = matcher.match(coefficients, b1)
        errors[level] = {
            "t1_mae_percent": 100 * (maps.t1 / t1 - 1).abs().mean().item(),
            "t2_mae_percent": 100 * (maps.t2 / t2 - 1).abs().mean().item(),
        }
    return errors


def fit_reference(path, coefficients, b1, simulation):
    from mrfit.dictionary import Dictionary

    dictionary = Dictionary(path)
    voxels = coefficients[0].numel()
    print(
        f"Computing the fine-grid reference for {voxels:,} voxels "
        f"with {len(dictionary.t1):,} atoms per voxel",
        flush=True,
    )
    start = perf_counter()
    reference = dictionary.match(coefficients, b1)
    print(f"Fine-grid fit took {perf_counter() - start:.1f} s", flush=True)
    return reference, simulation_errors(dictionary, simulation)


def benchmark(args):
    import triton

    from mrfit.dictionary import Dictionary

    b1_range = Matcher(f"{args.sequence}-small", device="cpu").b1_range
    coefficients, b1, brain = load_scan(args.data, args.sequence, b1_range)
    for grid in ("native", "reference"):
        path = args.data / f"{args.sequence}-dictionary-{grid}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Extract the {args.sequence} sequence archive."
            )
    simulation = simulate_signals(
        args.data / f"{args.sequence}-sequence.pt", SIMULATION
    )
    reference, simulated = fit_reference(
        args.data / f"{args.sequence}-dictionary-reference.pt",
        coefficients,
        b1,
        simulation,
    )
    torch.cuda.empty_cache()
    regions = {"pd_foreground": reference.pd.flatten() > PD_THRESHOLD}
    if brain is not None:
        regions["brain"] = brain
    result = {
        "sequence": args.sequence,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "dtype": "float32",
        "spatial_shape": list(coefficients.shape[1:]),
        "voxels": reference.pd.numel(),
        "positive_reference_pd_voxels": int((reference.pd > 0).sum()),
        "b1": "scan" if b1 is not None else 1.0,
        "b1_range": b1_range,
        "warmup_full_volumes": 1,
        "timed_repeats": args.repeats,
        "network_batch_size": args.batch_size,
        "pd_threshold": PD_THRESHOLD,
        "scoring_voxels": {name: int(mask.sum()) for name, mask in regions.items()},
        "simulation": {**SIMULATION, "methods": {"reference": simulated}},
        "methods": {},
    }
    names = ["native", "small", "large"]
    if args.compile:
        names.extend(["small-compiled", "large-compiled"])
    for name in names:
        if name == "native":
            matcher = Dictionary(args.data / f"{args.sequence}-dictionary-native.pt")
        else:
            size = name.removesuffix("-compiled")
            matcher = Matcher(
                f"{args.sequence}-{size}",
                device="cuda",
                batch_size=args.batch_size,
                compile=name.endswith("-compiled"),
            )
            if matcher.b1_range != b1_range:
                raise ValueError("Both networks must cover the same B1 range")
        label = "standard dictionary" if name == "native" else name
        print(f"Warming up {label} before {args.repeats} timed runs", flush=True)
        maps, timing = time_method(matcher, coefficients, b1, args.repeats)
        result["methods"][name] = {**timing, **score(maps, reference, regions)}
        print(f"Median for {label} was {timing['median_seconds']:.3f} s", flush=True)
        del maps
        if not name.endswith("-compiled"):
            result["simulation"]["methods"][name] = simulation_errors(
                matcher, simulation
            )
        if (
            name == "small"
            and brain is not None
            and b1 is not None
            and args.sequence == "fisp-3t"
        ):
            nominal = matcher.match(
                coefficients[:, brain.reshape(coefficients.shape[1:])]
            )
            result["nominal_b1_small_brain_t2_mae_ms"] = (
                (nominal.t2 - reference.t2.flatten()[brain]).abs().mean().item()
            )
        del matcher
        gc.collect()
        torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", choices=("fisp-3t", "fisp-7t"), default="fisp-3t")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--compile", action="store_true", help="Also time compiled networks")
    p.add_argument("--batch-size", type=int, default=262144)
    args = p.parse_args()
    if args.batch_size < 1 or args.repeats < 2:
        p.error("Use a positive batch size and at least two timed runs")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    try:
        result = benchmark(args)
    except (FileNotFoundError, ValueError) as error:
        p.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

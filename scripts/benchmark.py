import argparse
import gc
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from mrfit import Matcher


def measure(matcher, x, field, repeats):
    matcher.match(x, b1=field)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        maps = matcher.match(x, b1=field)
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return maps, {
        "wall_seconds": times,
        "median_seconds": median(times),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def score(maps, reference):
    pred, target = maps.pd.flatten().double(), reference.pd.flatten().double()
    positive = target > 0
    energy = pred.dot(pred)
    scale = pred.dot(target) / energy if energy > 0 else 0.0
    pd_error = (scale * pred[positive] - target[positive]).abs() / target[positive]
    errors = {}
    for name, unit, absolute in (
        ("t1", "ms", (maps.t1 - reference.t1).abs()),
        ("t2", "ms", (maps.t2 - reference.t2).abs()),
        ("pd_relative", "percent", pd_error),
    ):
        absolute = absolute.flatten()
        multiplier = 100 if name == "pd_relative" else 1
        errors[f"{name}_mae_{unit}"] = (
            multiplier * absolute.mean().item() if absolute.numel() else None
        )
        ordered = absolute.sort().values
        for label, permille in (
            ("p50", 500),
            ("p90", 900),
            ("p99", 990),
            ("p99_9", 999),
        ):
            rank = (permille * ordered.numel() + 999) // 1000
            errors[f"{name}_{label}_{unit}"] = (
                multiplier * ordered[rank - 1].item() if rank else None
            )
    return errors


def main():
    import triton

    from mrfit.dictionary import Dictionary

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--compile", action="store_true", help="Also benchmark compiled networks"
    )
    p.add_argument("--batch-size", type=int, default=262144)
    args = p.parse_args()
    if args.batch_size < 1 or args.repeats < 2:
        p.error("Use a positive batch size and at least two timed runs")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    case = torch.load(
        args.data / "fisp-3t-case.pt", weights_only=True, map_location="cpu"
    )
    coeffs = case["coeffs"]
    if coeffs.ndim != 4:
        raise ValueError("Expected full complex (rank, x, y, z) coefficients")
    x = coeffs.flatten(1)
    if "b1" in case and case["b1"].shape != coeffs.shape[1:]:
        raise ValueError("B1 shape must match the spatial dimensions")
    field = case["b1"].reshape(-1) if "b1" in case else torch.ones(x.shape[1])
    fixed_b1 = None if "b1" in case else 1.0
    dictionary = Dictionary(
        args.data / "fisp-3t-dictionary-reference.pt", fixed_b1=fixed_b1
    )
    print("Computing fine-grid reference on the full volume", flush=True)
    reference = dictionary.match(x, b1=field)
    del dictionary
    torch.cuda.empty_cache()
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "dtype": "float32",
        "spatial_shape": list(coeffs.shape[1:]),
        "voxels": x.shape[1],
        "positive_reference_pd_voxels": int((reference.pd > 0).sum()),
        "b1": "case map" if fixed_b1 is None else fixed_b1,
        "warmup_full_volumes": 1,
        "timed_repeats": args.repeats,
        "network_batch_size": args.batch_size,
        "p90_definition": "Nearest-rank 90th percentile of absolute voxel errors over the full field of view (ms).",
        "percentile_definition": "Nearest rank; full volume for absolute T1/T2 error (ms), positive reference PD for globally scaled absolute relative PD error (%).",
        "methods": {},
    }
    names = ["native", "small", "large"]
    if args.compile:
        names.extend(["small-compiled", "large-compiled"])
    for name in names:
        if name == "native":
            matcher = Dictionary(
                args.data / "fisp-3t-dictionary-native.pt", fixed_b1=fixed_b1
            )
        else:
            model = name.removesuffix("-compiled")
            matcher = Matcher(
                model,
                device="cuda",
                batch_size=args.batch_size,
                compile=name.endswith("-compiled"),
            )
        maps, timing = measure(matcher, x, field, args.repeats)
        result["methods"][name] = {**timing, **score(maps, reference)}
        print(name, result["methods"][name], flush=True)
        del matcher, maps
        gc.collect()
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

# FISP 3T matcher card

The `fisp-3t-small` and `fisp-3t-large` matchers estimate T1, T2 and relative PD from five complex FISP coefficients per voxel and a relative transmit field (B1). This benchmark uses the supplied 220 × 220 × 220 MAGNETOM Cima.X scan and its measured B1 map. The networks clip B1 to their training range (0.70 to 1.20) and predict continuous tissue parameters. Each dictionary uses its nearest B1 grid point. All errors measure agreement with fine-grid dictionary matching on this acquisition.

## Full-volume speedup and brain-mask errors

![Full-volume fitting speedup and brain-mask errors for T1, T2 and relative PD](../benchmarks/fisp-3t-speed-accuracy.png)

Speedup is the native dictionary's median fitting time divided by each compiled model's median time over all 10,648,000 voxels. Timings come from five synchronized runs after warmup on one NVIDIA RTX A6000. Whiskers show the speedup range across model runs.

The three error panels use the 1,648,299 voxels in the supplied brain mask. FSL BET generated the mask from the magnitude of the second reconstructed coefficient (`coeffs[1]`) with `-R -f 0.4 -m`. Solid bars show mean absolute errors and dashed outlines show their 90th percentiles.

## Error percentiles where reference PD > 0.05

The table covers all 3,331,297 voxels where the uncorrected fine-grid reference PD exceeds 0.05 after normalization to a volume maximum of one. This tissue mask includes signal-bearing structures outside the brain, such as scalp. Every method uses the same voxels.

T1 and T2 errors are absolute differences in milliseconds. Relative PD error is $100|s p-r|/r$ for predicted PD $p$ and positive reference PD $r$. For both the figure and table, each method uses one least-squares scale $s$ fitted over the entire volume before scoring. The benchmark uses uncorrected PD and nearest-rank percentiles.

| Measure | Method | MAE | Median | P90 | P99 | P99.9 |
|---|---|---:|---:|---:|---:|---:|
| T1 (ms) | Native dictionary | 5.94 | 5.00 | 10.00 | 50.00 | 100.00 |
| T1 (ms) | Small | 1.87 | 1.33 | 2.56 | 16.92 | 51.79 |
| T1 (ms) | Small, compiled | 1.87 | 1.33 | 2.56 | 16.92 | 51.79 |
| T1 (ms) | Large | 1.78 | 1.32 | 2.51 | 16.20 | 48.23 |
| T1 (ms) | Large, compiled | 1.78 | 1.32 | 2.51 | 16.20 | 48.23 |
| T2 (ms) | Native dictionary | 1.257 | 0.500 | 1.500 | 12.500 | 75.000 |
| T2 (ms) | Small | 0.738 | 0.193 | 0.654 | 8.378 | 71.744 |
| T2 (ms) | Small, compiled | 0.738 | 0.193 | 0.654 | 8.378 | 71.746 |
| T2 (ms) | Large | 0.739 | 0.193 | 0.651 | 8.341 | 71.313 |
| T2 (ms) | Large, compiled | 0.739 | 0.193 | 0.651 | 8.341 | 71.313 |
| Relative PD (%) | Native dictionary | 0.532 | 0.405 | 1.037 | 2.926 | 4.986 |
| Relative PD (%) | Small | 0.234 | 0.129 | 0.355 | 2.724 | 5.154 |
| Relative PD (%) | Small, compiled | 0.234 | 0.129 | 0.355 | 2.724 | 5.154 |
| Relative PD (%) | Large | 0.230 | 0.129 | 0.349 | 2.691 | 5.082 |
| Relative PD (%) | Large, compiled | 0.230 | 0.129 | 0.349 | 2.691 | 5.082 |

## Reproduce the results

Download and extract the FISP 3T archive, including `data/fisp-3t-brain-mask.nii.gz`. Run these commands from the repository root. The benchmark fits the full volume, then scores the supplied brain mask and the reference-PD threshold mask.

```bash
python scripts/benchmark.py --compile --repeats 5 --out results/benchmark.json
python scripts/plot_benchmark.py --results results/benchmark.json --out results/speed-accuracy.png
```

The benchmark record contains the unrounded measurements, timing runs and software versions. Each method's `brain` and `pd_foreground` entries give the figure and table errors, respectively. [Benchmark record](../benchmarks/fisp-3t-full.json) · [Data download](../README.md#download-the-fisp-3t-data)

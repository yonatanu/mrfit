# FISP 3T matcher card

The `fisp-3t-small` and `fisp-3t-large` matchers estimate T1, T2 and relative PD from five complex FISP coefficients per voxel and a relative transmit field (B1). This benchmark uses the supplied 220 × 220 × 220 MAGNETOM Cima.X scan and its measured B1 map. The networks clip B1 to their training range (0.70 to 1.20) and predict continuous tissue parameters. Each dictionary uses its nearest B1 grid point. All errors measure agreement with fine-grid dictionary matching on this acquisition.

## Full-volume speedup and brain-mask errors

![Full-volume fitting speedup and brain-mask errors for T1, T2 and relative PD](../benchmarks/fisp-3t-speed-accuracy.png)

Speedup is the native dictionary's median fitting time divided by each compiled model's median time over all 10,648,000 voxels. Timings come from five synchronized runs after warmup on one NVIDIA RTX A6000. Whiskers show the speedup range across model runs.

The three error panels use the 1,665,069 voxels in the supplied brain mask. FSL BET generated the mask from the magnitude of the second reconstructed coefficient (`coeffs[1]`) with `-R -f 0.4 -m`. Solid bars show mean absolute errors and dashed outlines show their 90th percentiles.

## Error percentiles where reference PD > 0.05

The table covers all 3,937,064 voxels where the uncorrected fine-grid reference PD exceeds 0.05 after normalization to a volume maximum of one. This tissue mask includes signal-bearing structures outside the brain, such as scalp. Every method uses the same voxels.

T1 and T2 errors are absolute differences in milliseconds. Relative PD error is $100|s p-r|/r$ for predicted PD $p$ and positive reference PD $r$. For both the figure and table, each method uses one least-squares scale $s$ fitted over the entire volume before scoring. The benchmark uses uncorrected PD and nearest-rank percentiles.

| Measure | Method | MAE | Median | P90 | P99 | P99.9 |
|---|---|---:|---:|---:|---:|---:|
| T1 (ms) | Native dictionary | 6.47 | 5.00 | 10.00 | 50.00 | 100.00 |
| T1 (ms) | Small | 2.09 | 1.36 | 2.73 | 20.83 | 59.76 |
| T1 (ms) | Small, compiled | 2.09 | 1.36 | 2.73 | 20.83 | 59.76 |
| T1 (ms) | Large | 1.95 | 1.32 | 2.57 | 20.45 | 54.95 |
| T1 (ms) | Large, compiled | 1.95 | 1.32 | 2.57 | 20.45 | 54.95 |
| T2 (ms) | Native dictionary | 1.617 | 0.500 | 1.500 | 20.000 | 125.000 |
| T2 (ms) | Small | 0.965 | 0.193 | 0.784 | 11.447 | 126.579 |
| T2 (ms) | Small, compiled | 0.965 | 0.193 | 0.784 | 11.447 | 126.579 |
| T2 (ms) | Large | 0.966 | 0.193 | 0.781 | 11.452 | 127.042 |
| T2 (ms) | Large, compiled | 0.966 | 0.193 | 0.781 | 11.451 | 127.042 |
| Relative PD (%) | Native dictionary | 0.527 | 0.395 | 1.033 | 2.872 | 5.472 |
| Relative PD (%) | Small | 0.211 | 0.124 | 0.333 | 2.283 | 5.547 |
| Relative PD (%) | Small, compiled | 0.211 | 0.124 | 0.333 | 2.283 | 5.547 |
| Relative PD (%) | Large | 0.208 | 0.123 | 0.326 | 2.262 | 5.487 |
| Relative PD (%) | Large, compiled | 0.208 | 0.123 | 0.326 | 2.262 | 5.487 |

## Reproduce the results

Download and extract the FISP 3T archive, including `data/fisp-3t-brain-mask.nii.gz`. Run these commands from the repository root. The benchmark fits the full volume, then scores the supplied brain mask and the reference-PD threshold mask.

```bash
python scripts/benchmark.py --compile --repeats 5 --out results/benchmark.json
python scripts/plot_benchmark.py --results results/benchmark.json --out results/speed-accuracy.png
```

The benchmark record contains the unrounded measurements, timing runs and software versions. Each method's `brain` and `pd_foreground` entries give the figure and table errors, respectively. [Benchmark record](../benchmarks/fisp-3t-full.json) · [Data download](../README.md#download-the-fisp-3t-data)

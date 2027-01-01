# Performance

## Accuracy in simulated signals

For the 3T sequence we simulated 30,000 signals with independently and uniformly sampled T1 (600–2000 ms), T2 (35–150 ms) and B1 (0.75–1.18) between the grid points, and added complex Gaussian noise in coefficient space (seed 0). The noise level is the norm of the noise relative to the norm of the signal. The table shows mean absolute percentage errors against the simulated T1 and T2.

| Method | T1, no noise | T2, no noise | T1, 2% noise | T2, 2% noise |
|---|---:|---:|---:|---:|
| Standard dictionary | 0.43% | 0.76% | 1.43% | 1.75% |
| Fine-grid dictionary | 0.11% | 0.31% | 1.37% | 1.61% |
| Small network | 0.01% | 0.01% | 1.37% | 1.58% |
| Large network | 0.01% | 0.01% | 1.37% | 1.58% |

Without noise the error of a dictionary is given by its grid. The networks interpolate and are more accurate. At 2% noise, the networks and the fine-grid dictionary have similar errors.

## Accuracy in vivo

We compared all methods with fine-grid dictionary matching (637 × 701 values of T1 and T2). The fine grid has a T1 step of 5 ms in tissue, and its rounding error of about 1.3 ms is included in the values below. All methods use the same B1 map, limited to the range of the networks. PD is compared after scaling each map to the reference by least squares.

| Scan | Method | T1 error | T2 error | PD error |
|---|---|---:|---:|---:|
| 3T, 1 mm | Standard dictionary | 6.89 ms | 1.33 ms | 0.46% |
|  | Small network | 2.02 ms | 0.53 ms | 0.14% |
|  | Large network | 1.89 ms | 0.53 ms | 0.14% |
| 7T, 0.5 mm | Standard dictionary | 5.86 ms | 0.84 ms | 0.42% |
|  | Small network | 1.75 ms | 0.62 ms | 0.23% |
|  | Large network | 1.68 ms | 0.60 ms | 0.22% |

![Speedup and brain errors at 3T](../benchmarks/fisp-3t-speed-accuracy.png)

![Speedup and brain errors at 7T](../benchmarks/fisp-7t-speed-accuracy.png)

Whiskers show the range of speedups across runs. The bars show the mean absolute error, the dashed outlines the 90th percentile, and the networks are compiled. The values in the table are mean absolute errors in the brain (1.7 million voxels at 3T, 14.5 million at 7T). The brain mask at 3T comes from FSL BET applied to the magnitude of the second coefficient (`-R -f 0.4 -m`).

The [3T record](../benchmarks/fisp-3t-full.json) and [7T record](../benchmarks/fisp-7t-full.json) report full-volume errors, brain errors and whole-head errors (uncorrected fine-grid PD above 0.08). Both records also include simulations at 0%, 2% and 5% noise for their respective sequences. Percentiles use nearest rank. For predicted PD $p$ and positive reference PD $r$, the error is $100|sp-r|/r$ with one least-squares scale $s$ per method fitted over the full volume.

## Fitting time

| Method | 220³ voxels | 440³ voxels | GPU memory (220³) |
|---|---:|---:|---:|
| Standard dictionary | 12.3 s | 96.9 s | 0.14 GiB |
| Small network | 1.6 s | 13.1 s | 0.78 GiB |
| Small network, compiled | 1.2 s | 9.1 s | 1.03 GiB |
| Large network | 3.8 s | 31.1 s | 1.54 GiB |
| Large network, compiled | 3.5 s | 28.4 s | 2.04 GiB |

Times are medians of five runs on one RTX A6000, after one run that is not counted. They include transfers between CPU and GPU. Loading, compilation, N4 and scoring are outside the timed interval. Dictionary matching is an exhaustive search over the standard dictionary (160 × 176 values of T1 and T2) at the nearest B1 value, in single precision, with a GPU kernel written for this package.

## Repeat the measurements

The benchmark takes about 6 minutes at 3T and 47 minutes at 7T. Most of this time is dictionary matching.

Extract the [3T example](../README.md#fit-the-example-scan) and the [3T sequence archive](training.md), and run

```bash
python scripts/benchmark.py --compile --out results/benchmark.json
python scripts/plot_benchmark.py --results results/benchmark.json --out results/speed-accuracy.png
```

The 7T scan is not public. To measure your own 7T scan, save the coefficients and B1 as `data/fisp-7t-case.pt` (keys `coeffs` and `b1`) and, if you have one, the brain mask as `data/fisp-7t-brain-mask.nii.gz`. Then add `--sequence fisp-7t`.

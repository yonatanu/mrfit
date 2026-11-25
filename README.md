# MRFit: fast dictionary matching for MR fingerprinting

MRFit estimates T1, T2 and relative proton density (PD) from reconstructed magnetic resonance fingerprinting (MRF) coefficients and an optional relative transmit field map ($B_1$). MRFit supports training on your own dictionary for a different acquisition or temporal basis.

![Full-volume small-model T1, T2 and relative PD maps in axial, sagittal and coronal views](benchmarks/fisp-3t-maps.png)

![Full-volume speedup and errors in T1, T2, and relative PD for classical matching and compiled MRFit models](benchmarks/fisp-3t-speed-accuracy.png)

## Install

Run these commands from the repository root. Pretrained inference runs on CPU or CUDA. Training and classical matching use Triton on an NVIDIA GPU under Linux.

```bash
mamba env create -f environment.yml
mamba activate mrfit
python -m pip install -e '.[examples]'
```

## Download the FISP 3T data

The [FISP 3T archive on Google Drive](https://drive.google.com/file/d/1Xxni-5h9kqJHIHzn9-Yb2tgab9Sps6TM/view?usp=sharing) is 2.42 GiB. From the repository root, run the commands below to download, verify, and extract it.

```bash
curl -fL 'https://drive.usercontent.google.com/download?id=1Xxni-5h9kqJHIHzn9-Yb2tgab9Sps6TM&export=download&confirm=t' -o mrfit-fisp-3t.zip &&
  echo 'e8efa972709567f5e218850abac64b9c029d3c01045b18585d8cada752fc7195  mrfit-fisp-3t.zip' | sha256sum -c - &&
  unzip mrfit-fisp-3t.zip
```

| File under `data/` | Contents |
|---|---|
| `fisp-3t-case.pt` | Five complex coefficients per voxel (`coeffs[5, 220, 220, 220]`) and the measured relative transmit field on the same grid (`b1[220, 220, 220]`). |
| `fisp-3t-dictionary-native.pt` | Classical baseline dictionary, 160 × 176 × 51 T1/T2/b1 grid, b1 from 0.70 to 1.20. |
| `fisp-3t-dictionary-training.pt` | Dictionary used to label training examples, 319 × 351 × 100, b1 from 0.70 to 1.20. |
| `fisp-3t-dictionary-reference.pt` | Fine-grid dictionary used to score predictions, 637 × 701 × 101, b1 from 0.70 to 1.30. |
| `fisp-3t-sequence.pt` | Flip-angle and timing schedules, the 500 × 5 complex subspace `basis`, and grids for all three dictionaries. |

For inference alone, `unzip mrfit-fisp-3t.zip data/fisp-3t-case.pt` suffices. The demo and benchmark read the measured b1 map from the case file. For reconstructions without a map, MRFit uses nominal b1 = 1.

## Run a pretrained model

```bash
python scripts/demo.py --model fisp-3t-small --out results/maps.pt --figure results/maps.png
python scripts/demo.py --model fisp-3t-large --out results/maps-large.pt
```

The script saves full-volume T1 and T2 maps in milliseconds and relative PD scaled to a maximum of 1. Add `--figure` to save a figure like the one at the top of this README. The display cutoff (`--pd-threshold`, default 0.05) applies only to the figure.

For a reconstruction in memory, pass a complex tensor shaped `(rank, *spatial)`. The optional b1 map and boolean mask have shape `spatial`. The pretrained networks expect coefficients in the supplied basis and its original coefficient order. The basis is supplied in `fisp-3t-sequence.pt`.

```python
import torch
from mrfit import Matcher

case = torch.load("data/fisp-3t-case.pt", map_location="cpu", weights_only=True)
recon, b1_map = case["coeffs"], case["b1"]
matcher = Matcher("fisp-3t-small")  # also the default
maps = matcher.match(recon, b1=b1_map)
t1_ms, t2_ms, relative_pd = maps.t1, maps.t2, maps.pd
```

For repeated inference, reuse `Matcher(compile=True)` to compile the network on its first call. The demo also accepts `--compile` and `--batch-size`.

### Optional PD bias correction

To reduce smooth intensity shading in relative PD, install the ANTsTorch extra and enable N4 in the demo.

```bash
python -m pip install -e '.[pd]'
python scripts/demo.py --model fisp-3t-small --correct-pd --shrink-factor 3 --out results/maps-n4.pt --figure results/maps-n4.png
```

Correction is off by default. N4 estimates the field where the original relative PD exceeds 0.05. The shrink factor (default 3) controls the sampling along each spatial axis during the fit. MRFit applies the field to the full PD map and sets its median gain in the foreground to one. Corrected PD can exceed one. T1 and T2 use the original fit. Enable it on a 2D or 3D reconstruction in Python with the same options.

```python
maps = matcher.match(recon, b1=b1_map, correct_pd=True, shrink_factor=3)
```

## Full-volume benchmark

```bash
python scripts/benchmark.py --compile --repeats 5 --out results/benchmark.json
python scripts/plot_benchmark.py --results results/benchmark.json --out results/speed-accuracy.png
```

To redraw the chart on CPU from the included measurements, pass `--results benchmarks/fisp-3t-full.json` to the plotting script.

We ran this benchmark on one NVIDIA RTX A6000. Each method fitted all **10,648,000 voxels** of the FISP 3T example using its measured b1 map. The table reports the median and range of five synchronized runs after one full-volume warmup per method. Running the script measures timing and peak memory on your own GPU. Timing includes transfers from CPU coefficients to GPU and back to CPU maps. Loading, compilation, reference generation and scoring are outside the timed interval. Peak memory includes the model weights or dictionary resident on the GPU.

| Method | Median time (s) | Range (s) | Peak GPU (MiB) | T1 MAE (ms) | T2 MAE (ms) | PD relative MAE |
|---|---:|---:|---:|---:|---:|---:|
| Native dictionary | 16.082 | 16.071 to 16.101 | 152 | 5.58 | 1.100 | 0.461% |
| Small | 1.545 | 1.541 to 1.554 | 794 | 1.72 | 0.586 | 0.168% |
| Small, compiled | 1.120 | 1.103 to 1.530 | 1,050 | 1.72 | 0.586 | 0.168% |
| Large | 3.818 | 3.790 to 3.832 | 1,568 | 1.63 | 0.578 | 0.162% |
| Large, compiled | 3.512 | 3.478 to 3.531 | 2,080 | 1.63 | 0.578 | 0.162% |

The chart compares the native dictionary with both compiled models. Speedup is the ratio of median fitting times. Whiskers show the range across timed model runs. Solid bars show mean errors and dashed outlines show the 90th percentile (nearest rank). T1 and T2 use absolute errors in milliseconds across all voxels. The reference is classical matching on the fine grid, with continuous predictions for MRFit. The networks clip b1 to their training range (0.70 to 1.20), and each dictionary uses its nearest b1 grid point. PD errors are absolute relative differences (%) over voxels with positive reference PD, after fitting one global scale factor. The display threshold has no role in scoring. Individual timings and software versions are in [the benchmark record](benchmarks/fisp-3t-full.json).

## Train on a dictionary

A dictionary is a `torch.save` file containing four tensors.

| Key | Contents |
|---|---|
| `atoms` | Complex subspace fingerprints shaped `(len(t1_ms), len(t2_ms), len(b1), rank)`. Keep the simulated amplitudes so the matcher can estimate PD. |
| `t1_ms`, `t2_ms` | Increasing positive T1 and T2 grids in milliseconds. Matching considers atoms with T1 ≥ T2. |
| `b1` | Increasing relative transmit field grid. A single value is supported. |

Start with a short run to check your setup. Each run takes a new output directory and saves the settings, seed and final weights.

```bash
python scripts/train.py --dictionary data/fisp-3t-dictionary-training.pt --recipe smoke --out results/smoke --eager
python scripts/demo.py --model results/smoke/model.pt --out results/smoke-maps.pt
```

For the full recipe, run either of the following. Substitute your own dictionary path to train on another sequence.

```bash
python scripts/train.py --dictionary data/fisp-3t-dictionary-training.pt --recipe small --out results/small --seed 0
python scripts/train.py --dictionary data/fisp-3t-dictionary-training.pt --recipe large --out results/large --seed 0
```

The classical dictionary matcher acts as the teacher. At the start of each run, the script samples dictionary atoms, adds complex noise, and uses the matcher to label each fingerprint with T1, T2 and PD. It keeps the labeled set in GPU memory and reshuffles it each epoch. Use `--samples` to set the number of fingerprints.

| Recipe | Synthetic fingerprints | Epochs | Batch size |
|---|---:|---:|---:|
| `smoke` | 65,536 | 6 | 4,096 |
| `small` | 320 million | 240 | 65,536 |
| `large` | 160 million | 120 | 65,536 |

Three quarters of the samples have noise-to-signal norm ratios between 0 and 0.3, and the rest between 0.3 and 1.5. The full recipes use AdamW (learning rate 0.0005, weight decay 0.01), four warmup epochs and cosine decay. The run stops at the specified epoch and saves `model.pt`. No validation case is required. The five-coefficient small recipe holds about 17 GiB of features and labels on the GPU before optimizer, shuffling and temporary allocations. Use `--epochs` to change the number of passes through the set.

### Model and loss

MRFit fits each voxel independently with a residual MLP. For the supplied 3T data, the model takes the real and imaginary parts of five phase-corrected, unit-norm coefficients, plus b1, for 11 inputs in total. The small model has three residual blocks of width 256. The large model has four of width 512. Each block uses layer normalization and two linear layers with a SiLU activation between them.

The three outputs encode T1, T2 and the ratio of PD to fingerprint norm on normalized log scales. Training averages the T1 and T2 Huber losses and adds the PD-ratio Huber loss with weight 0.1. All three use a threshold of 0.005.

### Why learn the matcher’s labels?

At the measured b1, the matcher chooses the atom with the largest absolute complex cosine similarity to the observed fingerprint. Noise can move a fingerprint across a boundary between two atoms. Labeling that noisy input with the matcher’s answer teaches the network which side of the boundary it landed on.

Training on the tissue parameters used to *generate* the fingerprint answers a different question. When several tissues could explain an observation, the estimate depends on how often each tissue was sampled, how noise was simulated, and which loss was used. Squared error favors a conditional mean. A MAP estimate would instead select the most probable tissue under a specified prior and noise model. We can sample noise to cover a range of inputs without assuming that the simulation gives the correct posterior for a reconstructed scan. In an earlier experiment with 160 million synthetic fingerprints, we compared continuous predictions with fine-grid matching on four held-out cases. T1 MAE was 2.59 ms with matcher labels and 82.98 ms with the generating tissue labels.

### Why predict PD from a unit-norm fingerprint?

For a measured fingerprint $s$ and its matched dictionary atom $a$, the fitted amplitude is $\mathrm{PD}=|a^H s|/\lVert a\rVert^2$. Doubling the signal doubles this amplitude and leaves the winning atom unchanged. The ratio $\mathrm{PD}/\lVert s\rVert$ therefore depends only on fingerprint shape and b1. It accounts for how much signal the chosen tissue produces per unit PD and how closely the fingerprint matches the atom.

The network sees the phase-aligned, unit-norm fingerprint and b1, and predicts this ratio alongside T1 and T2. MRFit multiplies the ratio by the measured norm, sets zero-signal voxels to zero, then divides the PD map by its volume maximum to report relative PD.

## Regenerate a dictionary

```bash
python scripts/simulate.py --sequence data/fisp-3t-sequence.pt --grid native --out results/fisp-3t-dictionary-native.pt
```

Use `--grid training` or `--grid reference` for the denser grids. The simulator uses a 180° inversion, a 15 ms inversion time and a 500-TR spoiled FISP schedule. The sequence file stores `flip_angles_deg` and `interleaved_flip_angles_deg` in degrees, and `tr_ms` and `te_ms` in milliseconds. The EPG simulation chains two acquisitions, carries longitudinal magnetization into the second, and projects its echoes with `echoes @ basis.conj()`. Reduce `--chunk` if GPU memory is limited.

## Run the checks

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Appendix: full-volume error percentiles

Absolute voxelwise errors against fine-grid matching on the 3T example. T1 and T2 include all 10,648,000 voxels. Relative PD uses the 10,485,605 voxels with positive reference PD after fitting one global scale. Percentiles use nearest rank.

| Measure | Method | Median | P90 | P99 | P99.9 |
|---|---|---:|---:|---:|---:|
| T1 (ms) | Native dictionary | 5.00 | 10.00 | 50.00 | 100.00 |
| T1 (ms) | Small | 1.28 | 2.43 | 12.96 | 47.70 |
| T1 (ms) | Small, compiled | 1.28 | 2.43 | 12.96 | 47.70 |
| T1 (ms) | Large | 1.27 | 2.39 | 11.74 | 41.21 |
| T1 (ms) | Large, compiled | 1.27 | 2.39 | 11.74 | 41.21 |
| T2 (ms) | Native dictionary | 0.500 | 1.000 | 10.500 | 65.000 |
| T2 (ms) | Small | 0.173 | 0.476 | 6.108 | 66.991 |
| T2 (ms) | Small, compiled | 0.173 | 0.476 | 6.108 | 66.991 |
| T2 (ms) | Large | 0.173 | 0.474 | 5.952 | 63.946 |
| T2 (ms) | Large, compiled | 0.173 | 0.474 | 5.952 | 63.946 |
| Relative PD (%) | Native dictionary | 0.363 | 0.910 | 1.935 | 4.224 |
| Relative PD (%) | Small | 0.113 | 0.284 | 1.294 | 4.573 |
| Relative PD (%) | Small, compiled | 0.113 | 0.284 | 1.294 | 4.573 |
| Relative PD (%) | Large | 0.111 | 0.278 | 1.193 | 4.336 |
| Relative PD (%) | Large, compiled | 0.111 | 0.278 | 1.193 | 4.336 |

## License

The MRFit code and all pretrained models are available under the [MIT License](LICENSE). The FISP 3T example ZIP, including the scan, measured b1 map, dictionaries and sequence file, is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing the data, credit the MRFit repository, link to the license, and indicate any changes.

### How to cite

If you use MRFit in a publication, please cite the [MRFit repository](./). If you use the example dataset, you can acknowledge it as follows.

> We used the MRFit 3T example dataset from the [MRFit repository](./).

## Supported sequences

- **FISP 3T**. Acquisition and reconstruction methods are described in [Cao et al., 2022](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.29194) and [Urman et al., 2026](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.70500).

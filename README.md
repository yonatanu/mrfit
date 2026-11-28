# MRFit: fast dictionary matching for MR fingerprinting

MRFit estimates T1, T2 and relative proton density (PD) from reconstructed magnetic resonance fingerprinting (MRF) coefficients and an optional relative transmit field map ($B_1$). MRFit supports training on your own dictionary for a different acquisition or temporal basis.

![Full-volume small-model T1, T2 and relative PD maps in axial, sagittal and coronal views](benchmarks/fisp-3t-maps.png)

![Full-volume fitting speedup and brain-mask errors for T1, T2 and relative PD](benchmarks/fisp-3t-speed-accuracy.png)

Speedup measures fitting time over the full volume. T1, T2 and relative PD errors are computed within the supplied brain mask. The [FISP 3T matcher card](matcher-cards/fisp-3t.md) reports the full error percentiles over voxels with reference PD > 0.05.

## Install

Run these commands from the repository root. Pretrained inference runs on CPU or CUDA. Training and classical matching use Triton on an NVIDIA GPU under Linux.

```bash
mamba env create -f environment.yml
mamba activate mrfit
python -m pip install -e '.[examples]'
```

## Download the FISP 3T data

The [FISP 3T archive on Google Drive](https://drive.google.com/file/d/1LHKmXTK7qs0jp0ysqcTZ5iRoT_yTGozU/view?usp=sharing) is 2.42 GiB. From the repository root, run the commands below to download, verify, and extract it.

```bash
curl -fL 'https://drive.usercontent.google.com/download?id=1LHKmXTK7qs0jp0ysqcTZ5iRoT_yTGozU&export=download&confirm=t' -o mrfit-fisp-3t.zip &&
  echo 'dd2703ca3f5f2824f21280ee8df9ce52f0297bc8b2c5479ffbb9ef9ce0fac851  mrfit-fisp-3t.zip' | sha256sum -c - &&
  unzip mrfit-fisp-3t.zip
```

| File under `data/` | Contents |
|---|---|
| `fisp-3t-case.pt` | A 3T MAGNETOM Cima.X brain scan with five complex coefficients per voxel (`coeffs[5, 220, 220, 220]`) and the measured relative transmit field on the same grid (`b1[220, 220, 220]`). |
| `fisp-3t-brain-mask.nii.gz` | Binary brain mask on the case grid for reproducing the benchmark figure. |
| `fisp-3t-dictionary-native.pt` | Classical baseline dictionary, 160 × 176 × 51 T1/T2/b1 grid, b1 from 0.70 to 1.20. |
| `fisp-3t-dictionary-training.pt` | Dictionary used to label training examples, 319 × 351 × 100, b1 from 0.70 to 1.20. |
| `fisp-3t-dictionary-reference.pt` | Fine-grid dictionary used to score predictions, 637 × 701 × 101, b1 from 0.70 to 1.30. |
| `fisp-3t-sequence.pt` | Flip-angle and timing schedules, the 500 × 5 complex subspace `basis`, and grids for all three dictionaries. |

The **native dictionary** is the baseline for classical matching. Its grid keeps the fingerprint search fast while retaining useful T1 and T2 resolution for 3T brain mapping. For example, it samples T1 in 20 ms steps around 1000 ms and T2 in 2 ms steps around 80 ms. For the 3T FISP acquisition and matching approach, see [Cao et al. (2022)](https://doi.org/10.1002/mrm.29194).

For inference alone, `unzip mrfit-fisp-3t.zip data/fisp-3t-case.pt` suffices. The demo and benchmark read the measured b1 map from the case file. For reconstructions without a map, MRFit uses nominal b1 = 1.

## Run a pretrained model

```bash
python scripts/demo.py --model fisp-3t-small --out results/maps.pt --figure results/maps.png
python scripts/demo.py --model fisp-3t-large --out results/maps-large.pt
```

The script saves full-volume T1 and T2 maps in milliseconds and relative PD scaled to a maximum of 1. The figure shows the central axial, sagittal and coronal slices (index 110 on each axis for this example). The README figure uses the small model with the N4 correction shown below. The display cutoff (`--pd-threshold`, default 0.05) applies only to the figure.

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

Correction is off by default. N4 estimates the field where the original relative PD exceeds 0.05. The cubic spline mesh uses 2, 4 and 8 spans per axis across three fitting levels, with iteration limits of 100, 70 and 40 and a convergence tolerance of 0.001. The shrink factor (default 3) controls the sampling along each spatial axis during the fit. MRFit applies the field to the full PD map and sets its median gain in the foreground to one. Corrected PD can exceed one. T1 and T2 use the original fit. Enable it on a 2D or 3D reconstruction in Python with the same options.

```python
maps = matcher.match(recon, b1=b1_map, correct_pd=True, shrink_factor=3)
```

## FISP 3T benchmark

```bash
python scripts/benchmark.py --compile --repeats 5 --out results/benchmark.json
python scripts/plot_benchmark.py --results results/benchmark.json --out results/speed-accuracy.png
```

To redraw the chart on CPU from the included measurements, pass `--results benchmarks/fisp-3t-full.json` to the plotting script.

We ran this benchmark on one NVIDIA RTX A6000. Each method fitted all **10,648,000 voxels** of the FISP 3T example using its measured b1 map. The table reports the median and range of five synchronized runs after one full-volume warmup per method. Timing includes transfers from CPU coefficients to GPU and back to CPU maps. Loading, compilation, reference generation and scoring are outside the timed interval. Peak GPU memory includes the model weights or dictionary.

| Method | Median time (s) | Range (s) | Peak GPU (MiB) | Brain T1 MAE (ms) | Brain T2 MAE (ms) | Brain PD relative MAE |
|---|---:|---:|---:|---:|---:|---:|
| Native dictionary | 16.156 | 16.133 to 16.207 | 152 | 7.01 | 2.240 | 0.574% |
| Small | 1.544 | 1.533 to 1.577 | 794 | 2.29 | 1.523 | 0.278% |
| Small, compiled | 1.143 | 1.100 to 1.493 | 1,050 | 2.29 | 1.523 | 0.278% |
| Large | 3.779 | 3.771 to 3.796 | 1,568 | 2.18 | 1.528 | 0.276% |
| Large, compiled | 3.482 | 3.474 to 3.499 | 2,080 | 2.18 | 1.528 | 0.276% |

The figure compares the native dictionary with both compiled models. Solid bars show mean absolute error and dashed outlines show the 90th percentile against fine-grid dictionary matching in the 1,665,069 brain-mask voxels. The card gives the scoring definitions and detailed results. [FISP 3T matcher card](matcher-cards/fisp-3t.md) · [Benchmark record](benchmarks/fisp-3t-full.json)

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

## License

The MRFit code and all pretrained models are available under the [MIT License](LICENSE). The FISP 3T example ZIP, including the scan, measured b1 map, brain mask, dictionaries and sequence file, is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). When sharing the data, credit the MRFit repository, link to the license, and indicate any changes.

### How to cite

If you use MRFit in a publication, please cite the [MRFit repository](./). If you use the example dataset, you can acknowledge it as follows.

> We used the MRFit 3T example dataset from the [MRFit repository](./).

## Sequence matcher cards

- [FISP 3T](matcher-cards/fisp-3t.md). Acquisition and reconstruction methods are described in [Cao et al., 2022](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.29194) and [Urman et al., 2026](https://onlinelibrary.wiley.com/doi/full/10.1002/mrm.70500).

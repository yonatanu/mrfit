<h1 align="center">
  <img src="docs/mrfit-logo.png" alt="MRFit" width="630" />
</h1>

MRFit computes T1, T2 and proton density (PD) maps from the subspace coefficients of an MR fingerprinting (MRF) reconstruction. Small neural networks replace the exhaustive dictionary search and account for the measured transmit field (B1). The compiled small network fits a 220³ brain volume in 1.2 s on one GPU. Standard dictionary matching takes 12.3 s. In simulations with 2% noise, the networks and a fine-grid dictionary give similar T1 and T2 errors.

![T1, T2 and PD maps of the 3T example in axial, sagittal and coronal view, fitted with fisp-3t-small. PD is corrected with N4.](benchmarks/fisp-3t-maps.png)

*The 3T example fitted with `fisp-3t-small` and N4 correction of PD.*

Networks for the 3T and 7T FISP acquisitions below are included. You can train a network for another sequence from its dictionary.

## Install

```bash
git clone https://github.com/yonatanu/mrfit.git
cd mrfit
mamba env create -f environment.yml
mamba activate mrfit
```

Map fitting runs on a CPU or an NVIDIA GPU. Dictionary matching and training need Linux and an NVIDIA GPU.

## Fit the example scan

Download the [3T example][3t-example] (405 MiB) into the repository folder. It contains the subspace coefficients and the measured B1 map of a 1 mm brain scan, and a brain mask. The spatial axes are head–foot, anterior–posterior and left–right. The mask has an identity affine, so use the array axes for orientation.

```bash
unzip mrfit-fisp-3t-example.zip
python scripts/fit_maps.py --network fisp-3t-small \
  --coefficients data/fisp-3t-case.pt \
  --out results/example --figure results/example.png
```

The output folder contains `t1.npy` and `t2.npy` in ms and `pd.npy`, scaled so that the 99.9th percentile of positive fitted values is 1. Fit each volume in one call. The T1 and T2 maps in the figure should look like those above. PD still shows the receive sensitivity of the coils, unless you add `--n4` (see below).

## Fit your own scan

| Input | Shape | Content |
|---|---|---|
| coefficients | 5 × X × Y × Z | complex subspace coefficients |
| B1 (optional) | X × Y × Z | transmit field relative to the nominal flip angle (1 = nominal) |
| mask (optional) | X × Y × Z | boolean array of voxels to fit |

The scan must use one of the acquisitions below, and the coefficients must be reconstructed with the temporal basis of the network. [MRF-Unroll](https://github.com/yonatanu/mrf-unroll) produces such coefficients from raw data. On the command line, pass them with `--coefficients` and the B1 map with `--b1`, both as NPY files. Use `--mask` for an optional boolean NPY mask.

```python
from mrfit import Matcher

matcher = Matcher("fisp-3t-small")
maps = matcher.match(coefficients, b1=b1)
t1_ms, t2_ms, pd = maps.t1, maps.t2, maps.pd
```

`matcher.basis` contains the temporal basis (500 × 5). Use exactly this basis in the reconstruction, because the order and the sign of its vectors matter. PD includes the receive sensitivity of the coils. To remove this smooth shading, run `pip install -e '.[pd]'` once and add `correct_pd=True`, or `--n4` on the command line.

Always supply B1 if you have it. Without it the fit assumes the nominal flip angle everywhere, and the mean absolute T2 error in the example brain mask rises from 0.53 to 21.53 ms with the small network. B1 values outside the range in the table below are set to the nearest limit.

## Networks

| Network | Acquisition | B1 range | Time per volume | T1 error | T2 error |
|---|---|---|---:|---:|---:|
| `fisp-3t-small` | [Cao 2022][cao-2022] and [Urman 2026][urman-2026], 3T, 1 mm, 220³ | 0.70–1.20 | 1.2 s | 2.0 ms | 0.5 ms |
| `fisp-3t-large` | same | 0.70–1.20 | 3.5 s | 1.9 ms | 0.5 ms |
| `fisp-7t-small` | [Cao 2026][cao-2026], 7T, 0.5 mm, 440³ | 0.20–1.50 | 9.1 s | 1.7 ms | 0.6 ms |
| `fisp-7t-large` | same | 0.20–1.50 | 28.4 s | 1.7 ms | 0.6 ms |

Errors are mean absolute differences from fine-grid dictionary matching in the brain. All methods use the same B1 map, limited to the range of the networks. Times are for one RTX A6000 and compiled networks (`Matcher(..., compile=True)`, useful for many volumes, because the first call takes longer). Start with the small network. The large one gives only slightly lower errors. See [performance](docs/performance.md) for the comparison with dictionary matching and for errors in simulated signals.

Both acquisitions are 500-TR FISP sequences with the same temporal basis and different flip-angle trains. Choose the network for your acquisition. The networks are not interchangeable, and MRFit cannot detect a wrong choice.

## Limits

- A network is valid only for its sequence and temporal basis. Another flip-angle train, TR or TE needs a new dictionary and [training](docs/training.md).
- T1 is limited to 20–5000 ms and T2 to 10–4000 ms.
- MRFit is a research tool and has not been validated for clinical diagnosis.

## More

[Method](docs/method.md) · [Training](docs/training.md) · [Performance](docs/performance.md)

## Citation and license

If you use MRFit in a publication, please cite the [MRFit repository](https://github.com/yonatanu/mrfit) and the paper of your acquisition listed above. If you use the 3T example, you can acknowledge it with this sentence.

> We used the MRFit 3T example dataset from the [MRFit repository](https://github.com/yonatanu/mrfit).

The code is available under [PolyForm Noncommercial 1.0.0](LICENSE). All other materials in the repository, the package and the [downloads](SHA256SUMS) use [CC BY-NC 4.0](LICENSE-ASSETS). These include the networks, the example scan, the sequences and dictionaries, the documentation, the figures and the benchmark records. When sharing these materials, credit the [MRFit repository](https://github.com/yonatanu/mrfit), link to the license, and indicate any changes.

[3t-example]: https://drive.google.com/file/d/1IrDMuFRiopHxM3sJbljwXh4He-KMfb47/view?usp=sharing
[cao-2022]: https://doi.org/10.1002/mrm.29194
[cao-2026]: https://doi.org/10.1002/mrm.70234
[urman-2026]: https://doi.org/10.1002/mrm.70500

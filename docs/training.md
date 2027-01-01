# Dictionaries and training

Training needs only a dictionary. Training and dictionary matching require Linux and an NVIDIA GPU. The archives below contain the sequences and dictionaries of the included networks. Download the one for your acquisition into the repository folder and extract it with `unzip`. Checksums are in [SHA256SUMS](../SHA256SUMS).

- [FISP 3T sequence and dictionaries](https://drive.google.com/file/d/1cv8r06kVZxfEOKko8azgPv1OPhFERet_/view?usp=sharing) (2.03 GiB)
- [FISP 7T sequence and dictionaries](https://drive.google.com/file/d/1b1WTsRtvyLYpPfPRgyHz2gzQYgs_m8uT/view?usp=sharing) (2.72 GiB)

The file names start with `fisp-3t` or `fisp-7t`.

| File | Content | T1 × T2 × B1, 3T | T1 × T2 × B1, 7T |
|---|---|---|---|
| `…-sequence.pt` | flip angles, TR, TE, temporal basis and the three grids | | |
| `…-dictionary-native.pt` | standard dictionary for conventional matching | 160 × 176 × 51 | 160 × 176 × 131 |
| `…-dictionary-training.pt` | dictionary for training | 319 × 351 × 100 | 319 × 351 × 131 |
| `…-dictionary-reference.pt` | fine-grid dictionary for the comparison in [performance](performance.md) | 637 × 701 × 101 | 637 × 701 × 131 |

## Train a network

First check the setup with a short run. It takes a few seconds and gives inaccurate maps.

```bash
python scripts/train.py --dictionary data/fisp-3t-dictionary-training.pt --preset test --out results/test
python scripts/fit_maps.py --network results/test/model.pt \
  --coefficients data/fisp-3t-case.pt --out results/test-maps
```

The included networks were trained with the presets `small` and `large` and seed 0.

```bash
python scripts/train.py --dictionary data/fisp-3t-dictionary-training.pt --preset small --out results/small
```

| Preset | Training signals | Epochs | Residual blocks × width |
|---|---:|---:|---:|
| `small` | 320 million | 240 | 3 × 256 |
| `large` | 160 million | 120 | 4 × 512 |

Both use AdamW with a learning rate of $5\times10^{-4}$, a batch size of 65,536, four warmup epochs and cosine decay. The training set stays on the GPU and takes about 17 GiB for `small`. The output folder contains the network and a `config.json` with all settings. Use a new output directory for each run.

## Use another sequence

1. Write a sequence file with the keys below. `simulate.py` covers inversion-prepared FISP sequences with constant RF phase. For other sequences, compute the dictionary with your own simulation.
2. Compute a dictionary with `python scripts/simulate.py --sequence my-sequence.pt --grid training --out my-dictionary.pt`
3. Train a network and compare it with dictionary matching on one of your scans.

| Key in the sequence file | Content |
|---|---|
| `flip_angles_deg` | nominal flip angles in degrees |
| `tr_ms`, `te_ms` | TR and TE of each excitation in ms |
| `basis` | temporal basis, TR × rank |
| `training` | grids `t1_ms`, `t2_ms` and `b1` |

A dictionary is a PyTorch file with the same three grids, in increasing order, and `atoms`, the complex projected signals of shape T1 × T2 × B1 × rank. Do not normalize the atoms, because their norm is needed for PD. `simulate.py` also stores `basis`, which `train.py` copies into the network as `matcher.basis`. When training from a dictionary without this key, including the downloadable dictionaries, `matcher.basis` is `None`. Use the basis from the sequence file. Atoms with T1 < T2 are ignored. The B1 grid sets the range of the network. B1 values outside are set to the nearest limit.

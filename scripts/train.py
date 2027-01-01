import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from mrfit.dictionary import Dictionary
from mrfit.network import LogScale, ResMLP, network_inputs


@dataclass(frozen=True)
class Preset:
    samples: int
    epochs: int
    hidden: int
    depth: int
    batch: int
    low_noise: tuple[float, float] = (0.0, 0.3)
    high_noise: tuple[float, float] = (0.3, 1.5)
    low_noise_fraction: float = 0.75
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup: int = 4
    warmup_start: float = 0.01
    huber_delta: float = 0.005
    pd_weight: float = 0.1


PRESETS = {
    "small": Preset(320_000_000, 240, 256, 3, 65536),
    "large": Preset(160_000_000, 120, 512, 4, 65536),
    "test": Preset(65536, 6, 256, 3, 4096),
}


def sample_b1(grid, b1_index):
    if len(grid) == 1:
        return grid[b1_index]
    center = grid[b1_index]
    left = grid[(b1_index - 1).clamp_min(0)]
    right = grid[(b1_index + 1).clamp_max(len(grid) - 1)]
    jitter = torch.rand_like(center) - 0.5
    return center + jitter * torch.where(jitter < 0, center - left, right - center)


def sample_signals(dictionary, size, noise_range):
    device = dictionary.atoms.device
    pairs = torch.randint(len(dictionary.t1), (size,), device=device)
    b1_index = torch.randint(len(dictionary.b1), (size,), device=device)
    clean = dictionary.unit_atoms[b1_index, pairs]
    noise = torch.randn_like(clean)
    ratio = torch.empty((size, 1), device=device).uniform_(*noise_range)
    return clean + ratio * F.normalize(noise, dim=1), b1_index


@torch.no_grad()
def training_data(dictionary, preset, seed, chunk=131072):
    device = dictionary.atoms.device
    n = preset.samples
    inputs = torch.empty((n, 2 * dictionary.rank), device=device)
    b1 = torch.empty((n, 1), device=device)
    targets = torch.empty((n, 3), device=device)
    split = int(n * preset.low_noise_fraction)
    for begin, end, noise_range, part_seed in (
        (0, split, preset.low_noise, seed + 1),
        (split, n, preset.high_noise, seed + 2),
    ):
        torch.manual_seed(part_seed)
        for start in range(begin, end, chunk):
            sl = slice(start, min(start + chunk, end))
            coefficients, b1_index = sample_signals(
                dictionary, sl.stop - start, noise_range
            )
            inputs[sl], norm = network_inputs(coefficients)
            b1[sl, 0] = sample_b1(dictionary.b1, b1_index)
            targets[sl] = dictionary.match_batch(coefficients, b1_index)
            targets[sl, 2] /= norm.clamp_min(1e-20)
    scale = LogScale.from_targets(targets, dictionary.t1, dictionary.t2)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        targets[sl] = scale.encode(targets[sl])
    return (inputs, b1), targets, scale.ranges


def train(network, inputs, targets, preset):
    coefficients, b1 = inputs
    n, epochs = preset.samples, preset.epochs
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=preset.learning_rate, weight_decay=preset.weight_decay
    )
    warmup = min(preset.warmup, epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup
    )
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=preset.warmup_start, total_iters=warmup
        )
        schedule = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [linear, cosine], [warmup]
        )
    else:
        schedule = cosine
    for epoch in range(epochs):
        total = torch.zeros((), device=targets.device)
        for idx in torch.randperm(n, device=targets.device).split(preset.batch):
            output = network(coefficients[idx], b1[idx])
            losses = F.huber_loss(
                output, targets[idx], delta=preset.huber_delta, reduction="none"
            ).mean(0)
            loss = losses[:2].mean() + preset.pd_weight * losses[2]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        schedule.step()
        print(f"Epoch {epoch+1}/{epochs}  loss {total.item()/n:.6g}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dictionary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--samples", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eager", action="store_true", help="Train without torch.compile")
    args = p.parse_args()
    preset = PRESETS[args.preset]
    n = preset.samples if args.samples is None else args.samples
    epochs = preset.epochs if args.epochs is None else args.epochs
    if n < 4 or epochs < 1:
        p.error("Supply at least four samples and one epoch")
    args.out.mkdir(parents=True, exist_ok=False)
    preset = replace(preset, samples=n, epochs=epochs)
    cfg = {
        "dictionary": str(args.dictionary),
        "preset": args.preset,
        "seed": args.seed,
        "eager": args.eager,
        **asdict(preset),
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    dictionary = Dictionary(args.dictionary)
    basis = dictionary.basis
    b1_range = (dictionary.b1[0].item(), dictionary.b1[-1].item())
    print(f"Matching {n:,} simulated signals", flush=True)
    inputs, targets, ranges = training_data(dictionary, preset, args.seed)
    del dictionary
    torch.manual_seed(args.seed)
    kwargs = dict(
        input_dim=inputs[0].shape[1] + 1,
        hidden=preset.hidden,
        depth=preset.depth,
        output_dim=3,
    )
    network = ResMLP(**kwargs).cuda()
    train(network if args.eager else torch.compile(network), inputs, targets, preset)
    torch.save(
        {
            "model_kwargs": kwargs,
            "model_state": network.state_dict(),
            "transform": ranges,
            "b1_range": b1_range,
            "basis": basis,
            "training": cfg,
        },
        args.out / "model.pt",
    )


if __name__ == "__main__":
    main()

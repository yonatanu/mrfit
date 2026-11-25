import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from mrfit.dictionary import Dictionary
from mrfit.model import ResMLP, TargetScale, features


@dataclass(frozen=True)
class Recipe:
    samples: int
    epochs: int
    hidden: int
    depth: int
    batch: int


RECIPES = {
    "small": Recipe(320_000_000, 240, 256, 3, 65536),
    "large": Recipe(160_000_000, 120, 512, 4, 65536),
    "smoke": Recipe(65536, 6, 256, 3, 4096),
}


def sample_b1(grid, bins):
    if len(grid) == 1:
        return grid[bins]
    center = grid[bins]
    left = grid[(bins - 1).clamp_min(0)]
    right = grid[(bins + 1).clamp_max(len(grid) - 1)]
    jitter = torch.rand_like(center) - 0.5
    return center + jitter * torch.where(jitter < 0, center - left, right - center)


@torch.no_grad()
def training_data(dictionary, n, seed, chunk=131072):
    device = dictionary.atoms.device
    sig = torch.empty((n, 2 * dictionary.rank), device=device)
    field = torch.empty((n, 1), device=device)
    target = torch.empty((n, 3), device=device)
    valid = dictionary.valid.nonzero().flatten()
    base = 3 * n // 4
    for begin, end, lo, hi, part_seed in (
        (0, base, 0.0, 0.3, seed + 1),
        (base, n, 0.3, 1.5, seed + 2),
    ):
        torch.manual_seed(part_seed)
        for start in range(begin, end, chunk):
            sl = slice(start, min(start + chunk, end))
            size = sl.stop - sl.start
            pairs = valid[torch.randint(len(valid), (size,), device=device)]
            bins = torch.randint(len(dictionary.b1), (size,), device=device)
            clean = dictionary.unit_atoms[bins, pairs]
            noise = torch.randn_like(clean)
            ratio = torch.empty((size, 1), device=device).uniform_(lo, hi)
            x = clean + ratio * F.normalize(noise, dim=1)
            sig[sl], amplitude = features(x)
            field[sl, 0] = sample_b1(dictionary.b1, bins)
            target[sl] = dictionary.labels(x, bins)
            target[sl, 2] /= amplitude.clamp_min(1e-20)
    pd_ratios = target[:, 2].sort().values
    limits = {
        "t1_range": (dictionary.t1[0].item(), dictionary.t1[-1].item()),
        "t2_range": (dictionary.t2[0].item(), dictionary.t2[-1].item()),
        "pd_ratio_range": (
            max(pd_ratios[int(n * 1e-5)].item(), torch.finfo(pd_ratios.dtype).tiny),
            pd_ratios[min(n - 1, int(n * (1 - 1e-5)))].item(),
        ),
    }
    del pd_ratios
    scale = TargetScale(limits, device)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        target[sl] = scale.encode(target[sl])
    return sig, field, target, limits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dictionary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recipe", choices=RECIPES, default="small")
    p.add_argument("--samples", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eager", action="store_true", help="Train without torch.compile")
    args = p.parse_args()
    recipe = RECIPES[args.recipe]
    n = recipe.samples if args.samples is None else args.samples
    epochs = recipe.epochs if args.epochs is None else args.epochs
    if n < 4 or epochs < 1:
        p.error("Supply at least four samples and one epoch")
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = {
        **vars(args),
        "samples": n,
        "epochs": epochs,
        "batch": recipe.batch,
        "hidden": recipe.hidden,
        "depth": recipe.depth,
    }
    (args.out / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    dictionary = Dictionary(args.dictionary)
    b1_range = (dictionary.b1[0].item(), dictionary.b1[-1].item())
    print(f"Labeling {n:,} noisy fingerprints", flush=True)
    sig, b1, target, ranges = training_data(dictionary, n, args.seed)
    del dictionary
    torch.manual_seed(args.seed)
    kwargs = dict(
        input_dim=sig.shape[1] + 1,
        hidden=recipe.hidden,
        depth=recipe.depth,
        output_dim=3,
    )
    net = ResMLP(**kwargs).cuda()
    model = net if args.eager else torch.compile(net)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    warmup = min(4, epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup
    )
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=warmup
        )
        schedule = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [linear, cosine], [warmup]
        )
    else:
        schedule = cosine
    for epoch in range(epochs):
        total = torch.zeros((), device="cuda")
        for idx in torch.randperm(n, device="cuda").split(recipe.batch):
            output = model(sig[idx], b1[idx])
            losses = F.huber_loss(
                output, target[idx], delta=0.005, reduction="none"
            ).mean(0)
            loss = losses[:2].mean() + 0.1 * losses[2]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        schedule.step()
        print(f"Epoch {epoch+1}/{epochs}  loss {total.item()/n:.6g}", flush=True)
    torch.save(
        {
            "model_kwargs": kwargs,
            "model_state": net.state_dict(),
            "transform": ranges,
            "b1_range": b1_range,
        },
        args.out / "model.pt",
    )


if __name__ == "__main__":
    main()

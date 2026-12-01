"""Milestone M4 (part 2): are the heatmaps faithful to their own model?

    python -m lowbit_lens.faithfulness            # all models, seeds and settings
    python -m lowbit_lens.faithfulness --models resnet18 --seeds 0 --settings FP32

Deletion and insertion (Petsiuk et al., 2018), D30-D32:
  deletion   remove the image's 7x7 squares in the order the Grad-CAM map ranks
             them (most important first) and track the model's probability for
             the class the map explains. A faithful map makes it drop fast:
             lower area under the curve (AUC) is better.
  insertion  start from an image with every square removed and put squares back
             in the same order. A faithful map makes the probability rise fast:
             higher AUC is better.
  random     the same two curves with the squares in a fixed random order per
             image (the same order for every model and setting), as a reference.

"Removed" means replaced by a heavily blurred copy of the same image (D30), so
the model never sees black patches unlike anything in its training data.
Curves have 10 steps of about 10% of the image (5 of 49 squares), D31.

Every test image is run (the 6 duplicates are left out in the analysis), one
step at a time over the whole test set in M2's order and batch size, so the
unmodified image (step 0) reproduces the stored predictions (D24).
Results go to runs/faithfulness/<model>_seed<seed>/<setting>.npz.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from .config import DEFAULT_CONFIG, Config, load_config
from .data import Split, normalize
from .explain import gradcam_path_for, load_data
from .fakequant import build_fake_quant, settings
from .models import load_checkpoint
from .train import run_dir

CPU = torch.device("cpu")
GRID = 7
CURVES = ("deletion", "insertion", "deletion_random", "insertion_random")


def faith_dir(cfg: Config) -> Path:
    return cfg.paths.runs_dir / "faithfulness"


def step_counts(cfg: Config) -> np.ndarray:
    """How many of the 49 squares are removed (or inserted) at each step."""
    n = GRID * GRID
    return np.round(np.linspace(0, n, cfg.faithfulness.steps + 1)).astype(int)


def cell_orders(maps: np.ndarray, image_idx: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Square order by heatmap (highest first, ties by position) and a fixed random order.

    The random order depends only on the image, so every model and setting sees
    the same random order for the same image.
    """
    flat = maps.reshape(len(maps), -1)
    by_map = np.argsort(-flat, axis=1, kind="stable")
    rand = np.stack([np.random.default_rng([seed, int(i)]).permutation(GRID * GRID) for i in image_idx])
    return by_map, rand


def square_mask(order: np.ndarray, k: int, size: int, device) -> torch.Tensor:
    """(N, 1, size, size) mask: 1 on the first k squares of each order, 0 elsewhere."""
    m = np.zeros((len(order), GRID * GRID), dtype=np.float32)
    if k:
        np.put_along_axis(m, order[:, :k], 1.0, axis=1)
    m = torch.from_numpy(m).view(-1, 1, GRID, GRID).to(device)
    return F.interpolate(m, size=(size, size), mode="nearest")


@torch.no_grad()
def curves_for(model, images_u8: torch.Tensor, classes: np.ndarray, by_map: np.ndarray, rand: np.ndarray,
               cfg: Config, device) -> np.ndarray:
    """Probabilities (N, 4 curves, steps + 1) of each image's explained class, and the
    top class of each unmodified image (step 0), which should be the explained class."""
    fc = cfg.faithfulness
    ks = step_counts(cfg)
    n, size = len(images_u8), images_u8.shape[-1]
    out = np.zeros((n, len(CURVES), len(ks)), dtype=np.float32)
    top0 = np.zeros(n, dtype=np.int64)
    bs = cfg.fakequant.batch_size
    cls = torch.from_numpy(classes).long()
    for step, k in enumerate(ks):
        for start in range(0, n, bs):
            sl = slice(start, start + bs)
            x = images_u8[sl].to(device).float().div_(255.0)
            blurred = gaussian_blur(x, kernel_size=fc.blur_kernel, sigma=fc.blur_sigma)
            c = cls[sl].to(device)
            for j, (order, inserting) in enumerate(((by_map, False), (by_map, True),
                                                    (rand, False), (rand, True))):
                m = square_mask(order[sl], k, size, device)
                mixed = blurred * (1 - m) + x * m if inserting else x * (1 - m) + blurred * m
                logits = model(normalize(mixed)).float()
                p = F.softmax(logits, dim=1)
                out[sl, j, step] = p.gather(1, c[:, None])[:, 0].cpu().numpy()
                if step == 0 and j == 0:
                    top0[sl] = logits.argmax(1).cpu().numpy()
    return out, top0


def auc(probs: np.ndarray) -> np.ndarray:
    """Area under each curve over the fraction of the image removed/inserted (0 to 1)."""
    return np.trapezoid(probs, dx=1.0 / (probs.shape[-1] - 1), axis=-1)


def run(cfg: Config, models: list[str], seeds: list[int], labels_wanted: list[str] | None,
        force: bool) -> None:
    calib, test, labels = load_data(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_labels = ["FP32"] + [f"W{w}A{a}" for _, w, a in settings(cfg)]
    for seed in seeds:
        for name in models:
            fp32, _ = load_checkpoint(run_dir(cfg, name, seed) / "best.pt", map_location=CPU)
            for label in labels_wanted or all_labels:
                path = faith_dir(cfg) / f"{name}_seed{seed}" / f"{label}.npz"
                if path.exists() and not force:
                    continue
                t0 = time.perf_counter()
                g = np.load(gradcam_path_for(cfg, name, seed, label))
                if label == "FP32":
                    model = fp32.to(device).eval()
                else:
                    w, a = (int(v) for v in label[1:].split("A"))
                    model = build_fake_quant(fp32, name, calib, w, a, cfg.quant.batch_size,
                                             cfg.fakequant.edge_bits).to(device).eval()
                by_map, rand = cell_orders(g["maps"], g["image_idx"], cfg.faithfulness.random_seed)
                probs, top0 = curves_for(model, test.images, g["pred"], by_map, rand, cfg, device)
                # Step 0 is the unmodified image: its top class should be the explained one.
                mismatch = int((top0 != g["pred"]).sum())
                empty = g["maps"].reshape(len(g["maps"]), -1).max(1) == 0
                path.parent.mkdir(parents=True, exist_ok=True)
                meta = {"model": name, "seed": seed, "setting": label, "curves": list(CURVES),
                        "steps": step_counts(cfg).tolist(), "images": int(len(probs)),
                        "empty_maps": int(empty.sum()), "step0_prediction_mismatches": mismatch,
                        "minutes": (time.perf_counter() - t0) / 60}
                path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
                tmp = path.with_name(path.stem + ".partial.npz")
                np.savez_compressed(tmp, probs=probs.astype(np.float16), image_idx=g["image_idx"],
                                    explained=g["pred"], empty=empty)
                os.replace(tmp, path)
                a_ = auc(probs[~empty])
                print(f"faithfulness {name} seed {seed} {label}: deletion AUC {a_[:, 0].mean():.3f} "
                      f"(random {a_[:, 2].mean():.3f}), insertion AUC {a_[:, 1].mean():.3f} "
                      f"(random {a_[:, 3].mean():.3f}), {mismatch} step-0 mismatches "
                      f"[{meta['minutes']:.1f} min]", flush=True)
                fp32.to(CPU)


def summary(cfg: Config) -> dict[str, list[dict]] | None:
    """Mean AUCs per model and setting (clean images, non-empty maps), D30-D32.

    gain = how much better the heatmap order is than the random order:
    random deletion AUC - deletion AUC, and insertion AUC - random insertion AUC.
    Higher gain = more faithful. Mean ± SD over seeds, [95% interval] from
    resampling images; broken seeds (D21) are left out and reported separately.
    """
    from .audit import load_excluded_test_indices
    from .data import load_labels
    from .metrics import bootstrap_ci

    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = np.ones(len(labels), dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    all_labels = ["FP32"] + [f"W{w}A{a}" for _, w, a in settings(cfg)]
    files = {(m, s, l): faith_dir(cfg) / f"{m}_seed{s}" / f"{l}.npz"
             for m in cfg.train.models for s in cfg.seeds for l in all_labels}
    if not all(f.exists() for f in files.values()):
        return None
    rng = np.random.default_rng(cfg.metrics.bootstrap_seed)
    rows, broken_rows = [], []
    quantities = {
        "deletion_auc": lambda a: a[:, 0],
        "insertion_auc": lambda a: a[:, 1],
        "deletion_gain_vs_random": lambda a: a[:, 2] - a[:, 0],
        "insertion_gain_vs_random": lambda a: a[:, 1] - a[:, 3],
    }
    for name in cfg.train.models:
        for label in all_labels:
            per_seed, broken_seeds, left_out = {}, [], 0
            for s in cfg.seeds:
                z = np.load(files[name, s, label])
                acc = float((z["explained"] == labels).mean())
                use = keep & ~z["empty"]
                left_out += int((keep & z["empty"]).sum())
                if acc < cfg.explain.broken_below:
                    broken_seeds.append(str(s))
                a = auc(z["probs"].astype(np.float32))
                vals = np.full((len(labels), len(quantities)), np.nan)
                for j, f in enumerate(quantities.values()):
                    vals[use, j] = f(a)[use]
                per_seed[str(s)] = (vals, acc < cfg.explain.broken_below)
            working = {s: v for s, (v, b) in per_seed.items() if not b}
            use_seeds = working or {s: v for s, (v, b) in per_seed.items()}
            row = {"model": name, "setting": label}
            for j, q in enumerate(quantities):
                wide = np.stack([v[:, j] for v in use_seeds.values()], axis=1)
                wide = wide[~np.all(np.isnan(wide), axis=1)]
                means = np.nanmean(wide, axis=0)
                lo, hi = bootstrap_ci(wide, cfg.metrics.bootstrap_samples, rng)
                sd = means.std(ddof=1) if len(means) > 1 else float("nan")
                row[q] = f"{means.mean():.3f} ± {sd:.3f} [{lo:.3f}, {hi:.3f}]"
            row["empty_maps_left_out"] = left_out
            row["broken_seeds_excluded"] = ", ".join(broken_seeds) if working else "all broken"
            (rows if working else broken_rows).append(row)
    return {"faithfulness": rows, "faithfulness_broken": broken_rows}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--models", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--settings", nargs="+")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    run(cfg, args.models or list(cfg.train.models), args.seeds or list(cfg.seeds), args.settings, args.force)


if __name__ == "__main__":
    main()

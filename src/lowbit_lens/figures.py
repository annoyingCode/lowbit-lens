"""Milestone M5: figures, all drawn from the saved results (never from typed numbers).

    python -m lowbit_lens.figures

Writes PNGs to results/figures/. Every chart has a table twin in
results/tables/ (the exact numbers). Style: one colour per model in a fixed
order (checked for colour-blind separation), direct labels plus distinct
marker shapes so colour is never the only cue, a single-hue blue scale for
heatmaps (no rainbow), hairline grid, one y-axis per panel.

Heatmap images are chosen by a fixed rule, not by hand (D36): one image per
class, at random with a fixed seed, among clean test images that every FP32
seed of every model classifies correctly; changed-prediction examples are the
first images (by test index) whose prediction changes for the chosen model.
"""

from __future__ import annotations

import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .audit import load_excluded_test_indices
from .config import DEFAULT_CONFIG, Config, load_config
from .data import class_names, load_labels, load_split
from .faithfulness import auc, faith_dir
from .fakequant import fq_dir
from .train import run_dir

# Reference palette (dataviz skill), light mode.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
MODEL_STYLE = {  # fixed order: slot 1 blue, slot 2 orange, slot 3 aqua; plus a marker each
    "resnet18": ("#2a78d6", "o", "ResNet-18"),
    "mobilenet_v2": ("#eb6834", "s", "MobileNetV2"),
    "googlenet": ("#1baf7a", "^", "GoogLeNet"),
}
NOISE_BAND = "#e1e0d9"
HEAT = LinearSegmentedColormap.from_list(  # single-hue blue ramp, transparent at zero
    "lowbit_blue", [(0.0, (0.80, 0.89, 0.98, 0.0)), (0.35, (0.53, 0.71, 0.94, 0.35)),
                    (1.0, (0.06, 0.26, 0.51, 0.85))])
SWEEPS = {
    "both": (["FP32", "W8A8", "W6A6", "W4A4", "W2A2"], "Weights and activations at b bits"),
    "weights": (["FP32", "W8A8", "W6A8", "W4A8", "W2A8"], "Only weights at b bits (activations 8)"),
}
XTICKS = ["32\n(FP32)", "8", "6", "4", "2"]


def short_name(name: str) -> str:
    return name.split("(")[0].strip().rstrip("s") if "granulocyte" in name else name


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, length=0)


def new_figure(ncols: int, width: float = 5.0, height: float = 3.8):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, height), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        style_axes(ax)
    return fig, axes[0]


def plot_lines(ax, values: dict[str, list[tuple[float, float] | None]], label_last: bool) -> None:
    """values[model] = [(mean, sd) or None per x position]; None = broken, not drawn."""
    for name, pts in values.items():
        color, marker, label = MODEL_STYLE[name]
        xs = [i for i, p in enumerate(pts) if p is not None]
        ys = [pts[i][0] for i in xs]
        sds = [pts[i][1] for i in xs]
        ax.errorbar(xs, ys, yerr=sds, color=color, marker=marker, markersize=6, linewidth=2,
                    elinewidth=1, capsize=0, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=label, zorder=3)
        if label_last and xs:
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK2, fontsize=8.5, va="center")
    ax.set_xticks(range(len(XTICKS)), XTICKS)
    ax.set_xlim(-0.3, len(XTICKS) - 1 + 0.9)
    ax.set_xlabel("bits", color=INK2, fontsize=9)


def save(fig, cfg: Config, stem: str) -> None:
    out = cfg.paths.results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out / stem}.png")


# --- data -----------------------------------------------------------------------

def clean_mask(cfg: Config, n: int) -> np.ndarray:
    keep = np.ones(n, dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    return keep


def accuracy_table(cfg: Config) -> dict[str, dict[str, list[float]]]:
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    out: dict[str, dict[str, list[float]]] = {}
    for name in cfg.train.models:
        out[name] = {}
        for label in sorted({s for xs, _ in SWEEPS.values() for s in xs}):
            accs = []
            for seed in cfg.seeds:
                if label == "FP32":
                    pred = np.load(run_dir(cfg, name, seed) / "test_logits.npy").argmax(1)
                    accs.append(float((pred == labels).mean()))
                else:
                    w, a = (int(v) for v in label[1:].split("A"))
                    accs.append(json.loads((fq_dir(cfg, name, seed, w, a) / "metrics.json").read_text())["test_acc"])
            out[name][label] = accs
    return out


def broken(cfg: Config, acc: dict, name: str, label: str) -> list[bool]:
    return [a < cfg.explain.broken_below for a in acc[name][label]]


# --- charts -----------------------------------------------------------------------

def accuracy_chart(cfg: Config, acc: dict) -> None:
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    majority = np.bincount(labels).max() / len(labels)
    fig, axes = new_figure(2)
    for ax, (sweep, (settings, title)) in zip(axes, SWEEPS.items()):
        vals = {n: [(np.mean(acc[n][s]), np.std(acc[n][s], ddof=1)) for s in settings] for n in cfg.train.models}
        ax.axhline(majority, color=MUTED, linewidth=1)
        ax.text(-0.25, majority + 0.015, "always guessing the most common class", color=MUTED, fontsize=8)
        ax.axhline(cfg.explain.broken_below, color=AXIS, linewidth=0.8)
        ax.text(-0.25, cfg.explain.broken_below + 0.015, "'broken' below 50% (D21)", color=MUTED, fontsize=8)
        plot_lines(ax, vals, label_last=False)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("test accuracy", color=INK2, fontsize=9)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0, 0.66), labelcolor=INK2)
    fig.suptitle("Accuracy holds down to 6 bits; at 2 bits every model breaks", x=0.01,
                 ha="left", color=INK, fontsize=12)
    fig.text(0.01, -0.12, "Mean over 3 seeds, bars = seed SD. Table: results/tables/bitwidth_sweep.md",
             color=MUTED, fontsize=8)
    save(fig, cfg, "accuracy_vs_bits")


def similarity_chart(cfg: Config, acc: dict) -> None:
    df = pd.read_csv(cfg.paths.runs_dir / "metrics" / "similarity_per_image.csv.gz", dtype={"seed": str})
    nf = df[df.comparison == "noise_floor"].groupby(["model", "seed"]).spearman.mean()
    q = df[(df.comparison == "quantized_vs_fp32") & (df.explained == "own")]
    per_seed = q.groupby(["model", "setting", "seed"]).spearman.mean()
    fig, axes = new_figure(2)
    for ax, (sweep, (settings, title)) in zip(axes, SWEEPS.items()):
        ax.axhspan(nf.min(), nf.max(), color=NOISE_BAND, zorder=1)
        ax.text(len(XTICKS) - 0.95, (nf.min() + nf.max()) / 2, "noise floor:\nFP32 seed vs seed",
                color=INK2, fontsize=8, va="center")
        vals = {}
        for name in cfg.train.models:
            pts = []
            for s in settings:
                if s == "FP32":
                    pts.append((1.0, 0.0))
                    continue
                ok = [str(seed) for seed, b in zip(cfg.seeds, broken(cfg, acc, name, s)) if not b]
                v = [per_seed[name, s, seed] for seed in ok]
                pts.append((np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0) if v else None)
            vals[name] = pts
        plot_lines(ax, vals, label_last=sweep == "weights")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("heatmap agreement with FP32\n(Spearman rank correlation, 7x7 Grad-CAM)", color=INK2, fontsize=9)
    axes[0].set_ylim(0.8, 1.005)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK2)
    fig.suptitle("8-bit heatmaps stay far closer to FP32 than two retrained FP32 models do",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, -0.15, "Mean over images and 3 seeds, bars = seed SD; band = range of seed-pair noise "
             "floors over all models. Broken models (<50% accuracy) are not drawn; 2-bit models are all broken.\n"
             "Table: results/tables/similarity_vs_fp32.md", color=MUTED, fontsize=8)
    save(fig, cfg, "similarity_vs_bits")


def faithfulness_chart(cfg: Config, acc: dict) -> None:
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = clean_mask(cfg, len(labels))
    settings = SWEEPS["both"][0]
    fig, axes = new_figure(2)
    for ax, (j, title) in zip(axes, ((0, "Deletion: drop faster than random"),
                                     (1, "Insertion: rise faster than random"))):
        vals = {}
        for name in cfg.train.models:
            pts = []
            for s in settings:
                gains = []
                for seed, b in zip(cfg.seeds, broken(cfg, acc, name, s)):
                    if b:
                        continue
                    z = np.load(faith_dir(cfg) / f"{name}_seed{seed}" / f"{s}.npz")
                    a = auc(z["probs"].astype(np.float32))[keep & ~z["empty"]]
                    gains.append((a[:, 2] - a[:, 0]).mean() if j == 0 else (a[:, 1] - a[:, 3]).mean())
                pts.append((np.mean(gains), np.std(gains, ddof=1) if len(gains) > 1 else 0.0) if gains else None)
            vals[name] = pts
        plot_lines(ax, vals, label_last=False)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.axhline(0, color=AXIS, linewidth=0.8)
    axes[0].set_ylabel("advantage of the Grad-CAM order\nover a random order (AUC)", color=INK2, fontsize=9)
    axes[0].set_ylim(0, 0.36)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=INK2)
    fig.suptitle("Faithfulness is unchanged at 8 bits; below that the two tests disagree",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, -0.15, "Weights and activations at b bits. Mean over images and seeds, bars = seed SD; "
             "broken models not drawn. Higher = more faithful in both panels.\n"
             "Table: results/tables/faithfulness.md", color=MUTED, fontsize=8)
    save(fig, cfg, "faithfulness_vs_bits")


# --- heatmap grids ----------------------------------------------------------------

def pick_grid_images(cfg: Config, labels: np.ndarray) -> np.ndarray:
    keep = clean_mask(cfg, len(labels))
    for name in cfg.train.models:
        for seed in cfg.seeds:
            keep &= np.load(run_dir(cfg, name, seed) / "test_logits.npy").argmax(1) == labels
    rng = np.random.default_rng(cfg.figures.grid_seed)
    return np.array([rng.choice(np.flatnonzero(keep & (labels == c))) for c in range(cfg.data.num_classes)])


def light_grey(img: np.ndarray) -> np.ndarray:
    """The image as light grey, so a blue heatmap on top stands out from the purple stain."""
    g = img.astype(np.float32).mean(axis=2, keepdims=True) / 255.0
    return np.repeat(0.55 + 0.45 * g, 3, axis=2)


def upsample(m: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)


def heatmap_grid(cfg: Config, name: str, images: np.ndarray, picks: np.ndarray, names: list[str]) -> None:
    seed = cfg.figures.seed
    settings = ["FP32", "W8A8", "W6A6", "W4A4", "W2A2"]
    maps = {s: np.load(cfg.paths.runs_dir / "explain" / "gradcam" / f"{name}_seed{seed}" / f"{s}.npz") for s in settings}
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"]})
    fig, axes = plt.subplots(len(picks), len(settings) + 1, figsize=(1.45 * (len(settings) + 1), 1.5 * len(picks)))
    fig.patch.set_facecolor(SURFACE)
    titles = ["image"] + ["FP32" if s == "FP32" else f"{s[1]}-bit" for s in settings]
    for r, idx in enumerate(picks):
        img = images[idx].transpose(1, 2, 0)
        for c in range(len(settings) + 1):
            ax = axes[r, c]
            ax.imshow(img if c == 0 else light_grey(img))
            if c:
                z = maps[settings[c - 1]]
                ax.imshow(upsample(z["maps"][idx], img.shape[0]), cmap=HEAT, vmin=0, vmax=1)
                pred = int(z["pred"][idx])
                if pred != int(maps["FP32"]["pred"][idx]):
                    ax.text(4, img.shape[0] - 8, f"predicts {short_name(names[pred])}", color="#ffffff",
                            fontsize=6.5, bbox={"facecolor": INK, "alpha": 0.7, "pad": 1.5, "linewidth": 0})
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(titles[c], color=INK, fontsize=9)
        axes[r, 0].set_ylabel(short_name(names[int(maps["FP32"]["pred"][idx])]), color=INK2, fontsize=8)
    label = MODEL_STYLE[name][2]
    fig.suptitle(f"{label} (seed {seed}): Grad-CAM for the predicted class at each bit-width "
                 "(weights and activations)", x=0.01, ha="left", color=INK, fontsize=10)
    fig.text(0.01, 0.005, "One correctly classified test image per class, chosen at random with a fixed seed "
             "(not hand-picked). Heatmaps are drawn over a grey copy of the image; maps are 7x7, smoothed for display "
             "only; darker blue = more important. "
             "2-bit models are broken (<50% accuracy).", color=MUTED, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save(fig, cfg, f"heatmaps_{name}")


def changed_panel(cfg: Config, images: np.ndarray, names: list[str]) -> None:
    """Images whose prediction changes at W4A4: map for the new class and for the FP32 class."""
    name, seed, setting = cfg.figures.changed_model, cfg.figures.seed, cfg.figures.changed_setting
    base = cfg.paths.runs_dir / "explain" / "gradcam" / f"{name}_seed{seed}"
    fp, q = np.load(base / "FP32.npz"), np.load(base / f"{setting}.npz")
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = clean_mask(cfg, len(labels))
    pos = {int(i): k for k, i in enumerate(q["changed"])}
    rows = [int(i) for i in q["changed"] if keep[i]][: cfg.figures.changed_examples]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"]})
    fig, axes = plt.subplots(len(rows), 4, figsize=(1.6 * 4, 1.65 * len(rows)), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for r, idx in enumerate(rows):
        img = images[idx].transpose(1, 2, 0)
        p_fp, p_q = int(fp["pred"][idx]), int(q["pred"][idx])
        panels = [("image", None), (f"FP32 map\nfor {short_name(names[p_fp])}", fp["maps"][idx]),
                  (f"{setting} map, new class\n{short_name(names[p_q])}", q["maps"][idx]),
                  (f"{setting} map, FP32 class\n{short_name(names[p_fp])}", q["maps_fp32_class"][pos[idx]])]
        for c, (title, m) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img if m is None else light_grey(img))
            if m is not None:
                ax.imshow(upsample(m, img.shape[0]), cmap=HEAT, vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, color=INK, fontsize=7.5)
    fig.suptitle(f"{MODEL_STYLE[name][2]} (seed {seed}) at {setting}: images whose prediction changed",
                 x=0.01, ha="left", color=INK, fontsize=10)
    fig.text(0.01, 0.005, f"The first {len(rows)} such clean test images by index (not hand-picked).",
             color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    save(fig, cfg, f"changed_predictions_{name}_{setting}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    acc = accuracy_table(cfg)
    accuracy_chart(cfg, acc)
    similarity_chart(cfg, acc)
    faithfulness_chart(cfg, acc)
    d = cfg.data
    test = load_split(d.dataset, "test", d.size, cfg.paths.data_dir)
    images, labels = test.images.numpy(), test.labels.numpy()
    names = class_names(d.dataset)
    picks = pick_grid_images(cfg, labels)
    for name in cfg.train.models:
        heatmap_grid(cfg, name, images, picks, names)
    if cfg.figures.changed_model in cfg.train.models:
        changed_panel(cfg, images, names)
    else:
        print(f"skipping the changed-prediction panel: {cfg.figures.changed_model} is not in this config")


if __name__ == "__main__":
    main()

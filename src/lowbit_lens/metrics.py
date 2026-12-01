"""Milestone M4 (part 1): how similar are heatmaps across bit-widths and seeds?

    python -m lowbit_lens.metrics

All comparisons use the Grad-CAM maps from M3 at their real 7x7 resolution
(D27) and leave out the 6 duplicated test images (D10). Three measures (D26):

  rank agreement  Spearman rank correlation of the 49 values: do both maps put
                  the squares in the same order of importance? 1 = same order.
  top overlap     intersection over union of the 10 highest squares (~20%):
                  do the most important regions match? 1 = same 10 squares.
  SSIM            structural similarity of the two maps as small images
                  (3x3 window): do they look alike? 1 = identical.

A pair is left out when either map is constant (e.g. empty), because a ranking
or a top region is then undefined; how many were left out is reported (D28).

Comparisons:
  - quantized vs FP32, same seed, each model explaining its own prediction;
    for images whose prediction changed, also the quantized model's map for
    the FP32 class (does it still see the original evidence?);
  - the noise floor: FP32 seed a vs FP32 seed b (pairs 0-1, 0-2, 1-2), on
    images where both seeds predict the same class.

Per-image values go to runs/metrics/ (gitignored); summaries with 95%
bootstrap intervals go to results/tables/.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from skimage.metrics import structural_similarity

from .audit import load_excluded_test_indices
from .config import DEFAULT_CONFIG, Config, load_config
from .data import load_labels
from .fakequant import settings

# --- the three measures (vectorised over images) -------------------------------------

def _flat(maps: np.ndarray) -> np.ndarray:
    return maps.reshape(len(maps), -1).astype(np.float64)


def defined(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where both maps vary (not constant), so every measure is defined."""
    return (_flat(a).std(1) > 0) & (_flat(b).std(1) > 0)


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image Spearman rank correlation (ties get average ranks); NaN if undefined."""
    ra, rb = rankdata(_flat(a), axis=1), rankdata(_flat(b), axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    denom = np.sqrt((ra**2).sum(1) * (rb**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (ra * rb).sum(1) / denom
    out[~defined(a, b)] = np.nan
    return out


def top_k_iou(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Overlap (intersection over union) of each map's k highest squares; NaN if undefined.

    Ties are broken by position (a stable sort), so the result is deterministic.
    """
    fa, fb = _flat(a), _flat(b)
    ta = np.argsort(-fa, axis=1, kind="stable")[:, :k]
    tb = np.argsort(-fb, axis=1, kind="stable")[:, :k]
    inter = np.array([len(np.intersect1d(x, y)) for x, y in zip(ta, tb)], dtype=np.float64)
    out = inter / (2 * k - inter)
    out[~defined(a, b)] = np.nan
    return out


def ssim(a: np.ndarray, b: np.ndarray, win_size: int) -> np.ndarray:
    """Per-image structural similarity of two maps scaled to [0, 1]; NaN if undefined."""
    ok = defined(a, b)
    out = np.full(len(a), np.nan)
    for i in np.flatnonzero(ok):
        out[i] = structural_similarity(a[i].astype(np.float64), b[i].astype(np.float64),
                                       data_range=1.0, win_size=win_size)
    return out


def measure(a: np.ndarray, b: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    mc = cfg.metrics
    return {"spearman": spearman(a, b), "top_overlap": top_k_iou(a, b, mc.top_k_cells),
            "ssim": ssim(a, b, mc.ssim_win_size)}


MEASURES = ("spearman", "top_overlap", "ssim")


# --- loading -----------------------------------------------------------------------

def gradcam(cfg: Config, name: str, seed: int, label: str):
    return np.load(cfg.paths.runs_dir / "explain" / "gradcam" / f"{name}_seed{seed}" / f"{label}.npz")


def per_image_table(cfg: Config) -> pd.DataFrame:
    """One row per (comparison, image) with all three measures."""
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = np.ones(len(labels), dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    clean = np.flatnonzero(keep)
    quant_labels = [f"W{w}A{a}" for _, w, a in settings(cfg)]
    rows = []
    for name in cfg.train.models:
        fp = {s: gradcam(cfg, name, s, "FP32") for s in cfg.seeds}

        # Noise floor: FP32 seed vs FP32 seed, images where both predict the same class.
        for s1, s2 in itertools.combinations(cfg.seeds, 2):
            same = clean[fp[s1]["pred"][clean] == fp[s2]["pred"][clean]]
            m = measure(fp[s1]["maps"][same], fp[s2]["maps"][same], cfg)
            rows.append(pd.DataFrame({"model": name, "comparison": "noise_floor", "seed": f"{s1}-{s2}",
                                      "setting": "FP32", "group": "same_prediction",
                                      "explained": "own", "image": same, **m}))

        # Quantized vs FP32, same seed.
        for seed in cfg.seeds:
            ref = fp[seed]
            for label in quant_labels:
                q = gradcam(cfg, name, seed, label)
                changed = np.zeros(len(labels), dtype=bool)
                changed[q["changed"]] = True
                acc = float((q["pred"] == labels).mean())
                broken = acc < cfg.explain.broken_below
                m = measure(q["maps"][clean], ref["maps"][clean], cfg)
                rows.append(pd.DataFrame({
                    "model": name, "comparison": "quantized_vs_fp32", "seed": str(seed),
                    "setting": label, "group": np.where(changed[clean], "changed", "unchanged"),
                    "explained": "own", "image": clean, "broken": broken, "test_acc": acc, **m}))
                # Changed images: the quantized model's map for the FP32 class.
                ch = q["changed"]
                ch_keep = np.isin(ch, clean)
                if ch_keep.any():
                    idx = ch[ch_keep]
                    m = measure(q["maps_fp32_class"][ch_keep], ref["maps"][idx], cfg)
                    rows.append(pd.DataFrame({
                        "model": name, "comparison": "quantized_vs_fp32", "seed": str(seed),
                        "setting": label, "group": "changed", "explained": "fp32_class",
                        "image": idx, "broken": broken, "test_acc": acc, **m}))
            print(f"metrics: {name} seed {seed} done", flush=True)
    df = pd.concat(rows, ignore_index=True)
    df["broken"] = df["broken"].fillna(False).astype(bool)
    return df


# --- summaries ---------------------------------------------------------------------

def bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean over images, resampling images (rows of `values`).

    `values` is (images, runs): each run (seed or seed pair) is averaged over the
    resampled images, then runs are averaged, so images are resampled jointly.
    """
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.nanmean(np.nanmean(values[idx], axis=1), axis=1)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(df: pd.DataFrame, cfg: Config) -> dict[str, list[dict]]:
    mc = cfg.metrics
    rng = np.random.default_rng(mc.bootstrap_seed)
    out: dict[str, list[dict]] = {"similarity_vs_fp32": [], "similarity_by_prediction": [],
                                  "similarity_broken": []}

    def cell(sub: pd.DataFrame, measure_name: str) -> str:
        wide = sub.pivot_table(index="image", columns="seed", values=measure_name, aggfunc="first")
        per_run = wide.mean(axis=0)  # mean over images, per seed (or seed pair)
        lo, hi = bootstrap_ci(wide.to_numpy(), mc.bootstrap_samples, rng)
        sd = per_run.std(ddof=1) if len(per_run) > 1 else float("nan")
        return f"{per_run.mean():.3f} ± {sd:.3f} [{lo:.3f}, {hi:.3f}]"

    for name in cfg.train.models:
        nf = df[(df.model == name) & (df.comparison == "noise_floor")]
        row = {"model": name, "setting": "noise floor (FP32 seed vs seed)"}
        row.update({m: cell(nf, m) for m in MEASURES})
        row["pairs_left_out"] = int(nf[MEASURES[0]].isna().sum())
        row["broken_seeds_excluded"] = "-"
        out["similarity_vs_fp32"].append(row)

        q = df[(df.model == name) & (df.comparison == "quantized_vs_fp32") & (df.explained == "own")]
        for label in [f"W{w}A{a}" for _, w, a in settings(cfg)]:
            sub = q[q.setting == label]
            working = sub[~sub.broken]
            broken_seeds = sorted(sub[sub.broken].seed.unique())
            target = "similarity_vs_fp32" if len(working) else "similarity_broken"
            use = working if len(working) else sub
            row = {"model": name, "setting": label}
            row.update({m: cell(use, m) for m in MEASURES})
            row["pairs_left_out"] = int(use[MEASURES[0]].isna().sum())
            row["broken_seeds_excluded"] = ", ".join(broken_seeds) if len(working) else "all broken"
            out[target].append(row)

            # Changed vs unchanged predictions (working seeds only), pooled over seeds.
            if len(working):
                for group, explained in (("unchanged", "own"), ("changed", "own")):
                    g = working[working.group == group]
                    out["similarity_by_prediction"].append(_pooled_row(name, label, group, "own", g, mc, rng))
                ch = df[(df.model == name) & (df.setting == label) & (df.explained == "fp32_class")
                        & (~df.broken)]
                out["similarity_by_prediction"].append(_pooled_row(name, label, "changed", "fp32_class", ch, mc, rng))
    return out


def _pooled_row(name, label, group, explained, g, mc, rng) -> dict:
    row = {"model": name, "setting": label, "images": group,
           "map_explains": "own prediction" if explained == "own" else "FP32's class",
           "n_pairs": int(len(g))}
    for m in MEASURES:
        v = g[m].to_numpy()
        v = v[~np.isnan(v)]
        if len(v) < 2:
            row[m] = "-"
            continue
        lo, hi = bootstrap_ci(v[:, None], mc.bootstrap_samples, rng)
        row[m] = f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]"
    row["pairs_left_out"] = int(g[MEASURES[0]].isna().sum())
    return row


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    out = cfg.paths.runs_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    df = per_image_table(cfg)
    df.to_csv(out / "similarity_per_image.csv.gz", index=False)
    summaries = summarise(df, cfg)
    (out / "similarity_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"wrote {out / 'similarity_per_image.csv.gz'} ({len(df)} rows) and the summary")


if __name__ == "__main__":
    main()

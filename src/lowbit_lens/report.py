"""Build results tables from finished runs (never from hand-typed numbers).

    python -m lowbit_lens.report
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics

import numpy as np

from .audit import load_excluded_test_indices
from .config import DEFAULT_CONFIG, Config, load_config
from .data import load_labels
from .train import run_dir


def load_metrics(cfg: Config) -> dict[tuple[str, int], dict]:
    out, missing = {}, []
    for name in cfg.train.models:
        for seed in cfg.seeds:
            path = run_dir(cfg, name, seed) / "metrics.json"
            if path.exists():
                out[name, seed] = json.loads(path.read_text())
            else:
                missing.append(f"{name} seed {seed}")
    if missing:
        raise FileNotFoundError(
            "missing finished runs: " + ", ".join(missing)
            + "\ntrain them with: python -m lowbit_lens.train"
        )
    return out


def add_clean_test_acc(cfg: Config, metrics: dict[tuple[str, int], dict]) -> int:
    """Accuracy on the test set without images that also occur in train/val.

    Returns how many test images were left out (see audit.py).
    """
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = np.ones(len(labels), dtype=bool)
    excluded = load_excluded_test_indices(cfg)
    keep[excluded] = False
    for (name, seed), m in metrics.items():
        logits = np.load(run_dir(cfg, name, seed) / "test_logits.npy")
        pred = logits.argmax(1)
        # Compare counts of correct images: metrics.json stores accuracy computed
        # in float32, so comparing accuracies directly would flag rounding noise.
        correct = int((pred == labels).sum())
        if correct != round(m["test_acc"] * len(labels)):
            raise RuntimeError(f"{name} seed {seed}: test_logits.npy disagrees with metrics.json")
        m["test_acc_clean"] = float((pred[keep] == labels[keep]).mean())
    return len(excluded)


def mean_sd(xs: list[float], digits: int = 4) -> str:
    """'mean ± sample SD' over seeds (SD over 3 seeds is a rough spread, not a CI)."""
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{statistics.mean(xs):.{digits}f} ± {statistics.stdev(xs):.{digits}f}"


def fp32_tables(cfg: Config) -> tuple[list[dict], list[dict], int]:
    metrics = load_metrics(cfg)
    n_excluded = add_clean_test_acc(cfg, metrics)
    per_seed = [
        {
            "model": name,
            "seed": seed,
            "params_M": round(m["params"] / 1e6, 2),
            "val_acc": f"{m['val_acc']:.4f}",
            "test_acc": f"{m['test_acc']:.4f}",
            "test_acc_clean": f"{m['test_acc_clean']:.4f}",
            "best_epoch": f"{m['best_epoch']}/{m['epochs']}",
            "train_min": round(m["train_minutes"], 1),
        }
        for (name, seed), m in metrics.items()
    ]
    summary = []
    for name in cfg.train.models:
        ms = [metrics[name, s] for s in cfg.seeds]
        summary.append(
            {
                "model": name,
                "params_M": round(ms[0]["params"] / 1e6, 2),
                "seeds": len(ms),
                "val_acc": mean_sd([m["val_acc"] for m in ms]),
                "test_acc": mean_sd([m["test_acc"] for m in ms]),
                "test_acc_clean": mean_sd([m["test_acc_clean"] for m in ms]),
            }
        )
    return summary, per_seed, n_excluded


def int8_tables(cfg: Config) -> tuple[list[dict], list[dict]] | None:
    """Real INT8 post-training quantization vs FP32, both evaluated on the CPU."""
    from .quantize import int8_dir

    paths = {(m, s): int8_dir(cfg, m, s) / "metrics.json" for s in cfg.seeds for m in cfg.train.models}
    if not all(p.exists() for p in paths.values()):
        return None
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = np.ones(len(labels), dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    ms = {}
    for (name, seed), path in paths.items():
        m = json.loads(path.read_text())
        pred = np.load(int8_dir(cfg, name, seed) / "test_logits.npy").argmax(1)
        if int((pred == labels).sum()) != round(m["int8_test_acc"] * len(labels)):
            raise RuntimeError(f"{name} seed {seed}: INT8 logits disagree with metrics.json")
        m["int8_test_acc_clean"] = float((pred[keep] == labels[keep]).mean())
        ms[name, seed] = m

    per_seed = [
        {
            "model": name,
            "seed": seed,
            "fp32_acc": f"{m['fp32_cpu_test_acc']:.4f}",
            "int8_acc": f"{m['int8_test_acc']:.4f}",
            "int8_acc_clean": f"{m['int8_test_acc_clean']:.4f}",
            "same_prediction": f"{m['agreement_with_fp32']:.4f}",
            "changed": m["flips_total"],
            "right_to_wrong": m["flips_correct_to_wrong"],
            "wrong_to_right": m["flips_wrong_to_correct"],
            "fp32_MB": round(m["fp32_size_mb"], 1),
            "int8_MB": round(m["int8_size_mb"], 1),
        }
        for (name, seed), m in ms.items()
    ]
    summary = []
    for name in cfg.train.models:
        rs = [ms[name, s] for s in cfg.seeds]
        summary.append(
            {
                "model": name,
                "fp32_acc": mean_sd([r["fp32_cpu_test_acc"] for r in rs]),
                "int8_acc": mean_sd([r["int8_test_acc"] for r in rs]),
                "int8_acc_clean": mean_sd([r["int8_test_acc_clean"] for r in rs]),
                "same_prediction": mean_sd([r["agreement_with_fp32"] for r in rs]),
                "changed_of_3421": " / ".join(str(r["flips_total"]) for r in rs),
                "fp32_MB": round(rs[0]["fp32_size_mb"], 1),
                "int8_MB": round(rs[0]["int8_size_mb"], 1),
                "smaller_by": f"{rs[0]['fp32_size_mb'] / rs[0]['int8_size_mb']:.2f}x",
            }
        )
    return summary, per_seed


def latency_tables(cfg: Config) -> tuple[list[dict], list[dict], dict] | None:
    path = cfg.paths.runs_dir / "int8" / "latency.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if "rounds" not in data["setup"]:
        return None  # older format; rerun: python -m lowbit_lens.quantize --latency-only
    rows = data["rows"]

    def medians(kind, name, threads, precision):
        return [r["median_ms"] for r in rows if (r["kind"], r["model"], r["threads"],
                r["precision"]) == (kind, name, threads, precision)]

    main = []
    for name in cfg.train.models:
        f, q = medians("main", name, 1, "fp32"), medians("main", name, 1, "int8")
        ratios = [a / b for a, b in zip(f, q)]
        main.append({
            "model": name,
            "fp32_ms": f"{statistics.median(f):.1f} ({min(f):.1f}-{max(f):.1f})",
            "int8_ms": f"{statistics.median(q):.1f} ({min(q):.1f}-{max(q):.1f})",
            "int8_faster_by": f"{statistics.median(ratios):.1f}x ({min(ratios):.1f}-{max(ratios):.1f})",
        })
    diag = []
    for name in cfg.train.models:
        threads = sorted({r["threads"] for r in rows if r["kind"] == "diagnostic"})
        f1 = statistics.median(medians("main", name, 1, "fp32"))
        q1 = statistics.median(medians("main", name, 1, "int8"))
        for t in threads:
            f, q = medians("diagnostic", name, t, "fp32"), medians("diagnostic", name, t, "int8")
            diag.append({
                "model": name,
                "threads": t,
                "fp32_ms": f"{statistics.median(f):.1f} ({min(f):.1f}-{max(f):.1f})",
                "int8_ms": f"{statistics.median(q):.1f} ({min(q):.1f}-{max(q):.1f})",
                "fp32_vs_1_thread": f"{statistics.median(f) / f1:.2f}x",
                "int8_vs_1_thread": f"{statistics.median(q) / q1:.2f}x",
            })
    return main, diag, data["setup"]


def fakequant_tables(cfg: Config) -> tuple[list[dict], list[dict]] | None:
    """Bit-width sweep (simulated quantization) and the fake-vs-real INT8 check."""
    from .fakequant import fq_dir, settings

    sets = settings(cfg)
    keys = [(m, s, sw, w, a) for (sw, w, a) in sets for m in cfg.train.models for s in cfg.seeds]
    if not all((fq_dir(cfg, m, s, w, a) / "metrics.json").exists() for m, s, _, w, a in keys):
        return None
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    keep = np.ones(len(labels), dtype=bool)
    keep[load_excluded_test_indices(cfg)] = False
    ms = {}
    for m, s, sw, w, a in keys:
        r = json.loads((fq_dir(cfg, m, s, w, a) / "metrics.json").read_text())
        pred = np.load(fq_dir(cfg, m, s, w, a) / "test_logits.npy").argmax(1)
        if int((pred == labels).sum()) != round(r["test_acc"] * len(labels)):
            raise RuntimeError(f"{m} seed {s} W{w}A{a}: logits disagree with metrics.json")
        r["test_acc_clean"] = float((pred[keep] == labels[keep]).mean())
        ms[m, s, w, a] = r

    sweep_rows = []
    for name in cfg.train.models:
        fp = [ms[name, s, 8, 8]["fp32_test_acc"] for s in cfg.seeds]
        sweep_rows.append({"model": name, "setting": "FP32", "sweep": "-",
                           "acc": mean_sd(fp), "acc_clean": "-", "same_prediction": "-",
                           "changed_of_3421": "-"})
        for sw, w, a in sets:
            rs = [ms[name, s, w, a] for s in cfg.seeds]
            sweep_rows.append({
                "model": name,
                "setting": f"W{w}A{a}",
                "sweep": "both + weights" if (w, a) == (8, 8) else sw,
                "acc": mean_sd([r["test_acc"] for r in rs]),
                "acc_clean": mean_sd([r["test_acc_clean"] for r in rs]),
                "same_prediction": mean_sd([r["agreement_with_fp32"] for r in rs]),
                "changed_of_3421": " / ".join(str(r["flips_total"]) for r in rs),
            })
    check_rows = [
        {"model": name, "seed": s,
         "same_prediction_as_real_int8": f"{ms[name, s, 8, 8]['agreement_with_real_int8']:.4f}",
         "images_that_differ": ms[name, s, 8, 8]["differs_from_real_int8"]}
        for name in cfg.train.models for s in cfg.seeds
    ]
    return sweep_rows, check_rows


def m3_tables(cfg: Config) -> dict[str, list[dict]]:
    """Grad-CAM coverage, the randomization sanity check and the Score-CAM INT8 check."""
    from scipy.stats import spearmanr

    from .fakequant import settings

    ex = cfg.paths.runs_dir / "explain"
    out: dict[str, list[dict]] = {}
    setting_labels = ["FP32"] + [f"W{w}A{a}" for _, w, a in settings(cfg)]

    # Grad-CAM coverage: empty maps, changed predictions and the broken-model rule (D21).
    gc = {}
    for name in cfg.train.models:
        for seed in cfg.seeds:
            for label in setting_labels:
                f = ex / "gradcam" / f"{name}_seed{seed}" / f"{label}.json"
                if not f.exists():
                    return out
                gc[name, seed, label] = json.loads(f.read_text())
    labels = load_labels(cfg.data.dataset, "test", cfg.data.size, cfg.paths.data_dir)
    rows = []
    for name in cfg.train.models:
        for label in setting_labels:
            accs, empties, changed = [], [], []
            for seed in cfg.seeds:
                z = np.load(ex / "gradcam" / f"{name}_seed{seed}" / f"{label}.npz")
                accs.append(float((z["pred"] == labels).mean()))
                empties.append(gc[name, seed, label]["empty_maps"])
                changed.append(gc[name, seed, label]["changed"])
            broken = [a < cfg.explain.broken_below for a in accs]
            rows.append({
                "model": name, "setting": label,
                "test_acc_per_seed": " / ".join(f"{a:.3f}" for a in accs),
                "broken_seeds": " / ".join("broken" if b else "ok" for b in broken),
                "empty_maps_per_seed": " / ".join(map(str, empties)),
                "changed_vs_fp32_per_seed": " / ".join(map(str, changed)),
            })
    out["gradcam_coverage"] = rows

    # Sanity check: median Spearman to the original maps after each randomization step.
    files = [ex / "sanity" / f"{n}_seed{s}.json" for n in cfg.train.models for s in cfg.seeds]
    if all(f.exists() for f in files):
        rows = []
        for name in cfg.train.models:
            runs = [json.loads((ex / "sanity" / f"{name}_seed{s}.json").read_text()) for s in cfg.seeds]
            for k, step in enumerate(runs[0]["steps"]):
                vals = [r["steps"][k]["median_spearman"] for r in runs]
                rows.append({"model": name, "step": k + 1,
                             "randomized_down_to": step["randomized_down_to"],
                             "median_spearman_vs_original": mean_sd(vals, 3),
                             "undefined_per_seed": " / ".join(str(r["steps"][k]["undefined"]) for r in runs)})
        out["sanity_randomization"] = rows

    # Score-CAM: does the simulated W8A8 model's heatmap match the real INT8 model's?
    def sc(name, seed, label):
        f = ex / "scorecam" / f"{name}_seed{seed}" / f"{label}.npz"
        return np.load(f) if f.exists() else None

    rows = []
    for name in cfg.train.models:
        for seed in cfg.seeds:
            z = {lab: sc(name, seed, lab) for lab in ("FP32", "W8A8", "INT8")}
            if any(v is None for v in z.values()):
                continue

            def med_rho(a, b):
                r = [spearmanr(x.ravel(), y.ravel()).statistic for x, y in zip(a["maps"], b["maps"])
                     if x.std() > 0 and y.std() > 0]
                return float(np.median(r)), len(a["maps"]) - len(r)

            sim_real, und1 = med_rho(z["W8A8"], z["INT8"])
            fp_real, und2 = med_rho(z["FP32"], z["INT8"])
            rows.append({"model": name, "seed": seed, "images": len(z["INT8"]["maps"]),
                         "simulated_W8A8_vs_real_INT8": f"{sim_real:.3f}",
                         "FP32_vs_real_INT8": f"{fp_real:.3f}",
                         "same_prediction_W8A8_vs_INT8": int((z["W8A8"]["pred"] == z["INT8"]["pred"]).sum()),
                         "undefined": f"{und1} / {und2}"})
    if rows:
        out["scorecam_int8_check"] = rows
    return out


def write_table(rows: list[dict], stem: str, cfg: Config, note: str) -> None:
    out = cfg.paths.results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = list(rows[0])
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
        *("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows),
    ]
    (out / f"{stem}.md").write_text(f"{note}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / stem}.csv and .md")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    summary, per_seed, n_excluded = fp32_tables(cfg)
    base = (
        f"FP32 baselines on BloodMNIST {cfg.data.size}px, seeds {list(cfg.seeds)}. "
        "Test accuracy is for the checkpoint with the best validation accuracy; "
        "hyperparameters were not tuned (see docs/DECISIONS.md). "
        f"test_acc uses the official test set; test_acc_clean leaves out the {n_excluded} "
        "test images that are exact copies of training or validation images "
        "(results/tables/duplicate_images.csv)."
    )
    write_table(summary, "fp32_baselines", cfg, base + " Values are mean ± sample SD over seeds.")
    write_table(per_seed, "fp32_baselines_per_seed", cfg, base)

    int8 = int8_tables(cfg)
    if int8 is None:
        print("INT8 results not complete yet; skipping INT8 tables")
    else:
        summary8, per_seed8 = int8
        note8 = (
            f"Real INT8 post-training quantization ({cfg.quant.calib_images} calibration images "
            f"from the training set, PyTorch's standard {cfg.quant.backend} recipe). FP32 and INT8 "
            "are both evaluated on the CPU on the official test set (3421 images); int8_acc_clean "
            f"leaves out the {n_excluded} duplicated test images. same_prediction = share of test "
            "images where INT8 predicts the same class as FP32; changed = number of test images "
            "whose prediction changed. Sizes are saved weights in MB (10^6 bytes)."
        )
        write_table(summary8, "int8_ptq", cfg, note8 + " Values are mean ± sample SD over seeds; "
                    "changed_of_3421 lists seeds " + ", ".join(map(str, cfg.seeds)) + ".")
        write_table(per_seed8, "int8_ptq_per_seed", cfg, note8)

    fq = fakequant_tables(cfg)
    if fq is None:
        print("fake-quantization results not complete yet; skipping M2 tables")
    else:
        sweep_rows, check_rows = fq
        write_table(
            sweep_rows, "bitwidth_sweep", cfg,
            "Simulated (fake) quantization, evaluated on the GPU on the official test set "
            f"(3421 images). W = weight bits, A = activation bits; first layer, last layer and "
            f"input stay at {cfg.fakequant.edge_bits} bits. Sweep 'both' lowers weights and "
            "activations together; sweep 'weights' lowers only the weights. Same 512 "
            "calibration images and the same standard recipe as the real INT8 models (D16). "
            "acc_clean leaves out the "
            f"{n_excluded} duplicated test images. same_prediction = share of test images "
            "with the same predicted class as the FP32 model. Values are mean ± sample SD over "
            "seeds; changed_of_3421 lists seeds " + ", ".join(map(str, cfg.seeds)) + ".",
        )
        write_table(
            check_rows, "fake_vs_real_int8", cfg,
            "Faithfulness check of the simulator: predictions of the simulated W8A8 model "
            "(GPU) vs the real INT8 model from M1 (CPU), on the 3421 test images.",
        )

    notes = {
        "gradcam_coverage": (
            "Grad-CAM on all 3421 test images (the 6 duplicates are analysed apart later), per "
            f"setting, seeds {list(cfg.seeds)}. A model counts as broken when its test accuracy "
            f"is below {cfg.explain.broken_below:.0%} (rule fixed before any heatmaps, D21). Empty "
            "maps: the model's class score was clipped by the simulated rounding, so no gradient "
            "reached the explained layer (D23)."),
        "sanity_randomization": (
            "Sanity check (Adebayo et al., 2018): FP32 models, layers re-initialised cumulatively "
            "from the output side; Grad-CAM on 200 test images (25 per class) for the class the "
            "trained model predicted. Value: median per-image Spearman rank correlation to the "
            "original maps, mean ± SD over seeds. Values near 0 mean the maps depend on the "
            "trained weights, as a valid explanation method should. undefined = maps that are "
            "constant (e.g. all zero), where a rank correlation is not defined."),
        "scorecam_int8_check": (
            "Score-CAM on 200 test images (25 per class): median per-image Spearman rank "
            "correlation between heatmaps of the simulated W8A8 model and the real INT8 model, "
            "and between FP32 and real INT8. A high first value means the simulation also "
            "reproduces the real INT8 model's explanations, not only its predictions. undefined "
            "= image pairs with a constant map (W8A8-vs-INT8 / FP32-vs-INT8)."),
    }
    for stem, rows in m3_tables(cfg).items():
        write_table(rows, stem, cfg, notes[stem])

    sim_path = cfg.paths.runs_dir / "metrics" / "similarity_summary.json"
    if sim_path.exists():
        sims = json.loads(sim_path.read_text())
        mc = cfg.metrics
        common = (
            "Grad-CAM heatmaps compared on their 7x7 grid, 3415 clean test images. Measures: "
            "spearman = rank agreement of the 49 squares; top_overlap = intersection over union "
            f"of the {mc.top_k_cells} highest squares; ssim = structural similarity "
            f"({mc.ssim_win_size}x{mc.ssim_win_size} window). 1 = identical for all three. Pairs "
            "where a map is constant (e.g. empty) are left out and counted in pairs_left_out. "
            f"95% intervals in brackets: {mc.bootstrap_samples} resamples of the test images. ")
        write_table(sims["similarity_vs_fp32"], "similarity_vs_fp32", cfg, common + (
            "Each row: mean over images, mean ± SD over seeds, [95% interval]. The noise floor "
            "row compares FP32 models of different seeds (pairs 0-1, 0-2, 1-2) on images where "
            "both predict the same class: how much heatmaps differ from retraining alone. "
            "Quantized rows compare each quantized model with its own FP32 model; broken seeds "
            "(test accuracy below 50%, D21) are left out and listed."))
        write_table(sims["similarity_by_prediction"], "similarity_by_prediction", cfg, common + (
            "Images whose prediction stayed the same vs changed, pooled over working seeds "
            "(mean [95% interval]). For changed images, map_explains says whether the quantized "
            "map is for its own new prediction or for the FP32 model's class."))
        if sims["similarity_broken"]:
            write_table(sims["similarity_broken"], "similarity_broken", cfg, common + (
                "Settings where every seed is broken (test accuracy below 50%, D21). Shown for "
                "completeness; these models give nearly the same answer for every image, so their "
                "heatmaps do not explain a real decision."))

    gc_dir = cfg.paths.runs_dir / "explain" / "gradcam"
    if (gc_dir / f"{cfg.train.models[0]}_seed{cfg.seeds[0]}" / "W8A8.npz").exists():
        rows = []
        excluded = set(load_excluded_test_indices(cfg))
        for name in cfg.train.models:
            all_gaps, flip_gaps = [], []
            for seed in cfg.seeds:
                lg = np.load(run_dir(cfg, name, seed) / "test_logits.npy")
                srt = np.sort(lg, axis=1)
                gap = srt[:, -1] - srt[:, -2]
                keep = np.array([i not in excluded for i in range(len(gap))])
                ch = np.load(gc_dir / f"{name}_seed{seed}" / "W8A8.npz")["changed"]
                ch = np.array([i for i in ch if i not in excluded], dtype=int)
                all_gaps.append(gap[keep])
                flip_gaps.append(gap[ch])
            a, f = np.concatenate(all_gaps), np.concatenate(flip_gaps)
            rows.append({"model": name, "flipped_at_W8A8": len(f),
                         "median_gap_flipped": f"{np.median(f):.2f}" if len(f) else "-",
                         "max_gap_flipped": f"{f.max():.2f}" if len(f) else "-",
                         "median_gap_all_images": f"{np.median(a):.2f}"})
        write_table(rows, "flip_margins", cfg,
                    "FP32 gap between the top two class scores (logits), pooled over seeds, for "
                    "clean test images whose prediction changes at W8A8 vs for all clean test "
                    "images. Small gaps mean the FP32 model was nearly undecided between two classes.")

    from .faithfulness import summary as faith_summary

    faith = faith_summary(cfg)
    if faith is None:
        print("faithfulness results not complete yet; skipping faithfulness tables")
    else:
        fnote = (
            "Deletion/insertion (Petsiuk et al., 2018) on 3415 clean test images, Grad-CAM square "
            f"order, {cfg.faithfulness.steps} steps of ~10% of the image; removed squares show a "
            "blurred copy of the image (D30-D32). AUC = area under the probability of the explained "
            "class. Lower deletion AUC and higher insertion AUC = more faithful. gain_vs_random = "
            "improvement over removing squares in a fixed random order (higher = more faithful). "
            "Mean over images, mean ± SD over seeds, [95% interval from resampling images]. Images "
            "with an empty heatmap are left out (counted).")
        write_table(faith["faithfulness"], "faithfulness", cfg,
                    fnote + " Broken seeds (accuracy below 50%, D21) are left out and listed.")
        if faith["faithfulness_broken"]:
            write_table(faith["faithfulness_broken"], "faithfulness_broken", cfg,
                        fnote + " Settings where every seed is broken (D21), shown for completeness.")

    obs_path = cfg.paths.runs_dir / "fakequant" / "observer_check.json"
    if obs_path.exists():
        obs = json.loads(obs_path.read_text())
        write_table(
            [{"model": r["model"], "seed": r["seed"], "setting": r["setting"],
              "stock_acc": f"{r['stock_acc']:.4f}", "levels_aware_acc": f"{r['levels_aware_acc']:.4f}"}
             for r in obs],
            "observer_check", cfg,
            "Activation range search, tested before choosing (D16): PyTorch's stock "
            "HistogramObserver (always assumes 256 levels) vs a variant told the real number of "
            "levels. Test accuracy, seed-0 models. The stock observer was equal or better, so "
            "all results use it.",
        )

    lat = latency_tables(cfg)
    if lat is None:
        print("latency results missing or outdated; skipping latency tables")
    else:
        main_rows, diag_rows, setup = lat
        where = (f"One laptop only ({setup['cpu']}, {setup['logical_cpus']} logical CPUs), "
                 f"PyTorch {setup['torch']}, {setup['backend']} INT8 engine, batch size 1, "
                 "seed-0 models. Times on other machines or engines can differ a lot.")
        write_table(
            main_rows, "cpu_latency", cfg,
            f"CPU time per image on 1 thread, in milliseconds. {setup['rounds']} rounds alternate "
            f"FP32 and INT8; each round's value is the median of {setup['runs_per_round']} runs "
            f"after {setup['warmup']} warm-up runs. Shown: median over rounds (lowest-highest "
            "round in brackets); int8_faster_by is the median of per-round FP32/INT8 ratios. "
            + where,
        )
        write_table(
            diag_rows, "cpu_latency_multithread", cfg,
            "Multi-thread check, reported as a limitation of this setup. *_vs_1_thread compares "
            "each median with the same model's 1-thread median from cpu_latency: below 1x means "
            "more threads helped, above 1x means they made it slower. Where INT8 gets slower with "
            "more threads while FP32 gets faster, the cause is most likely the threading of this "
            "PyTorch build on Windows (not investigated further), not INT8 as such. "
            "Median over rounds (lowest-highest round in brackets), milliseconds. " + where,
        )


if __name__ == "__main__":
    main()

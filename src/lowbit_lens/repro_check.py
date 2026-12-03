"""Milestone M5: does rebuilding from scratch reproduce the stored results? (D35)

    python -m lowbit_lens.reproduce --config configs/repro_check.toml   # rebuild (~2 h)
    python -m lowbit_lens.repro_check                                   # compare

The rebuild retrains ResNet-18 seed 0 from scratch into runs_repro/ and runs its
whole pipeline. This script compares every saved artifact of that rebuild with
the original run in runs/ and writes results/tables/reproduction_check.md.
CPU timings are not compared (they depend on the moment, D13).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, load_config

REPRO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "repro_check.toml"


def compare_arrays(a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False, float("inf")
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    return bool(np.all(diff == 0)), float(np.nanmax(diff)) if diff.size else 0.0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--repro-config", default=str(REPRO_CONFIG))
    args = p.parse_args(argv)
    orig, rep = load_config(args.config), load_config(args.repro_config)
    name, seed = rep.train.models[0], rep.seeds[0]
    O, R = orig.paths.runs_dir, rep.paths.runs_dir
    rows = []

    def add(artifact: str, what: str, a, b, note: str = "") -> None:
        same, diff = compare_arrays(a, b)
        rows.append({"artifact": artifact, "compared": what, "identical": "yes" if same else "no",
                     "max_abs_difference": f"{diff:.3g}", "note": note})

    run = f"{name}_seed{seed}"
    mo = json.loads((O / "fp32" / run / "metrics.json").read_text())
    mr = json.loads((R / "fp32" / run / "metrics.json").read_text())
    add("FP32 training", "best epoch, val acc, test acc",
        [mo["best_epoch"], mo["val_acc"], mo["test_acc"]], [mr["best_epoch"], mr["val_acc"], mr["test_acc"]])
    add("FP32 training", "test class scores (3421 x 8)",
        np.load(O / "fp32" / run / "test_logits.npy"), np.load(R / "fp32" / run / "test_logits.npy"))
    add("real INT8 (M1)", "test class scores, CPU",
        np.load(O / "int8" / run / "test_logits.npy"), np.load(R / "int8" / run / "test_logits.npy"))
    for d in sorted((O / "fakequant" / run).iterdir()):
        add(f"simulated {d.name} (M2)", "test class scores, GPU",
            np.load(d / "test_logits.npy"), np.load(R / "fakequant" / run / d.name / "test_logits.npy"))
    for f in sorted((O / "explain" / "gradcam" / run).glob("*.npz")):
        a, b = np.load(f), np.load(R / "explain" / "gradcam" / run / f.name)
        add(f"Grad-CAM {f.stem} (M3)", "3421 maps (7x7)", a["maps"], b["maps"])
    for f in sorted((O / "explain" / "scorecam" / run).glob("*.npz")):
        a, b = np.load(f), np.load(R / "explain" / "scorecam" / run / f.name)
        add(f"Score-CAM {f.stem} (M3)", "200 maps (7x7)", a["maps"], b["maps"])
    so = json.loads((O / "explain" / "sanity" / f"{run}.json").read_text())
    sr = json.loads((R / "explain" / "sanity" / f"{run}.json").read_text())
    add("sanity check (M3)", "median Spearman per randomization step",
        [s["median_spearman"] for s in so["steps"]], [s["median_spearman"] for s in sr["steps"]])
    for f in sorted((O / "faithfulness" / run).glob("*.npz")):
        a, b = np.load(f), np.load(R / "faithfulness" / run / f.name)
        add(f"faithfulness {f.stem} (M4)", "deletion/insertion curves (float16)", a["probs"], b["probs"])

    out = orig.paths.results_dir / "tables"
    cols = list(rows[0])
    identical = sum(r["identical"] == "yes" for r in rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|",
             *("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows)]
    note = (f"Reproduction check (D35): {name} seed {seed} retrained from scratch and run through the "
            f"whole pipeline (`configs/repro_check.toml`), compared with the original run. "
            f"{identical} of {len(rows)} artifacts are identical to the last digit; the rest show the "
            f"largest difference. CPU timings are not compared.")
    (out / "reproduction_check.md").write_text(note + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"{identical}/{len(rows)} artifacts identical; wrote {out / 'reproduction_check.md'}")


if __name__ == "__main__":
    main()

"""Regenerate every result in the repo with one command.

    python -m lowbit_lens.reproduce            # reuse finished runs, fill in missing ones
    python -m lowbit_lens.reproduce --force    # retrain everything from scratch

Stages so far (more are added as milestones land, see docs/MILESTONES.md):
    1. fine-tune FP32 baselines (every model x seed) -> runs/fp32/
    2. data audit: duplicate images  -> results/tables/duplicate_images.{json,csv}
    3. per-image test predictions    -> runs/fp32/*/test_logits.npy (if missing)
    4. real INT8 quantization + CPU timing -> runs/int8/  (milestone M1)
    5. simulated 8/6/4/2-bit sweep   -> runs/fakequant/   (milestone M2)
    6. Grad-CAM, sanity check, Score-CAM -> runs/explain/ (milestone M3; Score-CAM
       on real INT8 models takes several hours on a laptop CPU)
    7. heatmap similarity + noise floor -> runs/metrics/   (milestone M4)
    8. faithfulness (deletion/insertion) -> runs/faithfulness/ (M4; several hours)
    9. tables                        -> results/tables/*.{csv,md}
   10. figures                       -> results/figures/*.png   (milestone M5)
"""

from __future__ import annotations

import argparse
import os

# Hide per-image progress bars (pytorch-grad-cam prints one per image). tqdm reads
# this setting when it is first imported, so it must be set before any import below.
os.environ.setdefault("TQDM_DISABLE", "1")

from . import audit, explain, fakequant, faithfulness, figures, metrics, predict, quantize, report, train
from .config import DEFAULT_CONFIG, load_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--force", action="store_true", help="retrain even if a finished run exists")
    args = p.parse_args(argv)
    cfg = load_config(args.config)

    todo = [
        (m, s) for s in cfg.seeds for m in cfg.train.models
        if args.force or not (train.run_dir(cfg, m, s) / "metrics.json").exists()
    ]
    if todo:
        print("[1/10] training: " + ", ".join(f"{m} seed {s}" for m, s in todo))
        for s in dict.fromkeys(s for _, s in todo):  # one call per seed, in order
            models = [m for m, s2 in todo if s2 == s]
            train.main(["--config", args.config, "--models", *models, "--seeds", str(s)])
    else:
        print("[1/10] training: all FP32 runs present, skipping (use --force to retrain)")

    print("[2/10] data audit")
    audit.main(["--config", args.config])
    print("[3/10] test predictions")
    predict.main(["--config", args.config])
    print("[4/10] INT8 quantization and CPU timing")
    quantize.main(["--config", args.config] + (["--force"] if args.force else []))
    print("[5/10] simulated bit-width sweep")
    fakequant.main(["--config", args.config, "--observer-check"] + (["--force"] if args.force else []))
    print("[6/10] heatmaps: Grad-CAM, sanity check, Score-CAM")
    for stage in ("gradcam", "sanity", "scorecam"):
        explain.main([stage, "--config", args.config] + (["--force"] if args.force else []))
    print("[7/10] heatmap similarity and noise floor")
    metrics.main(["--config", args.config])
    print("[8/10] faithfulness (deletion/insertion)")
    faithfulness.main(["--config", args.config] + (["--force"] if args.force else []))
    print("[9/10] tables")
    report.main(["--config", args.config])
    print("[10/10] figures")
    figures.main(["--config", args.config])


if __name__ == "__main__":
    main()

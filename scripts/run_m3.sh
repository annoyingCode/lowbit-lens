#!/usr/bin/env bash
# Milestone M3 run, in order (about 11 hours on an RTX 4050 laptop):
#   1. redo the M2 sweep with the shared GPU batch size (D24) and the observer check
#   2. Grad-CAM for every model, seed and setting on all test images
#   3. weight-randomization sanity check (FP32 models)
#   4. Score-CAM on 200 images: FP32, simulated W8A8 and real INT8
# Each step skips work that is already done, so the script can be restarted.
#
#   bash scripts/run_m3.sh            # from the repo root; logs go to runs/explain/m3.log
set -euo pipefail
export PYTHONUNBUFFERED=1
mkdir -p runs/explain
# Use the project's own environment directly, whatever `python` on PATH points to.
PY=.venv/Scripts/python; [[ -x "$PY" ]] || PY=.venv/bin/python
run() { echo "=== $* ($(date))"; "$PY" -u -W ignore -m "$@"; }
{
  if [[ ! -f runs/fakequant/.batch64_done ]]; then
    run lowbit_lens.fakequant --force --observer-check
    touch runs/fakequant/.batch64_done
  fi
  run lowbit_lens.explain gradcam
  run lowbit_lens.explain sanity
  run lowbit_lens.explain scorecam
  echo "=== all M3 steps finished ($(date))"
} 2>&1 | tee -a runs/explain/m3.log

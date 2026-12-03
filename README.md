# lowbit-lens

**When a CNN is quantized, its accuracy often barely changes. Does it still base
its decisions on the same evidence?**

This project measures how Grad-CAM explanations of image classifiers change as
numeric precision drops from 32-bit floats to 8, 6, 4 and 2 bits, on blood-cell
microscopy images (BloodMNIST).

**Scope of the claims.** The dataset has no ground-truth regions, so the project
tests whether quantized models stay *consistent* with the FP32 model's
explanations and whether those explanations stay *faithful* to the model. It does
not test whether any model looks at the medically correct evidence. Each design
choice and its alternatives are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

> **Status: work in progress.** Done: FP32 baselines (M0), real INT8
> quantization (M1), the simulated 8/6/4/2-bit sweep (M2), the heatmaps with
> their checks (M3), the comparison across bit-widths (M4) and figures with a
> reproduction check (M5). Next: write-up and demo (M7); quantization-aware
> training (M6) is optional.
> Every number here comes from a table the code generates; see
> [docs/MILESTONES.md](docs/MILESTONES.md) for the plan.

## Related work and what this project adds

Earlier studies have compared explanations of quantized and full-precision
image classifiers: Rabbi et al. (2026, preprint) with Grad-CAM and LIME on five
CNNs at INT8/INT4; Kerkouri et al. (2024) with Grad-CAM++ on ImageNet; and
Angelakis (2026, preprint) with a quantization-aware vision transformer on
MedMNIST, including BloodMNIST. All report that explanation stability depends
strongly on the architecture. This project builds on that work with controls
those studies do not combine: a **seed-to-seed noise floor** to judge how large
a change is, a check that **simulated quantization reproduces real INT8
explanations**, an analysis of **changed predictions split by which class the
map explains**, and a full **8/6/4/2-bit sweep with sanity checks** on a medical
dataset. Summaries and caveats: [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

## Study design

| | |
|---|---|
| **Data** | [BloodMNIST](https://medmnist.com/) (MedMNIST v2): 17,092 images, 8 blood-cell classes, official train/val/test split, 224 px |
| **Models** | ResNet-18, MobileNetV2, GoogLeNet: ImageNet-pretrained (torchvision), fine-tuned in FP32 with 3 seeds each |
| **Quantization** | Real INT8 post-training static quantization; simulated ("fake") quantization at 8/6/4/2 bits; optionally INT8 quantization-aware training |
| **Explanations** | Grad-CAM on FP32 and fake-quantized models; Score-CAM (gradient-free) on FP32, fake and real INT8 models |
| **Metrics** | Accuracy, model size, CPU latency; heatmap similarity to FP32 (Spearman rank correlation, top-k% region IoU, SSIM); faithfulness (deletion/insertion AUC); prediction-flipped vs unchanged images analysed separately |
| **Noise floor** | Heatmap similarity between FP32 models that differ only in their training seed: quantization effects are judged against it |
| **Sanity check** | Model-parameter randomization test (Adebayo et al., 2018) |

**A technical trap the design works around:** real INT8 PyTorch models run on
integer kernels that have no autograd, so gradient-based Grad-CAM cannot run on
them. Grad-CAM therefore runs on fake-quantized models (float tensors rounded to
the low-bit grid, which keeps gradients), and a gradient-free method (Score-CAM)
runs on the true INT8 models to check that the fake-quantized picture holds.

## Results

### Main findings so far

Read every number with its table; all come from the code, with 95% intervals.

- **At 8 bits, explanations barely change.** Grad-CAM maps of INT8-simulated
  models agree with their FP32 models far more closely (rank correlation
  0.993-0.999) than two FP32 models trained with different seeds agree with each
  other (the **noise floor**, about 0.95). Faithfulness (deletion/insertion) is
  unchanged. Simulated and real INT8 heatmaps match (Score-CAM, 0.997-1.000).
- **Below 8 bits it depends on the architecture.** ResNet-18 stays above the
  noise floor even at 4 bits (0.969 at W4A4). GoogLeNet at 4 bits (about
  0.91-0.92) and MobileNetV2 already at 6-bit weights and activations (0.928 at
  W6A6) fall below it: quantization then changes the explanations more than
  retraining with another seed does. (MobileNetV2 with only its weights at 6 bits
  stays above the floor, at 0.971.)
- **Changed predictions.** When an 8-bit model changes its answer, its map for
  the *original* class stays almost identical to the FP32 map (0.98-0.999 for
  all three models): the flip comes from nearly tied class scores, not from
  looking elsewhere. (Those images had a median FP32 gap of 0.13-0.37 between
  their top two class scores, against about 11-12 for all images;
  [flip_margins.md](results/tables/flip_margins.md).) At 6 bits this still holds for ResNet-18 and GoogLeNet
  (0.97-0.998) but not for MobileNetV2 (0.82 at W6A6); at 4 bits it weakens for
  ResNet-18 (0.90 at W4A4) and breaks down for GoogLeNet (0.62-0.66).
- **Faithfulness below 8 bits is ambiguous.** At 4 bits the deletion test says
  maps became less faithful while the insertion test says more faithful,
  relative to a random order. Both tests depend on how confident a model is,
  which quantization also changes, so no single direction is claimed.
- **Caveats.** One dataset (BloodMNIST, where models are very confident), three
  CNNs, simulated quantization below 8 bits, untuned training, and Grad-CAM on
  MobileNetV2 keeps some similarity even with random weights (sanity check).

### Figures

![Heatmap agreement with FP32 vs bit-width, with the seed-to-seed noise floor](results/figures/similarity_vs_bits.png)

![Grad-CAM heatmaps of GoogLeNet across bit-widths](results/figures/heatmaps_googlenet.png)

More: [accuracy vs bits](results/figures/accuracy_vs_bits.png),
[faithfulness vs bits](results/figures/faithfulness_vs_bits.png),
heatmap grids for [ResNet-18](results/figures/heatmaps_resnet18.png) and
[MobileNetV2](results/figures/heatmaps_mobilenet_v2.png), and
[changed predictions at 4 bits](results/figures/changed_predictions_googlenet_W4A4.png).
Example images are picked by a fixed rule, not by hand (D36); every figure has a
table with the exact numbers.

### All tables

- **FP32 baselines:** [fp32_baselines.md](results/tables/fp32_baselines.md):
  test accuracy for 3 models x 3 seeds, standard untuned training recipe.
- **Real INT8 post-training quantization:** [int8_ptq.md](results/tables/int8_ptq.md):
  accuracy, agreement with FP32 predictions and model size. On this dataset
  INT8 changes very few predictions; whether it changes the explanations is
  what the next milestones test.
- **Bit-width sweep (simulated quantization):** [bitwidth_sweep.md](results/tables/bitwidth_sweep.md):
  accuracy and changed predictions at 8, 6, 4 and 2 bits, for weights and
  activations together and for weights only. The simulator's 8-bit predictions
  were checked against the real INT8 models
  ([fake_vs_real_int8.md](results/tables/fake_vs_real_int8.md)), and the
  activation range search was tested before choosing it
  ([observer_check.md](results/tables/observer_check.md)).
- **Heatmaps (M3):** Grad-CAM for every model, seed and setting on all test
  images, using the pytorch-grad-cam library with three small, tested adapters
  ([gradcam_coverage.md](results/tables/gradcam_coverage.md) lists empty maps
  and which models count as broken under a rule fixed in advance, D21).
- **Sanity check:** [sanity_randomization.md](results/tables/sanity_randomization.md).
  When the trained weights are scrambled, Grad-CAM maps of ResNet-18 and
  GoogLeNet become unrelated to the originals, as they should. MobileNetV2's
  maps keep a modest similarity (median rank correlation about 0.27) even with
  all weights random, so part of its map shape is not learned; this is a
  caveat for interpreting MobileNetV2's heatmaps.
- **Simulated vs real INT8 heatmaps:** [scorecam_int8_check.md](results/tables/scorecam_int8_check.md).
  Score-CAM, which needs no gradients, runs on the real INT8 models. Their
  heatmaps match the simulated W8A8 models' heatmaps closely (median rank
  correlation 0.997-1.000 across models and seeds), so the simulated models,
  which Grad-CAM needs, stand in well for real INT8 ones.
- **Heatmap similarity (M4):** [similarity_vs_fp32.md](results/tables/similarity_vs_fp32.md)
  (rank agreement, top-10-square overlap and SSIM on the 7x7 maps, with the
  seed-to-seed noise floor), [similarity_by_prediction.md](results/tables/similarity_by_prediction.md)
  (changed vs unchanged predictions) and [similarity_broken.md](results/tables/similarity_broken.md).
- **Faithfulness (M4):** [faithfulness.md](results/tables/faithfulness.md),
  deletion and insertion with a blurred-image baseline and a random-order
  reference ([faithfulness_broken.md](results/tables/faithfulness_broken.md) for broken models).
- **CPU speed (one laptop only):** [cpu_latency.md](results/tables/cpu_latency.md)
  for 1 thread, measured in alternating rounds, and
  [cpu_latency_multithread.md](results/tables/cpu_latency_multithread.md), a
  limitation of this setup (D13 in the decision log). Speed numbers from one
  laptop should not be read as general speed-ups.

**Data audit.** The official BloodMNIST split contains a few byte-identical
images, including 6 test images that also appear in the training or validation
set (one with a conflicting label). Results use the official split and also
report a clean test accuracy without those 6 images; they are also excluded from
the heatmap analysis. Details: [docs/DECISIONS.md](docs/DECISIONS.md) (D10) and
[results/tables/duplicate_images.csv](results/tables/duplicate_images.csv).

## Reproduce

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for
training (developed on an RTX 4050 Laptop, 6 GB). The lockfile pins PyTorch
2.14.1 built for CUDA 13.0, which needs a recent NVIDIA driver; no separate CUDA
toolkit is required.

```bash
uv sync                                  # create .venv from uv.lock
uv run pytest                            # fast CPU checks
uv run python -m lowbit_lens.reproduce   # download data, train, regenerate tables
```

**Reproduction check:** ResNet-18 (seed 0) was rebuilt from scratch with the
one command and compared with the stored results: 28 of 30 saved results are
identical to the last digit, and the other two (Score-CAM on the GPU) differ
negligibly ([reproduction_check.md](results/tables/reproduction_check.md), D35).

All settings live in [configs/default.toml](configs/default.toml); seeds are fixed
and cuDNN runs in deterministic mode. A few GPU training kernels have no
deterministic version, so retraining can differ very slightly from run to run;
that variation is much smaller than the seed-to-seed spread the results report. BloodMNIST (a 1.5 GB file at 224 px) downloads
to `data/` on first run. If Zenodo is slow, `bash scripts/download_data.sh` fetches
the same file over parallel resumable connections and checks its MD5.

Useful pieces on their own:

```bash
uv run python -m lowbit_lens.train --models resnet18 --seeds 0   # one run
uv run python -m lowbit_lens.train --epochs 1 --limit 512     # smoke test (writes to runs/smoke/)
uv run python -m lowbit_lens.report                           # rebuild tables from finished runs
```

## Repository layout

```
configs/default.toml     every experiment setting
src/lowbit_lens/
  config.py              typed config loading
  seed.py                seeding and determinism
  data.py                BloodMNIST loading, GPU-side augmentation
  models.py              quantizable ResNet-18 / MobileNetV2 / GoogLeNet
  train.py               FP32 fine-tuning and test evaluation
  audit.py               duplicate-image check across splits
  predict.py             per-image test predictions for finished runs
  quantize.py            real INT8 quantization, size and CPU timing (M1)
  fakequant.py           simulated 8/6/4/2-bit quantization sweep (M2)
  explain.py             Grad-CAM, Score-CAM and the sanity check (M3)
  metrics.py             heatmap similarity and the noise floor (M4)
  faithfulness.py        deletion/insertion test (M4)
  figures.py             all figures, drawn from saved results (M5)
  repro_check.py         compares a from-scratch rebuild with the stored results (M5)
  report.py              tables built from run outputs
  reproduce.py           the one command that regenerates everything
tests/                   CPU unit tests
results/                 generated tables and figures (committed)
runs/, data/             checkpoints and downloads (not committed)
scripts/download_data.sh fallback dataset download
scripts/run_m3.sh        the M3 runs in order, restartable (Score-CAM on real INT8 takes hours)
docs/MILESTONES.md       plan
docs/DECISIONS.md        every design choice, with reasons and alternatives
docs/RELATED_WORK.md     closest prior work, read in full, and what this project adds
```

## References

- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Wang et al., *Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks*, CVPR Workshops 2020.
- Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018.
- Petsiuk et al., *RISE: Randomized Input Sampling for Explanation of Black-box Models*, BMVC 2018 (deletion/insertion metrics).
- Rabbi, Farabe & Rahman, *Same Predictions, Different Reasons: The Effect of Quantization on Model Explanations*, arXiv:2607.22872, 2026 (preprint).
- Kerkouri et al., *Quantization Effects on Neural Networks Perception: How would quantization change the perceptual field of vision models?*, arXiv:2403.09939, 2024.
- Angelakis, *qZACH-ViT: Quantization-Aware Intrinsic Explanations with Recursive Attribution-Stabilized Optimization*, arXiv:2607.15421, 2026 (preprint).
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.
- Yang et al., *MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification*, Scientific Data 2023.
- Acevedo et al., *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems*, Data in Brief 2020 (source of BloodMNIST).

## How this project was built

I used Claude (Anthropic's AI assistant) as a coding and research assistant
throughout this project. Claude wrote most of the code, ran the experiments
and drafted the documentation. I set the research question and study design,
discussed and approved every design choice (each one is recorded with its
alternatives in [docs/DECISIONS.md](docs/DECISIONS.md)), questioned results
that looked wrong, and decided what the project does and does not claim.
Commits made with Claude's help are marked `Co-Authored-By: Claude`.

Mistakes caught along the way are recorded in the decision log rather than
hidden (see D13 and D16).

## License

Code: [MIT](LICENSE). Data: BloodMNIST is distributed by MedMNIST under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); it is downloaded at run
time and not included in this repository.

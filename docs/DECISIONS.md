# Decision log

Every design choice, the reason for it and the alternatives considered. Status is
**agreed** (discussed and confirmed), **proposed** (in use, still open for
discussion) or **revised** (changed; the entry says what changed and why).

## D1. Research question and claims (agreed)

- **Question:** when a CNN is quantized, do its Grad-CAM explanations stay
  consistent with those of the FP32 model, and do they stay faithful to the
  model's own behaviour?
- **What we do not claim:** BloodMNIST has no ground-truth regions, and each image
  is mostly one centred cell. So we cannot say whether a model looks at the
  *correct* evidence, only whether quantized models look where the FP32 model
  looks (consistency) and whether the heatmaps track what drives the prediction
  (faithfulness, via deletion/insertion).
- **Novelty:** no claim of being first. A literature check comes before any
  framing in the README or blog post (scheduled in M4).
- **Literature check done (M4, D33):** closely related prior work exists
  (docs/RELATED_WORK.md); the project is framed as a controlled study that
  builds on it.
- *Alternative considered:* adding a dataset with segmentation masks to test
  "right evidence". Rejected for now (1–2 weeks of extra work); possible later
  extension.

## D2. Dataset resolution: 224 px (agreed)

Grad-CAM's map has the resolution of the last conv layer, which is input size ÷ 32:
2×2 at 64 px, 4×4 at 128 px, 7×7 at 224 px. Top-k% IoU and SSIM on a 4×4 grid
are too coarse to mean much. 224 px is also the ImageNet pretraining size and a
native MedMNIST+ size (no resampling by us).
- *Cost:* a 1.5 GB download, about 2.6 GB of RAM for all splits, slower training.
- *Alternatives:* 128 px (4×4 maps); 128 px upscaled to 224 (7×7 maps, but no
  real detail added and the same compute as 224).

## D3. Three training seeds per model (agreed)

Seeds 0, 1, 2. They give a spread (mean ± SD) for every result and a **noise
floor**: the heatmap similarity between two FP32 models that differ only in
their seed. A quantization effect is meaningful only relative to that floor.
- *Cost:* 3× training time.
- *Alternatives:* 1 seed (cannot separate quantization effects from retraining
  variation); 2 seeds (noise floor but no spread).

## D4. Training recipe: standard defaults, not tuned (agreed)

AdamW, peak learning rate 5e-4 with a one-cycle schedule (10% warm-up), weight
decay 1e-4, 15 epochs, batch 64, bfloat16 mixed precision for training speed
only. Augmentation: random rotations by 90° and flips (the 8 symmetries of the
square; cells have no canonical orientation). The checkpoint with the best
validation accuracy is kept, and the test set is evaluated exactly once.
- The same recipe is used for all three models and was not tuned. The study
  compares each model with its own quantized versions, so the baselines need to
  be solid, not state of the art. This is stated next to every accuracy table.
- *Alternative:* a small learning-rate search on the validation set.

## D5. Quantizable torchvision model variants (agreed)

`torchvision.models.quantization` versions of ResNet-18, MobileNetV2 and GoogLeNet,
loaded with the standard ImageNet weights. In FP32 they compute the same function
as the standard models, and they contain what real INT8 conversion needs (quant
stubs, fusable Conv+BN+ReLU blocks, quantization-safe residual adds). Fine-tuning
these variants means the exact same weights are later quantized.
- *Alternative:* standard models with FX graph-mode quantization, which inserts
  the hooks automatically. Rejected: less transparent, and FX mode is being
  phased out in favour of torchao.

## D6. Software versions (agreed)

PyTorch 2.14.1 + torchvision 0.29.1 (CUDA 13.0 builds), Python 3.12, managed with
uv. `uv.lock` pins every package; `requirements.txt` is exported from it for pip
users.
- Checked before pinning: eager-mode quantization (`torch.ao.quantization`) and
  `torchvision.models.quantization` both exist in these versions.
- Consequence: the Windows build offers only the `onednn` quantized engine. INT8
  CPU latency will be reported as "this laptop, onednn backend, N threads" and
  not as a general speed-up figure. Accuracy and heatmap results do not depend
  on the engine.
- *Alternative:* an older PyTorch whose Windows build has the x86/fbgemm engine.
  Rejected: unverified, and it would mean an older, soon-unsupported stack.

## D7. Reproducibility mechanics (agreed)

One TOML config; fixed seeds; cuDNN deterministic mode with
`torch.use_deterministic_algorithms(warn_only=True)` (a few CUDA kernels have no
deterministic version, so GPU runs are repeatable up to those ops); results
tables are generated only from run outputs, never typed by hand;
`python -m lowbit_lens.reproduce` reruns everything.
- Steps after training (quantization, explanations, metrics) run in eval mode or
  on CPU and are to be checked for bit-exact repeatability when they are built.
- *Alternative:* strict determinism, which errors on any non-deterministic op.
  Rejected: may force model changes and slower kernels, and the variation it
  removes is far smaller than the seed-to-seed variation already measured (D3).

## D8. Data source and integrity (agreed)

BloodMNIST 224 px from the official MedMNIST+ Zenodo record (10519652), checked
against the MD5 published in the `medmnist` package. `scripts/download_data.sh`
exists because Zenodo was very slow per connection during setup; it uses parallel
resumable ranges of the same official file.
- Default path: `medmnist` downloads on first run and verifies the same MD5
  (through torchvision's `download_url`). The script is a documented fallback;
  both paths end with a checksum-verified official file.

## D9. License and authorship (agreed)

Code: MIT license, author Abdul Wahab Khan. Data: BloodMNIST is CC BY 4.0. The
README credits MedMNIST v2 and the original dataset (Acevedo et al., 2020), and
the data is never committed to the repository (`data/` is gitignored).
- *Alternatives:* Apache-2.0 (adds a patent grant; more formal); no license
  (blocks reuse; unusual for research code).

## D10. Duplicate images in the official split (agreed)

An audit (`python -m lowbit_lens.audit`) found 17 groups of byte-identical images
in BloodMNIST 224 px: 8 within train, 5 train/test, 3 train/val and 1 val/test.
One train/test pair has conflicting labels (class 1 in train, class 6 in test).
The full list is in `results/tables/duplicate_images.csv`.
- **Decision:** keep the official split so results stay comparable with other
  work, and also report `test_acc_clean`, which leaves out the 6 test images that
  are copies of training or validation images. The same 6 images are left out of
  the heatmap analysis (M3–M4), so no conclusion rests on a copied image.
- **What the clean score showed:** all 9 FP32 models classify the 5 consistently
  labelled copies correctly, and predict the training label (class 1) for the
  conflicting image. The clean score is therefore slightly higher (+0.03
  percentage points in every run), so the copies did not inflate the results.
- **Limitation:** only exact copies are detected, not near-duplicates.
- *Alternatives:* note it and change nothing (no clean score); remove the copies
  from the dataset (cleanest, but not comparable with published numbers).

## D11. INT8 calibration set: 512 training images (agreed)

Activation ranges are measured on 512 training images, drawn at random with a
fixed seed (`quant.calib_seed`) so every model is calibrated on the same images.
Test images are never used for calibration. Images are not augmented.
- *Alternatives:* all ~12,000 training images (slower, usually barely different;
  possible later sensitivity check); 128 images (risk of an unrepresentative range).

## D12. Rounding recipe: PyTorch's standard onednn recipe (agreed)

Eager-mode post-training static quantization: fuse Conv+BN(+ReLU), attach the
default `onednn` observers, calibrate, convert. As shipped in PyTorch 2.14.1:
weights are per-channel symmetric INT8 (`PerChannelMinMaxObserver`); activations
are per-tensor 8-bit with a range picked from a histogram (`HistogramObserver`,
no reduced range). The point is to measure what practitioners actually get.
- *Alternative:* a simplest-possible recipe (per-layer weights, min/max
  ranges): easier to explain but worse than anything used in practice.
- FP32 and INT8 are compared on the **CPU**, so quantization is the only
  difference. FP32 GPU-vs-CPU prediction agreement is recorded as a check.

## D13. CPU speed measurement (revised, agreed)

**Final method:** batch size 1 (one image at a time, like an app) on **1 thread**.
Each of 5 rounds times every model in FP32 and INT8, alternating which goes
first; a round's value is the median of 100 runs after 10 warm-up runs. Reported:
the median over rounds, the lowest and highest round, and the median per-round
speed-up. Labelled "this laptop, onednn engine, PyTorch 2.14.1" only.

**Why it was revised.** The first plan (1 thread and all threads, 200 runs,
one pass) gave numbers that did not hold up:
- ResNet-18 in INT8 with 2, 4 or 8 threads was several times *slower* than on
  1 thread (repeated over rounds), while its FP32 version sped up normally with
  more threads. GoogLeNet in INT8 showed this only mildly and MobileNetV2 not at all. It looks
  like a threading problem in this PyTorch build on Windows, not a property of
  INT8. It is reported per model in a separate table as a limitation
  (`cpu_latency_multithread`), never as a speed result.
- FP32 single-thread time differed between sessions (about 79 vs 122 ms for
  ResNet-18). The CPU (Intel i5-13420H) mixes fast and slow cores, and Windows
  decides which one runs the job. Alternating rounds make that drift visible
  in the reported range instead of hiding it in one number.
- *Alternatives considered:* spend time fixing multi-threaded INT8 (uncertain,
  and speed is not the project's main question); drop speed entirely (loses a
  practical, honestly measurable result).

## D14. Which models are quantized and timed (agreed)

All 9 models (3 architectures x 3 seeds) are quantized and evaluated, which the
noise-floor comparison needs. Speed is measured for the seed-0 model of each
architecture only, because all seeds of an architecture have the same structure
and therefore the same amount of computation.

## D15. Simulated ("fake") quantization with PyTorch's built-in tools (agreed)

PyTorch can only run real 8-bit models, so 6-, 4- and 2-bit models are simulated:
values stay floats but are snapped to a b-bit grid before use. Built with
PyTorch's own `FakeQuantize` modules and the same recipe as the real INT8 models
(same fusion, same 512 calibration images, per-channel symmetric weights,
histogram-based activation ranges), so only the number of levels changes.
- Gradients pass through the rounding step unchanged and are zeroed where a
  value was clipped (PyTorch's standard "straight-through" rule). This is what
  lets Grad-CAM run on these models.
- **Faithfulness check:** the simulated W8A8 model's predictions are compared
  with the real INT8 model from M1 on all test images (`fake_vs_real_int8`).
- *Alternative:* a small custom simulator. More transparent line by line, but it
  would differ from PyTorch's real INT8 recipe and weaken that check.

## D16. Activation range search: PyTorch's standard observer (agreed, tested)

PyTorch's `HistogramObserver` always picks its clipping range as if the grid
had 256 levels, even when it has 16 or 4. A "levels-aware" variant that
optimises for the real number of levels was written and **tested before
choosing**: it was never better and was clearly worse in one case (ResNet-18
W4A4: 96.7% vs 98.2% with the stock observer). The likely reason is that it
clips large activations more, and those rare large values matter for the
decision. All results use the standard observer. The comparison is regenerated
by `python -m lowbit_lens.fakequant --observer-check` (`observer_check` table).
- Note for honesty: the levels-aware variant was first proposed as a fix on
  theoretical grounds; the data showed the reasoning was wrong, so it was dropped.

## D17. Two sweeps: weights + activations, and weights only (agreed)

- Sweep "both": weights and activations at the same bit-width (W8A8, W6A6,
  W4A4, W2A2).
- Sweep "weights": only the weights are lowered, activations stay 8-bit (W6A8,
  W4A8, W2A8), a common real-world setup. W8A8 belongs to both sweeps.
- Accuracy is measured for both (cheap). Which sweep the heatmap study (M3-M4)
  uses is decided after seeing these results.

## D18. First layer, last layer and input stay at 8 bits (agreed)

In every setting the input quantization, the first layer (sees raw pixels) and
the last layer (makes the decision) stay at 8 bits, following common practice
in low-bit quantization research. The layer names are fixed per model and a
test checks they are the first and last weighted layers.
- *Alternative:* every layer at the same bit-width: one simple rule, but more
  models collapse completely, leaving little to explain.

## D19. Which images get heatmaps (agreed)

Grad-CAM runs on every test image for every model, seed and setting (the 6
duplicated test images are computed but left out of the analysis, D10), so
every image whose prediction changed is included. Score-CAM and the sanity
check use a fixed subset: 25 clean test images per class (200), drawn with a
fixed seed (`explain.subset_seed`).
- *Alternative:* the 200-image subset for everything. At 8 bits only 1-10
  predictions change, so a subset would contain almost none of them.

## D20. Which class a heatmap explains (agreed)

Each model's heatmap explains the class that model predicted (the reasons for
its own decision). Where a quantized model predicts a different class than its
FP32 model, a second heatmap for the FP32 class is stored, to ask whether the
quantized model still sees the original evidence.
- *Alternatives:* always FP32's class (does not explain the quantized model's
  own decision); always the true label (mixes "explaining the model" with
  "explaining the answer key").

## D21. Broken models: a fixed rule, decided before any heatmaps (agreed)

A model (each seed separately) with test accuracy below 50% counts as broken
(`explain.broken_below`). Its heatmaps are computed and shown, labelled broken,
but kept out of the main averages and reported separately: a model that gives
nearly the same answer for every image has no decision to explain.
- At the time of the decision the split was not a close call: every 2-bit
  model and MobileNetV2 at W4A4 scored 7-23% (always guessing the most common
  class gives 19.5%); every other model scored 56% or more. Any cut-off from
  25% to 55% gives the same split.
- Fixing the rule before seeing any heatmaps avoids choosing the cut-off that
  makes results look best.
- *Alternative:* average everything; broken models would pull every
  similarity number down for a reason accuracy already shows.

## D22. Score-CAM on real INT8: 3 seeds, overnight (agreed; estimate revised)

200 images x 3 models x 3 seeds on the real INT8 models (CPU), and the same
images on FP32 and simulated W8A8 (GPU). Real INT8 runs with batches of 64
masked images on 4 threads: with batches (unlike single images, D13) more
threads help, about 3.5x faster than 1 thread. 8 threads gave nothing extra.
- My first estimate (6-8 h on 1 thread) was 3-4x too low; a timing test showed
  about 26 h on 1 thread. On 4 threads it comes back to roughly 7 h.
- *Alternative:* seed 0 only (no spread across seeds).

## D23. Heatmap tool: pytorch-grad-cam for everything (agreed)

PyTorch has no Grad-CAM or Score-CAM built in. All heatmaps come from the
widely used `grad-cam` library (pytorch-grad-cam 1.5.7, pinned), so one
established tool is used on every model. Three small adapters, each tested:
- real INT8 activations are converted to floats before the library reads them;
- maps stay at the target layer's 7x7 grid instead of being resized to
  224x224 (a test checks they equal the library's own maps before its resize
  step); as in the library, each map is scaled to [0, 1];
- real INT8 models get a device marker, because the library finds the device
  from the model's first weight and INT8 models keep weights in packed form.

Target layers are the last convolutional blocks (ResNet-18 `layer4`,
MobileNetV2 `features.18`, GoogLeNet `inception5b`), the usual Grad-CAM choice.

**Empty heatmaps.** Simulated models also round their final class scores. If a
winning score lies beyond the range seen in calibration it is clipped, a clipped
value passes no gradient, and Grad-CAM returns an empty map. A check found this
rare (5 of 3,421 test images above the range for ResNet-18 W8A8). Empty maps are
kept, counted and reported for every model and setting; how they enter the
similarity numbers is decided with the metrics (M4).
- *Alternatives:* our own implementation checked against the library (more
  of our own code to trust); Captum for Grad-CAM plus our own Score-CAM (two
  tools, so differences could come from the tools).

## D24. Low-bit simulated models are sensitive to GPU batch size (finding)

Rebuilding a simulated model reproduces its stored predictions exactly when the
same GPU batch size is used, but with a different batch size some predictions
change. First seen for ResNet-18 seed 0 with low-bit activations (batch 64 vs
256: W6A6 3, W4A4 6, W2A2 52 of 3,421 images; 0 with 8-bit activations, and 0 on
the CPU). Rerunning the whole M2 sweep at batch 64 showed it can also happen,
more rarely, with 8-bit activations (e.g. 1 image for ResNet-18 seed 1 W8A8, 5
for GoogLeNet seed 1 W2A8). The GPU adds numbers in a slightly different order
for different batch sizes; with a grid of levels, a value right at the edge
between two levels can tip over, and coarser grids make this more likely. The
M2 table moved only slightly (e.g. ResNet-18 W4A4 changed predictions per seed
51/97/70 -> 49/104/69); no conclusion changed.
- Note for honesty: the first version of this entry said it "never" happens
  with 8-bit activations, generalising from one model and seed; the full rerun
  showed otherwise.
- **Consequence:** one GPU batch size (64, `fakequant.batch_size`) is used for
  simulated models in M2 and M3, and M2 was rerun with it. Grad-CAM runs over
  all test images in the same order as M2, and every run checks that its
  predictions equal the stored ones, stopping otherwise.
- This is reported as a property of low-bit simulation, not hidden.

## D25. Sanity check design (standard setup from the M3 plan)

Model-parameter randomization (Adebayo et al., 2018), cascading from the
output side: for each FP32 model, layers are re-initialised with PyTorch's
default initialisation one group at a time (fixed seed), and Grad-CAM is
recomputed on the 200-image subset, for the class the trained model predicted.
Similarity to the original maps is the Spearman rank correlation per image
(the measure used in the original paper). A method that explains the model
should show a large drop as layers are randomized.

## D26. Three similarity measures (agreed)

Heatmaps are compared with three measures, each catching a different kind of
change: Spearman rank correlation of the 49 squares (same order of
importance?), overlap (intersection over union) of the 10 highest squares,
about 20% (same most important region?), and SSIM with a 3x3 window (do the
maps look alike?). All three are 1 for identical maps.
- *Alternative:* rank agreement only (simplest, but can miss a moved top region).

## D27. Compare at the real 7x7 resolution (agreed)

Maps are compared on the 7x7 grid the model produces. Stretching to 224x224
adds smooth in-between values, not information, and can make maps look more
similar than they are.
- *Alternative:* the stretched 224x224 maps people look at.

## D28. Empty heatmaps are left out and counted (agreed)

When either map is constant (in practice: an empty Grad-CAM map, D23), rank
agreement and the top region are undefined, so the pair is left out and the
number left out is reported in every table. A check confirmed that the left-out
pairs are exactly the empty maps (e.g. ResNet-18 W8A8: 3 + 5 + 26 over seeds).
- *Alternative:* count empty maps as zero similarity, which would penalise
  quantization for a side effect of the simulation (clipped class scores).

## D29. How similarity numbers are summarised (proposed)

- Top region = the 10 highest squares; ties broken by position (stable sort).
- Noise floor: FP32 seed pairs 0-1, 0-2, 1-2, on images where both seeds
  predict the same class, so both maps explain the same class.
- Each table cell: mean over images per seed (or seed pair), then mean ± SD
  over seeds, with a 95% interval from 1,000 resamples of the test images
  (images resampled jointly across seeds). Medians are in the per-image file.
- Changed vs unchanged predictions: pooled over working seeds; for changed
  images both the map for the new prediction and the map for the FP32 class are
  compared with the FP32 map.
- Fairness check: the noise floor uses only images where seeds agree, so the
  quantized comparison was also checked on unchanged images only
  (`similarity_by_prediction`); no conclusion changed.

## D30. Faithfulness: "removed" squares show a blurred copy (agreed)

Deletion and insertion (Petsiuk et al., 2018) replace removed squares with a
heavily blurred copy of the same image (Gaussian, kernel 51, sigma 10); insertion
starts from the fully blurred image. Colours and brightness stay natural, so a
confidence drop reflects missing evidence rather than unusual black patches.
- *Alternative:* black squares (the original deletion setting).

## D31. Faithfulness: all images, 10 steps (agreed)

All 3,415 clean test images (so changed predictions are included), in 10 steps
of about 10% of the image (5 of 49 squares). The probability tracked is that of
the class the heatmap explains. Step 0 (unmodified image) is checked to
reproduce the explained class.
- *Alternatives:* 49 steps (about 5x the compute for little change in AUC);
  a 200-image subset (too few changed predictions).
- Timing: about 3-4 min per setting for ResNet-18, 2-3x longer for the others;
  roughly 8-9 h in total (my earlier estimate of 6-8 h was low).

## D32. Faithfulness: random-order reference (agreed)

Each image also gets deletion and insertion curves with its squares in a fixed
random order (the same order for every model and setting), so results can be
read as "better than random by how much".

## D33. Framing after the literature check (agreed)

Related work (Rabbi et al. 2026; Kerkouri et al. 2024; Angelakis 2026;
an unread preprint, Quant-XAI) already compares quantized and full-precision
explanations. The README presents this project as a controlled study building
on that work, lists what it adds, and makes no "first" claims. Details and
caveats in docs/RELATED_WORK.md.
- *Alternative:* frame the project as a replication of Rabbi et al. on medical
  data (too tied to one unreviewed preprint).

## D34. Reading the faithfulness results (finding)

At 8 bits, deletion and insertion results equal FP32's. At 4 bits (and
MobileNetV2 at 6 bits) the two tests disagree: Grad-CAM's advantage over a random
order shrinks for deletion and grows for insertion (e.g. ResNet-18 W4A4:
deletion gain 0.221 -> 0.151, insertion gain 0.249 -> 0.299). Both tests depend on
the model's confidence behaviour, which quantization changes (the random-order
curves move as well). The project therefore claims no direction for
faithfulness below 8 bits, only that the standard tests disagree.

## D35. Reproduction check: one model rebuilt from scratch (agreed)

ResNet-18 seed 0 is retrained from scratch into separate folders
(`configs/repro_check.toml`: same settings, `runs_repro/`, `results_repro/`)
and run through the whole pipeline; `python -m lowbit_lens.repro_check`
compares every saved artifact with the original run
(`results/tables/reproduction_check.md`). CPU timings are not compared.
- *Alternatives:* rebuild all 9 models (about 19 h); skip (the one-command
  pipeline would be untested end to end).
- **Result:** 28 of 30 artifacts are identical to the last digit (training,
  real INT8, all simulated settings, all Grad-CAM maps, the sanity check and all
  faithfulness curves). The exceptions are Score-CAM on the GPU (FP32 and
  simulated W8A8): tiny differences (largest 3.6e-5 and 0.003 on a 0-1 map),
  with every map ranking the image regions the same way (rank agreement with
  the original at least 0.9997). Likely cause: the heatmap step does not switch
  on cuDNN's deterministic mode, and Score-CAM runs thousands of GPU passes per
  image. Real INT8 Score-CAM (CPU) is identical. This does not affect any
  conclusion; it is reported rather than hidden.
- The rebuild's figures step first failed because the changed-prediction panel
  named a model not in the rebuild; that panel is now skipped when its model is
  absent.

## D36. Figures: examples chosen by rule, single-hue heatmaps (agreed)

- Heatmap grids show one image per class, chosen at random with a fixed seed
  among clean test images that every FP32 seed of every model classifies
  correctly; the changed-prediction panel shows the first such images by test
  index (GoogLeNet, seed 0, W4A4). Nothing is hand-picked, and captions say so.
- Heatmaps use a single-hue blue scale over a grey copy of the image (the blood
  stain is itself purple-blue); no rainbow colour map. Maps are 7x7, smoothed
  for display only.
- Model colours follow a fixed order checked with a colour-vision-deficiency
  validator; lines also differ by marker shape, and every chart has a table.

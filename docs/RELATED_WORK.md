# Related work (literature check, December 2026)

This project is **not the first** to study how quantization changes the
explanations of image classifiers. Below is what the closest work did, read
from the papers themselves (not from abstracts or search snippets), and what
this project does differently. Most items are preprints that have not been
peer reviewed; their numbers are reported as the papers state them.

## Closest prior work

**Rabbi, Farabe & Rahman (2026), "Same Predictions, Different Reasons: The
Effect of Quantization on Model Explanations"**, arXiv:2607.22872 (preprint).
- Five CNNs (VGG19, ResNet-18, EfficientNet-B0, DenseNet161, MobileNetV2)
  fine-tuned on two small binary tasks (Food-101 pizza vs steak; Poribohon-BD
  bike vs bicycle). Post-training quantization to INT8 and INT4.
- Grad-CAM and LIME; Pearson correlation, SSIM and top-20% IoU against FP32;
  deletion/insertion AUC.
- Findings: accuracy is not a reliable indicator of explanation stability; the
  effect differs strongly by architecture (e.g. Grad-CAM correlation for
  MobileNetV2 0.81 at INT8, 0.75 at INT4); on images whose prediction changed,
  explanations shift strongly.
- Not reported: training-seed variation (one fine-tuning run), parameter-
  randomization sanity check, whether results match real integer execution.
  The paper describes its quantization both as static post-training
  quantization and as weight-only quantization (GPFQ).

**Kerkouri, Tliba, Chetouani & Bruno (2024), "Quantization Effects on Neural
Networks Perception"**, arXiv:2403.09939 (the arXiv comment says accepted at
IPTA 2024).
- Six CNNs on 10,000 ImageNet validation images; simulated INT16 and INT8.
- Grad-CAM++; SIM, KLD and correlation against FP32 and against salient-object
  masks. Reports large architecture differences (INT8-vs-FP32 correlation from
  0.89 for SqueezeNet to 0.46 for EfficientNet-B0).
- No faithfulness test, sanity check, seed variation or changed-prediction analysis.

**Angelakis (2026), "qZACH-ViT: Quantization-Aware Intrinsic Explanations with
Recursive Attribution-Stabilized Optimization"**, arXiv:2607.15421 (preprint).
- A small vision transformer trained with INT8 quantization-aware training on
  seven MedMNIST datasets, including BloodMNIST; real INT8 projections via ONNX.
- Proposes explanations built into the model; reports INT8 maps nearly identical
  to FP32 (rank correlation 0.994), with deletion/insertion, parameter-
  randomization checks and 10 training seeds.
- Different question (designing a model whose explanations survive INT8),
  transformer rather than CNNs, no bit-width sweep, no seed-to-seed baseline.

**Quant-XAI** (Research Square preprint, plant-disease images): search results
describe it as measuring "explainability drift" under INT8 post-training
quantization. The full text could not be retrieved (download too large and a
403 on ResearchGate), so it is **not** summarised or relied on here.

## What this project adds

None of the works above combines the following; each idea on its own exists in
the literature, and no claim of being first is made.

1. **A seed-to-seed noise floor.** Heatmap changes from quantization are judged
   against how much heatmaps differ between FP32 models trained with different
   seeds (3 seeds per architecture).
2. **Simulated vs real INT8 explanations.** Grad-CAM needs simulated ("fake")
   quantization; Score-CAM on the real INT8 models shows the simulated heatmaps
   match the real ones (median rank correlation 0.997-1.000).
3. **Changed predictions, split by explained class.** For images whose
   prediction flips, the quantized model's map for its new class and its map
   for the original FP32 class are both compared with the FP32 map.
4. **A full bit-width sweep** (8, 6, 4, 2 bits; weights and activations together
   and weights only) with a parameter-randomization sanity check, on a medical
   dataset, with a data audit (duplicate images) and a fixed rule for broken models.

## How results relate

- Like Rabbi et al. and Kerkouri et al., this project finds strong architecture
  differences (MobileNetV2 is the most fragile here).
- Rabbi et al. report that changed predictions come with shifted explanations.
  Here, at 8 bits (and at 6 bits for ResNet-18 and GoogLeNet), the map for the
  *original* class stays almost identical on changed images; the shift is in
  the map for the *new* class.
  The setups differ (datasets, quantization method, metrics), so this is a
  refinement worth noting, not a contradiction.
- Rabbi et al. report that faithfulness (deletion/insertion) is preserved even
  at low-bit quantization. Here it is unchanged at 8 bits, but at 4 bits the
  two tests disagree: the advantage over a random order shrinks for deletion
  and grows for insertion. Their setup differs (black deletion baseline, 50
  steps, INT4 weight quantization, other data), so this is reported as a
  different finding under a different setup, not as a correction.

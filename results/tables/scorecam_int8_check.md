Score-CAM on 200 test images (25 per class): median per-image Spearman rank correlation between heatmaps of the simulated W8A8 model and the real INT8 model, and between FP32 and real INT8. A high first value means the simulation also reproduces the real INT8 model's explanations, not only its predictions. undefined = image pairs with a constant map (W8A8-vs-INT8 / FP32-vs-INT8).

| model | seed | images | simulated_W8A8_vs_real_INT8 | FP32_vs_real_INT8 | same_prediction_W8A8_vs_INT8 | undefined |
|---|---|---|---|---|---|---|
| resnet18 | 0 | 200 | 1.000 | 0.999 | 200 | 0 / 0 |
| resnet18 | 1 | 200 | 1.000 | 0.999 | 200 | 0 / 0 |
| resnet18 | 2 | 200 | 1.000 | 0.999 | 200 | 0 / 0 |
| mobilenet_v2 | 0 | 200 | 0.997 | 0.996 | 200 | 0 / 0 |
| mobilenet_v2 | 1 | 200 | 0.997 | 0.994 | 198 | 0 / 0 |
| mobilenet_v2 | 2 | 200 | 0.998 | 0.996 | 200 | 0 / 0 |
| googlenet | 0 | 200 | 1.000 | 0.999 | 200 | 0 / 0 |
| googlenet | 1 | 200 | 1.000 | 0.999 | 200 | 0 / 0 |
| googlenet | 2 | 200 | 1.000 | 0.998 | 200 | 0 / 0 |

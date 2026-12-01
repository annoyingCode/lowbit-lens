Grad-CAM heatmaps compared on their 7x7 grid, 3415 clean test images. Measures: spearman = rank agreement of the 49 squares; top_overlap = intersection over union of the 10 highest squares; ssim = structural similarity (3x3 window). 1 = identical for all three. Pairs where a map is constant (e.g. empty) are left out and counted in pairs_left_out. 95% intervals in brackets: 1000 resamples of the test images. Each row: mean over images, mean ± SD over seeds, [95% interval]. The noise floor row compares FP32 models of different seeds (pairs 0-1, 0-2, 1-2) on images where both predict the same class: how much heatmaps differ from retraining alone. Quantized rows compare each quantized model with its own FP32 model; broken seeds (test accuracy below 50%, D21) are left out and listed.

| model | setting | spearman | top_overlap | ssim | pairs_left_out | broken_seeds_excluded |
|---|---|---|---|---|---|---|
| resnet18 | noise floor (FP32 seed vs seed) | 0.953 ± 0.014 [0.952, 0.954] | 0.713 ± 0.052 [0.709, 0.718] | 0.920 ± 0.026 [0.918, 0.922] | 0 | - |
| resnet18 | W8A8 | 0.999 ± 0.000 [0.999, 0.999] | 0.981 ± 0.004 [0.980, 0.982] | 0.999 ± 0.000 [0.999, 1.000] | 34 |  |
| resnet18 | W6A6 | 0.998 ± 0.000 [0.997, 0.998] | 0.963 ± 0.001 [0.962, 0.965] | 0.998 ± 0.000 [0.998, 0.999] | 36 |  |
| resnet18 | W6A8 | 0.998 ± 0.001 [0.998, 0.999] | 0.971 ± 0.001 [0.970, 0.972] | 0.999 ± 0.000 [0.998, 0.999] | 38 |  |
| resnet18 | W4A4 | 0.969 ± 0.007 [0.967, 0.970] | 0.817 ± 0.008 [0.813, 0.820] | 0.949 ± 0.009 [0.947, 0.951] | 3 |  |
| resnet18 | W4A8 | 0.988 ± 0.001 [0.988, 0.989] | 0.884 ± 0.005 [0.882, 0.887] | 0.983 ± 0.000 [0.983, 0.984] | 8 |  |
| mobilenet_v2 | noise floor (FP32 seed vs seed) | 0.952 ± 0.000 [0.951, 0.953] | 0.716 ± 0.004 [0.712, 0.721] | 0.912 ± 0.004 [0.910, 0.914] | 0 | - |
| mobilenet_v2 | W8A8 | 0.993 ± 0.002 [0.993, 0.994] | 0.918 ± 0.008 [0.915, 0.920] | 0.991 ± 0.002 [0.990, 0.992] | 19 |  |
| mobilenet_v2 | W6A6 | 0.928 ± 0.026 [0.926, 0.930] | 0.736 ± 0.033 [0.732, 0.740] | 0.846 ± 0.061 [0.843, 0.849] | 1 |  |
| mobilenet_v2 | W6A8 | 0.971 ± 0.004 [0.969, 0.972] | 0.824 ± 0.013 [0.821, 0.827] | 0.949 ± 0.011 [0.946, 0.951] | 5 |  |
| mobilenet_v2 | W4A8 | 0.867 ± 0.038 [0.863, 0.871] | 0.648 ± 0.028 [0.642, 0.654] | 0.761 ± 0.047 [0.756, 0.767] | 0 |  |
| googlenet | noise floor (FP32 seed vs seed) | 0.952 ± 0.002 [0.951, 0.953] | 0.697 ± 0.009 [0.693, 0.702] | 0.900 ± 0.005 [0.898, 0.902] | 0 | - |
| googlenet | W8A8 | 0.998 ± 0.000 [0.998, 0.998] | 0.962 ± 0.004 [0.961, 0.964] | 0.998 ± 0.000 [0.998, 0.999] | 22 |  |
| googlenet | W6A6 | 0.993 ± 0.002 [0.993, 0.994] | 0.903 ± 0.014 [0.901, 0.905] | 0.989 ± 0.004 [0.989, 0.990] | 11 |  |
| googlenet | W6A8 | 0.994 ± 0.002 [0.993, 0.994] | 0.908 ± 0.015 [0.906, 0.910] | 0.990 ± 0.004 [0.990, 0.991] | 14 |  |
| googlenet | W4A4 | 0.912 ± 0.039 [0.909, 0.914] | 0.652 ± 0.054 [0.648, 0.657] | 0.816 ± 0.057 [0.813, 0.820] | 2 |  |
| googlenet | W4A8 | 0.920 ± 0.042 [0.918, 0.922] | 0.668 ± 0.058 [0.664, 0.672] | 0.835 ± 0.068 [0.831, 0.838] | 1 |  |

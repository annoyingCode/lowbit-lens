Grad-CAM heatmaps compared on their 7x7 grid, 3415 clean test images. Measures: spearman = rank agreement of the 49 squares; top_overlap = intersection over union of the 10 highest squares; ssim = structural similarity (3x3 window). 1 = identical for all three. Pairs where a map is constant (e.g. empty) are left out and counted in pairs_left_out. 95% intervals in brackets: 1000 resamples of the test images. Settings where every seed is broken (test accuracy below 50%, D21). Shown for completeness; these models give nearly the same answer for every image, so their heatmaps do not explain a real decision.

| model | setting | spearman | top_overlap | ssim | pairs_left_out | broken_seeds_excluded |
|---|---|---|---|---|---|---|
| resnet18 | W2A2 | 0.572 ± 0.137 [0.568, 0.576] | 0.246 ± 0.024 [0.243, 0.248] | 0.300 ± 0.074 [0.297, 0.304] | 0 | all broken |
| resnet18 | W2A8 | 0.230 ± 0.408 [0.224, 0.235] | 0.078 ± 0.044 [0.076, 0.079] | -0.093 ± 0.264 [-0.097, -0.090] | 0 | all broken |
| mobilenet_v2 | W4A4 | -0.077 ± 0.227 [-0.081, -0.073] | 0.097 ± 0.120 [0.094, 0.099] | -0.013 ± 0.174 [-0.016, -0.011] | 0 | all broken |
| mobilenet_v2 | W2A2 | -0.142 ± 0.220 [-0.330, 0.201] | 0.081 ± 0.090 [0.071, 0.145] | -0.112 ± 0.147 [-0.210, 0.080] | 6832 | all broken |
| mobilenet_v2 | W2A8 | 0.545 ± 0.209 [0.541, 0.549] | 0.335 ± 0.160 [0.332, 0.339] | 0.413 ± 0.170 [0.410, 0.416] | 0 | all broken |
| googlenet | W2A2 | 0.034 ± 0.162 [0.029, 0.039] | 0.127 ± 0.052 [0.125, 0.129] | 0.019 ± 0.092 [0.017, 0.022] | 2 | all broken |
| googlenet | W2A8 | 0.487 ± 0.312 [0.482, 0.492] | 0.250 ± 0.243 [0.247, 0.252] | 0.351 ± 0.313 [0.348, 0.354] | 0 | all broken |

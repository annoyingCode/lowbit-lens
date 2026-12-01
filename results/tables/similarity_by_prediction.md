Grad-CAM heatmaps compared on their 7x7 grid, 3415 clean test images. Measures: spearman = rank agreement of the 49 squares; top_overlap = intersection over union of the 10 highest squares; ssim = structural similarity (3x3 window). 1 = identical for all three. Pairs where a map is constant (e.g. empty) are left out and counted in pairs_left_out. 95% intervals in brackets: 1000 resamples of the test images. Images whose prediction stayed the same vs changed, pooled over working seeds (mean [95% interval]). For changed images, map_explains says whether the quantized map is for its own new prediction or for the FP32 model's class.

| model | setting | images | map_explains | n_pairs | spearman | top_overlap | ssim | pairs_left_out |
|---|---|---|---|---|---|---|---|---|
| resnet18 | W8A8 | unchanged | own prediction | 10236 | 0.999 [0.999, 0.999] | 0.982 [0.981, 0.983] | 1.000 [1.000, 1.000] | 34 |
| resnet18 | W8A8 | changed | own prediction | 9 | 0.763 [0.615, 0.898] | 0.432 [0.344, 0.521] | 0.622 [0.465, 0.766] | 0 |
| resnet18 | W8A8 | changed | FP32's class | 9 | 0.999 [0.998, 0.999] | 0.980 [0.939, 1.000] | 0.999 [0.998, 0.999] | 0 |
| resnet18 | W6A6 | unchanged | own prediction | 10232 | 0.998 [0.998, 0.998] | 0.964 [0.963, 0.965] | 0.999 [0.999, 0.999] | 36 |
| resnet18 | W6A6 | changed | own prediction | 13 | 0.662 [0.438, 0.845] | 0.400 [0.281, 0.511] | 0.589 [0.398, 0.750] | 0 |
| resnet18 | W6A6 | changed | FP32's class | 13 | 0.996 [0.995, 0.997] | 0.972 [0.930, 1.000] | 0.995 [0.993, 0.997] | 0 |
| resnet18 | W6A8 | unchanged | own prediction | 10232 | 0.999 [0.999, 0.999] | 0.972 [0.970, 0.973] | 0.999 [0.999, 0.999] | 38 |
| resnet18 | W6A8 | changed | own prediction | 13 | 0.642 [0.436, 0.821] | 0.394 [0.295, 0.497] | 0.587 [0.416, 0.746] | 0 |
| resnet18 | W6A8 | changed | FP32's class | 13 | 0.998 [0.997, 0.998] | 0.986 [0.958, 1.000] | 0.997 [0.996, 0.999] | 0 |
| resnet18 | W4A4 | unchanged | own prediction | 10023 | 0.975 [0.974, 0.976] | 0.825 [0.823, 0.828] | 0.957 [0.956, 0.958] | 3 |
| resnet18 | W4A4 | changed | own prediction | 222 | 0.689 [0.650, 0.726] | 0.419 [0.393, 0.445] | 0.586 [0.548, 0.624] | 0 |
| resnet18 | W4A4 | changed | FP32's class | 222 | 0.898 [0.884, 0.913] | 0.680 [0.654, 0.706] | 0.824 [0.800, 0.848] | 0 |
| resnet18 | W4A8 | unchanged | own prediction | 10167 | 0.990 [0.990, 0.990] | 0.887 [0.885, 0.890] | 0.986 [0.985, 0.986] | 8 |
| resnet18 | W4A8 | changed | own prediction | 78 | 0.754 [0.703, 0.805] | 0.472 [0.430, 0.518] | 0.661 [0.604, 0.715] | 0 |
| resnet18 | W4A8 | changed | FP32's class | 78 | 0.951 [0.938, 0.964] | 0.749 [0.713, 0.787] | 0.898 [0.866, 0.923] | 0 |
| mobilenet_v2 | W8A8 | unchanged | own prediction | 10218 | 0.994 [0.994, 0.994] | 0.919 [0.917, 0.921] | 0.992 [0.992, 0.993] | 19 |
| mobilenet_v2 | W8A8 | changed | own prediction | 27 | 0.688 [0.599, 0.772] | 0.307 [0.251, 0.367] | 0.457 [0.357, 0.542] | 0 |
| mobilenet_v2 | W8A8 | changed | FP32's class | 27 | 0.982 [0.974, 0.988] | 0.854 [0.802, 0.903] | 0.972 [0.958, 0.984] | 0 |
| mobilenet_v2 | W6A6 | unchanged | own prediction | 9978 | 0.938 [0.937, 0.939] | 0.746 [0.743, 0.750] | 0.859 [0.857, 0.861] | 1 |
| mobilenet_v2 | W6A6 | changed | own prediction | 267 | 0.554 [0.519, 0.587] | 0.351 [0.325, 0.377] | 0.372 [0.336, 0.405] | 0 |
| mobilenet_v2 | W6A6 | changed | FP32's class | 267 | 0.815 [0.799, 0.829] | 0.625 [0.605, 0.647] | 0.632 [0.611, 0.653] | 0 |
| mobilenet_v2 | W6A8 | unchanged | own prediction | 10080 | 0.975 [0.975, 0.976] | 0.831 [0.828, 0.834] | 0.955 [0.954, 0.956] | 5 |
| mobilenet_v2 | W6A8 | changed | own prediction | 165 | 0.684 [0.638, 0.732] | 0.410 [0.376, 0.447] | 0.542 [0.491, 0.585] | 0 |
| mobilenet_v2 | W6A8 | changed | FP32's class | 165 | 0.914 [0.901, 0.927] | 0.733 [0.709, 0.756] | 0.822 [0.802, 0.842] | 0 |
| mobilenet_v2 | W4A8 | unchanged | own prediction | 7079 | 0.935 [0.933, 0.936] | 0.740 [0.736, 0.744] | 0.857 [0.854, 0.860] | 0 |
| mobilenet_v2 | W4A8 | changed | own prediction | 3166 | 0.717 [0.710, 0.725] | 0.442 [0.434, 0.449] | 0.547 [0.539, 0.555] | 0 |
| mobilenet_v2 | W4A8 | changed | FP32's class | 3166 | 0.716 [0.707, 0.724] | 0.510 [0.502, 0.518] | 0.470 [0.460, 0.479] | 123 |
| googlenet | W8A8 | unchanged | own prediction | 10239 | 0.998 [0.998, 0.998] | 0.963 [0.961, 0.964] | 0.999 [0.999, 0.999] | 22 |
| googlenet | W8A8 | changed | own prediction | 6 | 0.442 [0.249, 0.599] | 0.257 [0.189, 0.341] | 0.273 [0.143, 0.414] | 0 |
| googlenet | W8A8 | changed | FP32's class | 6 | 0.988 [0.980, 0.995] | 0.944 [0.833, 1.000] | 0.972 [0.940, 0.995] | 0 |
| googlenet | W6A6 | unchanged | own prediction | 10214 | 0.994 [0.994, 0.995] | 0.905 [0.903, 0.907] | 0.991 [0.991, 0.991] | 11 |
| googlenet | W6A6 | changed | own prediction | 31 | 0.604 [0.493, 0.704] | 0.307 [0.238, 0.377] | 0.439 [0.348, 0.529] | 0 |
| googlenet | W6A6 | changed | FP32's class | 31 | 0.970 [0.962, 0.977] | 0.798 [0.747, 0.848] | 0.926 [0.903, 0.949] | 0 |
| googlenet | W6A8 | unchanged | own prediction | 10218 | 0.995 [0.995, 0.995] | 0.909 [0.907, 0.911] | 0.992 [0.992, 0.992] | 14 |
| googlenet | W6A8 | changed | own prediction | 27 | 0.598 [0.479, 0.710] | 0.299 [0.226, 0.382] | 0.426 [0.325, 0.525] | 0 |
| googlenet | W6A8 | changed | FP32's class | 27 | 0.971 [0.963, 0.979] | 0.792 [0.744, 0.845] | 0.924 [0.897, 0.947] | 0 |
| googlenet | W4A4 | unchanged | own prediction | 9188 | 0.933 [0.932, 0.934] | 0.679 [0.675, 0.683] | 0.846 [0.843, 0.848] | 2 |
| googlenet | W4A4 | changed | own prediction | 1057 | 0.728 [0.715, 0.739] | 0.423 [0.411, 0.435] | 0.563 [0.550, 0.577] | 0 |
| googlenet | W4A4 | changed | FP32's class | 1057 | 0.662 [0.643, 0.680] | 0.474 [0.461, 0.487] | 0.514 [0.496, 0.532] | 5 |
| googlenet | W4A8 | unchanged | own prediction | 9247 | 0.941 [0.940, 0.942] | 0.696 [0.692, 0.699] | 0.866 [0.863, 0.868] | 1 |
| googlenet | W4A8 | changed | own prediction | 998 | 0.725 [0.712, 0.737] | 0.415 [0.403, 0.426] | 0.551 [0.538, 0.564] | 0 |
| googlenet | W4A8 | changed | FP32's class | 998 | 0.617 [0.596, 0.639] | 0.449 [0.433, 0.463] | 0.486 [0.469, 0.505] | 5 |

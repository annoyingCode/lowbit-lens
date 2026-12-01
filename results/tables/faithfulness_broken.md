Deletion/insertion (Petsiuk et al., 2018) on 3415 clean test images, Grad-CAM square order, 10 steps of ~10% of the image; removed squares show a blurred copy of the image (D30-D32). AUC = area under the probability of the explained class. Lower deletion AUC and higher insertion AUC = more faithful. gain_vs_random = improvement over removing squares in a fixed random order (higher = more faithful). Mean over images, mean ± SD over seeds, [95% interval from resampling images]. Images with an empty heatmap are left out (counted). Settings where every seed is broken (D21), shown for completeness.

| model | setting | deletion_auc | insertion_auc | deletion_gain_vs_random | insertion_gain_vs_random | empty_maps_left_out | broken_seeds_excluded |
|---|---|---|---|---|---|---|---|
| resnet18 | W2A2 | 0.595 ± 0.241 [0.590, 0.599] | 0.626 ± 0.240 [0.623, 0.629] | 0.017 ± 0.016 [0.016, 0.018] | 0.014 ± 0.008 [0.013, 0.015] | 0 | all broken |
| resnet18 | W2A8 | 0.885 ± 0.102 [0.885, 0.886] | 0.897 ± 0.093 [0.897, 0.897] | 0.006 ± 0.010 [0.006, 0.006] | 0.005 ± 0.005 [0.005, 0.006] | 0 | all broken |
| mobilenet_v2 | W4A4 | 0.229 ± 0.057 [0.229, 0.229] | 0.233 ± 0.061 [0.232, 0.233] | 0.002 ± 0.002 [0.002, 0.003] | 0.001 ± 0.001 [0.001, 0.001] | 0 | all broken |
| mobilenet_v2 | W2A2 | nan ± nan [0.920, 0.989] | nan ± nan [0.928, 0.989] | nan ± nan [0.000, 0.007] | nan ± nan [-0.000, 0.000] | 6832 | all broken |
| mobilenet_v2 | W2A8 | 0.650 ± 0.374 [0.649, 0.650] | 0.673 ± 0.380 [0.672, 0.673] | 0.016 ± 0.006 [0.015, 0.016] | 0.007 ± 0.004 [0.007, 0.007] | 0 | all broken |
| googlenet | W2A2 | 0.366 ± 0.112 [0.365, 0.367] | 0.374 ± 0.107 [0.373, 0.375] | 0.004 ± 0.004 [0.003, 0.005] | 0.005 ± 0.001 [0.004, 0.005] | 2 | all broken |
| googlenet | W2A8 | 0.455 ± 0.223 [0.454, 0.456] | 0.473 ± 0.212 [0.473, 0.474] | 0.010 ± 0.017 [0.009, 0.010] | 0.008 ± 0.007 [0.008, 0.008] | 0 | all broken |

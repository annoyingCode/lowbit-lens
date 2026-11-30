Sanity check (Adebayo et al., 2018): FP32 models, layers re-initialised cumulatively from the output side; Grad-CAM on 200 test images (25 per class) for the class the trained model predicted. Value: median per-image Spearman rank correlation to the original maps, mean ± SD over seeds. Values near 0 mean the maps depend on the trained weights, as a valid explanation method should. undefined = maps that are constant (e.g. all zero), where a rank correlation is not defined.

| model | step | randomized_down_to | median_spearman_vs_original | undefined_per_seed |
|---|---|---|---|---|
| resnet18 | 1 | fc | 0.884 ± 0.031 | 28 / 4 / 10 |
| resnet18 | 2 | layer4 | -0.106 ± 0.006 | 0 / 0 / 0 |
| resnet18 | 3 | layer3 | 0.021 ± 0.012 | 0 / 0 / 0 |
| resnet18 | 4 | layer2 | 0.080 ± 0.045 | 13 / 13 / 14 |
| resnet18 | 5 | layer1 | 0.145 ± 0.012 | 26 / 24 / 24 |
| resnet18 | 6 | bn1 | 0.045 ± 0.009 | 23 / 22 / 21 |
| mobilenet_v2 | 1 | classifier | -0.107 ± 0.451 | 33 / 17 / 55 |
| mobilenet_v2 | 2 | features.18 | 0.472 ± 0.227 | 35 / 31 / 16 |
| mobilenet_v2 | 3 | features.17 | 0.089 ± 0.027 | 15 / 19 / 12 |
| mobilenet_v2 | 4 | features.16 | 0.037 ± 0.034 | 1 / 8 / 6 |
| mobilenet_v2 | 5 | features.15 | 0.037 ± 0.068 | 1 / 5 / 11 |
| mobilenet_v2 | 6 | features.14 | 0.083 ± 0.014 | 18 / 13 / 10 |
| mobilenet_v2 | 7 | features.13 | 0.089 ± 0.023 | 13 / 16 / 12 |
| mobilenet_v2 | 8 | features.12 | 0.071 ± 0.046 | 18 / 13 / 13 |
| mobilenet_v2 | 9 | features.11 | 0.129 ± 0.031 | 5 / 10 / 6 |
| mobilenet_v2 | 10 | features.10 | 0.136 ± 0.010 | 6 / 13 / 10 |
| mobilenet_v2 | 11 | features.9 | 0.136 ± 0.006 | 12 / 15 / 13 |
| mobilenet_v2 | 12 | features.8 | 0.159 ± 0.012 | 15 / 13 / 8 |
| mobilenet_v2 | 13 | features.7 | 0.183 ± 0.022 | 3 / 1 / 2 |
| mobilenet_v2 | 14 | features.6 | 0.174 ± 0.020 | 5 / 3 / 4 |
| mobilenet_v2 | 15 | features.5 | 0.171 ± 0.012 | 6 / 4 / 5 |
| mobilenet_v2 | 16 | features.4 | 0.170 ± 0.025 | 0 / 0 / 0 |
| mobilenet_v2 | 17 | features.3 | 0.127 ± 0.001 | 0 / 0 / 1 |
| mobilenet_v2 | 18 | features.2 | 0.298 ± 0.005 | 0 / 0 / 0 |
| mobilenet_v2 | 19 | features.1 | 0.090 ± 0.033 | 14 / 12 / 13 |
| mobilenet_v2 | 20 | features.0 | 0.265 ± 0.007 | 1 / 1 / 1 |
| googlenet | 1 | fc | -0.168 ± 0.154 | 10 / 14 / 17 |
| googlenet | 2 | inception5b | -0.075 ± 0.109 | 14 / 11 / 20 |
| googlenet | 3 | inception5a | 0.194 ± 0.011 | 10 / 16 / 3 |
| googlenet | 4 | inception4e | 0.120 ± 0.072 | 25 / 24 / 25 |
| googlenet | 5 | inception4d | 0.005 ± 0.078 | 26 / 25 / 25 |
| googlenet | 6 | inception4c | 0.083 ± 0.069 | 25 / 25 / 25 |
| googlenet | 7 | inception4b | 0.098 ± 0.005 | 26 / 25 / 25 |
| googlenet | 8 | inception4a | 0.088 ± 0.080 | 26 / 25 / 25 |
| googlenet | 9 | inception3b | -0.197 ± 0.011 | 26 / 26 / 26 |
| googlenet | 10 | inception3a | 0.102 ± 0.079 | 26 / 25 / 25 |
| googlenet | 11 | conv3 | 0.419 ± 0.043 | 26 / 25 / 25 |
| googlenet | 12 | conv2 | 0.120 ± 0.071 | 36 / 31 / 36 |
| googlenet | 13 | conv1 | 0.108 ± 0.019 | 26 / 25 / 25 |

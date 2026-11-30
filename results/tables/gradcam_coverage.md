Grad-CAM on all 3421 test images (the 6 duplicates are analysed apart later), per setting, seeds [0, 1, 2]. A model counts as broken when its test accuracy is below 50% (rule fixed before any heatmaps, D21). Empty maps: the model's class score was clipped by the simulated rounding, so no gradient reached the explained layer (D23).

| model | setting | test_acc_per_seed | broken_seeds | empty_maps_per_seed | changed_vs_fp32_per_seed |
|---|---|---|---|---|---|
| resnet18 | FP32 | 0.993 / 0.994 / 0.990 | ok / ok / ok | 0 / 0 / 0 | 0 / 0 / 0 |
| resnet18 | W8A8 | 0.992 / 0.993 / 0.989 | ok / ok / ok | 3 / 5 / 26 | 3 / 3 / 3 |
| resnet18 | W6A6 | 0.992 / 0.993 / 0.989 | ok / ok / ok | 5 / 6 / 25 | 4 / 4 / 5 |
| resnet18 | W6A8 | 0.992 / 0.993 / 0.989 | ok / ok / ok | 5 / 6 / 27 | 5 / 3 / 5 |
| resnet18 | W4A4 | 0.982 / 0.966 / 0.971 | ok / ok / ok | 1 / 0 / 2 | 49 / 104 / 69 |
| resnet18 | W4A8 | 0.987 / 0.985 / 0.986 | ok / ok / ok | 1 / 0 / 7 | 30 / 30 / 18 |
| resnet18 | W2A2 | 0.171 / 0.165 / 0.138 | broken / broken / broken | 0 / 0 / 0 | 2841 / 2854 / 2948 |
| resnet18 | W2A8 | 0.169 / 0.169 / 0.169 | broken / broken / broken | 0 / 0 / 0 | 2840 / 2837 / 2825 |
| mobilenet_v2 | FP32 | 0.992 / 0.991 / 0.992 | ok / ok / ok | 0 / 0 / 0 | 0 / 0 / 0 |
| mobilenet_v2 | W8A8 | 0.991 / 0.990 / 0.991 | ok / ok / ok | 8 / 3 / 8 | 6 / 11 / 10 |
| mobilenet_v2 | W6A6 | 0.966 / 0.958 / 0.984 | ok / ok / ok | 0 / 0 / 1 | 103 / 127 / 37 |
| mobilenet_v2 | W6A8 | 0.982 / 0.970 / 0.982 | ok / ok / ok | 0 / 1 / 4 | 40 / 85 / 40 |
| mobilenet_v2 | W4A4 | 0.072 / 0.090 / 0.169 | broken / broken / broken | 0 / 0 / 0 | 3176 / 3116 / 2842 |
| mobilenet_v2 | W4A8 | 0.727 / 0.560 / 0.777 | ok / ok / ok | 0 / 0 / 0 | 924 / 1493 / 760 |
| mobilenet_v2 | W2A2 | 0.182 / 0.169 / 0.182 | broken / broken / broken | 3421 / 3418 / 5 | 2796 / 2832 / 2796 |
| mobilenet_v2 | W2A8 | 0.182 / 0.094 / 0.091 | broken / broken / broken | 0 / 0 / 0 | 2796 / 3100 / 3112 |
| googlenet | FP32 | 0.992 / 0.993 / 0.992 | ok / ok / ok | 0 / 0 / 0 | 0 / 0 / 0 |
| googlenet | W8A8 | 0.991 / 0.993 / 0.992 | ok / ok / ok | 0 / 16 / 6 | 1 / 2 / 3 |
| googlenet | W6A6 | 0.990 / 0.992 / 0.991 | ok / ok / ok | 0 / 7 / 4 | 10 / 5 / 16 |
| googlenet | W6A8 | 0.990 / 0.992 / 0.992 | ok / ok / ok | 0 / 9 / 5 | 10 / 3 / 14 |
| googlenet | W4A4 | 0.917 / 0.961 / 0.807 | ok / ok / ok | 0 / 2 / 0 | 284 / 128 / 649 |
| googlenet | W4A8 | 0.930 / 0.969 / 0.801 | ok / ok / ok | 0 / 1 / 0 | 236 / 99 / 669 |
| googlenet | W2A2 | 0.182 / 0.223 / 0.120 | broken / broken / broken | 0 / 2 / 0 | 2798 / 2659 / 3012 |
| googlenet | W2A8 | 0.182 / 0.083 / 0.182 | broken / broken / broken | 0 / 0 / 0 | 2796 / 3137 / 2796 |

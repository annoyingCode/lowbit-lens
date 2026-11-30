Simulated (fake) quantization, evaluated on the GPU on the official test set (3421 images). W = weight bits, A = activation bits; first layer, last layer and input stay at 8 bits. Sweep 'both' lowers weights and activations together; sweep 'weights' lowers only the weights. Same 512 calibration images and the same standard recipe as the real INT8 models (D16). acc_clean leaves out the 6 duplicated test images. same_prediction = share of test images with the same predicted class as the FP32 model. Values are mean ± sample SD over seeds; changed_of_3421 lists seeds 0, 1, 2.

| model | setting | sweep | acc | acc_clean | same_prediction | changed_of_3421 |
|---|---|---|---|---|---|---|
| resnet18 | FP32 | - | 0.9923 ± 0.0017 | - | - | - |
| resnet18 | W8A8 | both + weights | 0.9914 ± 0.0017 | 0.9917 ± 0.0017 | 0.9991 ± 0.0000 | 3 / 3 / 3 |
| resnet18 | W6A6 | both | 0.9913 ± 0.0022 | 0.9916 ± 0.0022 | 0.9987 ± 0.0002 | 4 / 4 / 5 |
| resnet18 | W6A8 | weights | 0.9914 ± 0.0019 | 0.9917 ± 0.0019 | 0.9987 ± 0.0003 | 5 / 3 / 5 |
| resnet18 | W4A4 | both | 0.9729 ± 0.0083 | 0.9732 ± 0.0083 | 0.9784 ± 0.0081 | 49 / 104 / 69 |
| resnet18 | W4A8 | weights | 0.9862 ± 0.0007 | 0.9864 ± 0.0007 | 0.9924 ± 0.0020 | 30 / 30 / 18 |
| resnet18 | W2A2 | both | 0.1578 ± 0.0172 | 0.1581 ± 0.0173 | 0.1578 ± 0.0171 | 2841 / 2854 / 2948 |
| resnet18 | W2A8 | weights | 0.1692 ± 0.0000 | 0.1695 ± 0.0000 | 0.1716 ± 0.0023 | 2840 / 2837 / 2825 |
| mobilenet_v2 | FP32 | - | 0.9917 ± 0.0007 | - | - | - |
| mobilenet_v2 | W8A8 | both + weights | 0.9908 ± 0.0007 | 0.9911 ± 0.0007 | 0.9974 ± 0.0008 | 6 / 11 / 10 |
| mobilenet_v2 | W6A6 | both | 0.9693 ± 0.0134 | 0.9695 ± 0.0134 | 0.9740 ± 0.0136 | 103 / 127 / 37 |
| mobilenet_v2 | W6A8 | weights | 0.9781 ± 0.0073 | 0.9783 ± 0.0074 | 0.9839 ± 0.0076 | 40 / 85 / 40 |
| mobilenet_v2 | W4A4 | both | 0.1103 ± 0.0519 | 0.1102 ± 0.0523 | 0.1100 ± 0.0520 | 3176 / 3116 / 2842 |
| mobilenet_v2 | W4A8 | weights | 0.6880 ± 0.1134 | 0.6885 ± 0.1130 | 0.6904 ± 0.1125 | 924 / 1493 / 760 |
| mobilenet_v2 | W2A2 | both | 0.1780 ± 0.0076 | 0.1779 ± 0.0073 | 0.1792 ± 0.0061 | 2796 / 2832 / 2796 |
| mobilenet_v2 | W2A8 | weights | 0.1223 ± 0.0521 | 0.1223 ± 0.0518 | 0.1223 ± 0.0523 | 2796 / 3100 / 3112 |
| googlenet | FP32 | - | 0.9923 ± 0.0009 | - | - | - |
| googlenet | W8A8 | both + weights | 0.9922 ± 0.0009 | 0.9925 ± 0.0009 | 0.9994 ± 0.0003 | 1 / 2 / 3 |
| googlenet | W6A6 | both | 0.9908 ± 0.0010 | 0.9911 ± 0.0010 | 0.9970 ± 0.0016 | 10 / 5 / 16 |
| googlenet | W6A8 | weights | 0.9912 ± 0.0013 | 0.9915 ± 0.0013 | 0.9974 ± 0.0016 | 10 / 3 / 14 |
| googlenet | W4A4 | both | 0.8949 ± 0.0791 | 0.8954 ± 0.0790 | 0.8966 ± 0.0782 | 284 / 128 / 649 |
| googlenet | W4A8 | weights | 0.9001 ± 0.0880 | 0.9007 ± 0.0878 | 0.9022 ± 0.0870 | 236 / 99 / 669 |
| googlenet | W2A2 | both | 0.1748 ± 0.0521 | 0.1749 ± 0.0521 | 0.1748 ± 0.0520 | 2798 / 2659 / 3012 |
| googlenet | W2A8 | weights | 0.1492 ± 0.0575 | 0.1489 ± 0.0577 | 0.1495 ± 0.0575 | 2796 / 3137 / 2796 |

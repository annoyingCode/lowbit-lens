Reproduction check (D35): resnet18 seed 0 retrained from scratch and run through the whole pipeline (`configs/repro_check.toml`), compared with the original run. 28 of 30 artifacts are identical to the last digit; the rest show the largest difference. CPU timings are not compared.

| artifact | compared | identical | max_abs_difference | note |
|---|---|---|---|---|
| FP32 training | best epoch, val acc, test acc | yes | 0 |  |
| FP32 training | test class scores (3421 x 8) | yes | 0 |  |
| real INT8 (M1) | test class scores, CPU | yes | 0 |  |
| simulated W2A2 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W2A8 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W4A4 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W4A8 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W6A6 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W6A8 (M2) | test class scores, GPU | yes | 0 |  |
| simulated W8A8 (M2) | test class scores, GPU | yes | 0 |  |
| Grad-CAM FP32 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W2A2 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W2A8 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W4A4 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W4A8 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W6A6 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W6A8 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Grad-CAM W8A8 (M3) | 3421 maps (7x7) | yes | 0 |  |
| Score-CAM FP32 (M3) | 200 maps (7x7) | no | 3.58e-05 |  |
| Score-CAM INT8 (M3) | 200 maps (7x7) | yes | 0 |  |
| Score-CAM W8A8 (M3) | 200 maps (7x7) | no | 0.00294 |  |
| sanity check (M3) | median Spearman per randomization step | yes | 0 |  |
| faithfulness FP32 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W2A2 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W2A8 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W4A4 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W4A8 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W6A6 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W6A8 (M4) | deletion/insertion curves (float16) | yes | 0 |  |
| faithfulness W8A8 (M4) | deletion/insertion curves (float16) | yes | 0 |  |

FP32 gap between the top two class scores (logits), pooled over seeds, for clean test images whose prediction changes at W8A8 vs for all clean test images. Small gaps mean the FP32 model was nearly undecided between two classes.

| model | flipped_at_W8A8 | median_gap_flipped | max_gap_flipped | median_gap_all_images |
|---|---|---|---|---|
| resnet18 | 9 | 0.13 | 0.75 | 11.06 |
| mobilenet_v2 | 27 | 0.37 | 2.61 | 12.24 |
| googlenet | 6 | 0.30 | 0.74 | 10.97 |

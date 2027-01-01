# HemoTrace YOLOv8n research detector

**Research use only.** The detector locates RBC, WBC and Platelets in a single microscope image field. Outputs measure agreement with BCCD annotations. They cannot substitute for lab CBC measurements or support clinical decisions.

## Training and selection

The [BCCD dataset](BCCD_DATASET.md) contains 255 training, 54 validation and 54 held-out images after deduplication. The upstream source lacks specimen IDs, so separation by specimen remains unverified. The model started from the official [YOLOv8n checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). The [training guide](DETECTOR_TRAINING.md) gives the commands and scoring rules.

The local NVIDIA GeForce RTX 3050 A Laptop GPU had 4,094 MiB total and 2,201 MiB free at initial inspection. The driver was 617.80. PyTorch 2.1.2+cu121 and torchvision 0.16.2+cu121 ran CUDA 12.1 with Ultralytics 8.3.161. CUDA tensor and NMS checks passed. The one-epoch smoke run took 53.36 seconds. The baseline took 671.58 seconds for 30 epochs with validation. Both ran at 640 px with batch 4 and full precision.

Epoch 28 maximized validation fitness, with validation mAP50 of 0.93957 and mAP50–95 of 0.66463. The selected checkpoint SHA-256 is `ecf0b29e9f09b0d53ad7d4952fefe5953b3926b5e0356e625775e1ce3a5bfe91`. The [run records](../metadata/detector) include both stages' checkpoint hashes, GPU memory readings and epoch histories.

## Held-out test

The 54 fields contain 739 annotated boxes. Offline evaluation took 13.48 seconds. Overall mAP50 was **0.9211** and mAP50–95 was **0.6512**. Precision, recall, and field count errors use fixed confidence 0.25. AP summarizes performance across confidence thresholds.

| Class | Precision | Recall | AP50 | AP50–95 | Count MAE per field |
| --- | ---: | ---: | ---: | ---: | ---: |
| RBC | 0.5129 | 0.8986 | 0.9013 | 0.6705 | 8.9630 |
| WBC | 0.9636 | 1.0000 | 0.9943 | 0.8218 | 0.0370 |
| Platelets | 0.7167 | 0.9556 | 0.8677 | 0.4615 | 0.3519 |

### Confusion at IoU 0.50

Rows represent annotations. Columns represent predictions. Unmatched predictions and missed annotations are counted separately.

| Annotation | RBC | WBC | Platelets | Missed |
| --- | ---: | ---: | ---: | ---: |
| RBC | 576 | 0 | 0 | 65 |
| WBC | 0 | 53 | 0 | 0 |
| Platelets | 0 | 0 | 43 | 2 |
| Unmatched prediction | 547 | 2 | 17 | — |

## Observed failures

At the fixed threshold, the detector returned 1,123 RBC predictions against 641 annotations. The resulting overcount limits use as a field counter. The three local comparison images in `runs/detector/test/` show the largest absolute count errors for each class.

- **RBC, BloodImage_00187** has 19 extra detections, including boxes along cropped edges.
- **WBC, BloodImage_00171** has one extra detection around a large purple region at the upper edge.
- **Platelets, BloodImage_00298** has three predictions and zero platelet annotations.

Some extra boxes align with visible structures lacking reference boxes. These comparisons cannot distinguish every detection error from incomplete annotation. The WBC recall reflects only 53 labeled instances. Results are limited to this small dataset and its acquisition conditions.

Weights and field images remain local. See the [license inventory](LICENSE_INVENTORY.md#detector-environment) for the applicable distribution review.

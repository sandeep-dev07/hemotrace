# Local image-field counter

Use the [Windows training environment](DETECTOR_TRAINING.md) and the verified Phase 03 checkpoint at `artifacts/cell_detector/best.pt`. The service loads the detector once per instance, checks SHA-256 before loading, verifies the three class IDs, and uses local inference. The version `bccd-yolov8n-v1` identifies the exact checkpoint in [baseline.json](../metadata/detector/baseline.json). A retrained checkpoint requires its own reviewed hash and version.

From PowerShell at the repository root, update the existing detector environment and run the demo with the prepared BCCD test image. Choose a new output directory for each run.

```powershell
python -m pip --python .venv-train install -r requirements-training.txt
$env:PYTHONPATH = (Resolve-Path src).Path
.\.venv-train\Scripts\python.exe -m hemotrace.count_field data/bccd-yolo/images/test/BloodImage_00271.jpg --output outputs/field-00271 --confidence 0.25 --iou 0.70 --max-detections 300
.\.venv\Scripts\python.exe -m pytest -q
```

Use `CellCounter(options).count(image_bytes)` from `hemotrace.counter` to get a validated `FieldReport` and the oriented RGB image. Configure thresholds with `DetectorOptions` from `hemotrace.schemas`. Use `export(directory, report, image)` from `hemotrace.count_field` to write the local bundle.

- `report.json` contains source type, image SHA-256, oriented width and height, model version and hash, options, timing, status, totals, and detections. Coordinates are pixel edges in the oriented image.
- `report.csv` repeats field totals on each detection row. Read the totals once per field. A single row with empty detection columns represents an empty or uncertain result.
- `annotated.png` displays numbered boxes and confidence scores with an 80-pixel header. IDs follow the JSON array order starting at 1. The overlay and both reports use the label “cells detected in this image/field”.

## Input and uncertainty

The decoder accepts single-frame, opaque JPEG and PNG content up to 10 MiB, 12 million pixels, and 8192 pixels per side. It checks dimensions before full decoding, applies EXIF orientation and clears embedded metadata. Invalid input exits with code 2. Keep reports and source images local under ignored directories.

Fields are uncertain if a side is below 96 pixels, more than 90% of grayscale pixels are ≤16 or ≥239 at one extreme, or detail is low. At a maximum working side of 640 pixels the detail gate checks grayscale standard deviation below 5 or RMS difference from a radius-1 Gaussian blur below 0.35. These are research heuristics. They cannot verify that an image is a blood smear or detect every image defect.

Ultralytics applies class-aware NMS. The service checks scaled box geometry and suppresses residual same-class overlaps above the configured IoU threshold. It requests one extra detection to check for truncation. Exceeding the limit or losing every candidate to filtering withholds counts. Uncertain reports contain null counts and a reason. A quality-passing image with an empty detector response has zero detections. No measurement or diagnostic output is derived from the field.

## Manual verification and timing

I tallied the colored **reference annotation boxes** by hand on three held-out BCCD images and checked the tallies against the label files. The comparison includes the largest RBC count error from Phase 03. Counts are in RBC / WBC / Platelets order.

| Image | Manual reference | Service | Extra RBC detections versus reference |
| --- | --- | --- | ---: |
| BloodImage_00271 | 11 / 1 / 1 | 26 / 1 / 1 | 15 |
| BloodImage_00296 | 12 / 1 / 3 | 21 / 1 / 3 | 9 |
| BloodImage_00187 | 6 / 1 / 1 | 25 / 1 / 1 | 19 |

The default threshold admits many RBC predictions on cropped edges and overlapping or unannotated structures. Manual reference tallies measure agreement with the available annotations. Annotation completeness remains uncertain. Review boxes before interpreting totals. See the [full held-out evaluation](MODEL_CARD.md).

The RTX 3050 A Laptop GPU took 17.94 seconds for the first CLI prediction including imports, model loading and warm-up. With a reused instance, three repeated calls per field gave a median of 50.98 ms across nine calls (45.43–68.02 ms). The timer covers the predictor call through box transfer, excluding image decoding, quality checks, report rendering and disk writes. Repeated calls returned identical detections on these fields.

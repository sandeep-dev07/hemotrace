# Reproducing the YOLOv8n detector

Use Windows x64, Python 3.11.9, an NVIDIA driver compatible with the CUDA 12.1 wheels, and the [frozen BCCD splits](BCCD_DATASET.md). Run commands from the repository root. The training environment is separate from the application and converter environment. The recorded run reused the locally installed torch and torchvision CUDA binaries in an isolated virtual environment. The commands below install the same versions from the wheel indexes for a fresh environment.

```powershell
python -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-train\Scripts\python.exe -m pip check
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
New-Item -ItemType Directory -Force artifacts/cell_detector
curl.exe -fL --retry 2 -o artifacts/cell_detector/yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
Get-FileHash artifacts/cell_detector/yolov8n.pt
```

The scripts check the upstream checkpoint SHA-256 before training, use GPU 0, run CUDA non-maximum suppression to verify torchvision, and check the image and label hashes against the tracked manifests. They use local Ultralytics settings with offline mode enabled. The training command verifies only train and validation. The evaluation command checks the held-out assets and the selected weight digest.

## Run sequence

```powershell
.\.venv-train\Scripts\python.exe -u scripts/train_detector.py smoke
.\.venv-train\Scripts\python.exe -u scripts/train_detector.py baseline
Copy-Item runs/detector/baseline/weights/best.pt artifacts/cell_detector/best.pt
.\.venv-train\Scripts\python.exe -u scripts/evaluate_detector.py
.\.venv\Scripts\python.exe -m pytest -q
```

Allow each stage to finish successfully before starting the next. Use a fresh checkout or archive previous run directories first. The smoke run checks one full epoch. The baseline restarts from the COCO initialization. Both runs use 640 px inputs, batch 4, zero Windows data-loader workers, full precision, AdamW with initial learning rate 0.001, seed 42 and deterministic mode. The baseline trains for up to 30 epochs with patience 10. Training uses the pinned package's default online augmentation with mosaic enabled throughout. Validation and test use unaugmented images.

An interrupted baseline with an intact optimizer checkpoint can continue with the following command.

```powershell
.\.venv-train\Scripts\python.exe -u scripts/train_detector.py baseline --resume
```

Ultralytics strips optimizer state at normal completion. The trainer stores effective arguments in `args.yaml`, epoch metrics in `results.csv`, and checkpoints in `weights/best.pt` and `weights/last.pt` under each stage in `runs/detector/`. The stage record includes GPU details, available memory at startup, elapsed seconds for training and final validation, and file hashes. On resume, elapsed seconds cover the resumed invocation. Timestamps inside serialized checkpoints and numerical differences across environments can change hashes on retraining.

## Selection and scoring

The pinned Ultralytics validation fitness uses 10% mAP50 and 90% mAP50–95. The evaluation script loads the resulting baseline `best.pt`. AP uses Ultralytics validation at confidence floor 0.001 with class-aware NMS at IoU 0.70. mAP50–95 averages across IoU thresholds 0.50 through 0.95 in increments of 0.05.

For a single operating point, the script runs prediction at confidence 0.25 and NMS IoU 0.70. It greedily pairs boxes in descending IoU order at IoU ≥ 0.50, allowing each box one match across classes. Precision and recall come from the confusion matrix at that operating point. Unmatched predictions occupy the background row and missed annotations the background column. Per-class count MAE averages absolute differences between predicted and annotated box counts over every field, including zero-count fields.

Local outputs under `runs/detector/test/` include aggregate metrics, per-field errors and confusion, and one side-by-side image per class selected by largest absolute count error. An image can be selected for more than one class. Keep local predictions, weights, and raw logs outside Git. See the [model card](MODEL_CARD.md) for results and limits.

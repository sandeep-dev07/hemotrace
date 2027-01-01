"""Run the offline CUDA smoke test or the validation-selected BCCD baseline."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "detector"
DATA = ROOT / "data" / "bccd-yolo"
META = ROOT / "metadata" / "bccd"
INITIAL = ROOT / "artifacts" / "cell_detector" / "yolov8n.pt"
INITIAL_HASH = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
os.environ.update(YOLO_CONFIG_DIR=str(RUNS / "settings"), YOLO_OFFLINE="true",
                  YOLO_AUTOINSTALL="false", MPLBACKEND="Agg", CUBLAS_WORKSPACE_CONFIG=":4096:8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_split(split):
    receipt = json.loads((META / "receipt.json").read_text())
    manifest = META / f"{split}.csv"
    if digest(manifest) != receipt["manifest_sha256"][split]:
        raise ValueError(f"Manifest mismatch: {split}")
    with manifest.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for kind in ("image", "label"):
        expected = {DATA / row[kind] for row in rows}
        if expected != set((DATA / f"{kind}s" / split).iterdir()):
            raise ValueError(f"Unexpected {kind} set in {split}")
        for row in rows:
            if digest(DATA / row[kind]) != row[f"{kind}_sha256"]:
                raise ValueError(f"Changed asset: {row[kind]}")
    # Ultralytics caches use paths and file sizes, which can miss same-size edits.
    (DATA / "labels" / f"{split}.cache").unlink(missing_ok=True)
    return rows


def configure():
    RUNS.mkdir(parents=True, exist_ok=True)
    import torch
    import torchvision
    import ultralytics
    import yaml

    ultralytics.settings.update({"sync": False, "hub": False})
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run.")
    torch.set_num_threads(2)
    boxes = torch.tensor([[0., 0., 1., 1.]], device="cuda:0")
    torchvision.ops.nms(boxes, torch.ones(1, device="cuda:0"), 0.5)
    free, total = torch.cuda.mem_get_info()
    device = dict(gpu=torch.cuda.get_device_name(0), free_bytes=free, total_bytes=total,
                  driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                  "--format=csv,noheader", "-i", "0"], text=True).strip(),
                  torch=torch.__version__, torchvision=torchvision.__version__,
                  cuda=torch.version.cuda, ultralytics=ultralytics.__version__)
    print(device, flush=True)
    config = yaml.safe_load((DATA / "dataset.yaml").read_text())
    if config != dict(train="images/train", val="images/val", test="images/test", nc=3,
                      names={0: "RBC", 1: "WBC", 2: "Platelets"}):
        raise ValueError("Unexpected dataset layout or class mapping")
    config["path"] = DATA.as_posix()
    (RUNS / "bccd.yaml").write_text(yaml.safe_dump(config))
    return device


def train(stage, resume):
    device = configure()
    from ultralytics import YOLO

    if stage == "baseline" and not (RUNS / "smoke" / "record.json").exists():
        raise RuntimeError("Complete smoke first")
    for split in ("train", "val"):
        verify_split(split)
    if digest(INITIAL) != INITIAL_HASH:
        raise ValueError("Unexpected initialization weights")
    folder = RUNS / stage
    if folder.exists() and not resume:
        raise FileExistsError(folder)
    weights = folder / "weights"
    checkpoint = weights / "last.pt" if resume else INITIAL
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    options = dict(epochs=1 if stage == "smoke" else 30, patience=10, seed=42,
                   deterministic=True, imgsz=640, batch=4, workers=0, device=0,
                   amp=False, optimizer="AdamW", lr0=0.001, save=True, val=True,
                   plots=False, cache=False, close_mosaic=0, verbose=False)
    start = time.perf_counter()
    model = YOLO(str(checkpoint))
    model.train(data=str(RUNS / "bccd.yaml"), project=str(RUNS), name=stage,
                resume=resume, exist_ok=resume, **options)
    elapsed = time.perf_counter() - start
    with (folder / "results.csv").open() as file:
        epochs = list(csv.DictReader(file))
    record = dict(device=device, options=options, elapsed_seconds=round(elapsed, 2),
                  resumed=resume, epochs_completed=len(epochs), initial_sha256=INITIAL_HASH,
                  dataset_receipt_sha256=digest(META / "receipt.json"),
                  checkpoints={name: digest(weights / name) for name in ("best.pt", "last.pt")})
    (folder / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "baseline"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.stage, args.resume)

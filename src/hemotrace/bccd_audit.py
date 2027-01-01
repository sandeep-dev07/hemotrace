"""Verify a prepared BCCD dataset and draw reproducible overlay samples."""

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

from hemotrace.bccd_assets import (
    CLASSES, IMAGE_EXTENSIONS, SPLITS, counts_for, duplicate_reason, fingerprint, index_assets,
    read_yolo, sha256,
)

MANIFEST_FIELDS = (
    "image_id", "group_id", "image", "label", "image_sha256", "pixel_sha256",
    "xml_sha256_lf", "label_sha256", *CLASSES,
)
DATASET_YAML = """train: images/train
val: images/val
test: images/test
nc: 3
names:
  0: RBC
  1: WBC
  2: Platelets
"""


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def manifest_sha256(path: Path) -> str:
    # Git may use CRLF for tracked CSVs on Windows.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n"))


def validate_dataset(root: Path) -> dict:
    if (root / "dataset.yaml").read_text(encoding="utf-8") != DATASET_YAML:
        raise ValueError("dataset.yaml paths or class mapping differ from the expected BCCD layout.")
    receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
    if receipt["augmentation"] != "none":
        raise ValueError("The prepared splits must contain original images only.")
    distribution = {}
    image_ids = set()
    groups = {}
    fingerprints = []
    for split in SPLITS:
        images = index_assets(root / "images" / split, IMAGE_EXTENSIONS)
        labels = index_assets(root / "labels" / split, {".txt"})
        path = root / "manifests" / f"{split}.csv"
        if manifest_sha256(path) != receipt["manifest_sha256"][split]:
            raise ValueError(f"Manifest hash mismatch in {split}.")
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(MANIFEST_FIELDS):
                raise ValueError(f"Unexpected manifest columns in {split}.")
            rows = list(reader)
        keys = {row["image_id"].casefold() for row in rows}
        if not rows or len(keys) != len(rows) or keys != images.keys() or keys != labels.keys():
            raise ValueError(f"Missing, extra, or repeated image/label pairs in {split}.")
        class_totals = Counter()
        histograms = {name: Counter() for name in (*CLASSES, "all")}
        split_groups = set()
        for row in rows:
            image_id = row["image_id"]
            key = image_id.casefold()
            group = row["group_id"]
            if (
                key in image_ids or not group or groups.setdefault(group, split) != split
                or images[key].stem != image_id or labels[key].stem != image_id
            ):
                raise ValueError(f"Repeated image, split group overlap, or inconsistent ID at {image_id}.")
            image_ids.add(key)
            split_groups.add(group)
            image = images[key]
            label = labels[key]
            if row["image"] != image.relative_to(root).as_posix() or row["label"] != label.relative_to(root).as_posix():
                raise ValueError(f"Manifest paths do not match the paired assets for {image_id}.")
            label_bytes = label.read_bytes()
            try:
                boxes = read_yolo(label_bytes.decode("ascii"))
            except ValueError as error:
                raise ValueError(f"{label}: {error}") from error
            _, _, digest = fingerprint(image)
            if (
                digest.file_hash != row["image_sha256"]
                or digest.pixel_hash != row["pixel_sha256"]
                or sha256(label_bytes) != row["label_sha256"]
            ):
                raise ValueError(f"Image, pixel, or label hash mismatch for {image_id}.")
            fingerprints.append((split, image_id, digest))
            counts = counts_for(boxes)
            for name, count in counts.items():
                if row[name] != str(count):
                    raise ValueError(f"Manifest class count differs from labels for {image_id}.")
                histograms[name][count] += 1
            histograms["all"][len(boxes)] += 1
            class_totals.update(counts)
        distribution[split] = {
            "images": len(rows),
            "groups": len(split_groups),
            "class_totals": dict(class_totals),
            "per_image_count_histograms": {
                name: dict(sorted(histogram.items())) for name, histogram in histograms.items()
            },
        }
    for (split, image_id, digest), (other_split, other_id, other_digest) in combinations(fingerprints, 2):
        reason = duplicate_reason(digest, other_digest)
        if reason:
            raise ValueError(f"Duplicate {reason}: {split}/{image_id} and {other_split}/{other_id}.")
    if any(sum(split["class_totals"][name] for split in distribution.values()) == 0 for name in CLASSES):
        raise ValueError("Expected at least one retained annotation for each of the three classes.")
    return distribution


def draw_sample_grids(root: Path, seed: int) -> None:
    palette = ("#ff5d74", "#35e2ff", "#ffd55b")
    tile_width, tile_height = 320, 270
    output = root / "overlays"
    output.mkdir()
    for split in SPLITS:
        images = list((root / "images" / split).iterdir())
        images.sort(key=lambda path: sha256(f"{seed}:overlay:{path.name}".encode()))
        samples = images[:9]
        columns = min(3, len(samples))
        rows = (len(samples) + columns - 1) // columns
        grid = Image.new("RGB", (columns * tile_width, 30 + rows * tile_height), "#171a20")
        draw = ImageDraw.Draw(grid)
        key = f"{split.upper()}   |   RBC pink   WBC cyan   Platelets yellow"
        draw.text((8, 8), key, fill="white")
        for index, path in enumerate(samples):
            left = (index % columns) * tile_width
            top = 30 + (index // columns) * tile_height
            with Image.open(path) as image:
                image.thumbnail((tile_width - 8, tile_height - 26))
                x0, y0 = left + 4, top + 4
                grid.paste(image, (x0, y0))
                label = root / "labels" / split / f"{path.stem}.txt"
                boxes = read_yolo(label.read_text(encoding="ascii"))
                for class_id, x, y, w, h in boxes:
                    rect = (
                        x0 + (x - w / 2) * image.width, y0 + (y - h / 2) * image.height,
                        x0 + (x + w / 2) * image.width, y0 + (y + h / 2) * image.height,
                    )
                    draw.rectangle(rect, outline=palette[class_id], width=2)
            draw.text((left + 4, top + tile_height - 18), f"{path.stem}  |  {len(boxes)} boxes", fill="white")
        grid.save(output / f"{split}.png")

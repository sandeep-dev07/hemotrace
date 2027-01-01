"""Prepare and audit a local BCCD Pascal VOC checkout."""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from hemotrace.bccd_assets import (
    AHASH_MAX_DISTANCE, CLASSES, DHASH_MAX_DISTANCE, IMAGE_EXTENSIONS, SPLITS,
    ImageFingerprint, counts_for, duplicate_reason, fingerprint, index_assets,
    read_voc, read_xml_bytes, read_yolo, sha256,
)
from hemotrace.bccd_audit import (
    DATASET_YAML, MANIFEST_FIELDS, draw_sample_grids, manifest_sha256, validate_dataset, write_json,
)

DEFAULT_SEED = 42


@dataclass(frozen=True)
class Sample:
    image: Path
    digest: ImageFingerprint
    xml_hash: str
    labels: str

    @property
    def image_id(self) -> str:
        return self.image.stem


class Groups:
    def __init__(self, image_ids: list[str]) -> None:
        self.parents = {image_id: image_id for image_id in image_ids}

    def root(self, image_id: str) -> str:
        while self.parents[image_id] != image_id:
            self.parents[image_id] = self.parents[self.parents[image_id]]
            image_id = self.parents[image_id]
        return image_id

    def join(self, first: str, second: str) -> None:
        keep, merge = sorted((self.root(first), self.root(second)))
        self.parents[merge] = keep


def read_csv(path: Path | None, fields: list[str]) -> list[dict[str, str]]:
    if path is None:
        return []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            raise ValueError(f"{path.name} must have columns {', '.join(fields)}.")
        rows = list(reader)
    if any(set(row) != set(fields) or any(not value or value != value.strip() for value in row.values()) for row in rows):
        raise ValueError(f"{path.name} has an incomplete or malformed row.")
    return rows


def load_samples(source: Path, exclusions: list[dict[str, str]]) -> list[Sample]:
    images = index_assets(source / "JPEGImages", IMAGE_EXTENSIONS)
    annotations = index_assets(source / "Annotations", {".xml"})
    if not images or images.keys() != annotations.keys():
        raise ValueError(
            f"Expected paired BCCD assets. Missing XML: {sorted(images.keys() - annotations.keys())}; "
            f"missing images: {sorted(annotations.keys() - images.keys())}."
        )
    reviewed = defaultdict(dict)
    for row in exclusions:
        image_id = row["image_id"]
        index = int(row["object_index"])
        if index < 1 or index in reviewed[image_id]:
            raise ValueError(f"Invalid or repeated exclusion for {image_id} object {index}.")
        reviewed[image_id][index] = row["xml_sha256_lf"]
    if unknown := reviewed.keys() - {image.stem for image in images.values()}:
        raise ValueError(f"Reviewed exclusions reference unknown images: {sorted(unknown)}.")

    samples = []
    for key, image in images.items():
        width, height, digest = fingerprint(image)
        xml = read_xml_bytes(annotations[key])
        xml_hash = sha256(xml)
        entries = reviewed.get(image.stem, {})
        if any(expected_hash != xml_hash for expected_hash in entries.values()):
            raise ValueError(f"Reviewed exclusion no longer matches source XML for {image.stem}.")
        labels = read_voc(xml, image.name, width, height, set(entries))
        samples.append(Sample(image, digest, xml_hash, labels))
    return samples


def assign_splits(
    samples: list[Sample],
    group_rows: list[dict[str, str]],
    seed: int,
) -> tuple[dict[str, list[tuple[Sample, str]]], list[dict], dict[str, str]]:
    image_ids = [sample.image_id for sample in samples]
    duplicates = Groups(image_ids)
    groups = Groups(image_ids)
    duplicate_pairs = []
    for first, second in combinations(samples, 2):
        reason = duplicate_reason(first.digest, second.digest)
        if reason:
            duplicates.join(first.image_id, second.image_id)
            groups.join(first.image_id, second.image_id)
            duplicate_pairs.append({"first": first.image_id, "second": second.image_id, "reason": reason})

    known_groups = {}
    seen = set()
    for row in group_rows:
        image_id, group_id = row["image_id"], row["group_id"]
        if image_id not in groups.parents or image_id in seen:
            raise ValueError(f"Unknown or repeated image in group mapping: {image_id}.")
        seen.add(image_id)
        prior = known_groups.setdefault(group_id, image_id)
        groups.join(prior, image_id)

    retained = defaultdict(list)
    dropped = {}
    for sample in samples:
        representative = duplicates.root(sample.image_id)
        if representative == sample.image_id:
            retained[groups.root(sample.image_id)].append(sample)
        else:
            dropped[sample.image_id] = representative

    ordered = sorted(retained, key=lambda group_id: sha256(f"{seed}:{group_id}".encode()))
    if len(ordered) < 3:
        raise ValueError("At least three independent groups are needed for train, val, and test.")
    val_count = test_count = max(1, round(0.15 * len(ordered)))
    train_count = len(ordered) - val_count - test_count
    partitions = (
        ordered[:train_count],
        ordered[train_count:train_count + val_count],
        ordered[train_count + val_count:],
    )
    assigned = {
        split: sorted(
            [(sample, group_id) for group_id in keys for sample in retained[group_id]],
            key=lambda pair: pair[0].image_id,
        )
        for split, keys in zip(SPLITS, partitions, strict=True)
    }
    return assigned, duplicate_pairs, dropped


def write_split(root: Path, split: str, entries: list[tuple[Sample, str]]) -> str:
    images = root / "images" / split
    labels = root / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    manifest = root / "manifests" / f"{split}.csv"
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        for sample, group_id in entries:
            image = images / sample.image.name
            label = labels / f"{sample.image_id}.txt"
            shutil.copyfile(sample.image, image)
            label_bytes = sample.labels.encode("ascii")
            label.write_bytes(label_bytes)
            writer.writerow({
                "image_id": sample.image_id,
                "group_id": group_id,
                "image": image.relative_to(root).as_posix(),
                "label": label.relative_to(root).as_posix(),
                "image_sha256": sample.digest.file_hash,
                "pixel_sha256": sample.digest.pixel_hash,
                "xml_sha256_lf": sample.xml_hash,
                "label_sha256": sha256(label_bytes),
                **counts_for(read_yolo(sample.labels)),
            })
    return manifest_sha256(manifest)


def prepare_dataset(
    source: Path,
    output: Path,
    *,
    source_id: str,
    seed: int = DEFAULT_SEED,
    groups_csv: Path | None = None,
    exclusions_csv: Path | None = None,
) -> dict:
    source = source.resolve()
    output = output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the source tree.")
    groups = read_csv(groups_csv, ["image_id", "group_id"])
    exclusions = read_csv(exclusions_csv, ["image_id", "object_index", "xml_sha256_lf", "reason"])
    samples = load_samples(source, exclusions)
    assigned, duplicate_pairs, dropped = assign_splits(samples, groups, seed)
    metadata = {
        "source_id": source_id,
        "source_pairs": len(samples),
        "source_pairs_sha256": sha256(json.dumps([
            [sample.image_id, sample.digest.file_hash, sample.xml_hash] for sample in samples
        ], separators=(",", ":")).encode()),
        "classes": list(CLASSES),
        "seed": seed,
        "group_split_target": {"train": 0.70, "val": 0.15, "test": 0.15},
        "known_group_mappings": len(groups),
        "augmentation": "none",
        "reviewed_exclusions": len(exclusions),
        "deduplicated_images": len(dropped),
        "perceptual_thresholds": {"dhash": DHASH_MAX_DISTANCE, "ahash": AHASH_MAX_DISTANCE},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bccd-", dir=output.parent) as work_dir:
        staging = Path(work_dir) / "dataset"
        (staging / "manifests").mkdir(parents=True)
        (staging / "dataset.yaml").write_text(DATASET_YAML, encoding="utf-8", newline="\n")
        metadata["manifest_sha256"] = {
            split: write_split(staging, split, assigned[split]) for split in SPLITS
        }
        write_json(staging / "receipt.json", metadata)
        distribution = validate_dataset(staging)
        report = {
            **metadata,
            "duplicate_pairs": duplicate_pairs,
            "duplicate_reasons": dict(Counter(pair["reason"] for pair in duplicate_pairs)),
            "dropped_duplicate_images": dropped,
            "excluded_objects": exclusions,
            "splits": distribution,
            "validation": "passed",
        }
        write_json(staging / "audit.json", report)
        draw_sample_grids(staging, seed)
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Convert VOC, split groups, validate, and audit.")
    prepare.add_argument("--source", type=Path, required=True, help="Directory with JPEGImages and Annotations.")
    prepare.add_argument("--source-id", required=True, help="Source revision or fixture identifier for the receipt.")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--groups", type=Path, help="Optional CSV mapping image IDs to specimen or original groups.")
    prepare.add_argument("--exclusions", type=Path, help="Optional reviewed zero-area boxes identified by XML hash.")
    validate = commands.add_parser("validate", help="Check the prepared dataset on disk.")
    validate.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            report = prepare_dataset(
                args.source, args.output, source_id=args.source_id,
                seed=args.seed, groups_csv=args.groups, exclusions_csv=args.exclusions,
            )
            print(f"Prepared {sum(split['images'] for split in report['splits'].values())} images at {args.output}.")
            print(f"Audit and overlays: {args.output / 'audit.json'} and {args.output / 'overlays'}")
        else:
            print(json.dumps(validate_dataset(args.dataset), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"BCCD: {error}\n")


if __name__ == "__main__":
    main()

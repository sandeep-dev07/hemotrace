import importlib
import json

import pytest


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    return importlib.import_module("evaluate_detector")


def test_confusion_and_count_errors(detector):
    truth = [(0, 0, 0, 4, 4), (1, 10, 10, 12, 12), (2, 20, 20, 22, 22)]
    predictions = [(0, 0, 0, 4, 4), (0, 10, 10, 12, 12), (0, 0, 0, 4, 4)]
    matrix, errors = detector.score_field(truth, predictions)
    assert matrix == [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
    assert errors == [2, 1, 1]


def test_missing_predictions_and_borderline_iou(detector):
    truth = [(2, 0, 0, 2, 1)]
    assert detector.score_field(truth, [])[1] == [0, 0, 1]
    matrix, _ = detector.score_field(truth, [(2, 0, 0, 1, 1)])
    assert matrix[2][2] == 1


def test_targets_use_original_image_dimensions(detector, tmp_path):
    labels = tmp_path / "field.txt"
    labels.write_text("1 0.5 0.5 0.25 0.5")
    assert detector.targets(labels, 640, 480) == [(1, 240, 120, 400, 360)]


def test_split_verification_detects_same_size_label_changes(detector, tmp_path, monkeypatch):
    trainer = importlib.import_module("train_detector")
    monkeypatch.setattr(trainer, "DATA", tmp_path)
    monkeypatch.setattr(trainer, "META", tmp_path)
    image = tmp_path / "images/train/sample.jpg"
    label = tmp_path / "labels/train/sample.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    label.write_text("0 .5 .5 .2 .2")
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "image,label,image_sha256,label_sha256\n"
        f"images/train/sample.jpg,labels/train/sample.txt,{trainer.digest(image)},{trainer.digest(label)}\n"
    )
    receipt = {"manifest_sha256": {"train": trainer.digest(manifest)}}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    assert len(trainer.verify_split("train")) == 1
    label.write_text("1 .5 .5 .2 .2")
    with pytest.raises(ValueError, match="Changed asset"):
        trainer.verify_split("train")

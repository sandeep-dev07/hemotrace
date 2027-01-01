import csv
import sys
from io import BytesIO

import pytest
from PIL import Image, ImageDraw, ImageFilter
from pydantic import ValidationError

from hemotrace import count_field, counter
from hemotrace.schemas import CBCRecord, DetectorOptions, FieldReport, ResearchScreeningResult


def encode(image, fmt="PNG"):
    stream = BytesIO()
    image.save(stream, format=fmt)
    return stream.getvalue()


@pytest.fixture
def field():
    image = Image.new("RGB", (256, 192), "#ccbbbb")
    draw = ImageDraw.Draw(image)
    for x in range(0, 240, 32):
        for y in range(0, 180, 32):
            draw.ellipse((x, y, x + 24, y + 24), outline="#824489", width=3)
    image.putpixel((0, 0), (255, 255, 255))
    image.putpixel((1, 0), (0, 0, 0))
    return image


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_counts_are_post_nms_and_consistent(field, fmt, monkeypatch, tmp_path):
    rows = [
        [10, 10, 40, 40, 0.6, 0], [11, 10, 40, 40, 0.9, 0],
        [10, 10, 40, 40, 0.7, 1], [70, 70, 74, 74, 0.8, 2],
        [2, 3, 6, 7, 0.1, 0], [1, 1, 1, 4, 0.9, 0], [0, 0, 300, 90, 0.8, 1],
    ]
    service = counter.CellCounter()
    monkeypatch.setattr(service, "_predict", lambda image: rows)
    report, image = service.count(encode(field, fmt))
    assert [box.confidence for box in report.detections] == [0.9, 0.8, 0.7]
    assert report.counts.rbc_field_count == report.counts.wbc_field_count == report.counts.platelet_field_count == 1
    output = tmp_path / "demo"
    count_field.export(output, report, image)
    assert FieldReport.model_validate_json((output / "report.json").read_text()) == report
    with (output / "report.csv").open() as file:
        records = list(csv.DictReader(file))
    assert [row["class"] for row in records] == ["RBC", "Platelets", "WBC"]
    with Image.open(output / "annotated.png") as overlay:
        assert overlay.mode == "RGB"
        assert overlay.getpixel((100, 180)) == image.getpixel((100, 100))
    with pytest.raises(ValidationError):
        CBCRecord.model_validate(report.model_dump())
    with pytest.raises(ValidationError):
        ResearchScreeningResult.model_validate(report.model_dump())
    bad = report.model_dump()
    bad["counts"]["rbc_field_count"] += 1
    with pytest.raises(ValidationError):
        FieldReport.model_validate(bad)


@pytest.mark.parametrize("reason", ["blur", "underexposed", "overexposed"])
def test_quality_gate_withholds_counts_before_loading(reason, field):
    if reason == "blur":
        image = field.filter(ImageFilter.GaussianBlur(8))
    else:
        image = Image.new("RGB", field.size, "white" if reason == "overexposed" else "black")
    report, _ = counter.CellCounter().count(encode(image))
    assert report.status == "uncertain" and reason in report.reasons[0]
    assert report.counts is None and not report.detections and report.inference_ms is None


def test_empty_and_truncated_results_are_distinct(field, monkeypatch):
    service = counter.CellCounter(DetectorOptions(max_detections=1))
    monkeypatch.setattr(service, "_predict", lambda image: [])
    report, _ = service.count(encode(field))
    assert report.counts == counter.field_counts(())
    monkeypatch.setattr(service, "_predict", lambda image: [[1, 1, 5, 5, .9, 0], [8, 8, 10, 10, .8, 0]])
    report, _ = service.count(encode(field))
    assert report.status == "uncertain" and report.counts is None


def test_invalid_assets_and_checkpoint(field, tmp_path, monkeypatch):
    for data in (b"", b"invalid", encode(field, "GIF"), encode(field)[:40], encode(field, "JPEG")[:200]):
        with pytest.raises(ValueError):
            counter.decode(data)
    checkpoint = tmp_path / "bad.pt"
    checkpoint.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="Checkpoint"):
        counter.CellCounter(checkpoint=checkpoint).count(encode(field))
    monkeypatch.setattr(counter, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="megapixels"):
        counter.decode(encode(field))
    monkeypatch.setattr(counter, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="MiB"):
        counter.decode(encode(field))


def test_cli_bad_file_and_uncertain_image(tmp_path, monkeypatch, capsys):
    path = tmp_path / "demo.jpg"
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["count_field", str(path), "--output", str(output)])
    path.write_bytes(b"fake")
    with pytest.raises(SystemExit) as failure:
        count_field.main()
    assert failure.value.code == 2 and not output.exists()
    assert "Traceback" not in capsys.readouterr().err
    path.write_bytes(encode(Image.new("RGB", (200, 200), "white")))
    count_field.main()
    assert "Uncertain" in capsys.readouterr().out
    with (output / "report.csv").open() as file:
        assert next(csv.DictReader(file))["RBC"] == ""

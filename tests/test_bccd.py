import json
import random
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from hemotrace.bccd import prepare_dataset
from hemotrace.bccd_assets import duplicate_reason, fingerprint, read_voc, read_yolo, sha256
from hemotrace.bccd_audit import manifest_sha256, validate_dataset, write_json

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "bccd_synthetic.json").read_text())


def xml_for(name, width, height, boxes):
    objects = "".join(
        f"<object><name>{label}</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
        f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for label, x0, y0, x1, y1 in boxes
    )
    return (
        f"<annotation><filename>{name}</filename><size><width>{width}</width>"
        f"<height>{height}</height><depth>3</depth></size>{objects}</annotation>"
    ).encode("ascii")


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "VOC"
    images = source / "JPEGImages"
    annotations = source / "Annotations"
    images.mkdir(parents=True)
    annotations.mkdir()
    width, height = FIXTURE["width"], FIXTURE["height"]
    for image_id, seed in FIXTURE["image_seeds"].items():
        noise = random.Random(seed).randbytes(width * height * 3)
        image = Image.frombytes("RGB", (width, height), noise)
        name = f"{image_id}.jpg"
        image.save(images / name, quality=90)
        (annotations / f"{image_id}.xml").write_bytes(xml_for(name, width, height, FIXTURE["boxes"]))
    return source


def test_voc_round_trip_handles_edges_and_class_ids():
    width, height = FIXTURE["width"], FIXTURE["height"]
    xml = xml_for("fixture.jpg", width, height, FIXTURE["boxes"])
    yolo = read_yolo(read_voc(xml, "fixture.jpg", width, height, set()))
    assert [box[0] for box in yolo] == [0, 1, 2]
    assert yolo[0] == pytest.approx((0, 0.125, 0.125, 0.25, 0.25))
    assert yolo[-1] == pytest.approx((2, 61 / 64, 45 / 48, 6 / 64, 6 / 48))


@pytest.mark.parametrize("box", [
    ("WBC", -1, 0, 10, 10), ("RBC", 0, 0, 65, 10),
    ("RBC", 10, 0, 1, 10), ("Unknown", 0, 0, 10, 10),
    ("Platelets", 1, 1, 1, 10),
])
def test_voc_rejects_invalid_boxes(box):
    with pytest.raises(ValueError, match="Invalid annotation"):
        read_voc(xml_for("fixture.jpg", 64, 48, [box]), "fixture.jpg", 64, 48, set())


def test_voc_rejects_wrong_dimensions_and_unsafe_xml():
    with pytest.raises(ValueError, match="dimensions"):
        read_voc(xml_for("fixture.jpg", 63, 48, []), "fixture.jpg", 64, 48, set())
    with pytest.raises(ValueError, match="DTDForbidden"):
        read_voc(b"<!DOCTYPE annotation><annotation />", "fixture.jpg", 64, 48, set())


@pytest.mark.parametrize("line", ["3 .5 .5 .2 .2", "0 NaN .5 .2 .2", "0 .5 .5 0 .2", "1 .95 .5 .2 .2"])
def test_yolo_rejects_invalid_ids_and_bounds(line):
    with pytest.raises(ValueError, match="YOLO"):
        read_yolo(line)


def test_prepare_reports_orphan_and_corrupt_images(source, tmp_path):
    image = source / "JPEGImages" / "field_f.jpg"
    image.unlink()
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="missing images"):
        prepare_dataset(source, output, source_id="synthetic")
    image.write_bytes(b"broken JPEG")
    with pytest.raises(ValueError, match="Cannot decode"):
        prepare_dataset(source, output, source_id="synthetic")
    assert not output.exists()


def test_exact_reencoding_and_flipped_perceptual_checks(source, tmp_path):
    image = source / "JPEGImages" / "field_a.jpg"
    _, _, original = fingerprint(image)
    altered = tmp_path / "altered.jpg"
    altered.write_bytes(image.read_bytes() + b"extra metadata after JPEG EOI")
    assert duplicate_reason(original, fingerprint(altered)[2]) == "identical_pixels"
    with Image.open(image) as decoded:
        ImageOps.mirror(decoded).save(altered, quality=90)
    assert duplicate_reason(original, fingerprint(altered)[2]) == "near_duplicate"


def test_prepared_splits_are_reproducible_grouped_and_validated(source, tmp_path):
    from_a = source / "JPEGImages" / "field_a.jpg"
    name = "field_z_copy.jpg"
    (from_a.parent / name).write_bytes(from_a.read_bytes())
    (source / "Annotations" / "field_z_copy.xml").write_bytes(
        xml_for(name, FIXTURE["width"], FIXTURE["height"], FIXTURE["boxes"])
    )
    groups = tmp_path / "groups.csv"
    groups.write_text("image_id,group_id\n" + "".join(
        f"{image_id},shared\n" for image_id in FIXTURE["shared_specimen"]
    ))
    first, second = tmp_path / "first", tmp_path / "second"
    report = prepare_dataset(source, first, source_id="synthetic", groups_csv=groups)
    rerun = prepare_dataset(source, second, source_id="synthetic", groups_csv=groups)
    assert report == rerun
    assert report["dropped_duplicate_images"] == {"field_z_copy": "field_a"}
    assert report["duplicate_reasons"] == {"identical_bytes": 1}
    assert report["splits"] == validate_dataset(first)
    for manifest in (first / "manifests").glob("*.csv"):
        text = manifest.read_text()
        assert ("field_a," in text) == ("field_b," in text)
        assert manifest.read_bytes() == (second / "manifests" / manifest.name).read_bytes()
    assert {path.name for path in (first / "overlays").iterdir()} == {"train.png", "val.png", "test.png"}

    receipt = first / "receipt.json"
    val_manifest = first / "manifests" / "val.csv"
    train_row = (first / "manifests" / "train.csv").read_text().splitlines()[1]
    val_lines = val_manifest.read_text().splitlines()
    val_fields = val_lines[1].split(",")
    val_fields[1] = train_row.split(",")[1]
    val_lines[1] = ",".join(val_fields)
    val_manifest.write_bytes(("\n".join(val_lines) + "\n").encode())
    tampered = json.loads(receipt.read_text())
    tampered["manifest_sha256"]["val"] = manifest_sha256(val_manifest)
    write_json(receipt, tampered)
    with pytest.raises(ValueError, match="split group overlap"):
        validate_dataset(first)
    val_manifest.write_bytes((second / "manifests" / "val.csv").read_bytes())
    receipt.write_bytes((second / "receipt.json").read_bytes())

    label = next((first / "labels" / "val").glob("*.txt"))
    original = label.read_bytes()
    label.write_text("9 .5 .5 .1 .1")
    with pytest.raises(ValueError, match="class ID"):
        validate_dataset(first)
    label.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="invalid|class ID"):
        validate_dataset(first)
    label.unlink()
    with pytest.raises(ValueError, match="Missing, extra, or repeated"):
        validate_dataset(first)


def test_reviewed_exclusion_is_bound_to_the_exact_xml(source, tmp_path):
    image, width, height = "field_a", FIXTURE["width"], FIXTURE["height"]
    xml = xml_for(f"{image}.jpg", width, height, [*FIXTURE["boxes"], ("RBC", 4, 4, 4, 4)])
    path = source / "Annotations" / f"{image}.xml"
    path.write_bytes(xml)
    expected = tmp_path / "exclusions.csv"
    expected.write_text(
        "image_id,object_index,xml_sha256_lf,reason\n"
        f"{image},4,{sha256(xml)},Reviewed synthetic zero-area object\n"
    )
    report = prepare_dataset(source, tmp_path / "ok", source_id="synthetic", exclusions_csv=expected)
    assert report["reviewed_exclusions"] == 1
    path.write_bytes(xml + b"\n")
    with pytest.raises(ValueError, match="no longer matches source XML"):
        prepare_dataset(source, tmp_path / "bad", source_id="synthetic", exclusions_csv=expected)

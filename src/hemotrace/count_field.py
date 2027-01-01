"""Count cells in one local image and export a research report."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from hemotrace.counter import MAX_BYTES, CellCounter
from hemotrace.schemas import DetectorOptions, FieldReport

COLORS = {"RBC": "#ff638a", "WBC": "#53eaff", "Platelets": "#ffdd52"}


def summary(report):
    counts = report.counts
    if counts is None:
        return "Uncertain - " + ", ".join(report.reasons)
    return (f"RBC {counts.rbc_field_count}    WBC {counts.wbc_field_count}    "
            f"Platelets {counts.platelet_field_count}")


def overlay(image, report):
    canvas = Image.new("RGB", (max(480, image.width), image.height + 80), "#122132")
    canvas.paste(image, (0, 80))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    draw.text((12, 7), report.label, fill="white", font=font)
    draw.text((12, 30), summary(report), fill="white", font=font)
    draw.text((12, 55), "Research only   /   Review boxes for extra RBC detections", fill="#c3d6ed")
    badges = []
    for index, box in enumerate(report.detections, 1):
        x0, y0, x1, y1 = box.xyxy
        color = COLORS[box.label]
        draw.rectangle((x0, y0 + 80, min(x1, image.width - 1), min(y1, image.height - 1) + 80),
                       outline=color, width=2)
        text = f"{index} {box.label} {box.confidence:.2f}"
        width = draw.textlength(text) + 5
        left = min(x0, canvas.width - width - 1)
        for y in (y0, y1 - 16, y0 + 16, y0 + 32):
            top = max(80, min(y + 80, canvas.height - 16))
            if all(left + width < a or left > b or abs(top - c) >= 16 for a, b, c in badges):
                break
        badges.append((left, left + width, top))
    for index, (box, (left, right, top)) in enumerate(zip(report.detections, badges), 1):
        draw.rectangle((left, top, right, top + 15), fill="#122132")
        draw.text((left + 2, top + 1), f"{index} {box.label} {box.confidence:.2f}", fill=COLORS[box.label])
    return canvas


def export(output: Path, report: FieldReport, image: Image.Image):
    if output.exists():
        raise ValueError("Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        folder = Path(work) / "report"
        folder.mkdir()
        (folder / "report.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        with (folder / "report.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["label", "status", "reason", "source", "image_sha256", "width", "height",
                             "model_version", "RBC", "WBC", "Platelets", "id", "class", "confidence",
                             "x0", "y0", "x1", "y1"])
            counts = report.counts
            totals = [counts.rbc_field_count, counts.wbc_field_count,
                      counts.platelet_field_count] if counts else [""] * 3
            common = [report.label, report.status, ", ".join(report.reasons), report.source,
                      report.image_sha256, report.width, report.height, report.model_version, *totals]
            if not report.detections:
                writer.writerow([*common, *([""] * 7)])
            for index, box in enumerate(report.detections, 1):
                writer.writerow([*common, index, box.label, box.confidence, *box.xyxy])
        overlay(image, report).save(folder / "annotated.png")
        folder.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    defaults = DetectorOptions()
    parser.add_argument("--confidence", type=float, default=defaults.confidence)
    parser.add_argument("--iou", type=float, default=defaults.iou)
    parser.add_argument("--max-detections", type=int, default=defaults.max_detections)
    args = parser.parse_args()
    try:
        options = DetectorOptions(confidence=args.confidence, iou=args.iou,
                                  max_detections=args.max_detections)
        with args.image.open("rb") as file:
            data = file.read(MAX_BYTES + 1)
        report, image = CellCounter(options).count(data)
        export(args.output, report, image)
        print(report.label, summary(report))
        print("Research only. Review boxes for extra RBC detections.")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

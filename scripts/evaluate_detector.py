"""Evaluate the validation winner once, keeping field-level examples local."""
import json
import time

from train_detector import DATA, RUNS, configure, digest, verify_split

NAMES = ["RBC", "WBC", "Platelets"]
CONF = 0.25
NMS = 0.7


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def score_field(truth, predictions):
    """Rows are true classes, columns are predictions. Index 3 means background."""
    matrix = [[0] * 4 for _ in range(4)]
    pairs = [(iou(target[1:], prediction[1:]), i, j)
             for i, target in enumerate(truth) for j, prediction in enumerate(predictions)]
    matched_truth, matched_predictions = set(), set()
    for overlap, i, j in sorted(pairs, reverse=True):
        if overlap < 0.5:
            break
        if i not in matched_truth and j not in matched_predictions:
            matrix[truth[i][0]][predictions[j][0]] += 1
            matched_truth.add(i)
            matched_predictions.add(j)
    for i, box in enumerate(truth):
        if i not in matched_truth:
            matrix[box[0]][3] += 1
    for j, box in enumerate(predictions):
        if j not in matched_predictions:
            matrix[3][box[0]] += 1
    errors = [abs(sum(matrix[i]) - sum(row[i] for row in matrix)) for i in range(3)]
    return matrix, errors


def targets(path, width, height):
    boxes = []
    for line in path.read_text().splitlines():
        label, cx, cy, w, h = line.split()
        x, y, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        boxes.append((int(label), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def save_example(result, truth, destination):
    from PIL import Image, ImageDraw

    original = Image.fromarray(result.orig_img[:, :, ::-1])
    width, height = original.size
    canvas = Image.new("RGB", (2 * width, height + 30), "#172431")
    canvas.paste(original, (0, 30))
    canvas.paste(Image.fromarray(result.plot()[:, :, ::-1]), (width, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "Annotations   RBC pink   WBC cyan   Platelets yellow", fill="white")
    draw.text((width + 8, 7), f"Predictions   confidence >= {CONF}", fill="white")
    for label, x0, y0, x1, y1 in truth:
        draw.rectangle((x0, y0 + 30, x1, y1 + 30), outline=["#ff377d", "#10efff", "#ffec00"][label], width=2)
    canvas.save(destination)


def evaluate():
    folder = RUNS / "baseline"
    record = json.loads((folder / "record.json").read_text())
    weights = folder / "weights" / "best.pt"
    if digest(weights) != record["checkpoints"]["best.pt"]:
        raise ValueError("Selected checkpoint has changed")
    output = RUNS / "test"
    if (output / "metrics.json").exists():
        raise FileExistsError("Test report already present")
    configure()
    from ultralytics import YOLO

    rows = verify_split("test")
    output.mkdir(exist_ok=True)
    model = YOLO(str(weights))
    if list(model.names.values()) != NAMES:
        raise ValueError("Unexpected class mapping")
    start = time.perf_counter()
    metrics = model.val(data=str(RUNS / "bccd.yaml"), split="test", device=0, imgsz=640,
                        batch=2, workers=0, conf=0.001, iou=NMS, half=False, plots=False,
                        project=str(output), name="validation", exist_ok=True)
    ap = metrics.box
    if list(ap.ap_class_index) != [0, 1, 2]:
        raise ValueError("Expected all three classes")
    totals = [[0] * 4 for _ in range(4)]
    errors = [0] * 3
    examples = {}
    details = {}
    for row in rows:
        result = model.predict(str(DATA / row["image"]), conf=CONF, iou=NMS, imgsz=640,
                               device=0, half=False, verbose=False)[0]
        truth = targets(DATA / row["label"], *reversed(result.orig_shape))
        predictions = [(int(cls), *box) for cls, box in zip(result.boxes.cls.tolist(),
                                                             result.boxes.xyxy.tolist(), strict=True)]
        matrix, absolute = score_field(truth, predictions)
        details[row["image_id"]] = dict(absolute_errors=absolute, confusion=matrix)
        for i in range(4):
            for j in range(4):
                totals[i][j] += matrix[i][j]
        for i, name in enumerate(NAMES):
            errors[i] += absolute[i]
            if name not in examples or absolute[i] > examples[name]["absolute_error"]:
                examples[name] = dict(image=row["image_id"], absolute_error=absolute[i])
                save_example(result, truth, output / f"{name}.png")
    classes = {}
    for i, name in enumerate(NAMES):
        tp = totals[i][i]
        classes[name] = dict(precision=tp / max(1, sum(row[i] for row in totals)),
                             recall=tp / max(1, sum(totals[i])), AP50=float(ap.ap50[i]),
                             AP50_95=float(ap.ap[i]), count_MAE=errors[i] / len(rows))
    report = dict(checkpoint_sha256=digest(weights), images=len(rows), seconds=round(time.perf_counter() - start, 2),
                  confidence=CONF, nms_iou=NMS, match_iou=0.5, mAP50=float(ap.map50),
                  mAP50_95=float(ap.map), classes=classes, confusion=totals,
                  axes=NAMES + ["background"], examples=examples)
    (output / "fields.json").write_text(json.dumps(details, indent=2))
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    evaluate()

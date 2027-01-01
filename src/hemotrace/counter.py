"""Local image-field detection. No clinical pipeline dependencies."""
import hashlib
import os
import warnings
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageStat

from hemotrace.config import CELL_DETECTOR_ARTIFACT
from hemotrace.schemas import CellDetection, DetectorOptions, FieldReport, field_counts

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000
CLASSES = ("RBC", "WBC", "Platelets")
VERSION = "bccd-yolov8n-v1"
CHECKPOINT = "ecf0b29e9f09b0d53ad7d4952fefe5953b3926b5e0356e625775e1ce3a5bfe91"


def decode(data: bytes) -> Image.Image:
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Expected a nonempty image up to 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
                if image.width * image.height > MAX_PIXELS or max(image.size) > 8192:
                    raise ValueError("Image exceeds 12 megapixels or 8192 pixels per side.")
                if getattr(image, "is_animated", False):
                    raise ValueError("Animated images are unsupported.")
                image.verify()
            with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
                image.load()
                oriented = ImageOps.exif_transpose(image)
                if oriented.has_transparency_data:
                    rgba = oriented.convert("RGBA")
                    if rgba.getchannel("A").getextrema()[0] < 255:
                        raise ValueError("Use an opaque image.")
                rgb = oriented.convert("RGB")
                rgb.info.clear()
                return rgb
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Invalid or unsupported image. Use a complete JPEG or PNG.") from exc


def quality_issues(image):
    gray = image.convert("L")
    if min(gray.size) < 96:
        return ("insufficient resolution",)
    histogram = gray.histogram()
    pixels = gray.width * gray.height
    if sum(histogram[:17]) > 0.90 * pixels:
        return ("underexposed",)
    if sum(histogram[239:]) > 0.90 * pixels:
        return ("overexposed",)
    gray.thumbnail((640, 640))
    detail = ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1)))
    if ImageStat.Stat(detail).rms[0] < 0.35 or ImageStat.Stat(gray).stddev[0] < 5:
        return ("blur or insufficient detail",)
    return ()


def overlap(first, second):
    x0, y0, x1, y1 = first
    a, b, c, d = second
    intersection = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
    return intersection / ((x1 - x0) * (y1 - y0) + (c - a) * (d - b) - intersection)


def filter_boxes(rows, size, options):
    """Check output coordinates after scaling and suppress same-class duplicates."""
    width, height = size
    kept = []
    for x0, y0, x1, y1, score, index in sorted(rows, key=lambda row: row[4], reverse=True):
        if index not in range(len(CLASSES)) or not 0 <= score <= 1:
            raise ValueError("Invalid detector class or confidence.")
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            continue
        if score < options.confidence:
            continue
        label = CLASSES[int(index)]
        coords = (x0, y0, x1, y1)
        if any(box.label == label and overlap(coords, box.xyxy) > options.iou for box in kept):
            continue
        kept.append(CellDetection(label=label, confidence=score, xyxy=coords))
    return tuple(kept)


class CellCounter:
    def __init__(self, options=DetectorOptions(), checkpoint: Path = CELL_DETECTOR_ARTIFACT):
        self.options = options
        self.checkpoint = checkpoint
        self._model = None
        self._lock = Lock()

    def _load(self):
        if hashlib.sha256(self.checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
            raise ValueError(f"Checkpoint does not match {VERSION}.")
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                          YOLO_CONFIG_DIR=str(CELL_DETECTOR_ARTIFACT.parents[2] / "runs/detector/settings"))
        from ultralytics import YOLO, settings

        settings.update({"sync": False, "hub": False})
        model = YOLO(str(self.checkpoint))
        if model.task != "detect" or model.names != dict(enumerate(CLASSES)):
            raise ValueError("Unexpected detector task or class mapping.")
        return model

    def _predict(self, image):
        if self._model is None:
            self._model = self._load()
        result = self._model.predict(image, imgsz=640, conf=self.options.confidence,
                                     iou=self.options.iou, max_det=self.options.max_detections + 1,
                                     half=False, verbose=False, save=False)[0]
        return result.boxes.data.tolist()

    def count(self, data: bytes) -> tuple[FieldReport, Image.Image]:
        image = decode(data)
        reasons = quality_issues(image)
        elapsed = None
        boxes = ()
        if not reasons:
            with self._lock:
                start = perf_counter()
                rows = self._predict(image)
                elapsed = round((perf_counter() - start) * 1000, 2)
            boxes = filter_boxes(rows, image.size, self.options)
            if len(boxes) > self.options.max_detections:
                reasons = ("detection limit exceeded",)
                boxes = ()
            elif rows and not boxes:
                reasons = ("no valid boxes after filtering",)
        report = FieldReport(
            image_sha256=hashlib.sha256(data).hexdigest(), width=image.width, height=image.height,
            model_version=VERSION, checkpoint_sha256=CHECKPOINT, options=self.options,
            status="uncertain" if reasons else "counted", reasons=reasons, detections=boxes,
            counts=None if reasons else field_counts(boxes), inference_ms=elapsed,
        )
        return report, image

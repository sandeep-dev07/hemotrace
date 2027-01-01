"""Parsing, fingerprints, and YOLO label validation for BCCD assets."""

import hashlib
import warnings
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from pathlib import Path
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image

CLASSES = ("RBC", "WBC", "Platelets")
CLASS_IDS = {name: index for index, name in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
DHASH_MAX_DISTANCE = 5
AHASH_MAX_DISTANCE = 8
EDGE_TOLERANCE = 1e-9


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_xml_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def index_assets(directory: Path, extensions: set[str]) -> dict[str, Path]:
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            key = path.stem.casefold()
            if key in files:
                raise ValueError(f"Repeated asset stem in {directory}: {path.stem}")
            files[key] = path
    return files


@dataclass(frozen=True)
class ImageFingerprint:
    file_hash: str
    pixel_hash: str
    perceptual: tuple[tuple[int, int], ...]


def perceptual_signature(gray: Image.Image) -> tuple[int, int]:
    pixels = list(gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    horizontal = sum(
        (pixels[index] > pixels[index + 1]) << bit
        for bit, index in enumerate(i for i in range(72) if i % 9 != 8)
    )
    pixels = list(gray.resize((8, 8), Image.Resampling.LANCZOS).tobytes())
    total = sum(pixels)
    average = sum((value * 64 > total) << index for index, value in enumerate(pixels))
    return horizontal, average


def fingerprint(path: Path) -> tuple[int, int, ImageFingerprint]:
    data = path.read_bytes()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format != "JPEG":
                    raise ValueError(f"Expected a JPEG image: {path.name}")
                image.verify()
            with Image.open(BytesIO(data)) as image:
                orientation = image.getexif().get(274, 1)
                if orientation != 1 or image.mode != "RGB":
                    raise ValueError(f"Expected upright RGB JPEG pixels: {path.name}")
                width, height = image.size
                pixels = f"{width}x{height}:".encode("ascii") + image.tobytes()
                gray = image.convert("L")
                variants = [perceptual_signature(gray)]
                variants.extend(perceptual_signature(gray.transpose(op)) for op in Image.Transpose)
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError(f"Cannot decode image {path.name}: {error}") from error
    return width, height, ImageFingerprint(sha256(data), sha256(pixels), tuple(variants))


def duplicate_reason(left: ImageFingerprint, right: ImageFingerprint) -> str | None:
    if left.file_hash == right.file_hash:
        return "identical_bytes"
    if left.pixel_hash == right.pixel_hash:
        return "identical_pixels"
    for original, candidate in ((left, right), (right, left)):
        dhash, ahash = original.perceptual[0]
        if any(
            (dhash ^ other_dhash).bit_count() <= DHASH_MAX_DISTANCE
            and (ahash ^ other_ahash).bit_count() <= AHASH_MAX_DISTANCE
            for other_dhash, other_ahash in candidate.perceptual
        ):
            return "near_duplicate"
    return None


def read_voc(
    xml: bytes,
    image_name: str,
    width: int,
    height: int,
    excluded_indices: set[int],
) -> str:
    """Return YOLO text, omitting only explicitly reviewed zero-area boxes."""
    try:
        root = ElementTree.fromstring(xml, forbid_dtd=True)
        if root.tag != "annotation" or root.findtext("filename") != image_name:
            raise ValueError("Annotation filename does not match the image.")
        declared_shape = tuple(int(root.findtext(f"size/{key}", "")) for key in ("width", "height", "depth"))
        if declared_shape != (width, height, 3):
            raise ValueError(f"XML dimensions {declared_shape} differ from image {(width, height, 3)}.")
        lines = []
        for index, obj in enumerate(root.findall("object"), 1):
            label = obj.findtext("name")
            if label not in CLASS_IDS:
                raise ValueError(f"Object {index} has unknown class {label!r}.")
            x0, y0, x1, y1 = (
                int(obj.findtext(f"bndbox/{key}", "")) for key in ("xmin", "ymin", "xmax", "ymax")
            )
            if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
                raise ValueError(f"Object {index} has reversed or out-of-bounds coordinates.")
            if index in excluded_indices:
                if x0 != x1 and y0 != y1:
                    raise ValueError(f"Reviewed exclusion {index} is not a zero-area box.")
                continue
            if x0 == x1 or y0 == y1:
                raise ValueError(f"Object {index} has zero area.")
            xywh = ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height), (x1 - x0) / width, (y1 - y0) / height)
            lines.append(f"{CLASS_IDS[label]} " + " ".join(f"{value:.10f}" for value in xywh))
        if excluded_indices - set(range(1, len(root.findall("object")) + 1)):
            raise ValueError("Reviewed exclusion refers to a missing object.")
        result = "\n".join(lines) + ("\n" if lines else "")
        read_yolo(result)
        return result
    except (ParseError, DefusedXmlException, ValueError) as error:
        raise ValueError(f"Invalid annotation for {image_name}: {error}") from error


def read_yolo(text: str) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {"0", "1", "2"}:
            raise ValueError(f"YOLO line {line_number} must contain a class ID 0–2 and four coordinates.")
        x, y, w, h = map(float, fields[1:])
        if not (
            all(isfinite(value) and 0 <= value <= 1 for value in (x, y, w, h))
            and w > 0
            and h > 0
            and x - w / 2 >= -EDGE_TOLERANCE
            and y - h / 2 >= -EDGE_TOLERANCE
            and x + w / 2 <= 1 + EDGE_TOLERANCE
            and y + h / 2 <= 1 + EDGE_TOLERANCE
        ):
            raise ValueError(f"YOLO line {line_number} has an invalid normalized box.")
        boxes.append((int(fields[0]), x, y, w, h))
    return boxes


def counts_for(boxes: list[tuple[int, float, float, float, float]]) -> dict[str, int]:
    counts = Counter(box[0] for box in boxes)
    return {name: counts[index] for index, name in enumerate(CLASSES)}

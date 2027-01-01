"""Local settings and reserved model paths."""

import os
from pathlib import Path

from pydantic import TypeAdapter

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
CELL_DETECTOR_ARTIFACT = ARTIFACTS_DIR / "cell_detector" / "best.pt"
EXPERIMENTAL_SCREENER_ARTIFACT = ARTIFACTS_DIR / "anaemia_screener" / "model.joblib"


def experimental_screening_enabled() -> bool:
    return TypeAdapter(bool).validate_python(
        os.getenv("HEMOTRACE_EXPERIMENTAL_SCREENING_ENABLED", "false")
    )

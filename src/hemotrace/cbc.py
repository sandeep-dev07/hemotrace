"""Explicit, unit-bearing CBC inputs for statistical research."""
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, model_validator

from hemotrace.schemas import CBCRecord, ResearchContract

PUBLIC = "nhanes_2017_18"
MASS = {"g/dL": 1, "g/L": 0.1}
THOUSANDS = {"1000 cells/uL": 1, "10^9/L": 1, "cells/uL": 0.001}
# Each analyte maps to a normalized CBCRecord field and accepted input factors.
ANALYTES = {
    "haemoglobin": ("haemoglobin_g_dl", MASS),
    "mcv": ("mcv_fl", {"fL": 1}),
    "mch": ("mch_pg", {"pg": 1}),
    "mchc": ("mchc_g_dl", MASS),
    "rbc": ("rbc_million_per_ul", {"million cells/uL": 1, "10^12/L": 1, "cells/uL": 0.000001}),
    "wbc": ("wbc_thousand_per_ul", THOUSANDS),
    "platelets": ("platelets_thousand_per_ul", THOUSANDS),
}


class Measurement(ResearchContract):
    value: float | None = Field(ge=0)
    unit: str
    range_kind: Literal["assay_limits", "reference", "unavailable"] = "unavailable"
    low: float | None = Field(default=None, ge=0)
    high: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.range_kind == "unavailable":
            if self.low is not None or self.high is not None:
                raise ValueError("Specify the kind of range supplied.")
        elif self.low is None or self.high is None or self.low >= self.high:
            raise ValueError("A range requires increasing lower and upper bounds.")
        return self

    def normalize(self, name: str) -> float | None:
        unit = self.unit.strip().replace("µ", "u").replace("μ", "u")
        if unit.startswith("×10^"):
            unit = unit[1:]
        factor = ANALYTES[name][1].get(unit)
        if factor is None:
            raise ValueError(f"Unsupported unit for {name}: {self.unit!r}")
        if self.value is None:
            return None
        if self.value == 0 and name in ("haemoglobin", "mcv", "mch", "mchc"):
            raise ValueError(f"{name} must be positive.")
        return float(Decimal(str(self.value)) * Decimal(str(factor)))


class CBCInput(ResearchContract):
    source: Literal["nhanes_2017_18", "synthetic"]
    age_years: int | None = Field(default=None, ge=0, le=120)
    gender: Literal["male", "female"] | None = None
    pregnancy: Literal["yes", "no", "unknown", "unavailable"] = "unavailable"
    haemoglobin: Measurement | None = None
    mcv: Measurement | None = None
    mch: Measurement | None = None
    mchc: Measurement | None = None
    rbc: Measurement | None = None
    wbc: Measurement | None = None
    platelets: Measurement | None = None

    @model_validator(mode="after")
    def check_measurements(self) -> Self:
        for name in ANALYTES:
            measurement = getattr(self, name)
            if measurement is not None:
                measurement.normalize(name)
        return self

    def audit(self) -> dict:
        values = {}
        missing = []
        reasons = []
        for name, (field, _) in ANALYTES.items():
            measurement = getattr(self, name)
            value = measurement.normalize(name) if measurement else None
            values[field] = value
            if value is None:
                missing.append(name)
            elif measurement.range_kind == "assay_limits" and not (
                measurement.low <= measurement.value <= measurement.high
            ):
                reasons.append(f"outside_assay_limits:{name}")
        if "haemoglobin" in missing:
            reasons.append("missing_haemoglobin")
        record = None
        if not reasons:
            record = CBCRecord(source=self.source, **values).model_dump()
        if self.age_years is None or self.gender is None:
            reasons.append("missing_age_or_gender")
        if self.gender == "female" and self.pregnancy in ("unknown", "unavailable"):
            reasons.append("pregnancy_context_unresolved")
        if self.pregnancy == "yes":
            reasons.append("trimester_unavailable")
        return dict(original=self.model_dump(), normalized=values, missing=missing,
                    abstain_reasons=reasons, abstain=bool(reasons), record=record)

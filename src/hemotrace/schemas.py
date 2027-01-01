"""Data contracts for future research components."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

FieldCount = Annotated[int, Field(ge=0)]
PositiveMeasurement = Annotated[float, Field(gt=0)]
Concentration = Annotated[float, Field(ge=0)]
BloodGroup = Literal["O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"]
Explanation = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ResearchContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class FieldDetectionResult(ResearchContract):
    """Object counts from one microscope image field."""

    kind: Literal["image_field_counts"] = "image_field_counts"
    rbc_field_count: FieldCount
    wbc_field_count: FieldCount
    platelet_field_count: FieldCount


class CBCRecord(ResearchContract):
    """Lab-unit measurements with explicit research data provenance."""

    kind: Literal["cbc_measurements"] = "cbc_measurements"
    source: Literal["synthetic", "lab_report"]
    haemoglobin_g_dl: PositiveMeasurement
    mcv_fl: PositiveMeasurement | None = None
    mch_pg: PositiveMeasurement | None = None
    rbc_million_per_ul: Concentration | None = None
    wbc_thousand_per_ul: Concentration | None = None
    platelets_thousand_per_ul: Concentration | None = None


class ResearchScreeningResult(ResearchContract):
    """Research output that records which input class was used."""

    research_only: Literal[True] = True
    input_kind: Literal["cbc_measurements", "image_field_counts"]
    status: Literal["disabled", "insufficient_data", "evaluated"]
    outcome: Literal["flagged", "not_flagged"] | None = None
    research_label: Explanation | None = None
    explanation: Explanation | None = None

    @model_validator(mode="after")
    def check_result_state(self) -> Self:
        if self.status == "evaluated":
            if self.input_kind != "cbc_measurements":
                raise ValueError("Evaluated results require CBC measurements.")
            if self.outcome is None or self.explanation is None:
                raise ValueError("Evaluated results require an outcome and an explanation.")
        elif self.outcome is not None or self.research_label is not None:
            raise ValueError("Outcomes and labels require an evaluated result.")

        if self.research_label is not None and self.outcome != "flagged":
            raise ValueError("A research label requires a flagged outcome.")
        return self


class DonorDemo(ResearchContract):
    """A synthetic donor entry with no contact details."""

    source: Literal["synthetic"] = "synthetic"
    demo_id: Annotated[str, StringConstraints(pattern=r"^demo-[a-z0-9]+(?:-[a-z0-9]+)*$")]
    blood_group: BloodGroup
    demo_area: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]

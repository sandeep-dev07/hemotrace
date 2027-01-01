import pytest
from pydantic import ValidationError

from hemotrace.schemas import CBCRecord, DonorDemo, FieldDetectionResult, ResearchScreeningResult

FIELD_COUNTS = {"rbc_field_count": 42, "wbc_field_count": 0, "platelet_field_count": 7}
CBC = {"source": "synthetic", "haemoglobin_g_dl": 11.0, "mcv_fl": 72.0}


def test_field_counts_and_cbc_records_round_trip_separately():
    field_counts = FieldDetectionResult(**FIELD_COUNTS)
    record = CBCRecord(**CBC)
    assert FieldDetectionResult.model_validate_json(field_counts.model_dump_json()) == field_counts
    assert CBCRecord.model_validate_json(record.model_dump_json()) == record
    assert record.rbc_million_per_ul is None


def test_cbc_and_field_counts_cannot_replace_or_augment_one_another():
    field_counts = FieldDetectionResult(**FIELD_COUNTS)
    record = CBCRecord(**CBC)
    with pytest.raises(ValidationError):
        CBCRecord.model_validate(field_counts)
    with pytest.raises(ValidationError):
        CBCRecord.model_validate({**CBC, **FIELD_COUNTS})
    with pytest.raises(ValidationError):
        CBCRecord.model_validate({**CBC, "kind": field_counts.kind})
    with pytest.raises(ValidationError):
        CBCRecord.model_validate({**CBC, "source": field_counts.kind})
    with pytest.raises(ValidationError):
        FieldDetectionResult.model_validate({**FIELD_COUNTS, **record.model_dump()})


@pytest.mark.parametrize("invalid_count", [-1, 1.5, 1.0, True, "2"])
def test_invalid_field_counts_are_rejected(invalid_count):
    with pytest.raises(ValidationError):
        FieldDetectionResult(**{**FIELD_COUNTS, "rbc_field_count": invalid_count})


@pytest.mark.parametrize("invalid_value", [None, -1.0, 0.0, True, "11.0", float("inf"), float("nan")])
def test_invalid_haemoglobin_is_rejected(invalid_value):
    with pytest.raises(ValidationError):
        CBCRecord(**{**CBC, "haemoglobin_g_dl": invalid_value})


def test_cbc_requires_haemoglobin_and_rejects_invalid_concentrations():
    with pytest.raises(ValidationError):
        CBCRecord(source="lab_report", mcv_fl=80.0)
    with pytest.raises(ValidationError):
        CBCRecord(**CBC, wbc_thousand_per_ul=-0.1)


def test_image_only_result_can_record_insufficient_data():
    result = ResearchScreeningResult(
        input_kind="image_field_counts",
        status="insufficient_data",
        explanation="Haemoglobin measurement is missing.",
    )
    assert result.research_only is True
    assert result.outcome is None


def test_research_result_requires_cbc_for_an_outcome():
    evaluated = {"status": "evaluated", "outcome": "flagged", "explanation": "Demo explanation."}
    result = ResearchScreeningResult(input_kind="cbc_measurements", **evaluated)
    assert result.outcome == "flagged"
    with pytest.raises(ValidationError):
        ResearchScreeningResult(input_kind="image_field_counts", **evaluated)
    with pytest.raises(ValidationError):
        ResearchScreeningResult(input_kind="cbc_measurements", status="disabled", outcome="flagged")
    with pytest.raises(ValidationError):
        ResearchScreeningResult(input_kind="cbc_measurements", status="evaluated", outcome="flagged")


def test_donor_demo_rejects_invalid_group_and_contact_fields():
    donor = {"demo_id": "demo-01", "blood_group": "O+", "demo_area": "Demo District"}
    assert DonorDemo(**donor).source == "synthetic"
    with pytest.raises(ValidationError):
        DonorDemo(**{**donor, "blood_group": "A"})
    with pytest.raises(ValidationError):
        DonorDemo(**donor, phone="555-0100")
    with pytest.raises(ValidationError):
        DonorDemo(**donor, source="real")

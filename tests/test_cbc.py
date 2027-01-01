import json
from itertools import combinations

import pytest
from pydantic import ValidationError

from hemotrace import cbc_audit
from hemotrace.cbc import CBCInput, Measurement, PUBLIC
from hemotrace.schemas import FieldDetectionResult


@pytest.mark.parametrize("name,value,unit,expected", [
    ("haemoglobin", 123, "g/L", 12.3),
    ("mchc", 330, "g/L", 33),
    ("mcv", 88, "fL", 88),
    ("mch", 28, "pg", 28),
    ("rbc", 4250000, "cells/µL", 4.25),
    ("rbc", 4.25, "×10^12/L", 4.25),
    ("wbc", 5600, "cells/μL", 5.6),
    ("platelets", 240, "10^9/L", 240),
])
def test_units(name, value, unit, expected):
    assert Measurement(value=value, unit=unit).normalize(name) == expected


@pytest.mark.parametrize("name,value,unit", [
    ("haemoglobin", 12, "unknown"), ("rbc", 25, "cells/field"),
    ("platelets", 1, "10^12/L"), ("mch", 1, "fL"),
    ("mcv", 0, "fL"), ("mchc", -1, "g/dL"), ("wbc", None, ""),
    ("haemoglobin", float("nan"), "g/dL"), ("rbc", float("inf"), "cells/uL"),
    ("haemoglobin", "12", "g/dL"), ("mcv", True, "fL"),
])
def test_invalid_measurements(name, value, unit):
    with pytest.raises(ValidationError):
        CBCInput.model_validate({"source": "synthetic", name: {"value": value, "unit": unit}})


def test_rejects_image_and_unverified_outcomes():
    field = FieldDetectionResult(rbc_field_count=16, wbc_field_count=1, platelet_field_count=2)
    for extra in (field.model_dump(), {"subtype": "example"}, {"diagnosis": True}, {"patient_name": "fake"}):
        with pytest.raises(ValidationError):
            CBCInput.model_validate({**cbc_audit.practice()[0].model_dump(), **extra})


def test_distinguish_assay_limits_from_reference_and_missing_context():
    base = cbc_audit.practice()[0].model_dump()
    base["mcv"] = dict(value=42, unit="fL", range_kind="assay_limits", low=50, high=150)
    result = CBCInput.model_validate(base).audit()
    assert result["record"] is None and result["abstain_reasons"] == ["outside_assay_limits:mcv"]
    assert result["normalized"]["mcv_fl"] == 42
    base["mcv"]["range_kind"] = "reference"
    base["pregnancy"] = "unknown"
    result = CBCInput.model_validate(base).audit()
    assert result["abstain"] and result["abstain_reasons"] == ["pregnancy_context_unresolved"]
    assert result["record"]["haemoglobin_g_dl"] == 12.5
    assert result["original"]["haemoglobin"]["unit"] == "g/L"
    base["mcv"]["low"] = 160
    with pytest.raises(ValidationError):
        CBCInput.model_validate(base)
    assert "haemoglobin" in cbc_audit.practice()[1].audit()["missing"]


def test_partition_groups_deduplicates_and_rejects_practice_rows():
    # Stub source rows for isolated grouping tests only.
    first = CBCInput(source=PUBLIC, age_years=30)
    second = CBCInput(source=PUBLIC, age_years=31)
    rows = [(i, first) for i in range(1, 21)] + [(1, first), (1, second)]
    groups, splits, dropped = cbc_audit.partition(rows)
    assert dropped == 1 and len(groups[1]) == 2
    assert splits == cbc_audit.partition(reversed(rows))[1]
    assert set.union(*map(set, splits.values())) == set(groups)
    for a, b in combinations(splits.values(), 2):
        assert set(a).isdisjoint(b)
    with pytest.raises(ValueError, match="public"):
        cbc_audit.partition([*rows, (99, cbc_audit.practice()[0])])
    with pytest.raises(ValueError, match="Grouping unavailable"):
        cbc_audit.partition([*rows, (None, first)])


def test_separate_outputs_and_reproducible_hashes(tmp_path, monkeypatch):
    rows = [(i, CBCInput(source=PUBLIC, age_years=i)) for i in range(1, 11)]
    monkeypatch.setattr(cbc_audit, "read_public", lambda source: rows)
    root = tmp_path / "first"
    audit = cbc_audit.prepare(tmp_path, root)
    rows.reverse()
    assert cbc_audit.prepare(tmp_path, tmp_path / "second") == audit
    for path in root.glob("*/*.jsonl"):
        expected = PUBLIC if path.parent.name == "public" else "synthetic"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row["original"]["source"] == expected
            assert "SEQN" not in line


def test_reject_modified_source(tmp_path):
    pytest.importorskip("pandas")
    (tmp_path / "CBC_J.xpt").write_bytes(b"unverified")
    with pytest.raises(ValueError, match="checksum"):
        cbc_audit.prepare(tmp_path, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()

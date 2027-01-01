import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from hemotrace import anaemia_experiment as experiment
from hemotrace.cbc import CBCInput, PUBLIC
from hemotrace.schemas import CBCRecord, FieldDetectionResult


def panel(**changes):
    values = dict(source=PUBLIC, age_years=31, gender="female", pregnancy="no",
                  haemoglobin=dict(value=125, unit="g/L"), mcv=dict(value=85, unit="fL"),
                  rbc=dict(value=4.6, unit="10^12/L"), wbc=dict(value=6, unit="10^9/L"),
                  platelets=dict(value=200, unit="10^9/L"))
    return CBCInput.model_validate({**values, **changes})


@pytest.mark.parametrize("missing", ["age_years", "gender", "haemoglobin", "rbc", "mcv", "wbc", "platelets"])
def test_required_inputs_abstain(missing):
    assert experiment.input_status(panel(**{missing: None})) == "insufficient_data"


def test_scope_blocks_nonstudy_inputs():
    assert experiment.input_status(panel()) == "eligible"
    assert experiment.input_status(panel(pregnancy="unknown")) == "insufficient_data"
    for invalid in [
        panel(age_years=19), panel(age_years=45), panel(pregnancy="yes"),
        panel(source="synthetic"), panel(haemoglobin={"value": 290, "unit": "g/L"}),
        CBCRecord(source="lab_report", haemoglobin_g_dl=12),
        FieldDetectionResult(rbc_field_count=1, wbc_field_count=0, platelet_field_count=0),
    ]:
        assert experiment.input_status(invalid) == "out_of_scope"


def test_cutoffs_and_feature_exclusions(tmp_path, monkeypatch):
    import json

    rows = [panel(haemoglobin={"value": value, "unit": "g/L"}).audit() for value in [119, 120]]
    rows.append(panel(haemoglobin=None).audit())
    path = tmp_path / "data/cbc/public/train.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    receipt = {"splits": {"train": {"groups": 3, "rows": 3, "missing": {"haemoglobin": 1},
                                    "sha256": experiment.digest(path.read_bytes())}}}
    features, targets, summary = experiment.load_split("train", receipt)
    assert targets.tolist() == [1, 0]
    assert summary["status"]["insufficient_data"] == 1
    assert set(features.columns).isdisjoint({"haemoglobin_g_dl", "mch_pg", "mchc_g_dl"})
    path.write_text("changed")
    with pytest.raises(ValueError, match="Unverified"):
        experiment.load_split("train", receipt)


def test_scoring_and_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.7, 0.6, 0.9])
    stats = experiment.scores(y, p, 0.5)
    assert stats["confusion"] == [[1, 1], [0, 2]]
    assert stats["sensitivity"] == 1 and stats["specificity"] == 0.5
    assert stats["precision"] == pytest.approx(2 / 3)
    assert stats["f1"] == 0.8
    assert experiment.select_threshold(y, p) == 0.5
    assert experiment.scores(y, np.zeros(4), 0.5)["precision"] is None
    assert experiment.scores(np.zeros(4), p, 0.5)["auroc"] is None
    assert experiment.intervals(y, p, 0.5, 10) == experiment.intervals(y, p, 0.5, 10)


def test_selection_precedes_test_access(monkeypatch, tmp_path):
    calls = []

    def load(name, receipt):
        calls.append(name)
        return None, None, {}

    def stop(*args):
        raise ValueError("selection failed")

    monkeypatch.setattr(experiment, "load_split", load)
    monkeypatch.setattr(experiment, "train", stop)
    with pytest.raises(ValueError, match="selection failed"):
        experiment.run(tmp_path / "experiment")
    assert calls == ["train", "validation"]

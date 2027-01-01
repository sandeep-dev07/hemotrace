"""Offline aggregate comparison against a constructed NHANES haemoglobin target."""
import argparse
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hemotrace.cbc import ANALYTES, CBCInput, PUBLIC
from hemotrace.cbc_audit import COLUMNS, SEED, digest, partition, read_public
from hemotrace.config import EXPERIMENTAL_SCREENER_ARTIFACT

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "metadata/cbc/audit.json"
NUMERIC = ["age_years", "mcv_fl", "rbc_million_per_ul", "wbc_thousand_per_ul", "platelets_thousand_per_ul"]
FEATURES = [*NUMERIC, "gender"]
VERSION = "nhanes-hb-proxy-v1"
CUTOFF = {"female": 12.0, "male": 13.0}
THRESHOLDS = [i / 100 for i in range(1, 100)]


def input_status(panel):
    """Gate the study cohort without generating an individual prediction."""
    if not isinstance(panel, CBCInput) or panel.source != PUBLIC:
        return "out_of_scope"
    if panel.age_years is None or panel.gender is None:
        return "insufficient_data"
    if not 20 <= panel.age_years <= 44 or panel.pregnancy == "yes":
        return "out_of_scope"
    if panel.gender == "male" and panel.pregnancy != "unavailable":
        return "out_of_scope"
    audit = panel.audit()
    for name, (_, _, limits) in COLUMNS.items():
        value = audit["normalized"][ANALYTES[name][0]]
        if limits and value is not None and not limits[0] <= value <= limits[1]:
            return "out_of_scope"
    if audit["abstain"] or any(audit["normalized"][name] is None for name in NUMERIC[1:]):
        return "insufficient_data"
    return "eligible"


def load_split(name, receipt):
    data = (ROOT / "data/cbc/public" / f"{name}.jsonl").read_bytes()
    expected = receipt["splits"][name]
    if digest(data) != expected["sha256"] or expected["groups"] != expected["rows"]:
        raise ValueError(f"Unverified or repeated participants in {name}")
    rows = []
    targets = []
    statuses = Counter()
    for line in data.splitlines():
        row = json.loads(line)
        panel = CBCInput.model_validate(row["original"])
        if panel.source != PUBLIC or panel.audit() != row:
            raise ValueError("Unexpected source or inconsistent Phase 05 audit")
        status = input_status(panel)
        statuses[status] += 1
        if status != "eligible":
            continue
        values = row["record"]
        rows.append({"age_years": panel.age_years, "gender": panel.gender,
                     **{key: values[key] for key in NUMERIC[1:]}})
        targets.append(int(values["haemoglobin_g_dl"] < CUTOFF[panel.gender]))
    if sum(statuses.values()) != expected["rows"] or not rows:
        raise ValueError(f"Unexpected cohort size for {name}")
    frame = pd.DataFrame(rows, columns=FEATURES)
    summary = dict(sha256=expected["sha256"], status=dict(statuses), positives=sum(targets),
                   females=int((frame.gender == "female").sum()), missing_hb=expected["missing"]["haemoglobin"],
                   feature_means=frame[NUMERIC].mean().round(3).to_dict())
    return frame, np.asarray(targets), summary


def verify_groups(receipt):
    # Reconstruct the participant assignments in memory. No survey key is exported.
    groups, splits, duplicates = partition(read_public(ROOT / "data/cbc-source"))
    seen = set()
    for name, keys in splits.items():
        if seen.intersection(keys) or len(keys) != len(set(keys)):
            raise ValueError("Participant overlap")
        seen.update(keys)
        lines = (json.dumps(panel.audit(), sort_keys=True, allow_nan=False) + "\n"
                 for key in keys for panel in groups[key].values())
        if digest("".join(lines).encode()) != receipt["splits"][name]["sha256"]:
            raise ValueError("Reconstructed split differs from Phase 05")
    if seen != groups.keys() or duplicates or len(seen) != receipt["groups"]:
        raise ValueError("Participant coverage mismatch")
    return {"unique_groups": len(seen), "overlap": 0, "reconstructed_hashes_match": True}


def candidates():
    classifiers = {
        "prior": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                         class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
    }
    for name, classifier in classifiers.items():
        transform = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("context", OneHotEncoder(handle_unknown="error"), ["gender"]),
        ])
        yield name, Pipeline([("features", transform), ("model", classifier)])


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def scores(y, probability, threshold):
    predicted = probability >= threshold
    positive = y == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    tn = int((~predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    both = 0 < tp + fn < len(y)
    area = None
    if both:
        precision, recall, _ = precision_recall_curve(y, probability)
        area = float(auc(recall, precision))
    return dict(confusion=[[tn, fp], [fn, tp]], sensitivity=ratio(tp, tp + fn),
                specificity=ratio(tn, tn + fp), precision=ratio(tp, tp + fp),
                f1=ratio(2 * tp, 2 * tp + fp + fn),
                auroc=float(roc_auc_score(y, probability)) if both else None,
                pr_auc=area, average_precision=float(average_precision_score(y, probability)) if both else None,
                brier=float(np.mean((probability - y) ** 2)))


def select_threshold(y, probability):
    def rank(t):
        predicted = probability >= t
        f1 = 2 * y[predicted].sum() / (predicted.sum() + y.sum())
        return f1, -abs(t - 0.5), t

    return max(THRESHOLDS, key=rank)


def train(train_x, train_y, val_x, val_y):
    if min(np.bincount(train_y, minlength=2)) < 5 or len(np.unique(val_y)) < 2:
        raise ValueError("Too few examples of both classes for selection")
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    results = {}
    fitted = {}
    for name, model in candidates():
        oof = cross_val_predict(model, train_x, train_y, cv=folds, method="predict_proba")[:, 1]
        model.fit(train_x, train_y)
        val = model.predict_proba(val_x)[:, 1]
        threshold = 0.5 if name == "prior" else select_threshold(val_y, val)
        results[name] = dict(train_oof_at_half=scores(train_y, oof, 0.5),
                             threshold=threshold, validation=scores(val_y, val, threshold))
        fitted[name] = model
    winner = max(results, key=lambda key: (results[key]["validation"]["f1"],
                                          -results[key]["validation"]["brier"]))
    return fitted, results, winner


def intervals(y, probability, threshold, repeats=1000):
    rng = np.random.default_rng(SEED)
    draws = {}
    for _ in range(repeats):
        indices = rng.integers(0, len(y), size=len(y))
        for metric, value in scores(y[indices], probability[indices], threshold).items():
            if metric != "confusion" and value is not None:
                draws.setdefault(metric, []).append(value)
    return {key: {"bounds": np.quantile(values, [0.025, 0.975]).tolist(), "valid": len(values)}
            for key, values in draws.items()}


def run(output):
    if output.exists():
        raise ValueError("Choose a new output directory")
    receipt = json.loads(AUDIT.read_text())
    train_x, train_y, training = load_split("train", receipt)
    val_x, val_y, validation = load_split("validation", receipt)
    fitted, results, winner = train(train_x, train_y, val_x, val_y)
    threshold = results[winner]["threshold"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        stage = Path(workspace) / "experiment"
        stage.mkdir()
        artifact = stage / "model.joblib"
        joblib.dump(dict(version=VERSION, model=fitted[winner], threshold=threshold,
                         features=FEATURES, research_only=True), artifact, compress=3)
        # Model and operating points are frozen before opening the held-out split.
        separation = verify_groups(receipt)
        test_x, test_y, test = load_split("test", receipt)
        for name, model in fitted.items():
            probabilities = model.predict_proba(test_x)[:, 1]
            results[name]["test"] = scores(test_y, probabilities, results[name]["threshold"])
        selected = fitted[winner].predict_proba(test_x)[:, 1]
        subgroups = {}
        for gender in CUTOFF:
            mask = test_x.gender.to_numpy() == gender
            if min(np.bincount(test_y[mask], minlength=2)) >= 30:
                subgroups[gender] = scores(test_y[mask], selected[mask], threshold)
        calibration = []
        for block in np.array_split(np.argsort(selected), 5):
            calibration.append(dict(n=len(block), mean_score=float(selected[block].mean()),
                                    observed_fraction=float(test_y[block].mean())))
        report = dict(version=VERSION, research_only=True, clinical_deployment=False,
                      selected_test_calibration=calibration,
                      target="unadjusted Hb cutoff proxy", cutoff_g_dl=CUTOFF, seed=SEED,
                      features=FEATURES, cohort={"train": training, "validation": validation, "test": test},
                      separation=separation, comparison=results, selected=winner, threshold=threshold,
                      selected_test_bootstrap_95=intervals(test_y, selected, threshold),
                      selected_test_groups=subgroups, artifact_sha256=digest(artifact.read_bytes()),
                      python=platform.python_version(),
                      packages={pkg: version(pkg) for pkg in ("scikit-learn", "scipy", "numpy", "pandas", "joblib")})
        (stage / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
                                            + "\n", encoding="utf-8", newline="\n")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENTAL_SCREENER_ARTIFACT.parent)
    args = parser.parse_args()
    try:
        report = run(args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Experiment failed: {error}\n")
    print(f"Selected {report['selected']} at {report['threshold']}. Aggregate report in {args.output}")


if __name__ == "__main__":
    main()

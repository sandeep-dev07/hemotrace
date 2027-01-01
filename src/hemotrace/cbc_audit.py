"""Build local NHANES statistical partitions and an isolated synthetic practice set."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from hemotrace.cbc import ANALYTES, PUBLIC, CBCInput, Measurement

HASHES = {
    "CBC_J": "00f964098dc91272e415344554cbf1b627ecaeb2eda201518527446a7d81e742",
    "DEMO_J": "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec",
}
# Column, original unit, and documented analytical limits in that unit.
COLUMNS = {
    "haemoglobin": ("LBXHGB", "g/dL", (0.1, 25.5)),
    "mcv": ("LBXMCVSI", "fL", (50, 150)),
    "mch": ("LBXMCHSI", "pg", None),
    "mchc": ("LBXMC", "g/dL", None),
    "rbc": ("LBXRBCSI", "million cells/uL", (0.005, 8.5)),
    "wbc": ("LBXWBCSI", "1000 cells/uL", (0.05, 400)),
    "platelets": ("LBXPLTSI", "1000 cells/uL", (3, 3000)),
}
SEED = 42


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_public(directory):
    import pandas as pd

    tables = {}
    for name, expected in HASHES.items():
        path = directory / f"{name}.xpt"
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected source checksum for {name}")
        tables[name] = pd.read_sas(path, format="xport")
    demo = tables["DEMO_J"][["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"]]
    lab = tables["CBC_J"][["SEQN", *(column[0] for column in COLUMNS.values())]]
    for table in (demo, lab):
        if table.SEQN.isna().any() or (table.SEQN % 1 != 0).any():
            raise ValueError("Grouping unavailable: missing or malformed survey key")
    merged = lab.merge(demo, on="SEQN", how="left", validate="many_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Missing demographic linkage")
    for row in merged.itertuples(index=False):
        measurements = {}
        for name, (column, unit, limits) in COLUMNS.items():
            value = getattr(row, column)
            bounds = dict(low=limits[0], high=limits[1], range_kind="assay_limits") if limits else {}
            measurements[name] = Measurement(value=None if pd.isna(value) else value, unit=unit, **bounds)
        pregnancy = "unavailable" if pd.isna(row.RIDEXPRG) else {1: "yes", 2: "no", 3: "unknown"}[row.RIDEXPRG]
        yield int(row.SEQN), CBCInput(
            source=PUBLIC, age_years=None if pd.isna(row.RIDAGEYR) else int(row.RIDAGEYR),
            gender=None if pd.isna(row.RIAGENDR) else {1: "male", 2: "female"}[row.RIAGENDR],
            pregnancy=pregnancy, **measurements,
        )


def practice():
    # Hand-authored unit and abstention exercises, independent of public records.
    return [
        CBCInput(source="synthetic", age_years=31, gender="female", pregnancy="no",
                 haemoglobin=Measurement(value=125, unit="g/L"), mcv=Measurement(value=86, unit="fL"),
                 mch=Measurement(value=28, unit="pg"), mchc=Measurement(value=325, unit="g/L"),
                 rbc=Measurement(value=4.2, unit="10^12/L"), wbc=Measurement(value=6100, unit="cells/uL"),
                 platelets=Measurement(value=215, unit="10^9/L")),
        CBCInput(source="synthetic", age_years=35, gender="male", mcv=Measurement(value=85, unit="fL")),
        CBCInput(source="synthetic", haemoglobin=Measurement(value=14, unit="g/dL")),
    ]


def partition(rows):
    groups = defaultdict(dict)
    duplicates = 0
    for key, panel in rows:
        if type(key) is not int or key <= 0:
            raise ValueError("Grouping unavailable: invalid survey key")
        if panel.source != PUBLIC:
            raise ValueError("Only public records may enter the research splits")
        signature = panel.model_dump_json()
        if signature in groups[key]:
            duplicates += 1
        groups[key][signature] = panel
    ordered = sorted(groups, key=lambda key: digest(f"{PUBLIC}:{SEED}:{key}".encode()))
    if len(ordered) < 3:
        raise ValueError("At least three independent groups are required")
    holdout = max(1, round(len(ordered) * 0.15))
    splits = {"train": ordered[2 * holdout:], "validation": ordered[holdout:2 * holdout],
              "test": ordered[:holdout]}
    return groups, splits, duplicates


def write_rows(path, rows):
    missing, reasons = Counter(), Counter()
    valid = abstained = total = 0
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for panel in rows:
            result = panel.audit()
            missing.update(result["missing"])
            reasons.update(result["abstain_reasons"])
            valid += result["record"] is not None
            abstained += result["abstain"]
            total += 1
            file.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    return dict(rows=total, valid_measurements=valid, abstained=abstained,
                missing={name: missing[name] for name in ANALYTES},
                reasons=dict(reasons), sha256=digest(path.read_bytes()))


def prepare(source, output):
    if output.exists():
        raise ValueError("Choose a fresh output directory")
    groups, splits, duplicates = partition(read_public(source))
    audit = dict(source=PUBLIC, source_sha256=HASHES, seed=SEED, groups=len(groups),
                 duplicates_removed=duplicates, labels=None, splits={})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / "cbc"
        (staging / "public").mkdir(parents=True)
        (staging / "synthetic").mkdir()
        seen = set()
        for name, keys in splits.items():
            if seen.intersection(keys):
                raise ValueError("Survey key shared between partitions")
            seen.update(keys)
            rows = (groups[key][sig] for key in keys for sig in sorted(groups[key]))
            stats = write_rows(staging / "public" / f"{name}.jsonl", rows)
            audit["splits"][name] = dict(groups=len(keys), **stats)
        if seen != groups.keys():
            raise ValueError("Incomplete split coverage")
        audit["practice"] = write_rows(staging / "synthetic/practice.jsonl", practice())
        (staging / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8", newline="\n")
        staging.rename(output)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/cbc-source"))
    parser.add_argument("--output", type=Path, default=Path("data/cbc"))
    args = parser.parse_args()
    try:
        audit = prepare(args.source, args.output)
    except (OSError, ValueError, ImportError, KeyError) as error:
        parser.exit(1, f"CBC import failed: {error}\n")
    print(f"Audited {audit['groups']} public participant groups. See {args.output / 'audit.json'}")


if __name__ == "__main__":
    main()

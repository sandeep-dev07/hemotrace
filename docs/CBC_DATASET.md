# CBC dataset card · Phase 05

## Population and permission

Centers for Disease Control and Prevention, National Center for Health Statistics. National Health and Nutrition Examination Survey Data, 2017–2018. Hyattsville, MD, U.S. Department of Health and Human Services. The target population is the US civilian, noninstitutionalized population. Examined participants aged at least one year were eligible for the CBC component. Counts here describe the downloaded files. Population estimates would require the survey design and appropriate weights. [Cycle overview](https://wwwn.cdc.gov/Nchs/Nhanes/continuousnhanes/overview.aspx?BeginYear=2017) · [CBC codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.htm)

CDC describes federal materials as generally public domain. NCHS restricts use of public survey files to statistical reporting and analysis. Do not attempt identification, link to identifiable data, or investigate disclosure protections. HemoTrace joins only the two public components of this cycle using their documented survey key. Keep all row-level material in ignored local storage. [NCHS agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html) · [Citation and reuse](https://wwwn.cdc.gov/nchs/nhanes/NhanesCitation.aspx)

The 2015–16 release also provides CBC measurements. This build pins a single cycle to keep the population, identifiers and assay documentation aligned. [Earlier cycle variables](https://wwwn.cdc.gov/Nchs/Nhanes/Search/variablelist.aspx?Component=Laboratory&Cycle=2015-2016)

## Outcomes and leakage

CBC_J supplies laboratory observations. DEMO_J supplies context. Neither supplies an independently adjudicated anaemia outcome or evidence confirming a subtype in this import. The pipeline creates no target or subtype. The audit's `labels` is null. Missingness, abstention and assay limits are data-quality metadata.

Any future label defined by a haemoglobin cutoff or another formula would support **rule reproduction only**. Including the defining measurements or transformations leaks the rule. Removing haemoglobin alone can leave proxies such as the haemoglobin-dependent MCHC calculation. A held-out split cannot remove this circularity. Independent subtype work requires verified clinical outcomes, supporting input evidence, and review of how outcomes were assigned. [Laboratory methods](https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/labmethods/CBC-J-MET-508.pdf)

## Inputs and normalized units

Each local JSON line retains the original measurement, unit and supplied bounds, normalized values, missing analyte names, context, and explicit abstention reasons. Bounds stay in the original unit. Missing units and unrecognized units on supplied measurements fail validation. Absent measurements stay null. The adapter accepts ASCII u and both common micro symbols. A microscopy field count has no supported conversion.

| Variable | Analyte | Source and normalized unit | Additional accepted input |
| --- | --- | --- | --- |
| LBXHGB | Haemoglobin | g/dL | g/L divided by 10 |
| LBXMCVSI | MCV | fL | — |
| LBXMCHSI | MCH | pg | — |
| LBXMC | MCHC | g/dL | g/L divided by 10 |
| LBXRBCSI | RBC | million cells/µL | 10^12/L unchanged, cells/µL divided by 1,000,000 |
| LBXWBCSI | WBC | 1,000 cells/µL | 10^9/L unchanged, cells/µL divided by 1,000 |
| LBXPLTSI | Platelets | 1,000 cells/µL | 10^9/L unchanged, cells/µL divided by 1,000 |

The source codebook publishes assay detection limits for five selected analytes. MCH and MCHC bounds remain unavailable. Clinical reference intervals are unavailable. The importer preserves the published values, including one MCV outside the stated assay limits. The codebook discusses below-limit imputation, but this XPT lacks per-analyte detection flags. Individual imputation status cannot be established. HemoTrace performs no imputation.

Context comes from age at screening (RIDAGEYR, 80 means 80 or older), survey gender (RIAGENDR), and pregnancy status at exam (RIDEXPRG). Pregnancy status is released only for women aged 20–44. Unknown code 3 and unreleased values remain distinct. [Demographics codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm)

Missing haemoglobin or out-of-assay measurements prevent creation of a normalized CBCRecord. Missing age or gender, unresolved pregnancy context for female records, or reported pregnancy without trimester trigger conservative context abstention while preserving eligible measurements. This policy disproportionately flags female records outside the pregnancy release ages. Do not use the context-passing subset for population inference. A false abstention flag means only that these input checks passed. Screening remains disabled.

## Reproduce locally

After the [Windows bootstrap](../README.md#windows-setup), run in PowerShell from the repository root. Use a fresh destination or specify `--output data/cbc-repeat`. The importer verifies both XPT SHA-256 values before parsing.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cbc.txt
New-Item -ItemType Directory -Force data/cbc-source
curl.exe -fsSL -o data/cbc-source/CBC_J.xpt https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.xpt
curl.exe -fsSL -o data/cbc-source/DEMO_J.xpt https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt
.\.venv\Scripts\python.exe -m hemotrace.cbc_audit
.\.venv\Scripts\python.exe -m pytest -q
```

The importer deduplicates exact observations within each SEQN group before splitting. Equal values across different survey participants remain distinct. Missing or malformed keys halt the import. The 8,366 CBC entries matched distinct demographic keys. No duplicate observations were removed. Sorting groups by SHA-256 of source, seed 42 and survey key fixes the first 15% for test, next 15% for validation and remainder for training. The pipeline checks group overlap and complete coverage before publishing. Keys stay out of exported rows.

## Audited local partitions

| Public split | Rows | Missing haemoglobin | Valid measurement records | Input abstentions |
| --- | ---: | ---: | ---: | ---: |
| Train | 5,856 | 587 | 5,269 | 2,634 |
| Validation | 1,255 | 129 | 1,125 | 570 |
| Test | 1,255 | 122 | 1,133 | 556 |
| Total | 8,366 | 838 | 7,527 | 3,760 |

Measurement validity and context abstention can overlap. All seven analytes have 838 missing entries each. The local files under `data/cbc/public/` include abstained observations for auditing. Test is an internal holdout from the same survey cycle. Reserve it for final evaluation, keeping any fitting and preprocessing decisions within training and validation.

The separate `data/cbc/synthetic/practice.jsonl` contains three hand-authored practice rows for unit conversion, missing haemoglobin and missing context. Every practice row carries the synthetic source tag. The public partitioner rejects synthetic inputs. See the [aggregate audit and file checksums](../metadata/cbc/audit.json) for reproducibility.

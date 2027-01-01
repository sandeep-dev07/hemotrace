# Offline model card · nhanes-hb-proxy-v1

**Research use only. Clinical deployment is blocked.** This experiment measures agreement with a constructed haemoglobin rule. The public files provide no independently confirmed anaemia diagnosis. The command accepts only checksum-verified NHANES research partitions. The API has no prediction endpoint, including when the experimental flag is enabled. No patient-specific output, subtype, treatment or transfusion guidance is produced.

## Reproduction

Complete the [Windows setup](../README.md#windows-setup) and [Phase 05 import](CBC_DATASET.md). Run from the repository root with Python 3.11.9. Training and evaluation run locally on CPU.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m hemotrace.anaemia_experiment
.\.venv\Scripts\python.exe -m pytest -q
```

Use a fresh directory such as `--output artifacts/anaemia-repeat` for a repeat run. The default directory is `artifacts/anaemia_screener/`. The joblib file holds the selected fitted pipeline, version, ordered features, research flag and threshold. The [aggregate report](../metadata/anaemia/report.json) records package versions, split and artifact SHA-256 digests, out-of-fold metrics, validation and test comparisons, calibration and intervals. The fitted file stays local.

## Study question and eligibility

Can other CBC measures reproduce a binary rule defined by measured haemoglobin? For this exercise, a value strictly below 12.0 g/dL for nonpregnant women or 13.0 g/dL for men is positive. These numerical cutoffs come from WHO's 2024 adult table. This simplified rule uses the NHANES survey gender field and unadjusted haemoglobin. It omits adjustments such as elevation and smoking. [WHO guideline](https://www.who.int/publications/i/item/9789240088542/) · [NHANES context and assay documentation](CBC_DATASET.md)

The cohort covers ages 20–44 for both groups because the public release supplies pregnancy context for women in that range. The experiment excludes reported pregnancy, incompatible context, nonstudy sources and out-of-assay values as `out_of_scope`. Missing age, gender, required pregnancy context, measured haemoglobin or a predictor yields `insufficient_data` within scope. Scope checks take priority when multiple exclusions apply. No measurement is guessed or imputed.

Features are age, survey gender, MCV and volume-based RBC, WBC and platelet counts. Measured haemoglobin determines the reference label only. MCH and MCHC are excluded because they encode haemoglobin information. RBC and MCV still correlate with haemoglobin, and gender determines the applicable cutoff. Even high agreement is circular evidence for diagnostic purposes. Applying the label formula directly would agree by construction.

## Data separation and distributions

The fixed Phase 05 participant groups were retained. Each input file must match its tracked digest and contain one row per group. After selection the script reconstructs the original survey-key partitions, verifies all three hashes and checks coverage of 8,366 keys with zero overlap. Synthetic practice data stay outside the experiment.

| Split | Eligible | Positive | Positive rate | Insufficient | Out of scope | Missing Hb across full split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1,240 | 102 | 8.23% | 87 | 4,529 | 587 |
| Validation | 269 | 21 | 7.81% | 16 | 970 | 129 |
| Test | 284 | 24 | 8.45% | 24 | 947 | 122 |

Missing Hb overlaps other exclusions. Eligible mean age varied from 31.90 to 32.57 years and mean MCV from 86.68 to 87.71 fL. These unweighted results describe one selected cohort from a single survey cycle. Missingness and the pregnancy release restrictions affect inclusion. The internal holdout cannot establish population prevalence or generalization across laboratories, ages or survey cycles.

## Selection

Seed 42 fixes the split, training folds, classifiers and bootstrap. Five stratified folds within training provide out-of-fold comparisons at 0.50. Each fold fits its own ColumnTransformer with numeric standardization and gender one-hot encoding. Fresh pipelines fit on all training rows for validation. Logistic regression uses balanced class weights. The 200-tree Random Forest uses balanced subsample weights and a minimum leaf size of three. The trivial baseline always scores the training positive fraction.

For each learned model, validation F1 selects a threshold from 0.01 to 0.99 in steps of 0.01. Ties favor proximity to 0.50, then the higher cutoff. Highest validation F1 wins, with lower Brier score as the tie-breaker. The prior uses 0.50. The selected pipeline is frozen before test access.

| Model | Threshold | Validation F1 | Test sensitivity | Specificity | Precision | F1 | AUROC | PR-AUC | AP | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 0.50 | 0 | 0 | 1 | undefined | 0 | .500 | .542 | .085 | .0774 |
| Logistic regression | .87 | .850 | .750 | .992 | .900 | .818 | .990 | .933 | .934 | .0317 |
| Random Forest | .46 | .762 | .750 | .977 | .750 | .750 | .967 | .818 | .820 | .0344 |

PR-AUC uses trapezoidal interpolation. AP is stepwise average precision. The prior's single score produces a misleadingly large trapezoidal area because the curve includes the precision-one endpoint. Its AP equals the observed positive fraction. Precision is undefined for the prior because it flags no records.

### Selected logistic regression · test confusion

| Reference | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 258 | 2 |
| Positive | 6 | 18 |

The 1,000 fixed-seed participant bootstrap resamples give 95% percentile intervals of .571–.917 for sensitivity, .980–1.000 for specificity, .750–1.000 for precision and .684–.929 for F1. These intervals condition on the fitted model and observed cohort. They omit training variation, label uncertainty and the complex survey design. With only 24 test positives, neither gender group meets the reporting floor of 30 positives and 30 negatives.

The highest score quintile averaged .620 against an observed positive fraction of .429. Class weighting can distort probabilities. Treat these scores as ranking values for this experiment. The threshold is a validation choice with no individual clinical interpretation.

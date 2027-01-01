# HemoTrace project plan

HemoTrace is a research and portfolio prototype. Its outputs are for demonstration and research only. See the [safety and privacy note](docs/SAFETY_AND_PRIVACY.md) for the project boundaries.

## Phase 01

Set up the repository, a pinned Windows Python 3.11 environment, data contracts, local artifact paths, and a health endpoint. Experimental screening defaults to disabled. Completion requires a clean bootstrap, passing unit tests, a successful HTTP check of `/health`, and verification of the plan and foundation commit on the GitHub origin.

| Contract | Boundary |
| --- | --- |
| `FieldDetectionResult` | Nonnegative integer RBC, WBC, and platelet counts from a single microscope image field. |
| `CBCRecord` | Unit-bearing measurements with a stated source. Haemoglobin in g/dL is required. Optional measurements remain unset when absent. |
| `ResearchScreeningResult` | Stores input type, status, and research-only output. Evaluated outcomes require a CBC input and an explanation. Image-only input can record insufficient data. |
| `DonorDemo` | Synthetic donor identifier, blood group, and demo area. The contract has no contact fields. |

Field counts cannot be supplied to the CBC schema. There is no conversion from image field counts to volume-based CBC measurements. Missing haemoglobin is never filled from an image count.

## Phase 02

Prepare the original BCCD release for three-class detection. Validate and convert VOC annotations, deduplicate before splitting, and version the seed, manifests, reviewed exclusions, and hashes. Keep dataset assets, the audit report, and the annotated sample grids local. The [BCCD preparation guide](docs/BCCD_DATASET.md) records the source, repeatable commands, dataset checks, and observed distribution.

## Phase 03

Train YOLOv8n locally on the frozen BCCD training split, select a checkpoint on validation, and evaluate it on held-out fields. Record the environment and weight hashes and retain checkpoints and qualitative examples locally. See the [training commands](docs/DETECTOR_TRAINING.md) and [model card](docs/MODEL_CARD.md).

## Phase 04

The [local field counter](docs/FIELD_COUNTER.md) checks image quality and model identity, filters detections and exports an annotated field report. Counts stay scoped to the uploaded image. The manual comparison documents substantial RBC overcounting on three held-out examples.

## Phase 05

The [CBC dataset card](docs/CBC_DATASET.md) covers the public NHANES import, conversion rules, participant-grouped splits and synthetic practice set. Preserve measurements and abstain when required context is missing. Independent anaemia and subtype evaluation requires a verified outcome source. Experimental screening remains disabled by default.

## Phase 06

The [offline experiment](docs/ANAEMIA_EXPERIMENT.md) compares a training-prior baseline, logistic regression and Random Forest on a constructed haemoglobin target. Selection uses validation only. The experiment has no clinical endpoint and does not accept user reports. Clinical deployment remains blocked pending independent outcome evidence and external validation.

## Feature order

1. **Blood Cell Counter.** Evaluate candidate object detectors on a reviewed blood smear dataset and return RBC, WBC, and platelet counts per image field.
2. **Anaemia Screener.** Evaluate tabular models on eligible CBC research data and explain research predictions. Return insufficient data for image-only input. Keep experimental screening opt-in.
3. **Report Explainer.** Extract lab measurements and units from eligible PDF examples, show report reference ranges when available, and submit verified measurements to the CBC input path.
4. **Donor Matcher.** Demonstrate matching with synthetic records following a research flag. Obtain blood group and demo location as separate synthetic inputs. A screening result supplies neither donor eligibility nor an indication for transfusion.

## Local development

Use the instructions in the [README](README.md), the [artifact path conventions](artifacts/README.md), and the [dependency and data license inventory](docs/LICENSE_INVENTORY.md). Review the exact source and terms before adding any dataset, model, or new dependency.

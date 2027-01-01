# HemoTrace

HemoTrace is a research and portfolio prototype for blood smear image analysis, anaemia screening research, lab report explanation, and synthetic donor matching.

**Research use only. Do not use HemoTrace for diagnosis, treatment, transfusion decisions, or real donor recruitment.** Use synthetic or appropriately licensed and de-identified research data. See the [safety and privacy note](docs/SAFETY_AND_PRIVACY.md).

HemoTrace includes a local health API, data contracts, and a research detector for three cell classes. Follow the [BCCD preparation guide](docs/BCCD_DATASET.md) and [CUDA training guide](docs/DETECTOR_TRAINING.md) to reproduce the detector. The [model card](docs/MODEL_CARD.md) reports its performance and limitations.

## Count cells in an image

Run the [local image-field CLI](docs/FIELD_COUNTER.md) to generate JSON, CSV and an annotated RGB image. The [model card](docs/MODEL_CARD.md) documents frequent RBC overcounts.

## Audit public CBC measurements

Follow the [CBC dataset card](docs/CBC_DATASET.md) to reproduce the NHANES import, inspect missingness and input abstentions, and generate separate synthetic practice rows. The public data contain no verified anaemia outcomes.

## Reproduce the offline CBC experiment

The [experiment model card](docs/ANAEMIA_EXPERIMENT.md) covers the training command, validation selection, held-out results and limitations of a constructed haemoglobin target. The experiment accepts only the frozen public research splits. Clinical deployment is blocked.

## Windows setup

Install 64-bit Python 3.11 and ensure `python --version` reports 3.11.x. In PowerShell at the repository root, run the bootstrap and tests. Internet access to PyPI is needed for package installation.

```powershell
python --version
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
.\.venv\Scripts\python.exe -m pytest
```

The bootstrap can be rerun and accepts `-VenvPath .venv-test` to install into a separate environment. Use that environment's Python executable in subsequent commands. No activation, GPU, accounts, or paid services are required.

## Run the local API

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn hemotrace.main:app --host 127.0.0.1 --port 8000 --env-file .env
```

Create `.env` only on first setup. From a second PowerShell window, check that the server returns HTTP 200.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Compress
```

```json
{"status":"ok","research_only":true,"experimental_screening_enabled":false}
```

`HEMOTRACE_EXPERIMENTAL_SCREENING_ENABLED` defaults to `false` when unset. Phase 01 reports the flag in `/health`. Model execution and screening endpoints are future work.

## Repository guide

| Location | Contents |
| --- | --- |
| `src/hemotrace/` | API, configuration, and Pydantic contracts |
| `tests/` | Schema and health endpoint tests |
| `scripts/` | Windows environment bootstrap and offline detector training and evaluation |
| `data/` and `artifacts/` | Conventions for local files |
| `metadata/bccd/` | Versioned split manifests, dataset fingerprints, and reviewed exclusions |
| `docs/` | Safety, privacy, and [license inventory](docs/LICENSE_INVENTORY.md) |

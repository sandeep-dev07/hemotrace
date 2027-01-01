# Dependency and data license inventory

## Python dependencies

Versions are pinned in [requirements.txt](../requirements.txt). The list below reflects the installed distribution metadata and bundled license notices. Packages are installed from PyPI.

| License | Packages |
| --- | --- |
| MIT | annotated-doc, annotated-types, anyio, FastAPI, h11, iniconfig, pluggy, Pydantic, pydantic-core, pytest, setuptools, typing-inspection |
| BSD-3-Clause | Click, colorama, httpcore, HTTPX, idna, python-dotenv, Starlette, Uvicorn |
| BSD-2-Clause | Pygments |
| Apache-2.0 OR BSD-2-Clause | packaging |
| MPL-2.0 | certifi |
| PSF-2.0 | typing-extensions |

## Data and artifacts

| Item | Phase 01 use | License and provenance status |
| --- | --- | --- |
| Inline test fixtures | Original synthetic counts, CBC values, and demo donor entries | Created for this repository. No third-party dataset or patient record. |
| BCCD (Blood Cell Count and Detection) | Candidate for future detector research | Review the original dataset and the exact exported version, including images, annotations, and redistribution terms, before use. |
| Public CBC datasets | Candidates for future screening research | No dataset selected. Verify source permissions, de-identification, and redistribution terms for the chosen version. |
| PDF report examples | Future parsing fixtures | Use original synthetic reports or examples with documented permission and de-identification. |
| Donor records | Future synthetic demo dataset | Use generated records only. Record how they were generated and the source of any inputs. |
| Pretrained weights and trained models | Future model work | No weights or models included. Review the exact upstream terms and record training data provenance before use or distribution. |

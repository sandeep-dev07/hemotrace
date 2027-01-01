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
| MIT-CMU | Pillow |
| PSF-2.0 | defusedxml, typing-extensions |

## Data and artifacts

| Item | Project use | License and provenance status |
| --- | --- | --- |
| Synthetic test fixtures | Original counts, CBC values, demo donor entries, and generated VOC/JPEG pairs | Created for this repository from synthetic inputs. |
| BCCD (Blood Cell Count and Detection) | Phase 02 local detector dataset preparation | The pinned Shenggan release declares MIT. See the [source, notice, and handling policy](BCCD_DATASET.md#source-and-permitted-use). |
| Public CBC datasets | Candidates for future screening research | No dataset selected. Verify source permissions, de-identification, and redistribution terms for the chosen version. |
| PDF report examples | Future parsing fixtures | Use original synthetic reports or examples with documented permission and de-identification. |
| Donor records | Future synthetic demo dataset | Use generated records only. Record how they were generated and the source of any inputs. |
| Pretrained weights and trained models | Future model work | No weights or models included. Review the exact upstream terms and record training data provenance before use or distribution. |

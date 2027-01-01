# Local model artifacts

Phase 01 reserves these repository-relative paths.

| Path | Intended use |
| --- | --- |
| `artifacts/cell_detector/best.pt` | Future blood smear object detector |
| `artifacts/anaemia_screener/model.joblib` | Future experimental CBC model |

The artifact directories are created when needed. Phase 01 downloads and loads no models. Keep weights and serialized models local. Future phases should accept only artifacts with reviewed provenance.

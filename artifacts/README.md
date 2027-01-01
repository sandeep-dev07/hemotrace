# Local model artifacts

The project uses these repository-relative paths.

| Path | Intended use |
| --- | --- |
| `artifacts/cell_detector/yolov8n.pt` | Official pretrained initialization |
| `runs/detector/baseline/weights/` | Local validation winner and last checkpoint |
| `artifacts/cell_detector/best.pt` | Local copy of the selected research detector |
| `artifacts/anaemia_screener/model.joblib` | Offline CBC research pipeline, threshold and version |
| `artifacts/anaemia_screener/report.json` | Aggregate model comparison and artifact digest |

Keep weights and serialized models local. See the [training guide](../docs/DETECTOR_TRAINING.md) for the source and hash verification procedure.

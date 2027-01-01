# BCCD dataset preparation

## Source and permitted use

HemoTrace uses the Pascal VOC files under `BCCD/` from Shenggan's BCCD release at commit `d272fb14cdff6e473fafeeeba32aba5f560e9e43`. Its README credits cosmicad and akshaylamba for the original images and annotations and describes the reorganization into VOC format. The release declares the MIT license. Its notice permits use, copying, modification, and distribution of covered material with the copyright and permission notice retained in copies or substantial portions. The local source checkout keeps that notice. [Pinned README](https://github.com/Shenggan/BCCD_Dataset/blob/d272fb14cdff6e473fafeeeba32aba5f560e9e43/README.md) · [Pinned MIT notice](https://github.com/Shenggan/BCCD_Dataset/blob/d272fb14cdff6e473fafeeeba32aba5f560e9e43/LICENSE)

The SHA-256 of the pinned `LICENSE` with LF line endings is `e2b611c8f321cb03c8d1b378a343ef488b623cf714c48bee814f04fcf8ba26df`. The upstream credits establish origin but do not document patient consent or a separate grant for the credited repositories. HemoTrace uses the release for local research preparation and publishes only split metadata, fingerprints, and original synthetic test inputs. Keep source images, annotations, converted labels, and sample overlays local. [Credited cosmicad repository](https://github.com/cosmicad/dataset) · [Credited akshaylamba repository](https://github.com/akshaylamba/all_CELL_data)

| YOLO ID | Source label |
| --- | --- |
| 0 | RBC |
| 1 | WBC |
| 2 | Platelets |

## Reproduce on Windows

Run from the HemoTrace repository root using the [Windows bootstrap](../README.md#windows-setup). For a fresh source directory, fetch the pinned commit directly from public GitHub. The converter runs locally and requires no credentials or upload.

```powershell
$revision = "d272fb14cdff6e473fafeeeba32aba5f560e9e43"
git init data/bccd-source
git -C data/bccd-source fetch --depth 1 https://github.com/Shenggan/BCCD_Dataset.git $revision
git -C data/bccd-source checkout --detach FETCH_HEAD
git -C data/bccd-source rev-parse HEAD
```

Confirm the printed SHA matches `$revision`. Use a fresh output path for each run. Existing output directories are preserved.

```powershell
.\.venv\Scripts\python.exe -m hemotrace.bccd prepare `
  --source data/bccd-source/BCCD `
  --source-id $revision `
  --seed 42 `
  --exclusions metadata/bccd/reviewed-exclusions.csv `
  --output data/bccd-yolo

.\.venv\Scripts\python.exe -m hemotrace.bccd validate --dataset data/bccd-yolo
.\.venv\Scripts\python.exe -m pytest
```

The output includes `dataset.yaml`, split-specific `images/` and `labels/` directories, `manifests/`, `receipt.json`, `audit.json`, and three `overlays/` grids. Compare the receipt and the three generated CSVs with the tracked copies in [metadata/bccd](../metadata/bccd). The receipt fingerprints all original image/XML pairs, including the removed duplicate. The split manifests carry source and output hashes and per-class counts. Source XML hashes use LF-normalized bytes, and manifest hashes use LF line endings.

## Conversion and split policy

- Treat XML coordinates as image edges, consistent with the release's visualization script. Use positive endpoint differences for width and height and normalize centers and dimensions by decoded image size. Require paired assets, upright RGB JPEGs, matching XML dimensions, valid class IDs, and in-bounds boxes. Unknown or malformed annotations fail the run. [Upstream visualization script](https://github.com/Shenggan/BCCD_Dataset/blob/d272fb14cdff6e473fafeeeba32aba5f560e9e43/scripts/visualize.py)
- Exclude two upstream zero-area RBC boxes in images `BloodImage_00338` and `BloodImage_00343`. Each exception is tied to the exact normalized XML SHA-256 and one-based object index. Keep the remaining boxes on both images.
- Compare original JPEG bytes and decoded RGB pixels using SHA-256. Also compare 64-bit difference and average hashes across rotations and reflections. Flag a pair when both Hamming distances are at most 5 and 8, respectively. Deduplicate connected matches by retaining the lexicographically first image ID. These checks can miss heavily altered or shifted fields.
- Split original groups at a target ratio of 70% train, 15% validation, and 15% test with seed 42. The release provides image identifiers without specimen group metadata. The optional `--groups` CSV accepts `image_id,group_id` for known original-image or specimen relationships, including relationships attached to removed duplicates. Specimen-level separation is unverified for this release.
- Phase 02 creates no augmented images. Later training augmentation must use the frozen training split only. Keep validation and test on their original images.

## Verified run

The source contained 364 pairs. One near-duplicate pair showed the same field at slightly different focus. The run retained `BloodImage_00037` and excluded `BloodImage_00038`. It found no exact-file or exact-pixel duplicates, invalid output labels, unpaired output assets, or group or duplicate overlap under the recorded checks.

| Split | Images | RBC | WBC | Platelets | Boxes per image, min / median / max |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 255 | 2,876 | 265 | 266 | 1 / 14 / 30 |
| Validation | 54 | 611 | 53 | 48 | 2 / 13 / 25 |
| Test | 54 | 641 | 53 | 45 | 1 / 13 / 23 |
| Total | 363 | 4,128 | 371 | 359 | |

RBC accounts for roughly 85% of annotations. Platelets have zero annotations in 110 training, 26 validation, and 27 test images. The local audit includes complete per-image count histograms by class. Visual inspection covered nine images per split and showed the converted boxes over their source cells, including cropped cells at image edges. This sample checks conversion geometry and class colors. It leaves the upstream annotation completeness unverified.

# Assignment 2 ? Remote Sensing Scene Classification

Approval status: **Pending**. The planned task classifies a remote-sensing image into a scene class. The planned baseline is Simple CNN; the modern model is ImageNet-pretrained ResNet18. The planned controlled experiment compares frozen backbone and full fine-tuning, using accuracy, macro-F1, training/inference time and parameter counts. No training results are claimed.

## Dataset source and label provenance

- Original dataset: [RSICD publication](https://arxiv.org/abs/1712.07835) and [original repository](https://github.com/201528014227051/RSICD_optimal), revision `fc33b4555e4baa4d2f05ff0449479c89da2eeac2`. No formal dataset version was found.
- Hosting source for images: [Kaggle `tomtillo/satellite-image-caption-generation`](https://www.kaggle.com/datasets/tomtillo/satellite-image-caption-generation). Mirror archive SHA-256: `09637cb25b3035cb44a863fbe13269c38d5afb1f2b471f1bf39ab38c308cec48`.
- Class labels: the original repository's `txtclasses_rsicd.rar` contains per-class filename lists. All 10,921 unique mirror filenames match exactly one source list and an original `dataset_rsicd.json` record. Labels are the source list filenames; they are **not** inferred from captions or prefixes. Source list mapping SHA-256: `18d2564f5a2f4c30eb651d024c9676a433fddcccb99c88533d98c11fa28e2e63`. The 31 names below preserve source spelling, including distinct `Playground` and `playfields` lists; review their taxonomy before final analysis.
- Captions in the canonical manifest come from original `dataset_rsicd.json`, not the mirror CSV. Exactly 724 of 10,921 source caption lists match the mirror lists in order; 10,197 differ. The original captions are associated by the original image filename. Semantic pair quality remains to be reviewed; original-release image bytes were not independently compared with the mirror images.
- License / usage terms: **TO BE VERIFIED FROM ORIGINAL SOURCE**. Do not treat a hosting page's license as proof of rights in all upstream imagery. Proposal and main experiments require course approval.

## Counts and split

The verified metadata contains 10,921 images, 31 source classes and 54,605 original caption records. The mirror's split matches original metadata by filename for every image: 8,734 train, 1,094 validation and 1,093 test. Its minimum training-class count is 192. This satisfies the numerical targets of at least five classes and 5,000 training images, but approval and any minimum-per-class policy must be confirmed; numerical thresholds do not prove pair quality or permission.

| Source class | Total | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Airport | 420 | 336 | 42 | 42 |
| BareLand | 310 | 248 | 31 | 31 |
| BaseballField | 276 | 220 | 28 | 28 |
| Beach | 400 | 320 | 40 | 40 |
| Bridge | 459 | 367 | 46 | 46 |
| Center | 260 | 208 | 26 | 26 |
| Church | 240 | 192 | 24 | 24 |
| Commercial | 350 | 280 | 35 | 35 |
| DenseResidential | 410 | 328 | 41 | 41 |
| Desert | 300 | 240 | 30 | 30 |
| Farmland | 370 | 296 | 37 | 37 |
| Forest | 250 | 200 | 25 | 25 |
| Industrial | 390 | 312 | 39 | 39 |
| Meadow | 280 | 224 | 28 | 28 |
| MediumResidential | 290 | 232 | 29 | 29 |
| Mountain | 340 | 272 | 34 | 34 |
| Park | 350 | 280 | 35 | 35 |
| Parking | 390 | 312 | 39 | 39 |
| Playground | 370 | 296 | 37 | 37 |
| Pond | 420 | 336 | 42 | 42 |
| Port | 389 | 311 | 39 | 39 |
| RailwayStation | 260 | 208 | 26 | 26 |
| Resort | 290 | 232 | 29 | 29 |
| River | 410 | 328 | 41 | 41 |
| School | 300 | 240 | 30 | 30 |
| SparseResidential | 300 | 240 | 30 | 30 |
| Square | 330 | 264 | 33 | 33 |
| Stadium | 290 | 232 | 29 | 29 |
| StorageTanks | 396 | 316 | 40 | 40 |
| Viaduct | 420 | 336 | 42 | 42 |
| playfields | 661 | 528 | 67 | 66 |

The image-level manifest is `data/rsicd/processed/manifest.csv`; columns are `image_id`, relative `image_path`, `label`, JSON `captions`, and `split`. `data/rsicd/splits/hosted_split.json` persists the same original-metadata-matched image split. `RSICDBase` derives a sorted class-to-index mapping from the whole manifest, consistent across splits. Training uses a 224-pixel resize and ImageNet mean/std.

## Reproduction

From the repository root in a shell with `curl` and `tar` (on Windows use `curl.exe`):

```sh
uv sync --locked
uv run python scripts/download_rsicd.py  # skip if data/rsicd/source.zip already exists
mkdir -p data/rsicd/raw data/rsicd/source_metadata
uv run python -m zipfile -e data/rsicd/source.zip data/rsicd/raw
curl -fL https://raw.githubusercontent.com/201528014227051/RSICD_optimal/fc33b4555e4baa4d2f05ff0449479c89da2eeac2/txtclasses_rsicd.rar -o data/rsicd/source_metadata/txtclasses_rsicd.rar
curl -fL https://raw.githubusercontent.com/201528014227051/RSICD_optimal/fc33b4555e4baa4d2f05ff0449479c89da2eeac2/dataset_rsicd.json -o data/rsicd/source_metadata/dataset_rsicd.json
tar -xf data/rsicd/source_metadata/txtclasses_rsicd.rar -C data/rsicd/source_metadata
uv run python scripts/prepare_rsicd.py
uv run python scripts/validate_rsicd.py
uv run pytest tests/test_rsicd.py -v
```

The preparer checks pinned hashes of the mirror ZIP, original JSON and normalized class mapping, exact identifier coverage and split agreement; it then writes the manifest and split file deterministically. The validator checks those artifacts and extracted files against the ZIP. The data directory, source archives and generated artifacts are ignored by Git. If source hashes change, do not bypass checks for a real run; audit and document the new version first.

## Validation and limitations

The local audit found no missing labels, extracted images, corrupt archive images or extracted-file hash mismatches. There is one exact duplicate image pair **within** a split and no exact image hashes shared across splits. The original-caption manifest has 396 distinct caption strings repeated across splits; generic repeated text does not alone prove image leakage. `validation_summary.json` distinguishes statistics of the mirror CSV from those of the original-caption manifest. A2 structural loading succeeds; A3 raw samples load, but semantic image-caption alignment, original-vs-mirror image byte identity, license, caption-label overlap, multimodal tokenization, and instructor approval remain unresolved. Do not treat the structural validation status as approval.

Team workflow: see [START_HERE.md](START_HERE.md) and [TASKS.md](TASKS.md).

## Report

[HCMUT report skeleton](report/README.md) ? writing in progress; not a final report.

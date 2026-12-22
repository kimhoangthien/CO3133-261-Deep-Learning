# Assignment 3 — Multimodal Remote Sensing Scene Classification

Dataset approval: RSICD approved for Assignment 3, as confirmed by the project team.

The planned input is an aligned remote-sensing image and text caption; the
output is a scene class. The original dataset is RSICD (Lu et al.,
[paper](https://arxiv.org/abs/1712.07835),
[release](https://github.com/201528014227051/RSICD_optimal)). The candidate
[hosting mirror](https://www.kaggle.com/datasets/tomtillo/satellite-image-caption-generation)
has not yet been verified against that release. Version: unverified.
License / usage terms: TO BE VERIFIED FROM ORIGINAL SOURCE.

The archive contains 10,921 image rows and 54,605 caption records, five per
row. All referenced images exist and decode; no empty caption records were
found. These structural checks do not prove semantic image-caption alignment.
The hosted split has 8,734 train, 1,094 validation and 1,093 test images;
image names and SHA-256 hashes do not cross splits. Exact caption text appears
across splits (774 strings in the mirror and 396 in the training manifest).
The baseline uses the image-level manifest and 31 source-mapped scene classes. Text alone may
reveal target labels; measure this before interpreting multimodal results.

Planned comparison: image-only, text-only, concatenation plus MLP, and gated
fusion. Primary metrics: accuracy and macro-F1. Compute estimate: pending model,
hardware, sequence length and batch-size decisions; measure training and
inference times and parameter counts.

## Shared data contract

The image-level manifest and hosted split are described in the
[A2 data contract](../a2/README.md#shared-data-contract). The multimodal dataset
returns one image, its first source caption, label, and image ID; choosing the
first caption is deterministic in all splits. The collator preserves image and caption IDs
and produces `input_ids` and `attention_mask` for text modes. Image-text
alignment must be assessed beyond file-level checks. The EDA notebook has not
been executed as a course result. See [MODELS.md](MODELS.md) for the model foundation.

Team workflow: see [START_HERE.md](START_HERE.md) and [TASKS.md](TASKS.md).

## Report

[HCMUT report skeleton](report/README.md) ? writing in progress; not a final report.

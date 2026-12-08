# Assignment 3 — Multimodal Remote Sensing Scene Classification

Approval status: Pending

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
across splits (774 distinct strings), and target-label overlap cannot be
measured until labels are verified. Split by image, never by caption; the
hosted split is not yet adopted as canonical. **A3 DATA FOUNDATION: BLOCKED**
for classification because scene labels are not established. Text alone may
reveal target labels; measure this before interpreting multimodal results.

Planned comparison: image-only, text-only, concatenation plus MLP, and gated
fusion. Primary metrics: accuracy and macro-F1. Compute estimate: pending model,
hardware, sequence length and batch-size decisions; measure training and
inference times and parameter counts. No models are implemented here.

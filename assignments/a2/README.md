# Assignment 2 — Remote Sensing Scene Classification

Approval status: Pending

The planned task is image classification: remote-sensing image to scene class.
The planned dataset is RSICD, originally introduced by Lu et al. in
[Exploring Models and Data for Remote Sensing Image Caption Generation](https://arxiv.org/abs/1712.07835),
with the [original release](https://github.com/201528014227051/RSICD_optimal).
The candidate hosting source is [Kaggle](https://www.kaggle.com/datasets/tomtillo/satellite-image-caption-generation);
its compatibility with the original release and version are not yet verified.
License / usage terms: TO BE VERIFIED FROM ORIGINAL SOURCE.

An archive audit found 10,921 JPEGs, 10,921 metadata rows and 54,605 caption
records. Its CSV columns are `captions` and `filepath`: no explicit scene-class
field was found, and no documented label mapping has been verified. **A2 DATA
FOUNDATION: BLOCKED.** Do not infer classes from captions or filenames.
The hosted train/valid/test directories contain 8,734/1,094/1,093 rows;
these are not yet an approved canonical split. Image names and exact image
hashes did not overlap across those splits. Review source provenance, class
labels, and the split before preparing a shared manifest.

Planned baseline: Simple CNN. Planned modern model: ImageNet-pretrained ResNet18.
Controlled experiment: frozen backbone versus full fine-tuning. Primary metrics:
accuracy and macro-F1. Record training time, inference time and parameter count.
No model has been implemented in this task.

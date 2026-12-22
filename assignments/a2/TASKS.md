# A2 task board

Approval status: Pending. No experiments are claimed complete. Existing model code is a foundation to review, not a final submission. Original per-class filename lists now map all local image IDs; original release version/license, original-versus-mirror image byte identity and approval remain unresolved. Do not infer labels from captions or undocumented filenames.

Status vocabulary: **FOUNDATION IMPLEMENTED**, **REVIEW REQUIRED**, **PARTIAL**, **BLOCKED**, **NOT STARTED**, **COMPLETED**. A synthetic test does not by itself complete an assignment task.

## Ho?ng Thi?n Kim

### A2-KIM-01 ? — Dataset source and label verification

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a2-kim-data-baseline`
- **Status:** PARTIAL ? mapping verified; usage terms and full image provenance pending; existing code is a foundation where noted.
- **Priority:** Critical
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** scripts/download_rsicd.py, scripts/prepare_rsicd.py, scripts/validate_rsicd.py, src/datasets/rsicd.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** None; resolve first.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Priority: Critical

Inspect and verify:

- Original RSICD source.
- Hosted dataset source.
- Dataset version.
- Dataset usage terms/license.
- Original dataset compatibility.
- Authoritative scene-class labels.
- Image identifiers.
- Reliable mapping between images and classes.

Do not infer ground-truth labels from captions or use LLM-generated labels.

Filename or directory-based class extraction is acceptable only when its convention can be verified against authoritative dataset documentation.

If the current Kaggle mirror does not contain sufficient reliable classification labels, investigate an authoritative metadata source or a compatible dataset distribution.

Do not silently change the dataset or fabricate labels.

Primary files:

```text
scripts/download_rsicd.py
scripts/prepare_rsicd.py
scripts/validate_rsicd.py
src/datasets/rsicd.py
tests/test_rsicd.py
```

### A2-KIM-02 ? — Canonical manifest and split

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a2-kim-data-baseline`
- **Status:** PARTIAL ? source-matched split and extracted integrity validated; original image byte equivalence still unverified; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** scripts/prepare_rsicd.py, scripts/validate_rsicd.py, src/datasets/rsicd.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Complete and validate:

- Image-level manifest.
- Stable class-to-index mapping.
- Dataset integrity.
- Missing and corrupted image detection.
- Duplicate image detection.
- Cross-split image leakage detection.
- Extracted-file integrity.
- Deterministic train/validation/test protocol.

Prefer the existing hosted split if its suitability and provenance can be verified.

Otherwise propose a documented deterministic alternative.

The final split must be shared with A3.

Expected artifacts, subject to existing conventions:

```text
data/rsicd/processed/manifest.csv
data/rsicd/processed/validation_summary.json
data/rsicd/splits/hosted_split.json
```

Use the existing split filename unless there is a justified reason to replace it.

Do not commit raw datasets or large image archives.

### A2-KIM-03 ? — Exploratory Data Analysis

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a2-kim-data-baseline`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** assignments/a2/notebooks/eda.ipynb
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02 for class analysis.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary file:

```text
assignments/a2/notebooks/eda.ipynb
```

Complete and execute the existing notebook.

Required analysis:

- Dataset overview and verified sample counts.
- Number of scene classes.
- Class distribution.
- Class imbalance.
- Image dimensions.
- Representative scene images.
- Train/validation/test distribution.
- Dataset integrity and leakage checks.

Generate actual plots and observations.

Do not fabricate dataset statistics.

### A2-KIM-04 ? — Simple CNN baseline

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a2-kim-data-baseline`
- **Status:** PARTIAL — implementation and focused unit testing completed; real training and evaluation blocked pending dataset and experimental protocol approval.
- **Priority:** Normal
- **Existing implementation:** SimpleCNN reviewed and improved with batch normalization and dropout; the linear classifier interface is preserved. All five CNN-selected unit tests passed. No real-data experiment is claimed complete.
- **Primary files:** src/models/a2/simple_cnn.py, configs/a2/simple_cnn.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02 and approval for real training.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a2/simple_cnn.py
configs/a2/simple_cnn.yaml
```

Review the existing SimpleCNN implementation.

Reimplement or improve it if necessary.

Requirements:

- Simple and interpretable CNN baseline.
- Configurable class count.
- Correct input/output shapes.
- Raw classification logits.
- CrossEntropyLoss compatibility.
- Batch-size-one support.
- Shared training/evaluation integration.

**Implementation and test evidence**

- [x] Review and improve the SimpleCNN implementation.
- [x] Preserve configurable class count and the `nn.Linear` classifier interface.
- [x] Verify output shapes, including batch size one, and CrossEntropyLoss backward pass.
- [x] Verify optimizer parameter updates.
- [x] Pass all five CNN-selected unit tests.
- [ ] Verify shared training/evaluation integration with the approved RSICD data contract.
- [ ] Train and evaluate on the approved split.
- [ ] Export actual metrics, checkpoints and logs.

Test command: `python -m pytest -k "cnn" -v`

Observed result: **5 passed, 160 deselected in 5.28s.**

- `test_cnn_shapes_and_backward[1-48]`: PASSED
- `test_cnn_shapes_and_backward[2-64]`: PASSED
- `test_cnn_uses_configured_dropout`: PASSED
- `test_model_contract[cnn]`: PASSED
- `test_cnn_optimizer_step`: PASSED

These are focused unit-test results, not experimental performance metrics. Full-suite testing and real-data integration are not yet confirmed.

Train and evaluate the model after the dataset and experimental protocol are approved and ready.

Expected outputs:

```text
results/a2/simple_cnn/
checkpoints/a2/
logs/a2/
```

Follow existing output conventions.

### A2-KIM-05 ? — Dataset Proposal and reproducibility

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a2-kim-data-baseline`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** assignments/a2/README.md
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02 and course review.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary file:

```text
assignments/a2/README.md
```

Document:

- Problem definition.
- Dataset source/version/license.
- Input and output.
- Verified sample counts.
- Annotation and class information.
- Split and leakage-prevention protocol.
- Planned models.
- Evaluation metrics.
- Compute estimate.
- Subset rules, if applicable.
- Dataset approval status.
- Dataset preparation instructions.

Do not mark the proposal Approved without evidence.

## Ph?m H? Minh Khoa

### A2-KHOA-01 ? — ResNet18 implementation

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a2-khoa-resnet`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/models/a2/resnet18.py, configs/a2/resnet18_frozen.yaml, configs/a2/resnet18_finetune.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** None for review; A2-KIM-01/02 for real data.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a2/resnet18.py
configs/a2/resnet18_frozen.yaml
configs/a2/resnet18_finetune.yaml
```

Review the current ResNet18 implementation.

Reimplement or improve it when justified.

Verify:

- ImageNet-pretrained weights.
- Configurable classification head.
- Correct number of classes.
- Frozen-backbone behavior.
- BatchNorm behavior during frozen training.
- Trainable classifier.
- Full-fine-tuning behavior.
- Raw logits.
- Gradient flow.

Document the selected transfer-learning strategy.

### A2-KHOA-02 ? — Classification training pipeline

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a2-khoa-resnet`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/tasks/classification/trainer.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** Coordinate Antoine evaluator and shared core owners.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/tasks/classification/trainer.py
```

Supporting files, only when required:

```text
src/core/checkpoint.py
src/core/logger.py
tests/test_training.py
```

Review:

- Loss calculation.
- Optimizer configuration.
- Trainable parameter selection.
- Learning-rate handling.
- Training and validation loops.
- Checkpoint selection.
- Training time.
- Logging.
- Training history.

Reuse the existing classification infrastructure.

Do not create a separate A2 trainer if the current implementation is sufficient.

Maintain A1 compatibility.

### A2-KHOA-03 ? — Controlled transfer-learning experiment

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a2-khoa-resnet`
- **Status:** BLOCKED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** configs/a2/resnet18_frozen.yaml, configs/a2/resnet18_finetune.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02 and dataset approval.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Run two primary ResNet18 configurations:

1. Frozen backbone.
2. Full fine-tuning.

Hypothesis:

Full fine-tuning improves adaptation to remote-sensing imagery compared with frozen ImageNet features, potentially at increased training cost.

Changed factor:

Backbone freezing policy.

Fixed factors should include:

- Dataset split.
- Seed.
- Architecture.
- Image preprocessing.
- Augmentation.
- Optimizer family.
- Learning-rate policy.
- Training budget.
- Evaluation protocol.
- Checkpoint-selection rule.

If any factor must differ, explain the reason and avoid presenting the comparison as a strictly isolated experiment.

Use validation data for model selection.

Do not tune models using test results.

Expected outputs:

```text
results/a2/resnet18_frozen/
results/a2/resnet18_finetune/
checkpoints/a2/
logs/a2/
```

### A2-KHOA-04 ? — Training and compute analysis

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a2-khoa-resnet`
- **Status:** NOT STARTED; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** assignments/a2/notebooks/training_analysis.ipynb (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KHOA-03 actual logs.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Create:

```text
assignments/a2/notebooks/training_analysis.ipynb
```

Analyze:

- Training and validation loss.
- Training and validation performance.
- Convergence.
- Overfitting.
- Best epoch.
- Training time.
- Total parameters.
- Trainable parameters.
- Training-cost differences.
- Frozen versus full-fine-tuning trade-offs.

Use actual experiment logs.

Coordinate inference-time measurements with Antoine.

## Antoine Ansou Wu

### A2-ANTOINE-01 ? — Evaluation pipeline

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a2-antoine-analysis`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/tasks/classification/evaluator.py, src/tasks/classification/metrics.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** Coordinate Khoa trainer and Kim data IDs.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/tasks/classification/evaluator.py
src/tasks/classification/metrics.py
```

Review and improve:

- Accuracy.
- Macro-F1.
- Correct loss aggregation.
- Parameter counting.
- Inference timing.
- Evaluation mode.
- Prediction collection.
- Per-class performance.

Implement prediction export where currently missing.

Predictions should preserve:

```text
image_id
y_true
y_pred
confidence
```

Include logits or probabilities when useful and practical.

Do not rely only on implicit dataloader ordering to align samples across experiments.

Maintain compatibility with A1.

### A2-ANTOINE-02 ? — Quantitative comparison

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a2-antoine-analysis`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** results/a2/comparison.csv, results/a2/per_class_metrics.csv (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-04 and A2-KHOA-03 actual runs.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Compare:

- Simple CNN.
- ResNet18 Frozen.
- ResNet18 Full Fine-tuning.

Required metrics:

- Accuracy.
- Macro-F1.
- Per-class precision, recall and F1.
- Total/trainable parameter counts.
- Training time.
- Inference time.

Coordinate training-time information with Kim and Khoa.

Expected output locations:

```text
results/a2/comparison.csv
results/a2/per_class_metrics.csv
```

Use the actual repository's result conventions.

Do not create fabricated placeholder results.

### A2-ANTOINE-03 ? — Qualitative and error analysis

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a2-antoine-analysis`
- **Status:** NOT STARTED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** assignments/a2/notebooks/error_analysis.ipynb (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-ANTOINE-01/02 predictions.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Create:

```text
assignments/a2/notebooks/error_analysis.ipynb
```

Required analysis:

- Confusion matrices.
- Per-class performance.
- Correct prediction examples.
- Incorrect prediction examples.
- Difficult but correctly classified examples.
- Most confused scene classes.
- CNN versus ResNet error differences.
- Frozen versus fine-tuned error differences.
- Error groups.
- Error frequencies where measurable.
- Plausible causes supported by examples.
- Possible improvements.

The discussion must consider performance, model representations and computational trade-offs.

Do not declare a model superior based solely on accuracy.

## Shared Integration

- Kim owns `src/datasets/rsicd.py`, dataset registry, dataset scripts and dataset tests; integrate verified A2 labels/manifest/split into dev before A3 data integration.
- Khoa owns classification and multimodal trainers; Antoine owns both evaluators and classification metrics. Coordinate batch contracts and shared metrics; do not create duplicate trainers.
- Coordinate edits to model registry, train/evaluate entry points, core config/checkpoint/logger, dependency files, root README, AI disclosure and landing page. Model test files are shared: split tests only when useful; avoid duplicate tests.
- A2 batch: image, label, stable image ID when evaluating. A3 batch: image, caption, label, image ID, caption ID; collation yields input IDs and attention mask. Current dataset returns raw text; trainer expects token tensors. No caption-derived labels or cross-split image/caption leakage.
- Use one verified source, class mapping, image-level manifest and split across A2/A3. Repeated generic caption strings alone do not prove image leakage. Keep original caption text and audit label overlap.
- Default planned seed 42. Record experiment ID, assignment, model/config, dataset version/split, seed, hardware/software, training history, best checkpoint/epoch/selection rule, accuracy, macro-F1, times, parameter counts, predictions with stable IDs, and commit/tag. Use validation for selection; do not tune on test.
- Phase 1: Kim resolves provenance, license, labels, manifest, split and integrity while others review models and use synthetic tests. Phase 2: merge A2 data into dev, update A3 branches, integrate tokenization. Phase 3: after proposal approval run A2 CNN/frozen/fine-tuned and A3 image/text/concat/gated. Phase 4: training, errors, ablation and compute analyses. Phase 5: deliverables and final review.

## Final Deliverables and Handbook Checks

- Dataset Proposal and approval: **Pending**. Verify source, version and usage terms. Classification requires at least five classes and 5,000 training samples for A2, and approximately 5,000 aligned pairs for A3, unless an exception is approved; verify against the official handbook and proposal.
- Complete EDA, leakage-aware split, metrics (accuracy and macro-F1), quantitative/qualitative evaluation, errors, compute analysis and reproduction. A2 needs a simple baseline, pretrained model and controlled experiment. A3 needs genuine modality alignment, pair quality, missing modalities, text length, unimodal baselines, simple/improved fusion, controlled ablation and modality support/conflict analysis.
- Deliver assignment page, source, approved proposal, report, slides, video, checkpoints or reconstruction instructions, accurate AI disclosure and LMS submission. No approval, results or submission are claimed.

**Report ownership:** Kim ? problem, proposal/data, EDA, preparation/split/leakage, CNN and reproduction; Khoa ? ResNet/transfer, setup, training, controlled experiment and training cost; Antoine ? metrics, comparison, per-class/qualitative results, errors and inference cost; all ? discussion, limitations, conclusion, slides and video.

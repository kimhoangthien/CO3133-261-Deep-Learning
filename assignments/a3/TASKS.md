# A3 task board

Approval status: Pending. No experiments are claimed complete. Existing model code is a foundation to review, not a final submission. The local mirror has no verified class labels; source/version/license, mapping, extracted-image integrity and approval remain unresolved. Do not infer labels from captions or undocumented filenames.

Status vocabulary: **FOUNDATION IMPLEMENTED**, **REVIEW REQUIRED**, **PARTIAL**, **BLOCKED**, **NOT STARTED**, **COMPLETED**. A synthetic test does not by itself complete an assignment task.

## Ho?ng Thi?n Kim

### A3-KIM-01 ? — Multimodal dataset integration

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a3-kim-image-data`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/datasets/rsicd.py, src/datasets/registry.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02 shared manifest and split; coordinate tokenizer with Khoa.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/datasets/rsicd.py
src/datasets/registry.py
```

Proposed supporting file, if no equivalent exists:

```text
src/datasets/multimodal_collate.py
```

Reuse the verified A2 canonical manifest and split.

Do not introduce a separate incompatible dataset.

Complete:

- Image-caption alignment.
- Caption selection policy.
- Stable image and caption identifiers.
- Tokenizer initialization.
- Text tokenization.
- Batch collation.
- Attention-mask handling.
- Missing-caption handling.
- Multimodal dataset registry integration.

Tokenization must remain outside the neural-network model.

The existing dataset currently returns raw text, while the multimodal trainer expects token tensors.

Resolve that interface mismatch.

Expected conceptual batch:

```python
{
    "image": image_tensor,
    "input_ids": token_ids,
    "attention_mask": attention_mask,
    "label": labels,
    "image_id": image_ids,
    "caption_id": caption_ids,
}
```

Retain raw caption text when needed for qualitative analysis.

Adapt the exact implementation to the existing repository contracts.

### A3-KIM-02 ? — Multimodal EDA and pair validation

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a3-kim-image-data`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** assignments/a3/notebooks/multimodal_eda.ipynb
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-KIM-01; labels for class plots.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary file:

```text
assignments/a3/notebooks/multimodal_eda.ipynb
```

Complete and execute:

- Number of unique images.
- Number of image-caption pairs.
- Captions per image.
- Missing-modality rate.
- Caption length distribution.
- Duplicate caption analysis.
- Representative image-caption pairs.
- Pair-quality assessment.
- Class distribution.
- Cross-split leakage analysis.

All captions belonging to the same image must remain in the same split.

Repeated caption strings should be investigated, but do not automatically treat generic repeated captions as proof of image-level leakage.

### A3-KIM-03 ? — Caption-label overlap audit

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a3-kim-image-data`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** scripts/validate_rsicd.py, assignments/a3/notebooks/multimodal_eda.ipynb
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01 authoritative labels.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Inspect whether captions explicitly reveal target scene classes.

Measure:

- Overall exact class-name overlap.
- Per-class overlap.
- Representative examples.
- Obvious label-derived text, if present.

Expected artifact:

```text
data/rsicd/processed/caption_label_overlap.csv
```

Distinguish legitimate semantic descriptions from artificial target-label leakage.

Do not silently alter captions.

If overlap creates a significant shortcut-learning concern, document it and propose a controlled robustness experiment.

Coordinate with Antoine for analysis.

### A3-KIM-04 ? — Image encoder and image-only baseline

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a3-kim-image-data`
- **Status:** BLOCKED; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** src/models/a3/image_encoder.py, configs/a3/image_only.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02, approval and A3-KIM-01 for real training.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a3/image_encoder.py
configs/a3/image_only.yaml
```

Review or reimplement the current image encoder if needed.

Verify:

- Visual backbone.
- Pretrained initialization.
- Embedding extraction.
- Projection dimensions.
- Freezing/fine-tuning policy.
- Gradient flow.

Train and evaluate the image-only baseline under the A3 experimental protocol.

An A2 checkpoint may be reused when compatible with the same training split and preprocessing.

Do not reuse a model selected through test-set performance.

Document whether the image encoder is initialized from ImageNet, an A2 checkpoint or another verified source.

### A3-KIM-05 ? — Dataset Proposal and reproducibility

- **Owner:** Ho?ng Thi?n Kim
- **Feature branch:** `feature/a3-kim-image-data`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** assignments/a3/README.md
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A2-KIM-01/02, A3-KIM-01/02 and approval.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary file:

```text
assignments/a3/README.md
```

Document:

- Multimodal task.
- Image and text modalities.
- Dataset source/version/license.
- Number of paired samples.
- Pair validity.
- Split and leakage-prevention protocol.
- Caption selection/tokenization.
- Missing-modality policy.
- Planned models.
- Metrics.
- Compute estimate.
- Dataset approval status.
- Reproduction instructions.

## Ph?m H? Minh Khoa

### A3-KHOA-01 ? — Text encoder and text-only baseline

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a3-khoa-training`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/models/a3/text_encoder.py, configs/a3/text_only.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** Coordinate tokenization with Kim; A3-KIM-01 for real training.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a3/text_encoder.py
configs/a3/text_only.yaml
```

Review the existing DistilBERT-compatible text encoder.

Reimplement or improve it if justified.

Verify:

- Pretrained model initialization.
- Input IDs.
- Attention masks.
- Embedding extraction and pooling.
- Projection dimensions.
- Frozen/fine-tuning support.
- Gradient flow.
- Text-only classification.

Coordinate tokenizer/model compatibility with Kim.

Train and evaluate the text-only baseline after data integration.

### A3-KHOA-02 ? — Multimodal training pipeline

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a3-khoa-training`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/tasks/multimodal/trainer.py, tests/test_multimodal_training.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-KIM-01 for real batches; coordinate Antoine evaluator.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/tasks/multimodal/trainer.py
tests/test_multimodal_training.py
```

Review and complete the existing trainer.

Support:

- Image-only training.
- Text-only training.
- Concatenation fusion.
- Gated fusion.

Ensure:

- Correct modality-specific input handling.
- Correct classification loss.
- Optimizer configuration.
- Encoder freezing policies.
- Gradient flow.
- Validation loop.
- Checkpoint selection.
- Logging.
- Training history.
- Timing.

Use CrossEntropyLoss for scene classification.

Document the overall loss and whether separate modality-specific losses are used.

Do not introduce auxiliary losses without justification.

### A3-KHOA-03 ? — Controlled experiment execution

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a3-khoa-training`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** configs/a3/image_only.yaml, configs/a3/text_only.yaml, configs/a3/concat_fusion.yaml, configs/a3/gated_fusion.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** Approved data, A3-KIM-01, reviewed image/text/fusion modes.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Coordinate execution of the four required configurations:

```text
configs/a3/image_only.yaml
configs/a3/text_only.yaml
configs/a3/concat_fusion.yaml
configs/a3/gated_fusion.yaml
```

Kim owns the image-only implementation.

Khoa owns the text-only implementation and training protocol.

Antoine owns the fusion implementations.

Khoa coordinates consistent experiment execution across all four modes.

Control:

- Dataset split.
- Evaluation sample identity.
- Caption selection policy.
- Seed.
- Training budget.
- Compatible encoder initialization.
- Encoder freezing/fine-tuning policies.
- Metrics.
- Checkpoint-selection rule.

For fusion comparisons, keep image/text encoders and other relevant factors consistent wherever possible.

Do not run unapproved main experiments.

Expected outputs:

```text
results/a3/
checkpoints/a3/
logs/a3/
```

### A3-KHOA-04 ? — Training and compute analysis

- **Owner:** Ph?m H? Minh Khoa
- **Feature branch:** `feature/a3-khoa-training`
- **Status:** NOT STARTED; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** assignments/a3/notebooks/training_analysis.ipynb (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-KHOA-03 actual logs.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Create:

```text
assignments/a3/notebooks/training_analysis.ipynb
```

Analyze:

- Training and validation histories.
- Convergence.
- Overfitting.
- Total/trainable parameters.
- Training time.
- Best epoch.
- Computational overhead of multimodal fusion.
- Unimodal versus multimodal training cost.

Coordinate inference-cost measurements with Antoine.

## Antoine Ansou Wu

### A3-ANTOINE-01 ? — Simple fusion baseline

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a3-antoine-multimodal`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/models/a3/concat_fusion.py, configs/a3/concat_fusion.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** None for synthetic review; A3-KIM-01 and approval for experiments.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a3/concat_fusion.py
configs/a3/concat_fusion.yaml
```

Review or reimplement the existing concatenation fusion.

Expected method:

Image embedding + text embedding → concatenation → MLP → classification logits.

Verify:

- Embedding dimensions.
- Feature projection.
- Classification head.
- Gradient flow.
- Batch-size-one behavior.

Keep it sufficiently simple to act as the baseline fusion architecture.

### A3-ANTOINE-02 ? — Improved fusion

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a3-antoine-multimodal`
- **Status:** REVIEW REQUIRED; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/models/a3/gated_fusion.py, src/models/a3/multimodal_classifier.py, configs/a3/gated_fusion.yaml
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-ANTOINE-01 and Khoa/Kim encoder coordination.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary files:

```text
src/models/a3/gated_fusion.py
configs/a3/gated_fusion.yaml
src/models/a3/multimodal_classifier.py
```

Review or reimplement gated fusion.

Expected approach:

- Project both modalities to compatible representations.
- Learn a gating mechanism.
- Combine modality features using learned weights.
- Produce scene-classification logits.

An alternative improved fusion design is allowed if justified and feasible within the assignment scope.

Do not introduce an unnecessarily large architecture.

Verify:

- Gate behavior.
- Numerical stability.
- Gradient flow.
- Shape compatibility.
- Four-mode classifier integration.

Train and evaluate the two fusion models in coordination with Khoa.

### A3-ANTOINE-03 ? — Multimodal evaluation

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a3-antoine-multimodal`
- **Status:** PARTIAL; existing code is a foundation where noted.
- **Priority:** High
- **Existing implementation:** Foundation/scaffold exists; review and validate against this task.
- **Primary files:** src/tasks/multimodal/evaluator.py
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-KIM-01 stable image/caption IDs; coordinate Khoa.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Primary file:

```text
src/tasks/multimodal/evaluator.py
```

Complete prediction export with:

```text
image_id
caption_id
y_true
y_pred
confidence
model_name
```

Preserve the same evaluation sample identities across all four modes.

Use stable identifiers rather than assuming dataloader order is sufficient.

Compare:

- Image-only.
- Text-only.
- Concatenation fusion.
- Gated fusion.

Report:

- Accuracy.
- Macro-F1.
- Per-class metrics.
- Total/trainable parameters.
- Training time.
- Inference time.

Expected artifacts:

```text
results/a3/comparison.csv
results/a3/per_class_metrics.csv
```

### A3-ANTOINE-04 ? — Controlled ablation

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a3-antoine-multimodal`
- **Status:** BLOCKED; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** configs/a3/, results/a3/ (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-KHOA-03 and A3-ANTOINE-03 predictions.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Prepare the mandatory modality/fusion comparison.

Evaluate:

1. Image-only versus text-only.
2. Unimodal versus multimodal.
3. Concatenation versus gated fusion.

For each experiment, document:

- Hypothesis.
- Changed factor.
- Fixed factors.
- Metrics.
- Decision criterion.
- Actual result.
- Interpretation.

The comparison should isolate modality contributions or fusion-design differences where possible.

If caption-label overlap requires a robustness experiment, coordinate with Kim and Khoa.

Do not conceal or fabricate results when fusion fails to outperform a unimodal baseline.

### A3-ANTOINE-05 ? — Modality support/conflict and error analysis

- **Owner:** Antoine Ansou Wu
- **Feature branch:** `feature/a3-antoine-multimodal`
- **Status:** NOT STARTED; existing code is a foundation where noted.
- **Priority:** Normal
- **Existing implementation:** Dependent on the work listed below; no completed result claimed.
- **Primary files:** assignments/a3/notebooks/error_analysis.ipynb (future)
- **Supporting files:** assignment README, existing tests and configs; coordinate shared files listed below.
- **Dependencies:** A3-ANTOINE-03/04 predictions and A3-KIM-03 overlap audit.
- **Expected output:** documented and tested deliverables in the required work below; actual results only when available.
- **Definition of Done:** complete and verify every applicable requirement below, record evidence and blockers, and preserve A1 compatibility.

**Required work**

Create:

```text
assignments/a3/notebooks/error_analysis.ipynb
```

Analyze:

- Image correct, text incorrect.
- Image incorrect, text correct.
- Both unimodal models correct.
- Both unimodal models incorrect.
- Fusion fixes image-only errors.
- Fusion fixes text-only errors.
- Fusion introduces new errors.
- Cases involving ambiguous visual evidence.
- Cases involving incomplete or misleading captions.
- Modality support.
- Modality conflict.
- Per-class multimodal performance.
- Caption-label overlap and shortcut-learning concerns.

Include representative image-caption examples with actual predictions.

Report frequencies where measurable.

Explain why multimodal performance improves or fails to improve.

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

**Report ownership:** Kim ? data, alignment, EDA, tokenization, image encoder/baseline and reproduction; Khoa ? text encoder/baseline, training, setup and training cost; Antoine ? fusion, comparison, ablation, support/conflict, errors and inference cost; all ? discussion, limitations, conclusion, slides and video.

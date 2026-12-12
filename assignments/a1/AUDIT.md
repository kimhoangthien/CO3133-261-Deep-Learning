# Assignment 1 evidence audit

Review of the integrated tree at `b05ef59`, 13 December 2026. The referenced
`handbook-ene.pdf` was not found in the repository; the requirement and rubric
descriptions supplied in the task are therefore the provisional reference, not
independently verified handbook section citations. PASS denotes evidence for the
stated scope, not final submission readiness. Local results and checkpoints are
ignored by Git and must be preserved or published separately.

| Requirement (rubric weight) | Reference / status | Evidence and remaining work | Priority |
| --- | --- | --- | --- |
| Dataset, split and preprocessing (15%) | Brief §6; PASS | `src/datasets/fashion_mnist.py`: official test, seeded random non-stratified train/validation split, 54,000/6,000/10,000, fixed 0.5 normalization; no augmentation. Verify dataset license and source version. | Medium |
| EDA and representative samples (15%) | Brief §§6,11; PARTIAL | `notebooks/eda.ipynb` and local `results/a1/integration-review/eda.executed.ipynb`; reconcile findings and publish figures. | High |
| Data and training pipeline (15%) | Brief §8; PARTIAL | Shared loaders, trainer and evaluator exist; tests pass. Independently reproduce runs and investigate the earlier nonfinite MLP attempt. | High |
| Five implementations (30%) | Brief §7; PARTIAL | All five are registered in `src/models/registry.py`; Linear, MLP, CNN, LSTM and Transformer sources exist. CNN accepts `dropout_rate` without applying it; its module and config contain stale skeleton comments. Explicit CNN/Transformer behavioral tests needed. | High |
| Controlled five-model experiments (20%) | Brief §§8–10; MISSING | Local full-data Linear and MLP only; no CNN/RNN/Transformer checkpoints or full runs found. Train these with retained configs, split metadata, logs and validation-selected checkpoints. | Critical |
| Metrics and compute (20%) | Brief §10; PARTIAL | Linear/MLP local evaluation JSON contains accuracy, Macro-F1, parameter count, confusion matrix and timing. Timing is a single un-warmed CPU measurement; repeat consistently for all models. | High |
| Training curves and qualitative analysis (10%) | Brief §§10–12; PARTIAL | Two local histories and confusion matrices exist; five-model curves, prediction examples and error analysis are missing. | High |
| Reproducibility (10%) | Brief §§8,20; PARTIAL | Saved metadata and checkpoint hashes exist in local integration review; ignored artifacts are not accessible to a clean checkout. Retain artifacts, commit provenance and environment and reproduce. | High |
| Website (10%) | Brief §§15–19; PARTIAL | Existing pages need reconciliation with integrated state and five-model evidence. Validate published deployment and links. | High |
| Report, slides, video and LMS submission (10%) | Brief §§13,20; MISSING | No verified final deliverables or submission record. | Critical |
| Ablation | Brief §12; optional / NOT APPLICABLE | Recommended, not required; defer until mandatory comparison. | Low |

The local historical Linear and MLP runs used the same ordered split hash
`fe639a0534bdcc0b5427f37a5b89b2a8755a9104a055a0bbfdc037537b439360`, seed 42,
batch 64, ten epochs and Adam at 0.001. Best validation accuracy selects the
checkpoint, with the first maximum retained. They ran on CPU; the recorded
environment is Python 3.12.7, PyTorch 2.14.0+cpu, torchvision 0.29.0+cpu and an
AMD64 Family 23 Model 96 processor. Training time includes validation and
checkpoint writes; inference timing sums forward passes, includes the first
pass and excludes data loading/transfers. These single measurements do not
establish a reliable speed ranking.

| Model | Source / representation | Full test accuracy | Macro-F1 | Parameters | Fit seconds | Inference ms/sample | Best epoch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | `src/models/a1/linear.py`; flattened pixels, linear logits | 0.8406 | 0.839342 | 7,850 | 192.199 | 0.003811 | 10 |
| MLP | `src/models/a1/mlp.py`; flattened pixels, nonlinear hidden layer | 0.8759 | 0.875494 | 101,770 | 171.455 | 0.006577 | 10 |
| CNN | `src/models/a1/cnn.py`; convolutions and pooling | unavailable | unavailable | not measured | unavailable | unavailable | unavailable |
| LSTM | `src/models/a1/rnn.py`; 28 row timesteps, final hidden state | unavailable | unavailable | not measured | unavailable | unavailable | unavailable |
| Transformer | `src/models/a1/transformer.py`; row tokens, projection, position, attention, CLS | unavailable | unavailable | not measured | unavailable | unavailable | unavailable |

The two results come from local `results/a1/{linear,mlp}/{training,evaluation}.json`
and `checkpoints/a1/{linear,mlp}/best.pt`; these are ignored, not published.
The historical integration review records base commit `64e3912d417a760b3e4db82c00783611b2d49567`
plus then-uncommitted guard changes, so that commit alone is not a complete source
snapshot. Do not select runs by test accuracy. The MLP exceeds Linear on these
two observed metrics, but one run per architecture does not establish a general
ranking. CNN locality and weight sharing, recurrent row ordering and Transformer
attention/position are architectural biases, not experimentally established
advantages in this repository yet.

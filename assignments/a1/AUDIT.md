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

## Follow-up: CNN full-data run (14 December 2026)

A new CPU run from commit `dbcdc96` applied the configured CNN dropout in the classification head. It used seed 42, the original 54,000/6,000/10,000 split (`fe639a0534bdcc0b5427f37a5b89b2a8755a9104a055a0bbfdc037537b439360`), batch size 64, Adam at 0.001 and ten epochs. The best validation checkpoint was epoch 9; test accuracy was 0.9162 and macro-F1 was 0.916139, with 421,642 parameters. Full resolved configuration, history, evaluation and checkpoint hash are retained in `evidence/cnn_full_run.json`; the checkpoint itself is local and ignored. The recorded 523.117 seconds include training, validation and checkpoint writes. The single un-warmed CPU inference measurement must not be used as a controlled speed comparison.

The current MLP source uses two hidden layers and 235,146 parameters; the retained earlier MLP result is for a different one-hidden-layer model. A separate `mlp_final` configuration preserves that history. The remaining five-model comparison, warm-up benchmarks, prediction examples and error analysis are still pending. The local PyTorch build is CPU-only despite a detected GTX 1650 Ti.

The current MLP completed ten epochs on the same split and selected epoch 10. It achieved 0.8827 accuracy and 0.882673 macro-F1 with 235,146 parameters. See `evidence/mlp_final_run.json` for the configuration, history, test evaluation and checkpoint hash. This replaces the older MLP result for comparison with the current implementation; the historical artifacts remain preserved locally.

The LSTM full-data run selected epoch 10 and achieved 0.8875 accuracy and 0.887759 macro-F1, with 82,186 parameters. See `evidence/rnn_full_run.json` for the configuration, history, test evaluation and checkpoint hash.

The Transformer full-data run selected epoch 10 and achieved 0.8815 accuracy and 0.880607 macro-F1, with 69,642 parameters. Its configuration, history, evaluation and checkpoint hash are in `evidence/transformer_full_run.json`. The historical Linear result was re-evaluated with the current model and reproduced its recorded confusion matrix; its source snapshot remains incomplete. `evidence/linear_historical_run.json` preserves the known runtime and provenance.

All five evaluations match the same recorded split hash and their indexed prediction exports; see `evidence/comparison.csv`, `per_class_metrics.csv`, `error_overlap.json`, `selected_examples.csv`, and the executed error-analysis notebook. The five models share 403 test errors. CNN corrected 957 of Linear's errors, though it has separate errors of its own. The forward benchmark used CPU, one thread, batch 64, ten warm-up and 50 measured batches, after training stopped. Fit times include validation/checkpoint writing and were collected under differing background activity. One seed and incomplete historical Linear source provenance limit conclusions.

The CNN head now applies its configured dropout; a regression test verifies its value and train/evaluation mode. Remaining work: independently reproduce all runs; review report, slides, video, AI disclosure and submission; verify the website at the requested viewport widths; compile and visually inspect the LaTeX report. The official handbook PDF was unavailable in this checkout.

Final validation: `uv sync --locked` and `uv run python -m compileall src scripts` passed; `uv run pytest` passed 90 tests and targeted model/training/evaluation tests passed 43. Local HTML links, assets and report input files resolved, and report and website values matched the consolidated CSV. Local HTTP requests returned 200 for the overview, A1 page and sampled assets. Browser and native computer-use services were unavailable, so viewport rendering was not verified. The A1 report build stopped because `latexmk` was absent; XeLaTeX was also not on PATH.

A new `linear_final` full-data run at commit `a44e5c7` removes the historical source-snapshot uncertainty from the current comparison. It selected epoch 10 and reproduced 0.8406 accuracy and 0.839342 macro-F1; its configuration, full history, evaluation and checkpoint hash are in `evidence/linear_final_run.json`. All five warmed benchmarks and the consolidated tables were regenerated after training stopped. The original historical artifacts remain preserved.

## 14 December 2026: report writing

The modular A1 report now contains the five-model narrative, source references and tracked figures. The build was attempted but `latexmk` was unavailable; no compiled or visually inspected PDF is claimed. Team review of attribution and report claims remains outstanding. Earlier audit notes are historical snapshots.

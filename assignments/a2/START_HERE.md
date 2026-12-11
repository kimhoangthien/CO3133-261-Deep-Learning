# A2 ? Start here

## Overview

Remote Sensing Scene Classification: image ? scene class; compare Simple CNN, frozen ResNet18 and fully fine-tuned ResNet18. Accuracy and macro-F1 are primary metrics; report per-class performance, errors, training/inference time and parameter counts. RSICD or a verified compatible distribution is planned; source/version/license and scene labels remain unverified, approval is pending, and the hosted split is not yet approved. Existing models and synthetic tests are foundation implementations requiring member review; no final runs are claimed. A3 tokenization/batch integration is missing.

Read [TASKS.md](TASKS.md) for full task requirements, dependencies, files, expected outputs, and individual definitions of done, and [MODELS.md](MODELS.md) for existing architecture. The same verified manifest, class mapping and image-level split must serve both assignments. Do not infer labels from captions or split captions from one image across partitions.

## Setup

From the existing repository, use `uv sync --locked`. The branch commands below use a local branch if present; otherwise the tracking form creates it from the corresponding remote branch. Ensure your working tree is clean before switching.

## Kim

- **Branch:** `feature/a2-kim-data-baseline`
- **Tasks:** A2-KIM-01?05
- **Inspect and improve:** scripts/download_rsicd.py, scripts/prepare_rsicd.py, scripts/validate_rsicd.py, src/datasets/rsicd.py, tests/test_rsicd.py, assignments/a2/notebooks/eda.ipynb, src/models/a2/simple_cnn.py.
- **Order and dependencies:** Verify source/labels/license first; finalize manifest and split, then EDA and CNN review. Train only after approval.
- **Definition of Done:** Authoritative labels, finalized dataset/split, executed EDA, tested/trained CNN and reproducible proposal.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a2-kim-data-baseline
# If it is not local instead:
# git switch --track origin/feature/a2-kim-data-baseline
```

## Khoa

- **Branch:** `feature/a2-khoa-resnet`
- **Tasks:** A2-KHOA-01?04
- **Inspect and improve:** src/models/a2/resnet18.py, configs/a2/resnet18_frozen.yaml, configs/a2/resnet18_finetune.yaml, src/tasks/classification/trainer.py.
- **Order and dependencies:** Review ResNet/frozen BatchNorm and shared trainer with synthetic tests; wait for approved data, then run controlled experiments and analyze logs.
- **Definition of Done:** Reviewed models and trainer, two reproducible runs, checkpoints, training curves and cost analysis.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a2-khoa-resnet
# If it is not local instead:
# git switch --track origin/feature/a2-khoa-resnet
```

## Antoine

- **Branch:** `feature/a2-antoine-analysis`
- **Tasks:** A2-ANTOINE-01?03
- **Inspect and improve:** src/tasks/classification/evaluator.py, src/tasks/classification/metrics.py, tests/test_evaluation.py.
- **Order and dependencies:** Review metrics, add stable-ID prediction export; after Kim/Khoa runs compare models and execute error analysis.
- **Definition of Done:** Correct per-sample evaluation, three-model comparison, qualitative errors and inference cost.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a2-antoine-analysis
# If it is not local instead:
# git switch --track origin/feature/a2-antoine-analysis
```

## Shared contract and handoff

A2 consumes an image and label, with a stable image ID for evaluation. A3 consumes an image, caption, label, image ID and caption ID; collation must produce `input_ids` and `attention_mask` for the existing trainer. A2 data verification and the canonical split precede A3 data integration. Default seed is 42 unless the approved protocol differs. Preserve configuration, source/version/split, hardware/software, metrics, timings, checkpoints and stable prediction IDs for each run.

Use the shared trainers, evaluators and metrics; coordinate changes to `src/models/registry.py`, `src/train.py`, `src/evaluate.py`, `src/core/`, `pyproject.toml`, `uv.lock`, root README, `AI_USAGE.md` and `docs/index.html`. Keep A1 behavior intact. Training and evaluation ownership is separated in the task board.

Before handoff: run relevant tests, document implementation choices and blockers, inspect `git status`, `git diff`, and `git diff --check`; stage only your reviewed files, commit and push your assigned branch, then open a pull request into `dev`. Fetch and, only on a clean feature branch when rewriting it is appropriate, use `git rebase origin/dev`; if already pushed, update it with `git push --force-with-lease`. Never force-push `main` or `dev`. Remove TODOs only after completion and verification. Record actual AI use in `AI_USAGE.md` and the applicable assignment report/page.

## Find ownership annotations

```sh
git grep -n "TODO(A2, Kim)"
git grep -n "TODO(A2, Khoa)"
git grep -n "TODO(A2, Antoine)"
git grep -n "TODO(A3, Kim)"
git grep -n "TODO(A3, Khoa)"
git grep -n "TODO(A3, Antoine)"
git grep -n "TODO(A23-INTEGRATION)"
```

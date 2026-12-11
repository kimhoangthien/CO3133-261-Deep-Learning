# A3 ? Start here

## Overview

Multimodal Remote Sensing Scene Classification: aligned image + caption ? scene class; compare image-only, text-only, concat and gated fusion. Accuracy and macro-F1 are primary metrics; report per-class performance, errors, training/inference time and parameter counts. RSICD or a verified compatible distribution is planned; source/version/license and scene labels remain unverified, approval is pending, and the hosted split is not yet approved. Existing models and synthetic tests are foundation implementations requiring member review; no final runs are claimed. A3 tokenization/batch integration is missing.

Read [TASKS.md](TASKS.md) for full task requirements, dependencies, files, expected outputs, and individual definitions of done, and [MODELS.md](MODELS.md) for existing architecture. The same verified manifest, class mapping and image-level split must serve both assignments. Do not infer labels from captions or split captions from one image across partitions.

## Setup

From the existing repository, use `uv sync --locked`. The branch commands below use a local branch if present; otherwise the tracking form creates it from the corresponding remote branch. Ensure your working tree is clean before switching.

## Kim

- **Branch:** `feature/a3-kim-image-data`
- **Tasks:** A3-KIM-01?05
- **Inspect and improve:** src/datasets/rsicd.py, src/datasets/registry.py, assignments/a3/notebooks/multimodal_eda.ipynb, src/models/a3/image_encoder.py.
- **Order and dependencies:** First merge verified A2 data into dev; integrate aligned IDs, tokenizer/collation, audit captions and review image-only baseline.
- **Definition of Done:** Aligned tokenized batches, executed EDA/overlap audit, reviewed image baseline and reproducible proposal.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a3-kim-image-data
# If it is not local instead:
# git switch --track origin/feature/a3-kim-image-data
```

## Khoa

- **Branch:** `feature/a3-khoa-training`
- **Tasks:** A3-KHOA-01?04
- **Inspect and improve:** src/models/a3/text_encoder.py, src/tasks/multimodal/trainer.py, tests/test_multimodal_training.py.
- **Order and dependencies:** Review text encoder and trainer with synthetic inputs; coordinate tokenizer with Kim, then execute controlled four-mode runs after approval.
- **Definition of Done:** Reviewed text baseline and trainer, reproducible four-mode runs, logs/checkpoints and cost analysis.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a3-khoa-training
# If it is not local instead:
# git switch --track origin/feature/a3-khoa-training
```

## Antoine

- **Branch:** `feature/a3-antoine-multimodal`
- **Tasks:** A3-ANTOINE-01?05
- **Inspect and improve:** src/models/a3/concat_fusion.py, src/models/a3/gated_fusion.py, src/models/a3/multimodal_classifier.py, src/tasks/multimodal/evaluator.py.
- **Order and dependencies:** Review fusion and ID-preserving evaluation with synthetic data; after runs compare modes and analyze support/conflict.
- **Definition of Done:** Tested fusion, traceable predictions, ablation, actual examples and inference cost.
- **Do not change without coordination:** other members' model modules; shared dataset, registries, entry points, core utilities, dependency files and the other task's trainer/evaluator. See task board ownership.
- **Validation:** `uv run python -m compileall src scripts`, `uv run pytest`; use focused `uv run pytest tests/test_rsicd.py`, `tests/test_a2_models.py`, `tests/test_a3_models.py`, or `tests/test_multimodal_training.py` as relevant. No final-data run until dataset approval and integration.
- **Expected outputs:** see each task's primary files and output locations; use actual checkpoints/results, never placeholders.

```sh
git fetch origin
git switch feature/a3-antoine-multimodal
# If it is not local instead:
# git switch --track origin/feature/a3-antoine-multimodal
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

# CO3133 — Deep Learning and Its Applications

Ho Chi Minh City University of Technology – VNU-HCM
Faculty of Computer Science and Engineering
Semester **261** · Instructor **Lê Thành Sách**

One repository grows from **shared foundation → A1 → A2 → A3**.
Group G-08; confirmed team ownership is in [Assignment 1 tasks](assignments/a1/TASKS.md).
Repository: https://github.com/kimhoangthien/CO3133-261-Deep-Learning

## Architecture and current status

- `src/core`: task-independent YAML, seeds, devices, logs and checkpoints.
- `src/datasets`: dataset factories; Fashion-MNIST implemented.
- `src/models`: small factory registry with assignment-specific models.
- `src/tasks`: task-owned batch handling, objectives, training and evaluation.
- `src/train.py`, `src/evaluate.py`: common entry points dispatch to a task.
- `assignments`: notes, notebooks and analysis; reusable code stays in `src`.
- `docs`: plain HTML/CSS GitHub Pages website; no build step or JavaScript needed.

**A1:** Linear, MLP, CNN, row-sequence LSTM and Transformer are registered. Full-data test results are available for all five architectures. The earlier MLP run used a different architecture, and its initial nonfinite failure remains unexplained. See the [A1 README](assignments/a1/README.md) and [audit](assignments/a1/AUDIT.md) for configurations, evidence and remaining work.
A2/A3 model and data foundations are implemented and under review; verified dataset labels, provenance, approval and multimodal integration are pending. See [A2 start](assignments/a2/START_HERE.md) and [A3 start](assignments/a3/START_HERE.md).

See [PROJECT_TREE.md](PROJECT_TREE.md) for the complete source tree and
[VERIFICATION.md](VERIFICATION.md) for checks actually performed.

## Environment and installation

Use CPython 3.12, the version verified for this project. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```sh
uv sync --locked
```

The lockfile records the resolved versions. uv creates `.venv`; select that
interpreter in your editor. Notebook users can select `.venv` as the interpreter
and install an IPython kernel if their notebook frontend requires one.
PyTorch uses the standard package index; GPU support depends on the platform and
installed PyTorch build. The verified Windows build uses CPU.
`requirements.txt` is a generated pip-compatible fallback including tests;
regenerate it with `uv export --format requirements.txt --output-file requirements.txt`.

## Dataset and reproducibility

Fashion-MNIST is downloaded automatically to ignored `data/` on first use.
The official 60,000 training images are split into 54,000 training and 6,000
validation examples by default; the official 10,000 test images remain separate.
All models must keep seed, split and preprocessing fixed for comparison.
Normalization uses fixed mean/std 0.5/0.5, without fitting statistics on held-out data.
MNIST is permitted only for debugging; CIFAR-10 is optional, neither is implemented.

Seeds cover Python, NumPy, PyTorch, CUDA and worker initialization. Device `auto`
selects CUDA, then MPS, then CPU. cuDNN deterministic settings reduce variation;
bitwise equivalence across hardware/library versions is not promised.
Checkpoints record model/optimizer states, epoch, best validation accuracy, full
config, dataset metadata and split hash. Evaluation rejects incompatible model,
seed, preprocessing or split metadata. The test set never selects the checkpoint.

## Commands

```sh
uv run python scripts/smoke_test.py
uv run pytest
uv run python -m src.train --config configs/a1/linear_final.yaml
uv run python -m src.evaluate --config configs/a1/linear_final.yaml --checkpoint checkpoints/a1/linear_final/best.pt
```

The smoke test downloads real Fashion-MNIST, then uses 128 samples per split for
one CPU epoch for each of the five A1 models. It removes its temporary output files. First-run download time
is additional; unit tests use a mocked torchvision dataset and need no network.
Smoke metrics are not meaningful performance results.

Output paths are `<root>/<assignment>/<experiment_name>/`:

- `checkpoints/a1/linear_final/best.pt`: first checkpoint attaining the best validation accuracy.
- `logs/a1/linear_final/`: selected device, epoch metrics and evaluation log.
- `results/a1/linear_final/training.json`: history, elapsed fit time and provenance.
- `results/a1/linear_final/evaluation.json`: test metrics, confusion matrix and provenance.

Use a distinct `experiment_name` for each retained run; repeating a name overwrites
its checkpoint/results and appends logs. `dataset.max_samples` is an optional
positive debug limit per split; omit it for real experiments. Timing measures
synchronized forward passes after device transfer, including the first forward
pass; it excludes data loading and is only a basic timing check. Fit time includes
validation and checkpoint writing. Record hardware and use repeated warmed-up
measurements for the final compute-cost comparison.

## Remaining Assignment 1 work

A1 academic work is complete: [final report](https://drive.google.com/file/d/1LrzInsjYIlsdy-Mb_kYOZGYlSgx4vjZw/view?usp=drive_link) and [presentation slides](https://docs.google.com/presentation/d/1TSp8pWgp8iuFj_7BQ3zgcUCquAJEDIue/edit?usp=sharing&ouid=105361347404675345751&rtpof=true&sd=true). The YouTube presentation and LMS submission remain outstanding. See the [A1 README](assignments/a1/README.md) for checkpoint reconstruction; the historical MLP failure remains an experimental limitation.

## Extending the same foundation

**A2:** the dataset interface, Simple CNN, ResNet18 and shared classification pipeline exist. The mirror lacks verified scene labels and dataset approval remains pending. The team must review the foundation, validate the dataset, then execute the controlled experiments.

**A3:** image/text encoders, fusion and multimodal training foundations exist. The shared dataset still returns raw text and needs tokenizer/batch integration; labels, alignment and approval also require verification. See the separate assignment task boards for ownership and dependencies.

## Assignment 1 collaboration and Git workflow

- `main`: latest verified stable version of the whole course project; the tested
  initial foundation should ultimately be reviewed and incorporated here.
- `dev`: continuous development across A1, then A2, then A3. Finalized, verified
  work flows from `dev` into `main` at each milestone.
- `a1`, `a2`, `a3`: create only when each assignment is finalized, as snapshots;
  they are not daily development branches.
- Submission tags: `a1-draft`, `a1-final`; later milestones: `a2-proposal`, `a2-draft`,
  `a2-final`, `a3-proposal`, `a3-draft`, `a3-final`.
- Existing M2 branches: `feature/a1-rnn` (Hoàng Thiên Kim, 2352660),
  `feature/a1-cnn` (Phạm Hồ Minh Khoa, 2352585), and
  `feature/a1-transformer` (Antoine Ansou Wu, 2660057). `dev` is the development
  source of truth; synchronize it into these branches with safe merges.
- Feature branch → test/review → merge into `dev`. Retain the M2 branches for
  their owners' later analysis work; delete them only after their full scope is merged.
- Milestone: `dev` → final QA → `main` → submission tag. M1 uses `a1-draft`;
  at A1 Final only, create frozen branch `a1` and immutable tag `a1-final`.

M1 Draft (23 September 2026, 25%) is completed and merged. M2 Final is due
**21 October 2026, 23:59 GMT+7** (75%) and requires all five models: Linear,
MLP, CNN, one LSTM or GRU, and Transformer. See
[TASKS.md](assignments/a1/TASKS.md) for M1 records, M2 ownership, dependencies,
Definition of Done, report allocation and the common experiment contract.

Coordinate shared entry points, model/task registries, README, AI log and A1 page
at integration. Keep one common trainer/evaluator and comparison protocol.
Use the existing M2 branches; do not recreate them. Members implement their own
TODOs and coordinate shared integration. Final snapshot/tag creation waits for M2 QA.

## GitHub Pages

`docs/index.html` is the landing page; `docs/assignments/a1/index.html` is the A1
progress and baseline-results page; A2/A3 pages record foundation work and pending integration. All use shared
`docs/assets/css/style.css` and relative navigation suitable for repository subpaths.

After the foundation is reviewed and committed on `main`, configure GitHub:
**Settings → Pages → Deploy from a branch → Branch: main → Folder: /docs → Save**.
The A1 pages link to the final report and presentation slides. The YouTube presentation and LMS submission remain outstanding. Source links refer to the known repository; the AI-log link targets `main`.

## AI disclosure

[AI_USAGE.md](AI_USAGE.md) contains a template, the initialization record, and evidence-based
updates through 30 September 2026. Complete student identity, responsible reviewer and verification references.
The website also includes shared and assignment-specific AI disclosure sections.

## Report skeletons

The [A1 report source](assignments/a1/report/README.md) accompanies the final report PDF and slides. HCMUT skeletons are also prepared for [A2](assignments/a2/report/README.md) and [A3](assignments/a3/report/README.md). See each report README for XeLaTeX build and export instructions.

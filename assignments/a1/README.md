# Assignment 1: image classification

> **Audit update (13 December 2026):** All five architectures are now present
> and registered. Only Linear and MLP full-data runs were found locally; the
> five-model comparison and submission remain incomplete. The dated inventory
> below is historical. See [AUDIT.md](AUDIT.md) for current evidence and issues.

Main dataset: Fashion-MNIST. MNIST is debugging-only; CIFAR-10 is optional.
Linear, MLP, a row-sequence LSTM/GRU, and the shared training/evaluation pipeline are implemented.
CNN and Transformer remain TODO. Keep seed, split, normalization and evaluation
protocol identical for the main comparison.

**30 September 2026: M1 Draft completed and merged; M2 Final in progress.**
Start at [START_HERE.md](START_HERE.md). [TASKS.md](TASKS.md) defines the 17 M2
tasks: Kim owns RNN/reproducibility, Khoa CNN/training analysis, and Antoine
Transformer/error analysis. The existing feature branches use `dev` as their
integration source. Model skeletons are intentionally unimplemented/unregistered.

As of 23 September 2026, the local integration review records executed EDA,
34 passing tests, both-model smoke checks, and full-data CPU test accuracy of
84.06% (Linear) and 87.59% (MLP). An earlier MLP NaN failure remains unexplained;
finite-value guards and successful reruns do not resolve its cause. Submission
review was open in that historical record; remaining provenance questions are
tracked in M2 reproducibility/QA. The RNN is implemented and registered on
`feature/a1-rnn`. See [verification](../../VERIFICATION.md) and the
[A1 page](../../docs/assignments/a1/index.html).

## Remaining work

- Incorporate findings from the executed EDA copy into `notebooks/eda.ipynb`: split, class-balance, and
  representative-sample findings in its final section.
- Investigate the initial MLP nonfinite run and complete team review.
- Implement the three remaining model families and tune using validation data only.
- Extend full experiments beyond Linear/MLP and repeat timing measurements.
- Plot saved training/validation history and confusion matrices outside training.
- Collect correct/incorrect examples and explain representations/inductive biases.
- Write limitations, report/slides and presentation; update the website and AI log.

Smoke-test measurements are infrastructure checks, not assignment results.

## Report

[HCMUT report skeleton](report/README.md) ? writing in progress; not a final report.

## Full-data reconstruction commands

Run from the repository root after `uv sync --locked`. The default configurations use the full Fashion-MNIST split and select the best validation-accuracy checkpoint. These commands will train new models; published checkpoints are not currently available. The `mlp_final` name keeps the current two-hidden-layer run separate from the historical one-hidden-layer artifacts.

```powershell
uv run python -m src.train --config configs/a1/linear.yaml
uv run python -m src.train --config configs/a1/mlp_final.yaml
uv run python -m src.train --config configs/a1/cnn.yaml
uv run python -m src.train --config configs/a1/rnn.yaml
uv run python -m src.train --config configs/a1/transformer.yaml
```

Evaluate each checkpoint using its matching configuration and run name, for example:

```powershell
uv run python -m src.evaluate --config configs/a1/cnn.yaml --checkpoint checkpoints/a1/cnn/best.pt
```

The commands write local checkpoints, logs and result JSON in the ignored `checkpoints/a1/`, `logs/a1/` and `results/a1/` directories. Replace `cnn` with the corresponding config and experiment name (use `mlp_final` for the current MLP). Existing historical runs must be preserved before reusing their names. CUDA availability depends on the installed PyTorch build.

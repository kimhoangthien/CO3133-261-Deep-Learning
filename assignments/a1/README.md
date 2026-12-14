# Assignment 1: image classification

Fashion-MNIST is the primary dataset. All five architectures are implemented and registered: Linear, MLP, CNN, LSTM and Transformer. All five models have full-data evaluations; the results and remaining limitations are documented below. The training split, preprocessing and checkpoint rule are shared. See [AUDIT.md](AUDIT.md) for evidence and historical limitations, and [TASKS.md](TASKS.md) for team responsibilities.

The executed EDA covers class balance, dimensions, samples and leakage checks. The initial historical MLP nonfinite run remains unexplained; subsequent runs use finite-value guards. The final report and slides are complete; the YouTube presentation and LMS submission remain outstanding.

## Report

[Final Report (PDF)](https://drive.google.com/file/d/1LrzInsjYIlsdy-Mb_kYOZGYlSgx4vjZw/view?usp=drive_link) | [Presentation Slides](https://docs.google.com/presentation/d/1TSp8pWgp8iuFj_7BQ3zgcUCquAJEDIue/edit?usp=sharing&ouid=105361347404675345751&rtpof=true&sd=true) | [Report source](report/README.md)

## Full-data reconstruction commands

Run from the repository root after `uv sync --locked`. The new CPU training runs used `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4`; device and thread settings affect timing. The default configurations use the full Fashion-MNIST split and select the best validation-accuracy checkpoint. These commands will train new models; published checkpoints are not currently available. The `linear_final` and `mlp_final` names keep current runs separate from historical artifacts.

```powershell
uv run python -m src.train --config configs/a1/linear_final.yaml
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

The current Linear run reproduced 84.06% accuracy and 0.83934 macro-F1; its history and provenance are in [the Linear summary](evidence/linear_final_run.json). The new CNN full-data run achieved 91.62% test accuracy and 0.91614 macro-F1 (421,642 parameters; best validation epoch 9). Its recorded training and validation history and test evaluation are in [the CNN evidence summary](evidence/cnn_full_run.json). This is one run. The LSTM achieved 88.75% test accuracy and 0.88776 macro-F1; its recorded run is in [the LSTM summary](evidence/rnn_full_run.json). The Transformer achieved 88.15% test accuracy and 0.88061 macro-F1; its recorded run is in [the Transformer summary](evidence/transformer_full_run.json). Warmed one-thread CPU forward benchmarks are recorded in [the comparison](evidence/comparison.csv). The current two-hidden-layer MLP achieved 88.27% test accuracy and 0.88267 macro-F1; its evidence is in [the MLP summary](evidence/mlp_final_run.json). The earlier MLP result was produced by a different one-hidden-layer implementation. Generate the split and sample figures with `uv run python -m scripts.plot_a1_eda`, and history and confusion-matrix figures with `uv run python -m scripts.plot_a1_audit`.

For per-sample predictions and a repeatable single-thread CPU forward-pass benchmark, run `uv run python -m scripts.analyze_a1_predictions --model cnn` for each completed checkpoint (`linear_final`, `mlp_final`, `cnn`, `rnn`, or `transformer`). It verifies checkpoint and split metadata and writes indexed predictions with confidence to `results/a1/final_analysis/`. Run `uv run python -m scripts.plot_a1_predictions` to plot the lowest-confidence correct and highest-confidence wrong examples for each available model. Run benchmarks without concurrent training or other heavy work for meaningful comparisons.

Regenerate the consolidated table and accuracy, cost and per-class figures after exporting every model: `uv run python -m scripts.summarize_a1_results` and `uv run python -m scripts.plot_a1_per_class`. Execute and save the error-analysis notebook with `uv run python -m scripts.run_a1_error_analysis`. The comparison checks that split metadata and confusion matrices agree. Timing is hardware-specific; the runs had differing background activity.

The EDA notebook is `assignments/a1/notebooks/eda.ipynb`; it contains saved outputs and can be rerun from an editor using the project environment and a configured notebook kernel. Fashion-MNIST downloads automatically on the first training or EDA run if absent. The error-analysis notebook can be executed without Jupyter using the command above.

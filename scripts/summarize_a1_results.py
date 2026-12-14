"""Consolidate checked A1 evaluations and plot performance and cost.

Run each model's prediction exporter after training has stopped, then run
``uv run python -m scripts.summarize_a1_results`` from the repository root.
"""
import csv
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
from src.datasets.fashion_mnist import FASHION_MNIST_CLASSES


def main():
    names = ("linear_final", "mlp_final", "cnn", "rnn", "transformer")
    labels = ("Linear", "MLP", "CNN", "LSTM", "Transformer")
    root = Path("results/a1")
    rows = []
    analyses = {}
    split = None
    for name, label in zip(names, labels):
        evaluation = json.loads((root / name / "evaluation.json").read_text(encoding="utf-8"))
        training = json.loads((root / name / "training.json").read_text(encoding="utf-8"))
        analysis = json.loads((root / "final_analysis" / f"{name}.json").read_text(encoding="utf-8"))
        analyses[label] = analysis
        assert evaluation["dataset"]["max_samples"] is None
        assert evaluation["dataset"]["sizes"] == {"train": 54000, "val": 6000, "test": 10000}
        assert evaluation["checkpoint_epoch"] == analysis["checkpoint_epoch"]
        assert evaluation["metrics"]["confusion_matrix"] == analysis["metrics"]["confusion_matrix"]
        assert evaluation["metrics"]["num_parameters"] == analysis["total_parameters"]
        assert evaluation["dataset"]["split_sha256"] == analysis["split_sha256"]
        split = split or analysis["split_sha256"]
        assert split == analysis["split_sha256"]
        bench = analysis["benchmark"]
        assert (bench["device"], bench["threads"], bench["batch_size"], bench["warmup_batches"], bench["measured_batches"]) == ("cpu", 1, 64, 10, 50)
        rows.append({"model": label, "experiment": name, "accuracy": evaluation["metrics"]["accuracy"],
                     "macro_f1": evaluation["metrics"]["macro_f1"], "parameters": analysis["total_parameters"],
                     "trainable_parameters": analysis["trainable_parameters"],
                     "fit_seconds": training.get("total_seconds", training["training_seconds"]),
                     "forward_ms_per_sample": bench["forward_ms_per_sample"], "best_epoch": analysis["checkpoint_epoch"],
                     "split_sha256": split})
    out = Path("assignments/a1/evidence")
    out.mkdir(parents=True, exist_ok=True)
    for path in (out / "comparison.csv", root / "comparison.csv"):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with (out / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "class", "precision", "recall", "f1", "support"))
        for label, analysis in analyses.items():
            matrix = np.asarray(analysis["metrics"]["confusion_matrix"], dtype=float)
            tp = np.diag(matrix)
            precision = np.divide(tp, matrix.sum(0), out=np.zeros(10), where=matrix.sum(0) != 0)
            recall = np.divide(tp, matrix.sum(1), out=np.zeros(10), where=matrix.sum(1) != 0)
            f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=(precision + recall) != 0)
            for i, cls in enumerate(FASHION_MNIST_CLASSES):
                writer.writerow((label, cls, precision[i], recall[i], f1[i], int(matrix[i].sum())))
    reference = [(s["test_index"], s["target"]) for s in analyses["Linear"]["samples"]]
    errors = {}
    for label, analysis in analyses.items():
        samples = analysis["samples"]
        assert [(s["test_index"], s["target"]) for s in samples] == reference
        errors[label] = {s["test_index"] for s in samples if s["prediction"] != s["target"]}
    overlap = {"shared_errors": len(set.intersection(*errors.values())),
               "error_counts": {name: len(ids) for name, ids in errors.items()},
               "linear_errors_corrected": {name: len(errors["Linear"] - ids) for name, ids in errors.items() if name != "Linear"}}
    (out / "error_overlap.json").write_text(json.dumps(overlap, indent=2) + "\n", encoding="utf-8")
    with (out / "selected_examples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "selection", "test_index", "true_class", "predicted_class", "confidence"))
        for label, analysis in analyses.items():
            samples = analysis["samples"]
            correct = min((s for s in samples if s["target"] == s["prediction"]), key=lambda s: (s["confidence"], s["test_index"]))
            wrong = min((s for s in samples if s["target"] != s["prediction"]), key=lambda s: (-s["confidence"], s["test_index"]))
            for selection, sample in (("lowest-confidence correct", correct), ("highest-confidence error", wrong)):
                writer.writerow((label, selection, sample["test_index"], FASHION_MNIST_CLASSES[sample["target"]],
                                 FASHION_MNIST_CLASSES[sample["prediction"]], sample["confidence"]))
    figure_dir = Path("docs/assets/a1")
    figure_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for offset, key, label in ((-.18, "accuracy", "Accuracy"), (.18, "macro_f1", "Macro-F1")):
        ax.bar(x + offset, [r[key] for r in rows], .36, label=label)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Score", title="Fashion-MNIST test performance")
    ax.legend()
    fig.savefig(figure_dir / "model-scores.png", dpi=150)
    plt.close(fig)
    for key, filename, title, ylabel in (
        ("parameters", "parameter-counts.png", "Parameter count", "Parameters"),
        ("fit_seconds", "training-time.png", "Recorded fit time (not controlled)", "Seconds"),
        ("forward_ms_per_sample", "inference-time.png", "CPU forward benchmark", "Milliseconds per sample"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        ax.bar(labels, [r[key] for r in rows], color="#175b86")
        ax.set(title=title, ylabel=ylabel)
        fig.savefig(figure_dir / filename, dpi=150)
        plt.close(fig)
    report = Path("assignments/a1/report/figures")
    for filename in ("model-scores.png", "parameter-counts.png", "training-time.png", "inference-time.png"):
        shutil.copyfile(figure_dir / filename, report / filename)
    print(f"Wrote {len(rows)} verified model rows, split {split}")


if __name__ == "__main__":
    main()

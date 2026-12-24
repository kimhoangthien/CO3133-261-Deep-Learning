"""Render A2/A3 training figures from locally stored experiment histories.

Run from the repository root: python -m scripts.plot_khoa_a2_a3
The experiment outputs in results/ are intentionally excluded from Git.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "a2": (("resnet18_frozen", "Frozen ResNet18"),
           ("resnet18_finetune", "Fine-tuned ResNet18")),
    "a3": (("image_only", "Image-only"), ("text_only", "Text-only"),
           ("concat_fusion", "Concatenation"), ("gated_fusion", "Gated fusion")),
}


def load_runs(assignment):
    runs = []
    for name, label in RUNS[assignment]:
        folder = ROOT / "results" / assignment / name
        training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        history = training["history"]
        best = max(history, key=lambda entry: entry["val_accuracy"])
        if best["epoch"] != evaluation["checkpoint_epoch"]:
            raise ValueError(f"{name}: selected epoch differs from evaluation")
        if training["dataset"] != evaluation["dataset"]:
            raise ValueError(f"{name}: training and evaluation datasets differ")
        runs.append((label, training, evaluation, best))
    if len({run[2]["dataset"]["manifest_sha256"] for run in runs}) != 1:
        raise ValueError(f"{assignment}: runs have different manifests")
    return runs


def plot_histories(assignment, runs, out):
    fig, axes = plt.subplots(len(runs), 2, figsize=(11, 3.0 * len(runs)), squeeze=False)
    for row, (label, training, _, best) in enumerate(runs):
        history = training["history"]
        epochs = [entry["epoch"] for entry in history]
        for col, metric in enumerate(("loss", "accuracy")):
            axis = axes[row][col]
            for split, color in (("train", "#175b86"), ("val", "#b55c18")):
                axis.plot(epochs, [entry[f"{split}_{metric}"] for entry in history],
                          marker="o", markersize=3, label=split.capitalize(), color=color)
            axis.axvline(best["epoch"], color="#667085", linestyle="--", label="Selected epoch")
            axis.set(title=f"{label}: {metric}", xlabel="Epoch", ylabel=metric.title(), xticks=epochs)
            axis.grid(alpha=0.22)
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training-curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_compute(assignment, runs, out):
    labels = [run[0] for run in runs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    x = list(range(len(runs)))
    for axis in axes:
        axis.set_xticks(x, labels, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    metrics = [run[2]["metrics"] for run in runs]
    axes[0].bar(x, [item["num_parameters"] / 1e6 for item in metrics],
                color="#a6c4d6", label="Total")
    axes[0].bar(x, [item["num_trainable_parameters"] / 1e6 for item in metrics],
                color="#175b86", label="Trainable")
    axes[0].set(title="Parameter counts", ylabel="Parameters (millions)")
    axes[0].legend()
    axes[1].bar(x, [run[1]["training_seconds"] / 60 for run in runs], color="#b55c18")
    axes[1].set(title="Recorded training time", ylabel="Minutes")
    fig.tight_layout()
    fig.savefig(out / "compute-cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_validation_f1(runs, out):
    fig, axis = plt.subplots(figsize=(10, 4.2))
    for label, training, _, best in runs:
        history = training["history"]
        line, = axis.plot([entry["epoch"] for entry in history],
                          [entry["val_macro_f1"] for entry in history],
                          marker="o", markersize=3, label=label)
        axis.scatter(best["epoch"], best["val_macro_f1"], s=75,
                     facecolors="white", edgecolors=line.get_color(), zorder=3)
    axis.set(title="Validation macro-F1 across training", xlabel="Epoch", ylabel="Macro-F1",
             xticks=range(1, 11))
    axis.grid(alpha=0.22)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out / "validation-macro-f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    for assignment in RUNS:
        out = ROOT / "docs/assets" / assignment
        out.mkdir(parents=True, exist_ok=True)
        runs = load_runs(assignment)
        plot_histories(assignment, runs, out)
        plot_validation_f1(runs, out)
        plot_compute(assignment, runs, out)
        print(f"Updated {assignment} figures in {out}")


if __name__ == "__main__":
    main()

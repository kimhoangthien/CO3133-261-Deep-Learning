"""Plot available A1 histories and confusion matrices; requires local ignored JSON.

Run: uv run python -m scripts.plot_a1_audit
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/a1"
OUT.mkdir(parents=True, exist_ok=True)
names = ("linear_final", "mlp_final", "cnn", "rnn", "transformer")
display_names = {"linear_final": "Linear", "mlp_final": "MLP", "cnn": "CNN", "rnn": "LSTM", "transformer": "Transformer"}
histories = {name: json.loads((ROOT / f"results/a1/{name}/training.json").read_text())
             for name in names}
evaluations = {name: json.loads((ROOT / f"results/a1/{name}/evaluation.json").read_text())
               for name in names}
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
for name in names:
    rows = histories[name]["history"]
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split, style in (("train", "-"), ("val", "--")):
            ax.plot([r["epoch"] for r in rows], [r[f"{split}_{metric}"] for r in rows],
                    style, label=f"{display_names[name]} {split}")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=f"{metric.title()} by epoch")
        ax.legend(fontsize=8, ncol=2)
fig.savefig(OUT / "training-curves.png", dpi=150)
plt.close(fig)
fig, axes = plt.subplots(len(names), 1, figsize=(7, 5 * len(names)), constrained_layout=True)
for ax, name in zip(axes, names):
    matrix = np.asarray(evaluations[name]["metrics"]["confusion_matrix"])
    labels = evaluations[name]["dataset"]["class_names"]
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1000)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="True", title=display_names[name])
    ax.tick_params(axis="x", rotation=90)
fig.colorbar(image, ax=axes, label="Images")
fig.savefig(OUT / "confusion-matrices.png", dpi=150)
plt.close(fig)
report = ROOT / "assignments/a1/report/figures"
for name in names:
    matrix = np.asarray(evaluations[name]["metrics"]["confusion_matrix"])
    labels = evaluations[name]["dataset"]["class_names"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1000)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted", ylabel="True", title=display_names[name])
    ax.tick_params(axis="x", rotation=90)
    fig.colorbar(image, ax=ax, label="Images")
    fig.savefig(report / f"confusion_{name}.png", dpi=150)
    plt.close(fig)

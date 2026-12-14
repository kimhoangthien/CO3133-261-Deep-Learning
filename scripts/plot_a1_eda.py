"""Generate Fashion-MNIST split and representative-sample figures.

Run from the repository root: uv run python -m scripts.plot_a1_eda
"""
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

from src.core.config import load_config
from src.datasets.fashion_mnist import build_fashion_mnist


def main():
    bundle = build_fashion_mnist(load_config("configs/a1/linear.yaml"))
    datasets = bundle["datasets"] if "datasets" in bundle else {
        name: loader.dataset for name, loader in bundle["loaders"].items()
    }
    labels = bundle["metadata"]["class_names"]
    output = Path("docs/assets/a1")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, dataset in datasets.items():
        source = dataset.dataset if hasattr(dataset, "indices") else dataset
        targets = np.asarray(source.targets)
        if hasattr(dataset, "indices"):
            targets = targets[np.asarray(dataset.indices)]
        counts[name] = np.bincount(targets, minlength=10)
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    x = np.arange(10)
    for index, name in enumerate(("train", "val", "test")):
        ax.bar(x + (index - 1) * .25, counts[name], .25, label=name.title())
    ax.set(xticks=x, xticklabels=labels, ylabel="Images", title="Fashion-MNIST class distribution by split")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    fig.savefig(output / "class-distribution.png", dpi=150)
    plt.close(fig)
    train = datasets["train"]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4), constrained_layout=True)
    found = set()
    for image, label in train:
        label = int(label)
        if label in found:
            continue
        ax = axes.flat[label]
        ax.imshow(image.squeeze().numpy(), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(labels[label])
        ax.axis("off")
        found.add(label)
        if len(found) == 10:
            break
    fig.suptitle("First training-split example of each class (normalized)")
    fig.savefig(output / "representative-samples.png", dpi=150)
    plt.close(fig)
    report = Path("assignments/a1/report/figures")
    shutil.copyfile(output / "class-distribution.png", report / "eda.png")
    shutil.copyfile(output / "representative-samples.png", report / "samples.png")
    print("Split counts:", {name: values.tolist() for name, values in counts.items()})


if __name__ == "__main__":
    main()

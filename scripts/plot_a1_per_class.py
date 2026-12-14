"""Plot per-class F1 for the available indexed A1 prediction exports."""
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

from src.datasets.fashion_mnist import FASHION_MNIST_CLASSES


def main():
    root = Path("results/a1/final_analysis")
    names = [n for n in ("linear_final", "mlp_final", "cnn", "rnn", "transformer") if (root / f"{n}.json").exists()]
    if not names:
        raise RuntimeError("Run the prediction exporter first")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    x = np.arange(10)
    width = .8 / len(names)
    for index, name in enumerate(names):
        data = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        matrix = np.asarray(data["metrics"]["confusion_matrix"], dtype=float)
        denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * np.diag(matrix), denominator, out=np.zeros(10), where=denominator != 0)
        ax.bar(x - .4 + width * (index + .5), f1, width, label=name.replace("_final", ""))
    ax.set(xticks=x, xticklabels=FASHION_MNIST_CLASSES, ylabel="F1", ylim=(0, 1), title="Test per-class F1")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    output = Path("docs/assets/a1/per-class-f1.png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    shutil.copyfile(output, Path("assignments/a1/report/figures/per_class_f1.png"))


if __name__ == "__main__":
    main()

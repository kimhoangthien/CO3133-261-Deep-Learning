"""Plot difficult correct and confidently wrong examples for evaluated models.

Run after scripts.analyze_a1_predictions for each available model:
    uv run python -m scripts.plot_a1_predictions
"""
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from torchvision.datasets import FashionMNIST


def main():
    root = Path("results/a1/final_analysis")
    names = ("linear_final", "mlp_final", "cnn", "rnn", "transformer")
    available = [name for name in names if (root / f"{name}.json").exists()]
    if not available:
        raise RuntimeError("Run the prediction exporter before plotting examples")
    dataset = FashionMNIST("data", train=False, download=False)
    labels = dataset.classes
    fig, axes = plt.subplots(len(available), 2, figsize=(7, len(available) * 2.8), squeeze=False, constrained_layout=True)
    for row, name in enumerate(available):
        samples = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))["samples"]
        correct = min((s for s in samples if s["target"] == s["prediction"]), key=lambda s: (s["confidence"], s["test_index"]))
        wrong = min((s for s in samples if s["target"] != s["prediction"]), key=lambda s: (-s["confidence"], s["test_index"]))
        for column, sample in enumerate((correct, wrong)):
            image, _ = dataset[sample["test_index"]]
            ax = axes[row][column]
            ax.imshow(image, cmap="gray")
            ax.axis("off")
            ax.set_title(f"{name.replace('_final', '')}: {'low-confidence correct' if column == 0 else 'high-confidence error'}\n"
                         f"#{sample['test_index']} true: {labels[sample['target']]}\n"
                         f"pred: {labels[sample['prediction']]} ({sample['confidence']:.3f})", fontsize=9)
        individual, pair = plt.subplots(1, 2, figsize=(7, 3), constrained_layout=True)
        for column, sample in enumerate((correct, wrong)):
            image, _ = dataset[sample["test_index"]]
            pair[column].imshow(image, cmap="gray")
            pair[column].axis("off")
            pair[column].set_title(f"{'Low-confidence correct' if column == 0 else 'High-confidence error'}\n"
                                   f"#{sample['test_index']} true: {labels[sample['target']]}\n"
                                   f"pred: {labels[sample['prediction']]} ({sample['confidence']:.3f})", fontsize=9)
        individual.suptitle(name.replace("_final", ""))
        individual.savefig(Path("assignments/a1/report/figures") / f"examples_{name}.png", dpi=150)
        plt.close(individual)
    output = Path("docs/assets/a1/prediction-examples.png")
    fig.savefig(output, dpi=150)
    plt.close(fig)
    shutil.copyfile(output, Path("assignments/a1/report/figures/prediction_examples.png"))


if __name__ == "__main__":
    main()

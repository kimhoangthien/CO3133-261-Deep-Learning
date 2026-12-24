"""Tables and figures shared by the A2 and A3 error-analysis notebooks.

A sample is a dict with image_id, image_path, label, and for each model name its
predicted class and "<name>_confidence". `titles` maps model names to labels.
"""
import csv
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np

INK, MUTED, BLUES = "#191919", "#666666", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def correct(sample, name):
    return sample[name] == sample["label"]


def ratio(samples, condition):
    """Always show the counts next to a rate, because many groups are small."""
    count = sum(map(condition, samples))
    return f"{count} / {len(samples)} ({100 * count / len(samples):.1f}%)" if samples else "0 / 0"


def markdown(rows):
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
    return "\n".join(lines + ["| " + " | ".join(map(str, row.values())) + " |" for row in rows])


def confusion_matrix(samples, classes, name):
    index = {label: position for position, label in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for sample in samples:
        matrix[index[sample["label"]], index[sample[name]]] += 1
    return matrix


def class_f1(samples, classes, name):
    matrix = confusion_matrix(samples, classes, name)
    return 2 * matrix.diagonal() / np.maximum(matrix.sum(0) + matrix.sum(1), 1)


def confused_pairs(samples, name, title, top=5):
    """Most frequent (true, predicted) errors, as a share of the true class."""
    support = Counter(sample["label"] for sample in samples)
    pairs = Counter((s["label"], s[name]) for s in samples if not correct(s, name))
    return [{"Model": title, "True class": true, "Predicted": predicted,
             "Errors": f"{count} / {support[true]} ({100 * count / support[true]:.1f}%)"}
            for (true, predicted), count in sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:top]]


def write_review(path, samples, names, details=(), limit=None):
    """List images missed by at least one model for manual review.

    With a limit, keep a fixed-seed random sample. Never overwrite causes already written.
    """
    path = Path(path)
    if path.exists():
        return False
    fields = ("image_id", "label", *names, *details)
    errors = [s for s in samples if not all(correct(s, name) for name in names)]
    if limit and len(errors) > limit:
        errors = random_examples(errors, limit)
    rows = [{**{field: s[field] for field in fields}, "cause": "", "evidence": ""} for s in errors]
    if not rows:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return True


def reviewed_causes(path, titles):
    """Count the manually assigned causes, per model."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    causes = Counter(row["cause"].strip() or "not reviewed yet" for row in rows)
    return [{"Cause": cause, **{title: ratio([r for r in rows if not correct(r, name)],
                                             lambda r: (r["cause"].strip() or "not reviewed yet") == cause)
                                for name, title in titles.items()}} for cause, _ in causes.most_common()]


def random_examples(samples, count, seed=42):
    """Fixed-seed random choice, so that examples are not hand-picked."""
    chosen = np.random.default_rng(seed).permutation(len(samples))[:count]
    return [samples[index] for index in chosen]


def one_per_class(samples, key, count):
    """First samples in sorted order, with at most one image per class."""
    chosen = {}
    for sample in sorted(samples, key=key):
        chosen.setdefault(sample["label"], sample)
    return list(chosen.values())[:count]


def plot_confusions(samples, classes, titles, path):
    """Show the errors only: the gray diagonal holds correct predictions, which would hide them."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    lines = (len(titles) + 1) // 2
    figure, axes = plt.subplots(lines, 2, figsize=(13, 6.1 * lines), sharex=True, sharey=True, squeeze=False,
                                layout="constrained")
    ticks = range(len(classes))
    matrices = {name: confusion_matrix(samples, classes, name) for name in titles}
    shares = {name: np.ma.masked_array(matrix / np.maximum(matrix.sum(1, keepdims=True), 1), np.eye(len(classes)))
              for name, matrix in matrices.items()}
    limit = max(share.max() for share in shares.values()) or 1
    colors = LinearSegmentedColormap.from_list("blues", BLUES)
    colors.set_bad("#c2c2c2")
    for axis, name in zip(axes.flat, titles):
        matrix = matrices[name]
        drawn = axis.imshow(shares[name], cmap=colors, vmin=0, vmax=limit)
        axis.set_title(f"{titles[name]} ({100 * matrix.trace() / matrix.sum():.1f}% accuracy)", color=INK, loc="left")
        axis.set_xticks(ticks, classes, rotation=90, fontsize=7, color=MUTED)
        axis.set_yticks(ticks, classes, fontsize=7, color=MUTED)
        axis.tick_params(length=0)
        axis.spines[:].set_color("#c2c2c2")
    if len(titles) % 2:
        axes[-1, 1].set_visible(False)
        if lines > 1:
            axes[-2, 1].tick_params(labelbottom=True)
    figure.supxlabel("Predicted class", color=MUTED)
    figure.supylabel("True class", color=MUTED)
    bar = figure.colorbar(drawn, ax=axes, shrink=0.4, format=lambda value, _: f"{100 * value:.0f}%")
    bar.set_label("Errors, as a share of the true class (gray: correct)", color=MUTED)
    bar.outline.set_visible(False)
    figure.savefig(path, dpi=200)
    return figure


def plot_class_f1(samples, classes, titles, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    scores = np.array([class_f1(samples, classes, name) for name in titles]).T
    order = np.argsort(scores.mean(1), kind="stable")
    support = Counter(sample["label"] for sample in samples)
    lowest = min(np.floor(scores.min() * 10) / 10, 0.9)
    figure, axis = plt.subplots(figsize=(3 + len(titles), 10), layout="constrained")
    axis.imshow(scores[order], cmap=LinearSegmentedColormap.from_list("blues", BLUES[1:]), vmin=lowest, vmax=1, aspect="auto")
    for row, position in enumerate(order):
        for column, value in enumerate(scores[position]):
            axis.text(column, row, f"{100 * value:.0f}", ha="center", va="center", fontsize=9,
                      color="#ffffff" if value > lowest + 0.6 * (1 - lowest) else INK)
    axis.set_xticks(range(len(titles)), list(titles.values()), color=MUTED)
    axis.set_yticks(range(len(classes)), [f"{classes[i]} ({support[classes[i]]})" for i in order], fontsize=9, color=MUTED)
    axis.set_xticks(np.arange(0.5, len(titles) - 1), minor=True)
    axis.set_yticks(np.arange(0.5, len(classes) - 1), minor=True)
    axis.grid(which="minor", color="#ffffff", linewidth=2)
    axis.tick_params(which="both", length=0, top=True, labeltop=True, bottom=False, labelbottom=False)
    axis.spines[:].set_visible(False)
    axis.set_title("F1 (%) per class, hardest first\n(number of test images in brackets)", color=INK, loc="left", fontsize=11)
    figure.savefig(path, dpi=200)
    return figure


def plot_examples(rows, image_root, path, titles):
    """Show rows of (title, samples) with the actual predictions, and the caption if there is one."""
    import matplotlib.pyplot as plt
    from PIL import Image
    rows = [(title, samples) for title, samples in rows if samples]
    columns = max(len(samples) for _, samples in rows)
    figure = plt.figure(figsize=(3.3 * columns, (4.4 + 0.27 * len(titles)) * len(rows)), layout="constrained")
    for part, (title, samples) in zip(figure.subfigures(len(rows), 1, squeeze=False)[:, 0], rows):
        part.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, weight="bold")
        line = part.subplots(1, columns, squeeze=False)[0]
        for axis in line:
            axis.axis("off")
            axis.set_anchor("N")
        for axis, sample in zip(line, samples):
            with Image.open(Path(image_root) / sample["image_path"]) as source:
                axis.imshow(source.convert("RGB"))
            caption = []
            if "caption" in sample:
                short = textwrap.shorten(sample["caption"], 105, placeholder=" ...")
                caption = [textwrap.fill(f'"{short}"', 40)]
            answers = [f"{'✓' if correct(sample, name) else '✗'} {model}: {sample[name]} "
                       f"({100 * sample[f'{name}_confidence']:.0f}%)" for name, model in titles.items()]
            axis.set_title(f"True: {sample['label']}", fontsize=10, color=INK, loc="left", weight="bold")
            axis.text(0, -0.03, "\n".join([*caption, *answers]), fontsize=8, color=INK,
                      va="top", transform=axis.transAxes, linespacing=1.35)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return figure

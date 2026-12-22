"""Apply the A3 ablation criterion to finished runs, without retraining.

Implements the "Controlled Ablation Study" section of the A3 report: a paired
bootstrap of the test macro-F1 difference, resampling images within each class.
Reads training.json, evaluation.json and predictions.csv of the four runs and
writes ablation_verdicts.csv. With --manifest, it also writes accuracy by
caption type (class name mentioned or not) to ablation_by_caption.csv.

    python -m scripts.ablation_verdicts --manifest data/rsicd/processed/manifest.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.analyze_caption_overlap import mentions

RUNS = ("image_only", "text_only", "concat_fusion", "gated_fusion")
RESAMPLES = 10_000
SEED = 42


def load_runs(root):
    """Return shared image IDs and labels, plus aligned predictions for each run."""
    missing = [f"{name}/{file}" for name in RUNS
               for file in ("training.json", "evaluation.json", "predictions.csv")
               if not (Path(root) / name / file).exists()]
    if missing:
        raise ValueError("missing " + ", ".join(missing))
    targets, runs = None, {}
    for name in RUNS:
        training, evaluation = (json.loads((Path(root) / name / file).read_text(encoding="utf-8"))
                                for file in ("training.json", "evaluation.json"))
        with (Path(root) / name / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            rows = {row["image_id"]: row for row in csv.DictReader(handle)}
        labels = {image_id: int(row["y_true"]) for image_id, row in rows.items()}
        if targets is None:
            targets, class_names = labels, evaluation["dataset"]["class_names"]
        if labels != targets or evaluation["dataset"]["class_names"] != class_names:
            raise ValueError(f"{name} and {RUNS[0]} were not evaluated on the same labelled images")
        runs[name] = {
            "predictions": np.array([int(rows[image_id]["y_pred"]) for image_id in targets]),
            "val_macro_f1": training["history"][evaluation["checkpoint_epoch"] - 1]["val_macro_f1"]}
        accuracy = (runs[name]["predictions"] == np.array(list(targets.values()))).mean()
        if not np.isclose(accuracy, evaluation["metrics"]["accuracy"]):
            raise ValueError(f"{name}: predictions.csv does not match evaluation.json")
    return list(targets), np.array(list(targets.values())), class_names, runs


def macro_f1(targets, predictions, num_classes):
    """Macro-F1 of each row, with the same definition as the project's evaluator."""
    offsets = num_classes * np.arange(len(targets))[:, None]

    def count(classes):
        return np.bincount(classes.ravel(), minlength=num_classes * len(targets) + 1)[:-1].reshape(-1, num_classes)

    # Wrong predictions go to one extra bin, which is then dropped.
    correct = np.where(targets == predictions, targets + offsets, num_classes * len(targets))
    total = count(targets + offsets) + count(predictions + offsets)
    return (2 * count(correct) / np.maximum(total, 1)).mean(1)


def bootstrap_macro_f1(targets, runs, num_classes, resamples=RESAMPLES, seed=SEED, chunk=500):
    """Score every run on the same resampled images, keeping class sizes fixed."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    scores = {name: [] for name in runs}
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        sample = np.concatenate([rng.choice(images, (size, len(images))) for images in members], axis=1)
        for name, run in runs.items():
            scores[name].append(macro_f1(targets[sample], run["predictions"][sample], num_classes))
    return {name: np.concatenate(values) for name, values in scores.items()}


def verdict(low, high, accuracy_difference):
    if low > 0 and accuracy_difference > 0:
        return "supported"
    if high < 0 and accuracy_difference < 0:
        return "contradicted"
    return "inconclusive"


def evaluate_hypotheses(targets, num_classes, runs, resamples=RESAMPLES):
    # H2 reference: chosen on validation, never on test scores.
    best = max(RUNS[:2], key=lambda name: runs[name]["val_macro_f1"])
    comparisons = [("H1", "text_only", "image_only"), ("H2", "concat_fusion", best),
                   ("H2", "gated_fusion", best), ("H3", "gated_fusion", "concat_fusion")]
    scores = bootstrap_macro_f1(targets, runs, num_classes, resamples)
    rows = []
    for hypothesis, expected, reference in comparisons:
        low, high = np.percentile(scores[expected] - scores[reference], [2.5, 97.5])
        f1, accuracy = ({name: metric(runs[name]["predictions"]) for name in (expected, reference)}
                        for metric in (lambda p: macro_f1(targets[None], p[None], num_classes)[0],
                                       lambda p: (p == targets).mean()))
        accuracy_difference = accuracy[expected] - accuracy[reference]
        rows.append({"hypothesis": hypothesis, "expected_better": expected, "reference": reference,
                     "macro_f1_difference": f1[expected] - f1[reference], "ci_low": low, "ci_high": high,
                     "accuracy_difference": accuracy_difference,
                     "verdict": verdict(low, high, accuracy_difference)})
    return rows


def accuracy_by_caption(manifest, image_ids, targets, class_names, runs):
    """Secondary analysis: split test images by exact class mention in the first caption."""
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        captions = {row["image_id"]: json.loads(row["captions"])[0] for row in csv.DictReader(handle)}
    mentioned = np.array([mentions(class_names[label], captions[image_id])
                          for image_id, label in zip(image_ids, targets)])
    return [{"class_mentioned": bool(group), "images": int((mentioned == group).sum()),
             **{name: (run["predictions"] == targets)[mentioned == group].mean() for name, run in runs.items()}}
            for group in (True, False) if (mentioned == group).any()]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Apply the A3 ablation decision criterion")
    parser.add_argument("--results", default="results/a3")
    parser.add_argument("--manifest", help="RSICD manifest, for accuracy by caption type")
    args = parser.parse_args()
    try:
        image_ids, targets, class_names, runs = load_runs(args.results)
    except ValueError as error:
        raise SystemExit(f"Ablation refused: {error}")
    rows = evaluate_hypotheses(targets, len(class_names), runs)
    write_csv(Path(args.results) / "ablation_verdicts.csv", rows)
    for row in rows:
        print(f"{row['hypothesis']} {row['expected_better']} - {row['reference']}: macro-F1 "
              f"{100 * row['macro_f1_difference']:+.2f} points, 95% CI "
              f"[{100 * row['ci_low']:+.2f}, {100 * row['ci_high']:+.2f}], accuracy "
              f"{100 * row['accuracy_difference']:+.2f} points -> {row['verdict'].upper()}")
    if args.manifest:
        groups = accuracy_by_caption(args.manifest, image_ids, targets, class_names, runs)
        write_csv(Path(args.results) / "ablation_by_caption.csv", groups)
        for group in groups:
            print(f"Class {'mentioned' if group['class_mentioned'] else 'not mentioned'} "
                  f"({group['images']} images): "
                  + ", ".join(f"{name} {100 * group[name]:.2f}%" for name in RUNS))


if __name__ == "__main__":
    main()

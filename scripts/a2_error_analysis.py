"""Tables used by assignments/a2/notebooks/error_analysis.ipynb."""
import csv
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from scripts.ablation_verdicts import bootstrap_macro_f1, macro_f1
from scripts.compare_rsicd import check_same_test_set, format_cell, read_run, summarize
from scripts.error_analysis_common import correct, ratio

TITLES = {"simple_cnn": "Simple CNN", "resnet18_frozen": "Frozen ResNet18",
          "resnet18_finetune": "Fine-tuned ResNet18"}
PAIRS = (("resnet18_frozen", "simple_cnn"), ("resnet18_finetune", "simple_cnn"),
         ("resnet18_finetune", "resnet18_frozen"))
# Fixed before seeing any confusion: broad scene types, used to separate near from distant errors.
SCENE_TYPES = {
    "Residential": ("DenseResidential", "MediumResidential", "SparseResidential"),
    "Sports": ("BaseballField", "Playground", "Stadium", "playfields"),
    "Natural land": ("BareLand", "Desert", "Farmland", "Forest", "Meadow", "Mountain"),
    "Water": ("Beach", "Pond", "Port", "River"),
    "Transport": ("Airport", "Bridge", "Parking", "RailwayStation", "Viaduct"),
    "Buildings and public places": ("Center", "Church", "Commercial", "Industrial", "Park", "Resort",
                                    "School", "Square", "StorageTanks")}
SCENE_TYPE = {label: scene_type for scene_type, labels in SCENE_TYPES.items() for label in labels}


def load_samples(results, manifest):
    """Join the available runs and the manifest on image_id, one dict per test image."""
    results = Path(results)
    titles = {name: title for name, title in TITLES.items() if (results / name / "evaluation.json").exists()}
    if len(titles) < 2:
        raise ValueError(f"At least two evaluated A2 runs are needed under {results}, found {len(titles)}")
    runs = [read_run(results / name) for name in titles]
    check_same_test_set(runs)
    classes = runs[0]["evaluation"]["dataset"]["class_names"]
    predictions = {}
    for name in titles:
        with (results / name / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            predictions[name] = {row["image_id"]: row for row in csv.DictReader(handle)}
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        source = {row["image_id"]: row for row in csv.DictReader(handle)}
    samples = []
    for image_id, target in runs[0]["samples"].items():
        row, label = source[image_id], classes[int(target)]
        if row["label"] != label or row["split"] != "test":
            raise ValueError(f"{image_id}: predictions and manifest disagree on the label or split")
        sample = {"image_id": image_id, "image_path": row["image_path"], "label": label}
        for name in titles:
            sample[name] = classes[int(predictions[name][image_id]["y_pred"])]
            sample[f"{name}_confidence"] = float(predictions[name][image_id]["confidence"])
        samples.append(sample)
    return samples, classes, titles, [summarize(run) for run in runs]


def performance_and_cost(summaries):
    columns = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "num_parameters": "Parameters",
               "num_trainable_parameters": "Trainable", "train_and_validation_seconds": "Train + validation (s)",
               "inference_ms_per_sample": "Inference (ms/image)", "device": "Device"}
    return [{"Model": TITLES[row["experiment"]], **{title: format_cell(key, row[key]) for key, title in columns.items()}}
            for row in summaries]


def macro_f1_intervals(samples, classes, titles, pairs, resamples=10_000):
    """Macro-F1 of each model and of each paired difference, with 95% bootstrap intervals.

    Same method as the A3 ablation: test images are resampled within each class.
    """
    index = {label: position for position, label in enumerate(classes)}
    targets = np.array([index[s["label"]] for s in samples])
    runs = {name: {"predictions": np.array([index[s[name]] for s in samples])} for name in titles}
    scores = {name: macro_f1(targets[None], run["predictions"][None], len(classes))[0] for name, run in runs.items()}
    draws = bootstrap_macro_f1(targets, runs, len(classes), resamples)

    def row(label, value, values, sign=""):
        low, high = np.percentile(values, [2.5, 97.5])
        return {"Model or difference": label, "Macro-F1 (points)": f"{100 * value:{sign}.1f}",
                "95% interval": f"[{100 * low:{sign}.1f}, {100 * high:{sign}.1f}]"}

    return [*(row(title, scores[name], draws[name]) for name, title in titles.items()),
            *(row(f"{titles[a]} - {titles[b]}", scores[a] - scores[b], draws[a] - draws[b], "+") for a, b in pairs)]


def accuracy_if_merged(samples, titles, labels):
    """Accuracy if confusions between the given classes did not count. Exploratory: nothing is retrained."""
    def accepted(sample, name):
        return correct(sample, name) or {sample["label"], sample[name]} <= set(labels)
    return [{"Model": title, "Accuracy": ratio(samples, lambda s: correct(s, name)),
             f"Accuracy with {' and '.join(labels)} merged": ratio(samples, lambda s: accepted(s, name))}
            for name, title in titles.items()]


def error_patterns(samples, titles):
    """Partition the test set by which models are correct."""
    patterns = Counter(tuple(correct(sample, name) for name in titles) for sample in samples)
    ordered = sorted(patterns, key=lambda pattern: (-sum(pattern), [not value for value in pattern]))
    return [{**{title: "correct" if value else "wrong" for title, value in zip(titles.values(), pattern)},
             "Images": f"{patterns[pattern]} / {len(samples)} ({100 * patterns[pattern] / len(samples):.1f}%)"}
            for pattern in ordered]


def mcnemar_p(only_first, only_second):
    """Exact two-sided McNemar test on the images where exactly one model is correct."""
    total = only_first + only_second
    tail = sum(comb(total, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2 ** total)


def paired_comparison(samples, first, second):
    """How the errors of two models differ on the same images."""
    outcomes = Counter((correct(s, first), correct(s, second)) for s in samples)
    both_wrong = [s for s in samples if not correct(s, first) and not correct(s, second)]
    return {"Comparison": f"{TITLES[first]} vs {TITLES[second]}", "Both correct": outcomes[True, True],
            "Only the first": outcomes[True, False], "Only the second": outcomes[False, True],
            "Both wrong": outcomes[False, False],
            "Both wrong, same class": ratio(both_wrong, lambda s: s[first] == s[second]),
            "McNemar p": f"{mcnemar_p(outcomes[True, False], outcomes[False, True]):.3g}"}


def class_changes(samples, first, second, top=5):
    """Classes where the first model gains or loses most correct images over the second."""
    support, net = Counter(s["label"] for s in samples), Counter()
    for sample in samples:
        net[sample["label"]] += correct(sample, first) - correct(sample, second)
    ordered = sorted(net.items(), key=lambda item: (-item[1], item[0]))
    gains = [item for item in ordered if item[1] > 0][:top]
    losses = [item for item in reversed(ordered) if item[1] < 0][:top]
    return [{"Comparison": f"{TITLES[first]} vs {TITLES[second]}", "Class": label,
             "Net change in correct images": f"{change:+d} of {support[label]}"} for label, change in gains + losses]


def errors_by_scene_type(samples, titles):
    """Errors for each true scene type, and how many stay inside that type."""
    unknown = {s["label"] for s in samples} - set(SCENE_TYPE)
    if unknown:
        raise ValueError(f"No scene type for {sorted(unknown)}")
    rows = []
    for scene_type in [*SCENE_TYPES, "All"]:
        subset = [s for s in samples if scene_type in (SCENE_TYPE[s["label"]], "All")]
        if not subset:
            continue
        row = {"True scene type": scene_type}
        for name, title in titles.items():
            errors = [s for s in subset if not correct(s, name)]
            row[f"{title}: errors"] = ratio(subset, lambda s: not correct(s, name))
            row[f"{title}: same type"] = ratio(errors, lambda s: SCENE_TYPE[s[name]] == SCENE_TYPE[s["label"]])
        rows.append(row)
    return rows


def confidence_table(samples, titles, threshold=0.9):
    """Compare confidence on correct and wrong predictions, and count confident errors."""
    rows = []
    for name, title in titles.items():
        groups = {outcome: [s[f"{name}_confidence"] for s in samples if correct(s, name) == outcome]
                  for outcome in (True, False)}
        mean = {outcome: f"{100 * sum(values) / len(values):.1f}%" if values else "-" for outcome, values in groups.items()}
        rows.append({"Model": title, "Mean confidence when correct": mean[True], "Mean confidence when wrong": mean[False],
                     f"Errors above {100 * threshold:.0f}% confidence":
                         ratio([s for s in samples if not correct(s, name)], lambda s: s[f"{name}_confidence"] > threshold)})
    return rows

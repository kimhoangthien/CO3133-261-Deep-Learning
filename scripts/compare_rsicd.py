"""Compare finished A2 or A3 runs on RSICD without retraining or re-evaluating.

Reads training.json, evaluation.json and predictions.csv from
results/<assignment>/<experiment>/ and writes comparison.csv, comparison.md and
per_class_metrics.csv to results/<assignment>/. It stops if the runs did not
score exactly the same test samples, and lists every other protocol difference.

    python -m scripts.compare_rsicd --assignment a3
"""
import argparse
import csv
import json
from pathlib import Path

import torch

from src.tasks.classification.evaluator import write_csv
from src.tasks.classification.metrics import classification_metrics, per_class_metrics

EXPERIMENTS = {"a2": ["simple_cnn", "resnet18_frozen", "resnet18_finetune"],
               "a3": ["image_only", "text_only", "concat_fusion", "gated_fusion"]}
FILES = ("training.json", "evaluation.json", "predictions.csv")
PERCENTAGES = ("accuracy", "macro_f1", "best_validation_accuracy")


def read_run(directory):
    """Load one run and check that its three files describe the same model."""
    missing = [name for name in FILES if not (directory / name).exists()]
    if missing:
        raise ValueError(f"{directory.name}: missing {', '.join(missing)}; run src.evaluate again")
    training, evaluation = (json.loads((directory / name).read_text(encoding="utf-8"))
                            for name in FILES[:2])
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))

    for key in ("assignment", "task", "model", "seed", "training"):
        if training["config"].get(key) != evaluation["config"].get(key):
            raise ValueError(f"{directory.name}: training and evaluation configs differ on {key}")
    if training["dataset"] != evaluation["dataset"]:
        raise ValueError(f"{directory.name}: training and evaluation datasets differ")
    epoch = evaluation["checkpoint_epoch"]
    if not (epoch <= len(training["history"]) and training["history"][epoch - 1]["val_accuracy"]
            == training["best_validation_accuracy"]):
        raise ValueError(f"{directory.name}: evaluated checkpoint is not this run's best epoch")
    targets, predicted = (torch.tensor([int(row[key]) for row in predictions])
                          for key in ("y_true", "y_pred"))
    matrix = classification_metrics(targets, predicted, evaluation["dataset"]["num_classes"])["confusion_matrix"]
    if matrix != evaluation["metrics"]["confusion_matrix"]:
        raise ValueError(f"{directory.name}: predictions.csv does not match evaluation.json")
    return {"name": directory.name, "training": training, "evaluation": evaluation,
            "samples": {row["image_id"]: row["y_true"] for row in predictions},
            "captions": {row["caption_id"] for row in predictions if "caption_id" in row}}


def check_same_test_set(runs):
    reference = runs[0]
    for run in runs[1:]:
        for key in ("manifest_sha256", "class_names"):
            if run["evaluation"]["dataset"][key] != reference["evaluation"]["dataset"][key]:
                raise ValueError(f"{run['name']} and {reference['name']} use a different {key}")
        for key in ("samples", "captions"):
            if run[key] != reference[key]:
                raise ValueError(f"{run['name']} and {reference['name']} scored different test {key}")


def protocol(run):
    """Factors that should be equal across runs; None means not applicable."""
    config, dataset = run["evaluation"]["config"], run["evaluation"]["dataset"]
    training, parameters = config["training"], config["model"].get("parameters", {})
    rate = training["learning_rate"]
    factors = {"seed": config["seed"], "epochs": training["epochs"],
               "batch size": config["dataset"]["batch_size"],
               "weight decay": training.get("weight_decay", 0.0), "head learning rate": rate,
               "image preprocessing": dataset["transform"],
               "caption policy": dataset.get("caption_policy"), "tokenizer": dataset.get("tokenizer"),
               "max text length": dataset.get("max_length"),
               "training device": run["training"]["device"].split(":")[0],
               "evaluation device": run["evaluation"]["device"].split(":")[0]}
    if config["assignment"] == "a3":
        # A2 varies the backbone policy on purpose; in A3 it must stay fixed.
        for modality in ("image", "text"):
            if config["model"]["name"] in (f"{modality}_only", "concat", "gated"):
                factors[f"{modality} backbone learning rate"] = (
                    "frozen" if parameters.get(f"freeze_{modality}")
                    else training.get(f"{modality}_backbone_learning_rate") or rate)
    return factors


def protocol_differences(runs):
    factors = {run["name"]: protocol(run) for run in runs}
    differences = []
    for key in dict.fromkeys(key for values in factors.values() for key in values):
        found = {name: values[key] for name, values in factors.items() if values.get(key) is not None}
        if len(set(found.values())) > 1:
            differences.append(f"{key}: " + ", ".join(f"{name}={value}" for name, value in found.items()))
    return differences


def summarize(run):
    training, metrics = run["training"], run["evaluation"]["metrics"]
    return {"experiment": run["name"], "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "num_parameters": metrics["num_parameters"],
            "num_trainable_parameters": metrics.get("num_trainable_parameters", ""),
            # A2 stores the full loop separately; A3 training_seconds already includes validation.
            "train_and_validation_seconds": training.get("total_seconds", training["training_seconds"]),
            "inference_ms_per_sample": metrics["inference_ms_per_sample"],
            "best_validation_accuracy": training["best_validation_accuracy"],
            "best_epoch": run["evaluation"]["checkpoint_epoch"], "epochs": len(training["history"]),
            "test_samples": metrics["num_samples"], "device": run["evaluation"]["device"]}


def format_cell(key, value):
    if value == "":
        return "not recorded"
    if key in PERCENTAGES:
        return f"{100 * value:.2f}%"
    if key == "inference_ms_per_sample":
        return f"{value:.3f}"
    if key == "train_and_validation_seconds":
        return f"{value:.0f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def compare(root, experiments):
    """Write the comparison files and return the Markdown text."""
    root = Path(root)
    missing = [name for name in experiments if not (root / name / "evaluation.json").exists()]
    runs = [read_run(root / name) for name in experiments if name not in missing]
    if not runs:
        raise ValueError(f"No evaluated run under {root}")
    check_same_test_set(runs)
    rows = [summarize(run) for run in runs]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
    lines += ["| " + " | ".join(format_cell(*cell) for cell in row.items()) + " |" for row in rows]
    lines += ["", f"All rows score the same {rows[0]['test_samples']:,} test images.",
              "Times are only comparable when the runs used identical hardware."]
    if missing:
        lines += ["", "**Still missing:** " + ", ".join(missing)]
    differences = protocol_differences(runs)
    if differences:
        lines += ["", "**Protocol differences to resolve or report:**", ""]
        lines += [f"- {difference}" for difference in differences]
    text = "\n".join(lines) + "\n"

    write_csv(root / "comparison.csv", rows)
    write_csv(root / "per_class_metrics.csv", [
        {"experiment": run["name"], **row} for run in runs
        for row in per_class_metrics(run["evaluation"]["metrics"]["confusion_matrix"],
                                     run["evaluation"]["dataset"]["class_names"])])
    (root / "comparison.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description="Compare finished A2 or A3 runs")
    parser.add_argument("--assignment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--experiments", nargs="+", help="result folders to compare, in table order")
    args = parser.parse_args()
    try:
        print(compare(Path(args.results) / args.assignment,
                      args.experiments or EXPERIMENTS[args.assignment]))
    except ValueError as error:
        raise SystemExit(f"Comparison refused: {error}")


if __name__ == "__main__":
    main()

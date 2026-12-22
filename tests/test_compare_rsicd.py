"""Checks for the A2/A3 comparison: equal test samples and visible protocol differences."""
import csv
import json
import pytest
import torch
from scripts.compare_rsicd import EXPERIMENTS, compare
from src.tasks.classification.metrics import classification_metrics

TARGETS = [0, 0, 1, 1]
MODES = {"image_only": "image_only", "text_only": "text_only", "concat_fusion": "concat", "gated_fusion": "gated"}


def write_run(root, name, predictions, assignment="a3", **changes):
    """Write one finished run in the format produced by the project's trainers and evaluators."""
    training = {"epochs": 2, "learning_rate": 0.001, "weight_decay": 0.0}
    if assignment == "a3":
        training.update({f"{m}_backbone_learning_rate": rate for m, rate in (("image", 1e-4), ("text", 2e-5))
                         if name not in {"image": ["text_only"], "text": ["image_only"]}[m]})
    training.update(changes.get("training", {}))
    config = {"assignment": assignment, "task": "t", "experiment_name": name, "seed": changes.get("seed", 42),
              "dataset": {"batch_size": 32}, "model": {"name": MODES.get(name, name), "parameters": {}},
              "training": training}
    dataset = {"num_classes": 2, "class_names": ["Airport", "Beach"], "transform": "resize",
               "manifest_sha256": changes.get("manifest", "abc")}
    metrics = classification_metrics(torch.tensor(TARGETS), torch.tensor(predictions), 2)
    metrics.update(num_parameters=1000, num_trainable_parameters=10, inference_ms_per_sample=0.5, num_samples=4)
    history = [{"val_accuracy": 0.5}, {"val_accuracy": 0.75}]
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "training.json").write_text(json.dumps({
        "config": config, "dataset": dataset, "history": history, "training_seconds": 60.0,
        "best_validation_accuracy": 0.75, "device": "cuda", **changes.get("times", {})}), encoding="utf-8")
    (directory / "evaluation.json").write_text(json.dumps({
        "config": config, "dataset": dataset, "metrics": metrics, "device": changes.get("device", "cuda"),
        "checkpoint_epoch": changes.get("epoch", 2)}), encoding="utf-8")
    ids = changes.get("ids", ["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
    rows = [{"image_id": i, "y_true": t, "y_pred": p, "confidence": 0.9} for i, t, p in zip(ids, TARGETS, predictions)]
    if assignment == "a3":
        rows = [{"caption_id": row["image_id"] + ":0", **row} for row in rows]
    with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[::changes.get("order", 1)])


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_complete_a3_comparison(tmp_path):
    predictions = {"image_only": [0, 1, 1, 0], "text_only": [0, 0, 1, 0],
                   "concat_fusion": TARGETS, "gated_fusion": TARGETS}
    for name, values in predictions.items():
        # Row order must not matter: samples are matched on their IDs.
        write_run(tmp_path, name, values, order=-1 if name == "gated_fusion" else 1)
    text = compare(tmp_path, EXPERIMENTS["a3"])
    assert "Still missing" not in text and "Protocol differences" not in text
    rows = read_csv(tmp_path / "comparison.csv")
    assert [row["experiment"] for row in rows] == EXPERIMENTS["a3"]
    assert [float(row["accuracy"]) for row in rows] == [0.5, 0.75, 1, 1]
    classes = read_csv(tmp_path / "per_class_metrics.csv")
    assert len(classes) == 4 * 2
    assert [float(row["recall"]) for row in classes if row["experiment"] == "text_only"] == [1, 0.5]


def test_a2_uses_the_full_training_loop_time(tmp_path):
    write_run(tmp_path, "resnet18_frozen", TARGETS, "a2", times={"training_seconds": 60.0, "total_seconds": 90.0})
    text = compare(tmp_path, EXPERIMENTS["a2"])
    assert "**Still missing:** simple_cnn, resnet18_finetune" in text
    assert float(read_csv(tmp_path / "comparison.csv")[0]["train_and_validation_seconds"]) == 90


@pytest.mark.parametrize("change, message", [
    ({"training": {"learning_rate": 2e-5}}, "head learning rate: image_only=0.001, text_only=2e-05"),
    ({"seed": 7}, "seed: image_only=42, text_only=7"),
    ({"device": "cpu"}, "evaluation device: image_only=cuda, text_only=cpu"),
])
def test_protocol_differences_are_reported(tmp_path, change, message):
    write_run(tmp_path, "image_only", TARGETS)
    write_run(tmp_path, "text_only", TARGETS, **change)
    assert message in compare(tmp_path, EXPERIMENTS["a3"])


def test_backbone_rate_falls_back_to_the_single_rate(tmp_path):
    write_run(tmp_path, "concat_fusion", TARGETS)
    write_run(tmp_path, "gated_fusion", TARGETS, training={"text_backbone_learning_rate": None})
    assert "text backbone learning rate: concat_fusion=2e-05, gated_fusion=0.001" in compare(
        tmp_path, EXPERIMENTS["a3"])


@pytest.mark.parametrize("change, message", [
    ({"manifest": "other"}, "manifest_sha256"),
    ({"ids": ["a.jpg", "b.jpg", "c.jpg", "other.jpg"]}, "different test samples"),
    ({"epoch": 1}, "best epoch"),
])
def test_incomparable_runs_are_refused_without_output(tmp_path, change, message):
    write_run(tmp_path, "image_only", TARGETS)
    write_run(tmp_path, "text_only", TARGETS, **change)
    with pytest.raises(ValueError, match=message):
        compare(tmp_path, EXPERIMENTS["a3"])
    assert not (tmp_path / "comparison.csv").exists()


def test_stale_or_missing_predictions_are_refused(tmp_path):
    write_run(tmp_path, "image_only", TARGETS)
    path = tmp_path / "image_only" / "predictions.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",1,1,", ",1,0,", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match evaluation.json"):
        compare(tmp_path, EXPERIMENTS["a3"])
    path.unlink()
    with pytest.raises(ValueError, match="missing predictions.csv"):
        compare(tmp_path, EXPERIMENTS["a3"])

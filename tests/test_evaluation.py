"""Regression checks for the shared, architecture-independent evaluation protocol."""
import csv
import json
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.tasks.classification.evaluator import evaluate, evaluate_bundle
from src.tasks.classification.metrics import classification_metrics, count_parameters, per_class_metrics


def test_macro_f1_includes_all_ten_classes():
    result = classification_metrics(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 1]), 10)
    assert result["accuracy"] == 0.75
    assert result["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 10)
    assert len(result["confusion_matrix"]) == 10


def test_evaluation_predictions_loss_and_total_parameters():
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    model.weight.requires_grad_(False)
    inputs = torch.tensor([[4., 0.], [0., 4.], [4., 0.]])
    labels = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    criterion = torch.nn.CrossEntropyLoss()
    result = evaluate(model, loader, "cpu", 2, criterion, collect_predictions=True)
    assert result["predictions"] == [0, 1, 0]
    assert result["targets"] == labels.tolist()
    assert result["loss"] == pytest.approx(criterion(inputs, labels).item())
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx(2 / 3)
    assert result["num_parameters"] == count_parameters(model) == 4
    assert result["num_samples"] == 3
    assert result["inference_seconds"] >= 0
    assert result["inference_ms_per_sample"] == pytest.approx(1000 * result["inference_seconds"] / 3)
    bundle = {"loaders": {"test": loader}, "metadata": {"num_classes": 2}}
    bundled = evaluate_bundle(model, bundle, {}, torch.device("cpu"))
    assert bundled["loss"] == pytest.approx(result["loss"])
    assert "predictions" not in bundled and "targets" not in bundled


def test_empty_evaluation_is_rejected():
    loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="empty loader"):
        evaluate(torch.nn.Identity(), loader, "cpu", 2)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_logits_are_rejected_without_loss(value):
    loader = DataLoader(TensorDataset(torch.full((2, 2), value), torch.zeros(2, dtype=torch.long)))
    with pytest.raises(FloatingPointError, match="evaluation logits"):
        evaluate(torch.nn.Identity(), loader, "cpu", 2)


def test_nonfinite_evaluation_loss_is_rejected():
    loader = DataLoader(TensorDataset(torch.ones(2, 2), torch.zeros(2, dtype=torch.long)))
    with pytest.raises(FloatingPointError, match="evaluation loss"):
        evaluate(torch.nn.Identity(), loader, "cpu", 2,
                 lambda logits, labels: logits.sum() * float("nan"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def rsicd_config(tmp_path):
    """Five test images whose class (and only their class) is given by their color."""
    from PIL import Image
    root = tmp_path / "rsicd"
    (root / "raw").mkdir(parents=True)
    (root / "processed").mkdir()
    colors = {"airport": (255, 0, 0), "beach": (0, 255, 0), "forest": (0, 0, 255)}
    samples = [("train", name) for name in colors] + [("val", name) for name in colors]
    samples += [("test", name) for name in ("forest", "airport", "beach", "beach", "airport")]
    rows = []
    for index, (split, label) in enumerate(samples):
        name = f"{split}_{index}_{label}.png"
        Image.new("RGB", (8, 8), color=colors[label]).save(root / "raw" / name)
        rows.append({"image_id": name, "image_path": name, "label": label,
                     "captions": json.dumps(["A caption."]), "split": split})
    with (root / "processed" / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"assignment": "a2", "task": "classification", "experiment_name": "tiny", "seed": 42,
            "device": "cpu", "dataset": {"name": "rsicd", "root": str(root), "batch_size": 2, "image_size": 8},
            "model": {"name": "simple_cnn", "parameters": {}},
            "training": {"epochs": 1, "learning_rate": 0.001},
            **{kind: {"root": str(tmp_path / kind)} for kind in ("checkpoint", "logging", "results")}}


class ColorModel(torch.nn.Module):
    """Predict the class from the dominant channel, but call every beach an airport."""
    def forward(self, images):
        scores = images.mean((2, 3))
        beach = scores.argmax(1) == 1
        scores[beach] = torch.tensor([5.0, 0.0, 0.0])
        return scores


def test_per_class_metrics_match_hand_computed_values():
    rows = per_class_metrics([[3, 1, 0], [2, 2, 0], [0, 0, 0]], ["a", "b", "absent"])
    assert [row["support"] for row in rows] == [4, 4, 0]
    assert [row["precision"] for row in rows] == pytest.approx([3 / 5, 2 / 3, 0])
    assert [row["recall"] for row in rows] == pytest.approx([3 / 4, 1 / 2, 0])
    assert [row["f1"] for row in rows] == pytest.approx([2 / 3, 4 / 7, 0])
    with pytest.raises(ValueError, match="class_names"):
        per_class_metrics([[1, 0], [0, 1]], ["a"])


@pytest.mark.parametrize("shuffle", [False, True])
def test_prediction_export_keeps_each_image_with_its_id(rsicd_config, tmp_path, shuffle):
    from src.datasets.rsicd import build_rsicd
    bundle = build_rsicd(rsicd_config)
    if shuffle:
        bundle["loaders"]["test"] = DataLoader(bundle["loaders"]["test"].dataset, batch_size=2, shuffle=True)
    result = evaluate_bundle(ColorModel(), bundle, rsicd_config, "cpu")
    names = bundle["metadata"]["class_names"]
    rows = read_csv(tmp_path / "results/a2/tiny/predictions.csv")
    assert list(rows[0]) == ["image_id", "y_true", "y_pred", "confidence"]
    assert len({row["image_id"] for row in rows}) == len(rows) == result["num_samples"] == 5
    for row in rows:
        label = row["image_id"].removesuffix(".png").split("_")[2]
        assert names[int(row["y_true"])] == label
        assert names[int(row["y_pred"])] == ("airport" if label == "beach" else label)
        assert 1 / 3 < float(row["confidence"]) <= 1
    accuracy = sum(row["y_true"] == row["y_pred"] for row in rows) / len(rows)
    assert result["accuracy"] == pytest.approx(accuracy) == pytest.approx(3 / 5)
    classes = read_csv(tmp_path / "results/a2/tiny/per_class_metrics.csv")
    assert [row["class_name"] for row in classes] == names
    assert sum(int(row["support"]) for row in classes) == 5
    assert sum(float(row["f1"]) for row in classes) / 3 == pytest.approx(result["macro_f1"])


def test_a2_checkpoint_evaluation_writes_every_artifact(rsicd_config, tmp_path):
    from src.evaluate import run as run_evaluation
    from src.train import run as run_training
    trained = run_training(rsicd_config)
    result = run_evaluation(rsicd_config, trained["checkpoint"])
    output = tmp_path / "results/a2/tiny"
    assert json.loads((output / "evaluation.json").read_text(encoding="utf-8")) == result
    assert len(read_csv(output / "predictions.csv")) == result["metrics"]["num_samples"]
    assert len(read_csv(output / "per_class_metrics.csv")) == 3


def test_frozen_parameters_are_not_counted_as_trainable():
    from src.models.a2.resnet18 import ResNet18Classifier
    model = ResNet18Classifier(31, pretrained=False, freeze_backbone=True)
    assert count_parameters(model) == 11_192_415
    assert count_parameters(model, trainable_only=True) == 512 * 31 + 31


def test_datasets_without_image_ids_export_nothing(tmp_path):
    loader = DataLoader(TensorDataset(torch.eye(2), torch.tensor([0, 1])))
    config = {"assignment": "a1", "experiment_name": "x", "results": {"root": str(tmp_path)}}
    bundle = {"loaders": {"test": loader}, "metadata": {"num_classes": 2}}
    assert evaluate_bundle(torch.nn.Identity(), bundle, config, "cpu")["accuracy"] == 1
    assert not list(tmp_path.iterdir())

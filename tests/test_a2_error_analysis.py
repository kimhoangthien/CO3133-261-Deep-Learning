"""Checks for the A2 error-analysis tables."""
import csv
import json
import pytest
import torch
from scripts import a2_error_analysis as analysis
from scripts import error_analysis_common as common
from scripts.benchmark_a2_inference import time_models
from src.tasks.classification.metrics import classification_metrics

CLASSES = ["Beach", "DenseResidential", "MediumResidential"]
W, D, M = CLASSES
# label, then Simple CNN, frozen and fine-tuned predictions
CASES = [(W, W, W, W), (W, D, W, W), (D, M, D, M), (D, W, D, D), (M, D, D, M), (M, D, D, D)]
CNN, FROZEN, TUNED = analysis.TITLES


def write_results(root, names):
    index = {label: position for position, label in enumerate(CLASSES)}
    for name in names:
        column = 1 + list(analysis.TITLES).index(name)
        metrics = classification_metrics(torch.tensor([index[c[0]] for c in CASES]),
                                         torch.tensor([index[c[column]] for c in CASES]), 3)
        metrics.update(num_parameters=1000, num_trainable_parameters=10, inference_ms_per_sample=0.5, num_samples=6)
        config = {"assignment": "a2", "task": "classification", "seed": 42, "model": {"name": name}, "training": {}}
        dataset = {"num_classes": 3, "class_names": CLASSES, "manifest_sha256": "a"}
        (root / name).mkdir(parents=True)
        (root / name / "training.json").write_text(json.dumps(
            {"config": config, "dataset": dataset, "history": [{"val_accuracy": 0.5}], "best_validation_accuracy": 0.5,
             "training_seconds": 60, "total_seconds": 90}), encoding="utf-8")
        (root / name / "evaluation.json").write_text(json.dumps(
            {"config": config, "dataset": dataset, "metrics": metrics, "checkpoint_epoch": 1, "device": "cpu"}), encoding="utf-8")
        rows = [[f"{i}.jpg", index[c[0]], index[c[column]], 0.95 if i % 2 else 0.5] for i, c in enumerate(CASES)]
        with (root / name / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows([["image_id", "y_true", "y_pred", "confidence"], *(rows[::-1] if column == 2 else rows)])
    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["image_id", "image_path", "label", "split"], *(
            [f"{i}.jpg", f"{i}.jpg", case[0], "test"] for i, case in enumerate(CASES))])
    return root, manifest


@pytest.fixture
def loaded(tmp_path):
    return analysis.load_samples(*write_results(tmp_path, analysis.TITLES))


def test_samples_are_joined_on_image_id(loaded):
    samples, classes, titles, summaries = loaded
    assert classes == CLASSES and titles == analysis.TITLES
    assert [tuple(s[key] for key in ("label", CNN, FROZEN, TUNED)) for s in samples] == CASES
    rows = analysis.performance_and_cost(summaries)
    assert [row["Accuracy"] for row in rows] == ["16.67%", "66.67%", "66.67%"]
    assert rows[0]["Train + validation (s)"] == "90"


def test_missing_run_is_skipped_but_one_run_is_not_enough(tmp_path):
    results, manifest = write_results(tmp_path / "two", [FROZEN, TUNED])
    assert list(analysis.load_samples(results, manifest)[2]) == [FROZEN, TUNED]
    with pytest.raises(ValueError, match="At least two"):
        analysis.load_samples(*write_results(tmp_path / "one", [FROZEN]))


def test_error_patterns_partition_the_test_set(loaded):
    samples, _, titles, _ = loaded
    rows = analysis.error_patterns(samples, titles)
    assert [(*(row[title] for title in titles.values()), row["Images"].split(" / ")[0]) for row in rows] == [
        ("correct", "correct", "correct", "1"), ("wrong", "correct", "correct", "2"),
        ("wrong", "correct", "wrong", "1"), ("wrong", "wrong", "correct", "1"), ("wrong", "wrong", "wrong", "1")]


def test_paired_comparison(loaded):
    row = analysis.paired_comparison(loaded[0], TUNED, FROZEN)
    assert [row[key] for key in ("Both correct", "Only the first", "Only the second", "Both wrong")] == [3, 1, 1, 1]
    assert row["Both wrong, same class"] == "1 / 1 (100.0%)"


@pytest.mark.parametrize("first, second, expected", [(0, 0, 1), (5, 5, 1), (0, 5, 0.0625), (2, 8, 0.109375), (8, 2, 0.109375)])
def test_mcnemar_matches_known_binomial_values(first, second, expected):
    assert analysis.mcnemar_p(first, second) == pytest.approx(expected)


def test_class_changes_report_gains_and_losses(loaded):
    rows = analysis.class_changes(loaded[0], TUNED, FROZEN)
    assert [(row["Class"], row["Net change in correct images"]) for row in rows] == [(M, "+1 of 2"), (D, "-1 of 2")]


def test_scene_types_cover_all_rsicd_classes_once(loaded):
    labels = [label for group in analysis.SCENE_TYPES.values() for label in group]
    assert len(labels) == len(set(labels)) == 31
    rows = {row["True scene type"]: row for row in analysis.errors_by_scene_type(loaded[0], loaded[2])}
    assert list(rows) == ["Residential", "Water", "All"]
    assert rows["Residential"]["Simple CNN: errors"] == "4 / 4 (100.0%)"
    assert rows["Residential"]["Simple CNN: same type"] == "3 / 4 (75.0%)"
    assert rows["Water"]["Simple CNN: same type"] == "0 / 1 (0.0%)"


def test_confident_errors_are_counted(loaded):
    row = analysis.confidence_table(loaded[0], loaded[2])[0]
    assert row["Errors above 90% confidence"] == "3 / 5 (60.0%)"
    assert row["Mean confidence when correct"] == "50.0%"


def test_review_uses_a_reproducible_random_sample(loaded, tmp_path):
    names = (FROZEN, TUNED)
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    assert all(common.write_review(path, loaded[0], names, limit=2) for path in paths)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert paths[0].read_text(encoding="utf-8").count(".jpg") == 2


def test_macro_f1_intervals_contain_the_measured_scores(loaded):
    samples, classes, titles, summaries = loaded
    rows = analysis.macro_f1_intervals(samples, classes, titles, [(TUNED, FROZEN), (FROZEN, CNN)], resamples=200)
    assert [row["Macro-F1 (points)"] for row in rows[:3]] == [f"{100 * s['macro_f1']:.1f}" for s in summaries]
    assert rows[4]["Model or difference"] == "Frozen ResNet18 - Simple CNN"
    assert float(rows[4]["Macro-F1 (points)"]) == pytest.approx(
        100 * (summaries[1]["macro_f1"] - summaries[0]["macro_f1"]), abs=0.05)
    for row in rows:
        low, high = map(float, row["95% interval"].strip("[]").split(", "))
        assert low <= float(row["Macro-F1 (points)"]) <= high


def test_merging_classes_only_forgives_confusions_between_them(loaded):
    rows = analysis.accuracy_if_merged(loaded[0], loaded[2], (D, M))
    assert [row[f"Accuracy with {D} and {M} merged"].split(" ")[0] for row in rows] == ["4", "6", "6"]


def test_inference_benchmark_times_every_model():
    calls = []
    models = {name: lambda images, name=name: calls.append(name) for name in "ab"}
    times = time_models(models, torch.zeros(2, 3, 4, 4), rounds=3, warmup=1)
    assert calls == ["a", "b"] * 4 and set(times) == {"a", "b"} and min(times.values()) >= 0

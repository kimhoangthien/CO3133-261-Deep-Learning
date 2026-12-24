"""Checks for the A3 ablation criterion defined in the report."""
import csv
import json
import numpy as np
import pytest
import torch
from scripts import ablation_verdicts as ablation
from src.tasks.classification.metrics import classification_metrics

CLASSES = ["Airport", "BareLand", "Beach"]
TARGETS = np.repeat([0, 1, 2], 60)


def with_errors(count, start=0):
    """Correct predictions except for `count` images spread over all classes."""
    predictions = TARGETS.copy()
    wrong = (start + 7 * np.arange(count)) % len(TARGETS)
    predictions[wrong] = (predictions[wrong] + 1) % 3
    return predictions


def make_runs(image, text, concat, gated, val=(0.5, 0.6)):
    return {name: {"predictions": with_errors(count), "val_macro_f1": score}
            for name, count, score in zip(ablation.RUNS, (image, text, concat, gated), (*val, 0.9, 0.9))}


def write_results(root, runs):
    for position, (name, run) in enumerate(runs.items()):
        (root / name).mkdir(parents=True)
        (root / name / "training.json").write_text(json.dumps(
            {"history": [{"val_macro_f1": 0.0}, {"val_macro_f1": run["val_macro_f1"]}]}), encoding="utf-8")
        (root / name / "evaluation.json").write_text(json.dumps(
            {"checkpoint_epoch": 2, "dataset": {"class_names": CLASSES},
             "metrics": {"accuracy": float((run["predictions"] == TARGETS).mean())}}), encoding="utf-8")
        rows = [{"image_id": f"{i}.jpg", "y_true": t, "y_pred": p}
                for i, (t, p) in enumerate(zip(TARGETS, run["predictions"]))]
        with (root / name / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows[::-1] if position % 2 else rows)


def test_macro_f1_matches_the_project_metric():
    rng = np.random.default_rng(0)
    # Class 4 is never a target or a prediction, class 3 is only predicted.
    targets, predictions = rng.integers(0, 3, (20, 50)), rng.integers(0, 4, (20, 50))
    expected = [classification_metrics(torch.tensor(t), torch.tensor(p), 5)["macro_f1"]
                for t, p in zip(targets, predictions)]
    assert ablation.macro_f1(targets, predictions, 5) == pytest.approx(expected)


def test_bootstrap_is_paired_and_reproducible():
    runs = make_runs(30, 30, 10, 10)
    scores = ablation.bootstrap_macro_f1(TARGETS, runs, 3, resamples=700)
    assert len(scores["image_only"]) == 700 and scores["image_only"].std() > 0
    # Identical predictions must give identical scores on every resample.
    assert np.array_equal(scores["image_only"], scores["text_only"])
    again = ablation.bootstrap_macro_f1(TARGETS, runs, 3, resamples=700)
    assert np.array_equal(scores["concat_fusion"], again["concat_fusion"])


@pytest.mark.parametrize("low, high, accuracy, expected", [
    (0.01, 0.03, 0.02, "supported"), (-0.03, -0.01, -0.02, "contradicted"),
    (-0.01, 0.03, 0.02, "inconclusive"), (0.01, 0.03, -0.02, "inconclusive"),
    (-0.03, -0.01, 0.02, "inconclusive"), (0.0, 0.0, 0.0, "inconclusive")])
def test_verdict_follows_the_report_criterion(low, high, accuracy, expected):
    assert ablation.verdict(low, high, accuracy) == expected


def test_clear_differences_get_the_right_verdicts():
    rows = ablation.evaluate_hypotheses(TARGETS, 3, make_runs(image=20, text=80, concat=2, gated=2), 1000)
    assert [(row["hypothesis"], row["verdict"]) for row in rows] == [
        ("H1", "contradicted"), ("H2", "supported"), ("H2", "supported"), ("H3", "inconclusive")]
    for row in rows:
        assert row["ci_low"] <= row["macro_f1_difference"] <= row["ci_high"]


@pytest.mark.parametrize("val, expected", [((0.5, 0.6), "text_only"), ((0.7, 0.6), "image_only")])
def test_h2_reference_is_chosen_on_validation(val, expected):
    # Text-only always has the better test score, so using it would be a leak in the second case.
    rows = ablation.evaluate_hypotheses(TARGETS, 3, make_runs(60, 20, 5, 5, val), 50)
    assert [row["reference"] for row in rows if row["hypothesis"] == "H2"] == [expected, expected]


def test_command_line_outputs(tmp_path, monkeypatch, capsys):
    runs = make_runs(40, 20, 5, 5)
    write_results(tmp_path / "a3", runs)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "captions"])
        for i, label in enumerate(TARGETS):
            named = {0: "an airport", 1: "some bare land", 2: "sand and water"}[label]
            writer.writerow([f"{i}.jpg", json.dumps([named, "beach"])])
    monkeypatch.setattr("sys.argv", ["ablation", "--results", str(tmp_path / "a3"), "--manifest", str(manifest)])
    ablation.main()
    assert "H1 text_only - image_only" in capsys.readouterr().out
    with (tmp_path / "a3/ablation_verdicts.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    with (tmp_path / "a3/ablation_by_caption.csv").open(encoding="utf-8", newline="") as handle:
        groups = list(csv.DictReader(handle))
    # Only the first caption counts, so beaches are "not mentioned".
    assert [(row["class_mentioned"], row["images"]) for row in groups] == [("True", "120"), ("False", "60")]
    beaches = (runs["text_only"]["predictions"] == TARGETS)[TARGETS == 2].mean()
    assert float(groups[1]["text_only"]) == pytest.approx(beaches)


@pytest.mark.parametrize("breakage, message", [
    ("missing", "missing gated_fusion/predictions.csv"),
    ("label", "same labelled images"), ("prediction", "does not match evaluation.json")])
def test_inconsistent_runs_are_refused(tmp_path, breakage, message):
    write_results(tmp_path, make_runs(40, 20, 5, 5))
    path = tmp_path / "gated_fusion" / "predictions.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    if breakage == "missing":
        path.unlink()
    else:
        image_id, target, prediction = lines[1].split(",")
        changed = [image_id, str((int(target) + 1) % 3), prediction] if breakage == "label" else [
            image_id, target, str((int(prediction) + 1) % 3)]
        path.write_text("\n".join([lines[0], ",".join(changed), *lines[2:]]), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ablation.load_runs(tmp_path)

"""Checks for the A3 error-analysis tables and the gated logit decomposition."""
import csv
import json
import numpy as np
import pytest
import torch
from scripts import a3_error_analysis as analysis
from scripts import error_analysis_common as common
from src.models.a3.multimodal_classifier import MultimodalClassifier
from src.tasks.classification.metrics import classification_metrics

CLASSES = ["Airport", "BareLand", "Beach"]
A, B, C = CLASSES
# label, first caption, then image-only, text-only, concat and gated predictions
CASES = [(A, "an airport", A, A, A, A), (A, "a runway", A, B, A, B), (B, "some bare land", A, B, B, B),
         (B, "a beach", C, C, B, C), (C, "sand and water", A, B, A, C), (C, "a beach", C, C, C, A)]


@pytest.fixture
def files(tmp_path):
    index = {name: position for position, name in enumerate(CLASSES)}
    for column, name in enumerate(analysis.RUNS, start=2):
        directory = tmp_path / "results" / name
        directory.mkdir(parents=True)
        accuracy = np.mean([case[column] == case[0] for case in CASES])
        (directory / "training.json").write_text(json.dumps({"history": [{"val_macro_f1": 0.5}]}), encoding="utf-8")
        (directory / "evaluation.json").write_text(json.dumps(
            {"checkpoint_epoch": 1, "dataset": {"class_names": CLASSES}, "metrics": {"accuracy": accuracy}}), encoding="utf-8")
        rows = [[f"{i}.jpg", index[case[0]], index[case[column]], 0.5 + i / 100] for i, case in enumerate(CASES)]
        with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows([["image_id", "y_true", "y_pred", "confidence"], *(rows[::-1] if column % 2 else rows)])
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["image_id", "image_path", "label", "captions", "split"], *(
            [f"{i}.jpg", f"{i}.jpg", case[0], json.dumps([case[1], "an airport"]), "test"] for i, case in enumerate(CASES))])
    return tmp_path / "results", manifest


def test_samples_are_joined_and_grouped(files):
    samples, classes = analysis.load_samples(*files)
    assert classes == CLASSES
    assert [tuple(s[key] for key in ("label", "caption", *analysis.RUNS)) for s in samples] == CASES
    assert [s["gated_fusion_confidence"] for s in samples] == pytest.approx([0.5 + i / 100 for i in range(6)])
    both, image, text, same, neither = analysis.GROUPS
    assert [s["group"] for s in samples] == [both, image, text, same, neither, both]
    named, other, nothing = analysis.CAPTION_TYPES
    assert [s["caption_type"] for s in samples] == [named, nothing, named, other, nothing, named]


def test_manifest_label_mismatch_is_refused(files):
    results, manifest = files
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("0.jpg,0.jpg,Airport", "0.jpg,0.jpg,Beach"), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        analysis.load_samples(results, manifest)


def test_fusion_effects_use_the_right_denominators(files):
    samples, _ = analysis.load_samples(*files)
    effects = {row["Effect"]: (row["Concatenation"], row["Gated"]) for row in analysis.fusion_effects(samples)}
    assert effects == {
        "Fixes image-only errors": ("2 / 3 (66.7%)", "2 / 3 (66.7%)"),
        "Fixes text-only errors": ("2 / 3 (66.7%)", "1 / 3 (33.3%)"),
        "Correct although both were wrong": ("1 / 2 (50.0%)", "1 / 2 (50.0%)"),
        "Breaks correct image-only predictions": ("0 / 3 (0.0%)", "2 / 3 (66.7%)"),
        "Breaks correct text-only predictions": ("0 / 3 (0.0%)", "1 / 3 (33.3%)"),
        "New error although both were correct": ("0 / 2 (0.0%)", "1 / 2 (50.0%)")}


def test_group_table_covers_every_image(files):
    samples, _ = analysis.load_samples(*files)
    rows = analysis.accuracy_by(samples, "group", analysis.GROUPS, analysis.FUSIONS)
    assert sum(int(row["Share of test set"].split(" / ")[0]) for row in rows) == len(CASES)
    assert (rows[0]["Concatenation"], rows[0]["Gated"]) == ("2 / 2 (100.0%)", "1 / 2 (50.0%)")


def test_caption_effect_ignores_class_composition():
    # Every class is equally hard with or without its name, but easy classes are named more often.
    samples = []
    for label, named, unnamed, accuracy in ((A, 90, 10, 1.0), (B, 10, 90, 0.0)):
        for count, kind in ((named, analysis.CAPTION_TYPES[0]), (unnamed, analysis.CAPTION_TYPES[2])):
            samples += [{"label": label, "caption_type": kind,
                         **{name: label if accuracy else C for name in analysis.RUNS}}] * count
    assert all(row["Gain when the class is named"] == "+0.0 points"
               for row in analysis.caption_effect_within_classes(samples))


def test_confused_pairs_and_f1(files):
    samples, classes = analysis.load_samples(*files)
    pairs = common.confused_pairs(samples, "text_only", "Text-only")
    assert [(row["True class"], row["Predicted"], row["Errors"]) for row in pairs] == [
        (A, B, "1 / 2 (50.0%)"), (B, C, "1 / 2 (50.0%)"), (C, B, "1 / 2 (50.0%)")]
    targets, predictions = (torch.tensor([classes.index(s[key]) for s in samples]) for key in ("label", "gated_fusion"))
    expected = classification_metrics(targets, predictions, 3)
    assert common.confusion_matrix(samples, classes, "gated_fusion").tolist() == expected["confusion_matrix"]
    assert common.class_f1(samples, classes, "gated_fusion").mean() == pytest.approx(expected["macro_f1"])


def test_review_file_is_never_overwritten(files, tmp_path):
    samples, _ = analysis.load_samples(*files)
    path = tmp_path / "review" / "error_review.csv"
    assert common.write_review(path, samples, analysis.FUSIONS)
    text = path.read_text(encoding="utf-8")
    assert text.count(".jpg") == 4  # images 1, 3, 4 and 5 have at least one fusion error
    path.write_text(text.replace(",,", ",vague caption,seen", 1), encoding="utf-8")
    assert not common.write_review(path, samples, analysis.FUSIONS)
    assert {row["Cause"] for row in common.reviewed_causes(path, {"gated_fusion": "Gated"})} == {"vague caption", "not reviewed yet"}


def test_examples_are_reproducible_and_diverse(files):
    samples, _ = analysis.load_samples(*files)
    assert common.random_examples(samples, 3) == common.random_examples(samples, 3)
    chosen = common.one_per_class(samples, lambda s: -s["gated_fusion_confidence"], 3)
    assert [s["image_id"] for s in chosen] == ["5.jpg", "3.jpg", "1.jpg"]


class Image(torch.nn.Linear):
    def forward(self, image):
        return super().forward(image.mean((2, 3)))


class Text(torch.nn.Embedding):
    def forward(self, input_ids, attention_mask):
        return (super().forward(input_ids) * attention_mask.unsqueeze(-1)).mean(1)


def test_gate_contributions_explain_the_predicted_logit():
    torch.manual_seed(0)
    model = MultimodalClassifier("gated", 7, 6, 5, 8, Image(3, 6), Text(12, 5)).double()
    inputs = {"image": torch.randn(4, 3, 8, 8).double(), "input_ids": torch.randint(0, 12, (4, 5)),
              "attention_mask": torch.ones(4, 5, dtype=torch.long)}
    logits, bias = model(**inputs), model.head.classifier.bias
    predicted, image, text = analysis.gate_contributions(model, *inputs.values())
    assert torch.equal(predicted, logits.argmax(1))
    centered = logits.max(1).values - logits.mean(1) - (bias[predicted] - bias.mean())
    assert torch.allclose(image + text, centered)


@pytest.mark.parametrize("problem", [None, "dataset", "predictions"])
def test_checkpoint_analysis_matches_exported_predictions(files, tmp_path, monkeypatch, problem):
    torch.manual_seed(0)
    model = MultimodalClassifier("gated", 3, 6, 5, 8, Image(3, 6), Text(12, 5)).eval()
    batch = {"image": torch.randn(6, 3, 8, 8), "input_ids": torch.randint(0, 12, (6, 5)),
             "attention_mask": torch.ones(6, 5, dtype=torch.long), "image_id": [f"{i}.jpg" for i in range(6)]}
    samples, classes = analysis.load_samples(*files)
    with torch.no_grad():
        predicted = model(batch["image"], batch["input_ids"], batch["attention_mask"]).argmax(1).tolist()
    for sample, label in zip(samples, predicted):
        sample["gated_fusion"] = classes[(label + 1) % 3 if problem == "predictions" else label]
    checkpoint = tmp_path / "best.pt"
    torch.save({"config": {"model": {"name": "gated"}}, "metadata": {"split": "a"}, "model_state": model.state_dict()}, checkpoint)
    fresh = MultimodalClassifier("gated", 3, 6, 5, 8, Image(3, 6), Text(12, 5))
    monkeypatch.setattr("src.models.registry.build_model", lambda config, metadata: fresh)
    monkeypatch.setattr("src.datasets.registry.build_dataset", lambda config: {
        "metadata": {"split": "b" if problem == "dataset" else "a"}, "loaders": {"test": [batch]}})
    if problem:
        with pytest.raises(ValueError, match="differs|wrong checkpoint"):
            analysis.load_gate_contributions(checkpoint, samples, classes)
        return
    assert analysis.load_gate_contributions(checkpoint, samples, classes) == 0
    rows = analysis.contribution_table(samples)
    assert sum(row["Images"] for row in rows) == 6

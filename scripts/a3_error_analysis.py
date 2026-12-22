"""Tables, figures and gate analysis used by assignments/a3/notebooks/error_analysis.ipynb."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.ablation_verdicts import RUNS, load_runs
from scripts.analyze_caption_overlap import mentions
from scripts.error_analysis_common import correct, ratio

FUSIONS = ("concat_fusion", "gated_fusion")
TITLES = {"image_only": "Image-only", "text_only": "Text-only",
          "concat_fusion": "Concatenation", "gated_fusion": "Gated"}
GROUPS = ("both correct", "conflict, image correct", "conflict, text correct",
          "both wrong, same class", "conflict, both wrong")
CAPTION_TYPES = ("names the class", "names only another class", "names no class")


def load_samples(results, manifest):
    """Join the four prediction files and the manifest on image_id, one dict per test image."""
    image_ids, targets, classes, runs = load_runs(results)
    confidence = {}
    for name in RUNS:
        with (Path(results) / name / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            confidence[name] = {row["image_id"]: float(row["confidence"]) for row in csv.DictReader(handle)}
    with Path(manifest).open(encoding="utf-8-sig", newline="") as handle:
        source = {row["image_id"]: row for row in csv.DictReader(handle)}
    samples = []
    for index, (image_id, target) in enumerate(zip(image_ids, targets)):
        row, label = source[image_id], classes[target]
        if row["label"] != label or row["split"] != "test":
            raise ValueError(f"{image_id}: predictions and manifest disagree on the label or split")
        caption = json.loads(row["captions"])[0]
        named = {name for name in classes if mentions(name, caption)}
        sample = {"image_id": image_id, "image_path": row["image_path"], "caption": caption, "label": label,
                  "caption_type": CAPTION_TYPES[0 if label in named else 1 if named else 2]}
        for name in RUNS:
            sample[name] = classes[runs[name]["predictions"][index]]
            sample[f"{name}_confidence"] = confidence[name][image_id]
        sample["group"] = unimodal_group(sample)
        samples.append(sample)
    return samples, classes


def unimodal_group(sample):
    """Classify one image by what the two single-modality models predict."""
    image, text = correct(sample, "image_only"), correct(sample, "text_only")
    if image and text:
        return GROUPS[0]
    if image or text:
        return GROUPS[1 if image else 2]
    return GROUPS[3 if sample["image_only"] == sample["text_only"] else 4]


def accuracy_by(samples, key, values, names=RUNS):
    """Accuracy of each model within each value of a sample property."""
    rows = []
    for value in values:
        subset = [sample for sample in samples if sample[key] == value]
        rows.append({key.replace("_", " ").capitalize(): value, "Share of test set": ratio(samples, lambda s: s[key] == value),
                     **{TITLES[name]: ratio(subset, lambda s: correct(s, name)) for name in names}})
    return rows


def fusion_effects(samples):
    """What each fusion model repairs or breaks, relative to the single-modality models."""
    questions = [
        ("Fixes image-only errors", lambda s: not correct(s, "image_only"), True),
        ("Fixes text-only errors", lambda s: not correct(s, "text_only"), True),
        ("Correct although both were wrong", lambda s: s["group"] in GROUPS[3:], True),
        ("Breaks correct image-only predictions", lambda s: correct(s, "image_only"), False),
        ("Breaks correct text-only predictions", lambda s: correct(s, "text_only"), False),
        ("New error although both were correct", lambda s: s["group"] == GROUPS[0], False)]
    return [{"Effect": label, **{TITLES[name]: ratio([s for s in samples if subset(s)],
                                                    lambda s: correct(s, name) == outcome) for name in FUSIONS}}
            for label, subset, outcome in questions]


def caption_effect_within_classes(samples):
    """Accuracy gain when the caption names the class, comparing only images of the same class.

    Uses Mantel-Haenszel weights, so classes that are nearly always named do not drive the result.
    """
    rows = []
    for name in RUNS:
        gain, weight = 0.0, 0.0
        for label in {sample["label"] for sample in samples}:
            scores = {True: [], False: []}
            for sample in samples:
                if sample["label"] == label:
                    scores[sample["caption_type"] == CAPTION_TYPES[0]].append(correct(sample, name))
            if scores[True] and scores[False]:
                size = len(scores[True]) * len(scores[False]) / (len(scores[True]) + len(scores[False]))
                gain += size * (np.mean(scores[True]) - np.mean(scores[False]))
                weight += size
        rows.append({"Model": TITLES[name],
                     "Gain when the class is named": f"{100 * gain / weight:+.1f} points" if weight else "not measurable"})
    return rows


def gate_contributions(model, image, input_ids, attention_mask):
    """Split the gated logit of the predicted class into its image and text parts.

    Each part is centered over the classes, because a constant added to every
    logit does not change the prediction.
    """
    head = model.head
    image = head.image_projection(model.image_encoder(image))
    text = head.text_projection(model.text_encoder(input_ids, attention_mask))
    gate = head.gate(torch.cat((image, text), dim=-1)).sigmoid()
    parts = [part @ head.classifier.weight.T for part in (gate * image, (1 - gate) * text)]
    predicted = (parts[0] + parts[1] + head.classifier.bias).argmax(1, keepdim=True)
    return predicted.squeeze(1), *((part - part.mean(1, keepdim=True)).gather(1, predicted).squeeze(1) for part in parts)


def load_gate_contributions(checkpoint_path, samples, classes):
    """Run the gated checkpoint on the test set and add both contributions to each sample."""
    from src.core.checkpoint import load_checkpoint
    from src.core.device import select_device
    from src.datasets.registry import build_dataset
    from src.models.registry import build_model
    saved = load_checkpoint(checkpoint_path)
    config, device = saved["config"], select_device("auto")
    if config["model"]["name"] != "gated":
        raise ValueError("Gate contributions need the gated fusion checkpoint")
    bundle = build_dataset(config)
    if bundle["metadata"] != saved["metadata"]:
        raise ValueError("The local dataset differs from the one used for training")
    model = build_model(config, bundle["metadata"]).to(device).eval()
    model.load_state_dict(saved["model_state"])
    by_id = {sample["image_id"]: sample for sample in samples}
    changed = 0
    with torch.inference_mode():
        for batch in bundle["loaders"]["test"]:
            result = gate_contributions(model, *(batch[key].to(device) for key in ("image", "input_ids", "attention_mask")))
            for image_id, predicted, image, text in zip(batch["image_id"], *(values.tolist() for values in result)):
                by_id[image_id].update(image_contribution=image, text_contribution=text)
                changed += classes[predicted] != by_id[image_id]["gated_fusion"]
    if changed > 0.01 * len(samples):
        raise ValueError(f"{changed} predictions differ from predictions.csv: wrong checkpoint?")
    return changed


def contribution_table(samples):
    rows = []
    for group in GROUPS:
        subset = [sample for sample in samples if sample["group"] == group]
        if subset:
            rows.append({"Group": group, "Images": len(subset),
                         "Median image contribution": f"{np.median([s['image_contribution'] for s in subset]):.2f}",
                         "Median text contribution": f"{np.median([s['text_contribution'] for s in subset]):.2f}",
                         "Text contributes more": ratio(subset, lambda s: s["text_contribution"] > s["image_contribution"])})
    return rows

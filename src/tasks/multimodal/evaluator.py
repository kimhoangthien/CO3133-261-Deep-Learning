"""Evaluation of modality-aware batches."""
from time import perf_counter
import csv
import torch
from src.core.config import output_dir
from src.core.device import synchronize
from src.tasks.classification.metrics import classification_metrics, count_parameters


def model_inputs(model, batch, device):
    keys = {"image_only": ("image",), "text_only": ("input_ids", "attention_mask"),
            "concat": ("image", "input_ids", "attention_mask"),
            "gated": ("image", "input_ids", "attention_mask")}[model.mode]
    return {key: batch[key].to(device) for key in keys}


@torch.inference_mode()
def evaluate(model, loader, device, num_classes, criterion=None, *, collect_predictions=True,
             require_ids=False):
    device = torch.device(device)
    model.to(device).eval()
    targets, predictions = [], []
    records = []
    elapsed, loss_sum, count = 0.0, 0.0, 0
    for batch in loader:
        labels = batch["label"].to(device)
        inputs = model_inputs(model, batch, device)
        synchronize(device)
        start = perf_counter()
        logits = model(**inputs)
        synchronize(device)
        elapsed += perf_counter() - start
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite evaluation logits")
        if criterion is not None:
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite evaluation loss")
            loss_sum += loss.item() * labels.size(0)
        targets.append(labels.cpu())
        predictions.append(logits.argmax(1).cpu())
        if collect_predictions and ("image_id" in batch or "caption_id" in batch or require_ids):
            if "image_id" not in batch or "caption_id" not in batch:
                raise ValueError("Both image_id and caption_id are required for prediction export")
            image_ids, caption_ids = batch["image_id"], batch["caption_id"]
            if len(image_ids) != labels.size(0) or len(caption_ids) != labels.size(0):
                raise ValueError("Prediction identifiers must match batch size")
            confidence, predicted = logits.softmax(dim=1).max(dim=1)
            records.extend({"image_id": image_id, "caption_id": caption_id,
                            "y_true": target, "y_pred": pred, "confidence": score,
                            "model_name": model.mode}
                           for image_id, caption_id, target, pred, score in zip(
                               image_ids, caption_ids, labels.cpu().tolist(),
                               predicted.cpu().tolist(), confidence.cpu().tolist()))
        count += labels.size(0)
    if not count:
        raise ValueError("Cannot evaluate an empty loader")
    targets, predictions = torch.cat(targets), torch.cat(predictions)
    result = classification_metrics(targets, predictions, num_classes)
    result.update(num_parameters=count_parameters(model), inference_seconds=elapsed,
                  inference_ms_per_sample=1000 * elapsed / count, num_samples=count)
    if criterion is not None:
        result["loss"] = loss_sum / count
    if collect_predictions:
        result.update(predictions=predictions.tolist(), targets=targets.tolist())
        if records:
            if len(records) != count:
                raise ValueError("Missing identifiers in some evaluation batches")
            ids = [(row["image_id"], row["caption_id"]) for row in records]
            if any(not image_id or not caption_id for image_id, caption_id in ids) or len(set(ids)) != len(ids):
                raise ValueError("Evaluation image/caption identifiers must be nonempty and unique")
            result["prediction_records"] = records
    return result


def evaluate_bundle(model, bundle, config, device):
    metadata = bundle["metadata"]
    result = evaluate(model, bundle["loaders"]["test"], device,
                      metadata["num_classes"], torch.nn.CrossEntropyLoss(), require_ids=True)
    records = result.pop("prediction_records")
    output = output_dir(config, "results")
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "caption_id", "y_true",
                                                    "y_pred", "confidence", "model_name"])
        writer.writeheader()
        writer.writerows(records)
    matrix = torch.tensor(result["confusion_matrix"])
    with (output / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_id", "class_name", "support",
                                                    "precision", "recall", "f1"])
        writer.writeheader()
        for index, name in enumerate(metadata["class_names"]):
            tp = matrix[index, index].item()
            support = matrix[index, :].sum().item()
            predicted = matrix[:, index].sum().item()
            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            writer.writerow({"class_id": index, "class_name": name, "support": support,
                             "precision": precision, "recall": recall, "f1": f1})
    result["num_trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return result

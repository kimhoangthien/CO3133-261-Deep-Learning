"""Evaluation of modality-aware batches."""
from time import perf_counter
import torch
from src.core.device import synchronize
from src.tasks.classification.metrics import classification_metrics, count_parameters


def model_inputs(model, batch, device):
    keys = {"image_only": ("image",), "text_only": ("input_ids", "attention_mask"),
            "concat": ("image", "input_ids", "attention_mask"),
            "gated": ("image", "input_ids", "attention_mask")}[model.mode]
    return {key: batch[key].to(device) for key in keys}


# TODO(A3, Antoine): Preserve image and caption IDs for aligned modality and error analysis.
@torch.inference_mode()
def evaluate(model, loader, device, num_classes, criterion=None, *, collect_predictions=True):
    device = torch.device(device)
    model.to(device).eval()
    targets, predictions = [], []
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
    return result


def evaluate_bundle(model, bundle, config, device):
    return evaluate(model, bundle["loaders"]["test"], device,
                    bundle["metadata"]["num_classes"], torch.nn.CrossEntropyLoss())

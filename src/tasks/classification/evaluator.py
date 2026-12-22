import csv
from time import perf_counter
import torch
from torch.utils.data import DataLoader, Dataset
from src.core.config import output_dir
from src.core.device import synchronize
from .metrics import classification_metrics, count_parameters, per_class_metrics


class WithImageIds(Dataset):
    """Attach each manifest image ID to its own sample, so alignment never depends on order."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, self.dataset.rows[index]["image_id"]


@torch.inference_mode()
def evaluate(model, loader, device, num_classes, criterion=None, *, collect_predictions=False):
    """Evaluate logits with an optional per-sample mean loss.

    Timing covers synchronized forward passes only (including the first pass).
    Optional predictions/targets are JSON-safe lists in loader iteration order.
    Batches may carry image IDs as a third item; "records" then holds one
    image_id/y_true/y_pred/confidence row per sample.
    """
    device = torch.device(device)
    model.to(device)
    model.eval()
    targets, predictions, records = [], [], []
    total_loss, elapsed, count = 0.0, 0.0, 0
    for inputs, labels, *image_ids in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        synchronize(device)
        start = perf_counter()
        logits = model(inputs)
        synchronize(device)
        elapsed += perf_counter() - start
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite evaluation logits; metrics aborted")
        if criterion is not None:
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite evaluation loss; metrics aborted")
            total_loss += loss.item() * labels.size(0)
        targets.append(labels.cpu())
        predictions.append(logits.argmax(1).cpu())
        if image_ids:
            confidence = logits.softmax(1).gather(1, logits.argmax(1, keepdim=True)).squeeze(1)
            records.extend({"image_id": image_id, "y_true": target, "y_pred": prediction,
                            "confidence": score}
                           for image_id, target, prediction, score in zip(
                               image_ids[0], targets[-1].tolist(), predictions[-1].tolist(),
                               confidence.tolist(), strict=True))
        count += labels.size(0)
    if count == 0:
        raise ValueError("Cannot evaluate an empty loader")
    result = classification_metrics(torch.cat(targets), torch.cat(predictions), num_classes)
    result.update(num_parameters=count_parameters(model),
                  inference_seconds=elapsed, inference_ms_per_sample=1000 * elapsed / count,
                  num_samples=count)
    if criterion is not None:
        result["loss"] = total_loss / count
    if collect_predictions:
        result.update(predictions=torch.cat(predictions).tolist(), targets=torch.cat(targets).tolist())
    if records:
        result["records"] = records
    return result


validate = evaluate


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_bundle(model, bundle, config, device):
    """Evaluate the test split; datasets with image IDs also export CSV predictions."""
    loader, metadata = bundle["loaders"]["test"], bundle["metadata"]
    has_image_ids = hasattr(loader.dataset, "rows")
    if has_image_ids:
        loader = DataLoader(WithImageIds(loader.dataset), batch_size=loader.batch_size,
                            num_workers=loader.num_workers)
    result = evaluate(model, loader, device, metadata["num_classes"], torch.nn.CrossEntropyLoss())
    result["num_trainable_parameters"] = count_parameters(model, trainable_only=True)
    if has_image_ids:
        output = output_dir(config, "results")
        write_csv(output / "predictions.csv", result.pop("records"))
        write_csv(output / "per_class_metrics.csv",
                  per_class_metrics(result["confusion_matrix"], metadata["class_names"]))
    return result

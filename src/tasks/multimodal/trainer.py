"""Train multimodal classification with the project's checkpoint convention."""
from time import perf_counter
import torch
from src.core.checkpoint import save_checkpoint
from src.core.config import output_dir
from src.core.logger import write_json
from .evaluator import evaluate, model_inputs


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, correct, count = 0.0, 0, 0
    for batch in loader:
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**model_inputs(model, batch, device))
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite training gradient")
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite model parameter")
        total += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    if not count:
        raise ValueError("Cannot train on an empty loader")
    return {"loss": total / count, "accuracy": correct / count}


def build_optimizer(model, settings):
    """Use separate backbone rates when configured, keeping the default for heads."""
    backbone_rates = {
        "text_encoder.backbone.": settings.get("text_backbone_learning_rate"),
        "image_encoder.features.backbone.": settings.get("image_backbone_learning_rate"),
    }
    if all(rate is None for rate in backbone_rates.values()):
        return torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                weight_decay=settings.get("weight_decay", 0.0))

    for prefix, rate in backbone_rates.items():
        if rate is not None:
            if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not 0 < rate < float("inf"):
                raise ValueError(f"Invalid learning rate for {prefix}")
            if not any(name.startswith(prefix) for name, _ in model.named_parameters()):
                raise ValueError(f"Configured backbone not found: {prefix}")

    groups = {prefix: [] for prefix, rate in backbone_rates.items() if rate is not None}
    heads = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = next((key for key in groups if name.startswith(key)), None)
        if prefix is None:
            heads.append(parameter)
        else:
            groups[prefix].append(parameter)
    parameter_groups = [{"params": values, "lr": backbone_rates[prefix]}
                        for prefix, values in groups.items() if values]
    if heads:
        parameter_groups.append({"params": heads, "lr": settings["learning_rate"]})
    if not parameter_groups:
        raise ValueError("No trainable parameters for optimizer")
    return torch.optim.Adam(parameter_groups, lr=settings["learning_rate"],
                            weight_decay=settings.get("weight_decay", 0.0))


# TODO(A3, Khoa): Validate all four training modes with real tokenized multimodal batches.
def fit(model, bundle, config, device, logger):
    settings = config["training"]
    epochs = settings["epochs"]
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    optimizer = build_optimizer(model, settings)
    criterion = torch.nn.CrossEntropyLoss()
    checkpoint = output_dir(config, "checkpoint") / "best.pt"
    history, best = [], -1.0
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        train = train_one_epoch(model, bundle["loaders"]["train"], optimizer, criterion, device)
        val = evaluate(model, bundle["loaders"]["val"], device, bundle["metadata"]["num_classes"],
                       criterion, collect_predictions=False)
        history.append({"epoch": epoch, "train_loss": train["loss"], "train_accuracy": train["accuracy"],
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "val_macro_f1": val["macro_f1"]})
        logger.info("Epoch %s: %s", epoch, history[-1])
        if val["accuracy"] > best:
            best = val["accuracy"]
            save_checkpoint(checkpoint, model, optimizer, epoch, best, config, bundle["metadata"])
    result = {"history": history, "training_seconds": perf_counter() - start,
              "best_validation_accuracy": best, "checkpoint": str(checkpoint),
              "config": config, "dataset": bundle["metadata"], "device": str(device)}
    write_json(output_dir(config, "results") / "training.json", result)
    return result

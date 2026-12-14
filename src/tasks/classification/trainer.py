from time import perf_counter
import torch

from src.core.checkpoint import save_checkpoint
from src.core.config import output_dir
from src.core.device import synchronize
from src.core.logger import write_json
from .evaluator import validate


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(inputs)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Nonfinite training loss; optimizer update aborted"
            )

        loss.backward()

        if any(
            parameter.grad is not None
            and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError(
                "Nonfinite training gradient; optimizer update aborted"
            )

        optimizer.step()

        if any(
            not torch.isfinite(parameter).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError(
                "Nonfinite model parameter after optimizer update"
            )

        count += labels.size(0)
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()

    if count == 0:
        raise ValueError("Cannot train on an empty loader")

    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
    }


# TODO(A2, Khoa): Review optimizer, checkpoints and training cost against the controlled protocol.
def fit(model, bundle, config, device, logger):
    """Train and save the first checkpoint with maximal validation accuracy."""

    device = torch.device(device)
    settings = config["training"]
    epochs = settings["epochs"]

    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters")

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=settings["learning_rate"],
        weight_decay=settings.get("weight_decay", 0.0),
    )

    criterion = torch.nn.CrossEntropyLoss()

    history = []
    best_accuracy = -1.0
    best_macro_f1 = -1.0

    checkpoint = output_dir(config, "checkpoint") / "best.pt"

    total_start = perf_counter()
    training_seconds = 0.0
    validation_seconds = 0.0

    for epoch in range(1, epochs + 1):

        # Measure training time
        synchronize(device)
        train_start = perf_counter()

        train = train_one_epoch(
            model,
            bundle["loaders"]["train"],
            optimizer,
            criterion,
            device,
        )

        synchronize(device)
        training_seconds += perf_counter() - train_start

        # Measure validation time
        synchronize(device)
        val_start = perf_counter()

        val = validate(
            model,
            bundle["loaders"]["val"],
            device,
            bundle["metadata"]["num_classes"],
            criterion,
        )

        synchronize(device)
        validation_seconds += perf_counter() - val_start

        epoch_result = {
            "epoch": epoch,
            "train_loss": train["loss"],
            "train_accuracy": train["accuracy"],
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        }

        history.append(epoch_result)
        logger.info("Epoch %s: %s", epoch, epoch_result)

        # Select checkpoint using validation accuracy.
        if val["accuracy"] > best_accuracy:
            best_accuracy = val["accuracy"]
            best_macro_f1 = val["macro_f1"]

            save_checkpoint(
                checkpoint,
                model,
                optimizer,
                epoch,
                best_accuracy,
                config,
                bundle["metadata"],
            )

    synchronize(device)
    total_seconds = perf_counter() - total_start

    result = {
        "history": history,
        "training_seconds": training_seconds,
        "validation_seconds": validation_seconds,
        "total_seconds": total_seconds,
        "best_validation_accuracy": best_accuracy,
        "best_validation_macro_f1": best_macro_f1,
        "checkpoint": str(checkpoint),
        "config": config,
        "dataset": bundle["metadata"],
        "device": str(device),
    }

    write_json(
        output_dir(config, "results") / "training.json",
        result,
    )

    return result

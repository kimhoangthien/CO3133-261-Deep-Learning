import torch


def classification_metrics(targets, predictions, num_classes):
    """Aggregate all samples; absent classes contribute zero to macro-F1."""
    matrix = torch.bincount(targets * num_classes + predictions, minlength=num_classes**2).reshape(num_classes, num_classes)
    tp = matrix.diag().float()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = torch.where(denominator > 0, 2 * tp / denominator.clamp_min(1), 0)
    return {"accuracy": tp.sum().item() / max(1, matrix.sum().item()),
            "macro_f1": f1.mean().item(), "confusion_matrix": matrix.tolist()}


def per_class_metrics(confusion_matrix, class_names):
    """Precision, recall and F1 per class; undefined ratios are zero, as in macro-F1."""
    if len(confusion_matrix) != len(class_names):
        raise ValueError("class_names must match the confusion matrix")
    rows = []
    for index, name in enumerate(class_names):
        tp = confusion_matrix[index][index]
        support = sum(confusion_matrix[index])
        predicted = sum(row[index] for row in confusion_matrix)
        rows.append({"class_id": index, "class_name": name, "support": support,
                     "precision": tp / predicted if predicted else 0.0,
                     "recall": tp / support if support else 0.0,
                     "f1": 2 * tp / (support + predicted) if support + predicted else 0.0})
    return rows


def count_parameters(model, trainable_only=False):
    """Count all model parameters, including frozen ones unless trainable_only is set."""
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad or not trainable_only)

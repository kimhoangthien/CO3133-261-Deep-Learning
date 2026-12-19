import pytest
import torch
from torch import nn
from src.core.checkpoint import load_checkpoint
from src.tasks.multimodal import trainer
from src.models.a2.simple_cnn import SimpleCNN
from src.models.a3.multimodal_classifier import MultimodalClassifier
from src.tasks.multimodal.trainer import train_one_epoch
from src.tasks.multimodal.evaluator import evaluate


class Image(nn.Module):
    def __init__(self):
        super().__init__(); self.layer = nn.Linear(3, 6)
    def forward(self, image):
        return self.layer(image.mean(dim=(-1, -2)))


class Text(nn.Module):
    def __init__(self):
        super().__init__(); self.layer = nn.Embedding(12, 5)
    def forward(self, input_ids, attention_mask):
        return (self.layer(input_ids) * attention_mask.unsqueeze(-1)).mean(dim=1)


@pytest.mark.parametrize("mode", ["concat", "gated", "image_only", "text_only"])
def test_training_and_evaluation(mode):
    model = MultimodalClassifier(mode, 7, 6, 5, 8, Image(), Text())
    batch = {"image":torch.randn(2, 3, 16, 16), "input_ids":torch.ones(2, 4, dtype=torch.long),
             "attention_mask":torch.ones(2, 4, dtype=torch.long), "label":torch.tensor([1, 2])}
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    before = model.head.classifier[-1].weight.detach().clone() if mode == 'concat' else next(model.head.parameters()).detach().clone()
    result = train_one_epoch(model, [batch], opt, nn.CrossEntropyLoss(), 'cpu')
    assert result['loss'] > 0
    after = model.head.classifier[-1].weight if mode == 'concat' else next(model.head.parameters())
    assert not torch.equal(before, after)
    metrics = evaluate(model, [batch], 'cpu', 7, nn.CrossEntropyLoss())
    assert len(metrics['predictions']) == len(metrics['targets']) == 2


def test_cnn_optimizer_step():
    model=SimpleCNN(3,7); opt=torch.optim.Adam(model.parameters())
    before=model.classifier.weight.detach().clone()
    loss=nn.CrossEntropyLoss()(model(torch.randn(2,3,32,32)), torch.tensor([0,1]))
    loss.backward(); opt.step()
    assert not torch.equal(before, model.classifier.weight)


def test_fit_restores_first_best_validation_epoch(tmp_path, monkeypatch):
    import json
    from unittest.mock import Mock
    model = MultimodalClassifier("text_only", 2, 6, 5, 8, text_encoder=Text())
    batch = {"input_ids": torch.tensor([[1, 2], [3, 4]]),
             "attention_mask": torch.ones(2, 2, dtype=torch.long),
             "label": torch.tensor([0, 1])}
    bundle = {"loaders": {"train": [batch], "val": [batch]},
              "metadata": {"num_classes": 2}}
    config = {"assignment": "a3", "experiment_name": "checkpoint_test",
              "training": {"epochs": 4, "learning_rate": 0.01},
              "checkpoint": {"root": str(tmp_path / "checkpoints")},
              "results": {"root": str(tmp_path / "results")}}
    scores = iter([0.5, 1.0, 1.0, 0.0])
    f1_scores = iter([0.4, 0.6, 0.9, 0.2])
    states = []

    def controlled_validation(model, *args, **kwargs):
        states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
        return {"accuracy": next(scores), "macro_f1": next(f1_scores), "loss": 1 / len(states)}

    monkeypatch.setattr(trainer, "evaluate", controlled_validation)
    logger = Mock()
    result = trainer.fit(model, bundle, config, "cpu", logger)
    final_weight = model.head.weight.detach().clone()
    checkpoint = load_checkpoint(result["checkpoint"], model)
    assert checkpoint["epoch"] == 2
    assert checkpoint["best_metric"] == result["best_validation_accuracy"] == 1.0
    assert [row["val_macro_f1"] for row in result["history"]] == [0.4, 0.6, 0.9, 0.2]
    saved_history = json.loads((tmp_path / "results/a3/checkpoint_test/training.json").read_text())["history"]
    assert saved_history == result["history"]
    assert [call.args[2]["val_macro_f1"] for call in logger.info.call_args_list] == [0.4, 0.6, 0.9, 0.2]
    assert not torch.equal(final_weight, model.head.weight)
    for key, value in model.state_dict().items():
        assert torch.equal(value, states[1][key])
    assert all(state["step"].item() == 2 for state in checkpoint["optimizer_state"]["state"].values())


def test_prediction_export_preserves_ids_with_shuffled_batches(tmp_path):
    import csv
    from src.tasks.multimodal.evaluator import evaluate_bundle

    model = MultimodalClassifier("text_only", 2, 6, 5, 8, text_encoder=Text())
    batch = {"input_ids": torch.tensor([[1, 2], [3, 4]]),
             "attention_mask": torch.ones(2, 2, dtype=torch.long),
             "label": torch.tensor([1, 0]),
             "image_id": ["image-b", "image-a"], "caption_id": ["b:0", "a:0"]}
    bundle = {"loaders": {"test": [batch]},
              "metadata": {"num_classes": 2, "class_names": ["a", "b"]}}
    config = {"assignment": "a3", "experiment_name": "example",
              "results": {"root": str(tmp_path)}}
    result = evaluate_bundle(model, bundle, config, "cpu")
    with (tmp_path / "a3/example/predictions.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["image_id"], r["caption_id"], int(r["y_true"])) for r in rows] == [
        ("image-b", "b:0", 1), ("image-a", "a:0", 0)]
    assert all(0 <= float(r["confidence"]) <= 1 and r["model_name"] == "text_only" for r in rows)
    with (tmp_path / "a3/example/per_class_metrics.csv").open(newline="") as handle:
        classes = list(csv.DictReader(handle))
    assert sum(int(row["support"]) for row in classes) == result["num_samples"] == 2
    assert result["num_trainable_parameters"] > 0


def test_prediction_export_rejects_duplicate_ids(tmp_path):
    from src.tasks.multimodal.evaluator import evaluate_bundle

    model = MultimodalClassifier("text_only", 2, 6, 5, 8, text_encoder=Text())
    batch = {"input_ids": torch.ones(2, 2, dtype=torch.long),
             "attention_mask": torch.ones(2, 2, dtype=torch.long),
             "label": torch.tensor([0, 1]), "image_id": ["same", "same"],
             "caption_id": ["same:0", "same:0"]}
    bundle = {"loaders": {"test": [batch]},
              "metadata": {"num_classes": 2, "class_names": ["a", "b"]}}
    config = {"assignment": "a3", "experiment_name": "example",
              "results": {"root": str(tmp_path)}}
    with pytest.raises(ValueError, match="unique"):
        evaluate_bundle(model, bundle, config, "cpu")
    assert not (tmp_path / "a3/example/predictions.csv").exists()


@pytest.mark.parametrize("mode", ["concat", "gated"])
@pytest.mark.parametrize("freeze", [False, True])
def test_fusion_optimizer_uses_backbone_and_head_rates(mode, freeze):
    from src.models.a3.image_encoder import ImageEncoder
    from src.models.a3.text_encoder import TextEncoder
    from types import SimpleNamespace

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=5)
            self.embedding = nn.Embedding(12, 5)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    image = ImageEncoder(6, pretrained=False, freeze_backbone=freeze)
    text = TextEncoder(5, freeze_backbone=freeze, backbone=TinyBackbone())
    model = MultimodalClassifier(mode, 7, 6, 5, 8, image, text)
    settings = {"learning_rate": 0.001, "text_backbone_learning_rate": 0.00002,
                "image_backbone_learning_rate": 0.0001}
    optimizer = trainer.build_optimizer(model, settings)
    rates = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert id(parameter) not in rates
        elif name.startswith("text_encoder.backbone."):
            assert rates[id(parameter)] == pytest.approx(0.00002)
        elif name.startswith("image_encoder.features.backbone."):
            assert rates[id(parameter)] == pytest.approx(0.0001)
        else:
            assert rates[id(parameter)] == pytest.approx(0.001)
    assert len(rates) == sum(p.requires_grad for p in model.parameters())


def test_optimizer_rejects_unmatched_backbone_configuration():
    model = MultimodalClassifier("text_only", 2, 6, 5, 8, text_encoder=Text())
    with pytest.raises(ValueError, match="Configured backbone not found"):
        trainer.build_optimizer(model, {"learning_rate": 0.001,
                                        "text_backbone_learning_rate": 0.00002})

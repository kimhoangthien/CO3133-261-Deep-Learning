import pytest
import torch
from src.models.a2.simple_cnn import SimpleCNN
from src.models.a2.resnet18 import ResNet18Classifier
from src.models.registry import build_model


@pytest.mark.parametrize("batch,size", [(1, 48), (2, 64)])
def test_cnn_shapes_and_backward(batch, size):
    model = SimpleCNN(3, 7)
    logits = model(torch.randn(batch, 3, size, size))
    assert logits.shape == (batch, 7)
    torch.nn.functional.cross_entropy(logits, torch.zeros(batch, dtype=torch.long)).backward()
    assert model.classifier.weight.grad is not None


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
def test_resnet_shape_and_freezing(frozen, batch):
    model = ResNet18Classifier(7, pretrained=False, freeze_backbone=frozen).eval()
    assert all(p.requires_grad != frozen for p in model.features.backbone.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    with torch.no_grad():
        assert model(torch.randn(batch, 3, 64, 64)).shape == (batch, 7)
    model.train()
    assert model.features.backbone.training != frozen


def test_a2_registry():
    model = build_model({"assignment":"a2", "model":{"name":"simple_cnn"}},
                        {"input_shape":[3, 64, 64], "num_classes":7})
    assert isinstance(model, SimpleCNN)

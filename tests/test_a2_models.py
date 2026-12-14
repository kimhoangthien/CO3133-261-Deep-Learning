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


def test_resnet18_frozen_backbone_has_no_gradients():
    model = ResNet18Classifier(
        num_classes=7,
        pretrained=False,
        freeze_backbone=True,
    )

    model.train()

    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([0, 1])

    logits = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    # Backbone must not receive gradients.
    assert all(
        parameter.grad is None
        for parameter in model.features.backbone.parameters()
    )

    # Classification head must receive gradients.
    assert model.classifier.weight.grad is not None
    assert model.classifier.bias.grad is not None
    
def test_resnet18_finetune_backbone_has_gradients():
    model = ResNet18Classifier(
        num_classes=7,
        pretrained=False,
        freeze_backbone=False,
    )

    model.train()

    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([0, 1])

    logits = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    # Backbone must receive gradients.
    assert model.features.backbone.conv1.weight.grad is not None
    assert model.features.backbone.layer4[1].conv2.weight.grad is not None

    # Gradients must be finite.
    assert torch.isfinite(
        model.features.backbone.conv1.weight.grad
    ).all()

    # Classification head must also receive gradients.
    assert model.classifier.weight.grad is not None
    
def test_resnet18_frozen_batchnorm_statistics_do_not_change():
    model = ResNet18Classifier(
        num_classes=7,
        pretrained=False,
        freeze_backbone=True,
    )

    model.train()

    bn_layer = model.features.backbone.bn1

    before_mean = bn_layer.running_mean.clone()
    before_var = bn_layer.running_var.clone()

    images = torch.randn(2, 3, 64, 64)

    logits = model(images)

    # BatchNorm should remain in evaluation mode.
    assert bn_layer.training is False

    # Running statistics must remain unchanged.
    assert torch.equal(bn_layer.running_mean, before_mean)
    assert torch.equal(bn_layer.running_var, before_var)
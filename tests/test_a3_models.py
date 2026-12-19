from types import SimpleNamespace
import pytest
import torch
from torch import nn
from src.models.a3.image_encoder import ImageEncoder
from src.models.a3.text_encoder import TextEncoder
from src.models.a3.concat_fusion import ConcatFusion
from src.models.a3.gated_fusion import GatedFusion
from src.models.a3.multimodal_classifier import MultimodalClassifier


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.emb = nn.Embedding(20, 8)
    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids) * attention_mask.unsqueeze(-1))


class TinyImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 6)
    def forward(self, image):
        return self.linear(image.mean(dim=(-1, -2)))


@pytest.mark.parametrize("batch", [1, 2])
def test_encoders(batch):
    image = ImageEncoder(6, pretrained=False, freeze_backbone=True).eval()
    with torch.no_grad():
        assert image(torch.randn(batch, 3, 64, 64)).shape == (batch, 6)
    text = TextEncoder(5, freeze_backbone=True, backbone=TinyText())
    text.train()
    assert not text.backbone.training
    out = text(torch.ones(batch, 4, dtype=torch.long), torch.ones(batch, 4, dtype=torch.long))
    assert out.shape == (batch, 5)
    out.sum().backward()
    assert text.projection.weight.grad is not None
    assert text.backbone.emb.weight.grad is None


@pytest.mark.parametrize("cls", [ConcatFusion, GatedFusion])
@pytest.mark.parametrize("batch", [1, 3])
def test_fusion_backward(cls, batch):
    model = cls(6, 5, 8, 7)
    out = model(torch.randn(batch, 6), torch.randn(batch, 5))
    assert out.shape == (batch, 7)
    out.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("mode", ["image_only", "text_only", "concat", "gated"])
def test_classifier_modes(mode):
    model = MultimodalClassifier(mode, 7, 6, 5, 8, TinyImage(), TextEncoder(5, backbone=TinyText()))
    out = model(image=torch.randn(1, 3, 16, 16), input_ids=torch.ones(1, 4, dtype=torch.long),
                attention_mask=torch.ones(1, 4, dtype=torch.long))
    assert out.shape == (1, 7)
    out.sum().backward()


def test_actual_distilbert_offline():
    from transformers import DistilBertConfig, DistilBertModel
    config = DistilBertConfig(vocab_size=32, dim=16, hidden_dim=32, n_layers=1, n_heads=2)
    model = TextEncoder(5, backbone=DistilBertModel(config))
    output = model(torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long))
    assert output.shape == (1, 5)
    output.sum().backward()
    assert model.backbone.embeddings.word_embeddings.weight.grad is not None

def test_text_encoder_finetuning():
    backbone = TinyText()
    model = TextEncoder(
        embedding_dim=5,
        freeze_backbone=False,
        backbone=backbone,
    )

    model.train()

    input_ids = torch.ones(2, 4, dtype=torch.long)
    attention_mask = torch.ones(2, 4, dtype=torch.long)

    output = model(input_ids, attention_mask)

    assert output.shape == (2, 5)

    output.sum().backward()

    # Backbone must receive gradients.
    assert model.backbone.emb.weight.grad is not None

    # Projection must also receive gradients.
    assert model.projection.weight.grad is not None

    # Backbone must remain trainable.
    assert all(p.requires_grad for p in model.backbone.parameters())
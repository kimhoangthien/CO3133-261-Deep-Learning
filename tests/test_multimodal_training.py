import pytest
import torch
from torch import nn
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

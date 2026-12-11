"""Learned elementwise gate over projected modalities."""
import torch
from torch import nn


# TODO(A3, Antoine): Verify gate behavior and compare it with concatenation under fixed factors.
class GatedFusion(nn.Module):
    def __init__(self, image_dim, text_dim, hidden_dim, num_classes):
        super().__init__()
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, image, text):
        image = self.image_projection(image)
        text = self.text_projection(text)
        gate = torch.sigmoid(self.gate(torch.cat((image, text), dim=-1)))
        return self.classifier(gate * image + (1 - gate) * text)

"""Concatenation fusion classifier."""
import torch
from torch import nn


class ConcatFusion(nn.Module):
    def __init__(self, image_dim, text_dim, hidden_dim, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(image_dim + text_dim, hidden_dim),
                                        nn.ReLU(), nn.Linear(hidden_dim, num_classes))

    def forward(self, image, text):
        return self.classifier(torch.cat((image, text), dim=-1))

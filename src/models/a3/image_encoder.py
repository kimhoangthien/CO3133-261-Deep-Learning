"""Projected ResNet18 image embedding."""
from torch import nn
from src.models.a2.resnet18 import ResNet18Features


class ImageEncoder(nn.Module):
    def __init__(self, embedding_dim, pretrained=True, freeze_backbone=False):
        super().__init__()
        self.features = ResNet18Features(pretrained, freeze_backbone)
        self.projection = nn.Linear(self.features.output_dim, embedding_dim)

    def forward(self, image):
        return self.projection(self.features(image))

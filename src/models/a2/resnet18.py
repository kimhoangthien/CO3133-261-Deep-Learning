"""ResNet18 classification and shared image feature extraction."""
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


# TODO(A2, Khoa): Verify frozen backbone and BatchNorm behavior for the controlled experiment.
class ResNet18Features(nn.Module):
    def __init__(self, pretrained=True, freeze_backbone=False):
        super().__init__()
        network = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.output_dim = network.fc.in_features
        network.fc = nn.Identity()
        self.backbone = network
        self.freeze_backbone = freeze_backbone
        self.backbone.requires_grad_(not freeze_backbone)
        if freeze_backbone:
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()  # freeze BatchNorm statistics as well as parameters
        return self

    def forward(self, image):
        return self.backbone(image)


class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes, pretrained=True, freeze_backbone=False):
        super().__init__()
        self.features = ResNet18Features(pretrained, freeze_backbone)
        self.classifier = nn.Linear(self.features.output_dim, num_classes)

    def forward(self, image):
        return self.classifier(self.features(image))

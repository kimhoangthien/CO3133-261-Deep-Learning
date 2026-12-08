"""Composition of unimodal and multimodal classification experiments."""
from torch import nn
from .concat_fusion import ConcatFusion
from .gated_fusion import GatedFusion


class MultimodalClassifier(nn.Module):
    def __init__(self, mode, num_classes, image_dim, text_dim, fusion_dim,
                 image_encoder=None, text_encoder=None):
        super().__init__()
        if mode not in {"image_only", "text_only", "concat", "gated"}:
            raise ValueError(f"Unknown modality mode: {mode}")
        if mode != "text_only" and image_encoder is None:
            raise ValueError("image_encoder required")
        if mode != "image_only" and text_encoder is None:
            raise ValueError("text_encoder required")
        self.mode, self.image_encoder, self.text_encoder = mode, image_encoder, text_encoder
        if mode == "image_only":
            self.head = nn.Linear(image_dim, num_classes)
        elif mode == "text_only":
            self.head = nn.Linear(text_dim, num_classes)
        else:
            cls = ConcatFusion if mode == "concat" else GatedFusion
            self.head = cls(image_dim, text_dim, fusion_dim, num_classes)

    def forward(self, image=None, input_ids=None, attention_mask=None):
        if self.mode == "image_only":
            return self.head(self.image_encoder(image))
        if self.mode == "text_only":
            return self.head(self.text_encoder(input_ids, attention_mask))
        return self.head(self.image_encoder(image), self.text_encoder(input_ids, attention_mask))

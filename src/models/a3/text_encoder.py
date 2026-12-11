"""DistilBERT encoder; tokenization remains the data pipeline's responsibility."""
from torch import nn


# TODO(A3, Khoa): Verify pretrained text pooling, freezing and tokenizer compatibility.
class TextEncoder(nn.Module):
    def __init__(self, embedding_dim, model_name="distilbert/distilbert-base-uncased",
                 freeze_backbone=False, backbone=None):
        super().__init__()
        if backbone is None:
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(model_name)
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.backbone.requires_grad_(not freeze_backbone)
        if freeze_backbone:
            self.backbone.eval()
        self.projection = nn.Linear(backbone.config.hidden_size, embedding_dim)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.projection(output.last_hidden_state[:, 0, :])

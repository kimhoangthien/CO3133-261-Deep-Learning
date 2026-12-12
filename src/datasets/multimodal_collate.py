"""Collate stable image/caption pairs into mode-specific model inputs."""
import torch
from torch.utils.data._utils.collate import default_collate


class MultimodalCollator:
    def __init__(self, mode, tokenizer=None, max_length=64):
        if mode not in ("image_only", "text_only", "concat", "gated"):
            raise ValueError(f"Unsupported multimodal mode: {mode}")
        if mode != "image_only" and tokenizer is None:
            raise ValueError("A tokenizer is required for text modes")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        self.mode, self.tokenizer, self.max_length = mode, tokenizer, max_length

    def __call__(self, samples):
        result = {key: [sample[key] for sample in samples]
                  for key in ("image_id", "caption_id", "text")}
        result["label"] = torch.tensor([sample["label"] for sample in samples], dtype=torch.long)
        if self.mode != "text_only":
            result["image"] = default_collate([sample["image"] for sample in samples])
        if self.mode != "image_only":
            tokens = self.tokenizer(result["text"], padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            result["input_ids"] = tokens["input_ids"]
            result["attention_mask"] = tokens["attention_mask"]
        return result

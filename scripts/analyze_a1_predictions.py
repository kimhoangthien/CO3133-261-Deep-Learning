"""Export per-sample A1 predictions and a repeatable CPU forward benchmark.

Example: uv run python -m scripts.analyze_a1_predictions --model cnn
Output is written under the ignored results/a1 directory.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from src.core.checkpoint import load_checkpoint
from src.core.config import load_config
from src.core.seed import seed_everything
from src.datasets.registry import build_dataset
from src.models.registry import build_model
from src.tasks.classification.metrics import classification_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("linear_final", "mlp_final", "cnn", "rnn", "transformer"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config(f"configs/a1/{args.model}.yaml")
    seed_everything(config["seed"])
    bundle = build_dataset(config)
    saved = load_checkpoint(Path("checkpoints/a1") / args.model / "best.pt")
    for key in ("assignment", "task", "model", "seed"):
        if saved["config"].get(key) != config.get(key):
            raise ValueError(f"Checkpoint/config mismatch: {key}")
    if saved["metadata"] != bundle["metadata"]:
        raise ValueError("Checkpoint dataset/split mismatch")
    model = build_model(config, bundle["metadata"])
    model.load_state_dict(saved["model_state"])
    model.eval()
    loader = bundle["loaders"]["test"]
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Stable test indices require a sequential test loader")
    if bundle["metadata"].get("max_samples") is not None:
        raise ValueError("Full-data analysis does not accept a sample limit")
    predictions, targets, confidences = [], [], []
    with torch.inference_mode():
        for inputs, labels in loader:
            probabilities = model(inputs).softmax(dim=1)
            confidence, predicted = probabilities.max(dim=1)
            predictions.extend(predicted.tolist())
            targets.extend(labels.tolist())
            confidences.extend(confidence.tolist())
        inputs, _ = next(iter(loader))
        for _ in range(10):
            model(inputs)
        times = []
        for _ in range(50):
            start = time.perf_counter()
            model(inputs)
            times.append(time.perf_counter() - start)
    metrics = classification_metrics(torch.tensor(targets), torch.tensor(predictions), 10)
    result = {
        "model": args.model,
        "checkpoint_epoch": saved["epoch"],
        "split_sha256": bundle["metadata"]["split_sha256"],
        "metrics": metrics,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "benchmark": {"device": "cpu", "threads": 1, "batch_size": len(inputs), "warmup_batches": 10,
                      "measured_batches": 50, "forward_ms_per_sample": 1000 * sum(times) / (len(times) * len(inputs))},
        "samples": [{"test_index": i, "target": target, "prediction": pred, "confidence": conf}
                    for i, (target, pred, conf) in enumerate(zip(targets, predictions, confidences))],
    }
    out = Path("results/a1/final_analysis")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.model}.json").write_text(json.dumps(result), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()

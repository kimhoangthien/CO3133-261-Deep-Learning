"""Time the A2 checkpoints on one machine, so that their inference costs are comparable.

The times in evaluation.json come from different computers. This script times the
forward pass only, on random images, and alternates the models between rounds so
that a slowdown of the machine affects all of them. It writes inference_benchmark.csv.

    python -m scripts.benchmark_a2_inference
"""
import argparse
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from src.core.checkpoint import load_checkpoint
from src.models.registry import build_model
from src.tasks.classification.evaluator import write_csv

EXPERIMENTS = ("simple_cnn", "resnet18_frozen", "resnet18_finetune")


def load_model(path):
    saved = load_checkpoint(path)
    config = saved["config"]
    if "pretrained" in config["model"]["parameters"]:
        config["model"]["parameters"]["pretrained"] = False  # the checkpoint already holds every weight
    model = build_model(config, saved["metadata"])
    model.load_state_dict(saved["model_state"])
    return model.eval()


@torch.inference_mode()
def time_models(models, images, rounds=15, warmup=3):
    """Median milliseconds per image for each model."""
    times = {name: [] for name in models}
    for step in range(warmup + rounds):
        for name, model in models.items():
            start = perf_counter()
            model(images)
            if step >= warmup:
                times[name].append(1000 * (perf_counter() - start) / len(images))
    return {name: median(values) for name, values in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default="checkpoints/a2")
    parser.add_argument("--output", default="results/a2/inference_benchmark.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    models = {name: load_model(Path(args.checkpoints) / name / "best.pt") for name in EXPERIMENTS}
    times = time_models(models, torch.randn(args.batch_size, 3, 224, 224, generator=torch.Generator().manual_seed(42)))
    rows = [{"experiment": name, "ms_per_image": round(value, 2), "batch_size": args.batch_size, "device": "cpu",
             "processor": platform.processor(), "threads": torch.get_num_threads(), "torch": torch.__version__}
            for name, value in times.items()]
    write_csv(Path(args.output), rows)
    for row in rows:
        print(f"{row['experiment']}: {row['ms_per_image']:.1f} ms per image")


if __name__ == "__main__":
    main()

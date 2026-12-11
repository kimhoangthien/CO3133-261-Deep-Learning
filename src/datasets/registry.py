from .fashion_mnist import build_fashion_mnist
from .rsicd import build_rsicd

# TODO(A23-INTEGRATION): Coordinate the verified dataset and multimodal batch contract.
DATASETS = {"fashion_mnist": build_fashion_mnist, "rsicd": build_rsicd}


def build_dataset(config):
    name = config["dataset"]["name"]
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS)}")
    return DATASETS[name](config)

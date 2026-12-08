from .classification.trainer import fit
from .classification.evaluator import evaluate_bundle

from .multimodal.trainer import fit as fit_multimodal
from .multimodal.evaluator import evaluate_bundle as evaluate_multimodal

TASKS = {"classification": {"train": fit, "evaluate": evaluate_bundle},
         "multimodal_classification": {"train": fit_multimodal, "evaluate": evaluate_multimodal}}


def get_task(name):
    if name not in TASKS:
        raise ValueError(f"Unknown task: {name}")
    return TASKS[name]

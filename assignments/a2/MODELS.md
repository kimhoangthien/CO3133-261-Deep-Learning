# A2 model design and controlled comparison

The baseline is a three-convolution CNN with adaptive pooling. ResNet18 replaces
its classifier and supports pretrained weights and frozen or fine-tuned
backbones. The frozen mode also holds batch-normalization statistics fixed.
ImageNet-pretrained runs require the corresponding torchvision preprocessing;
the data integration must supply and record it.

Hypothesis: full fine-tuning adapts ImageNet features better to remote-sensing
imagery, at increased training cost. Change only the backbone freeze policy;
fix architecture, data split, seed, preprocessing, optimizer family, epochs,
metrics, and best-validation-accuracy checkpoint rule. Report accuracy,
macro-F1, training time, inference time, and parameter counts. No results yet.
Dataset metadata must supply input_shape and num_classes. No RSICD source,
labels, split or validation status is assumed by these model configs.

## Evaluation outputs

`python -m src.evaluate --config <config> --checkpoint <best.pt>` writes three
files to `results/a2/<experiment_name>/`: `evaluation.json` (metrics, confusion
matrix, total and trainable parameters), `predictions.csv` (`image_id`,
`y_true`, `y_pred`, `confidence`) and `per_class_metrics.csv` (support,
precision, recall, F1). Join runs on `image_id`, not on row order. Existing
checkpoints only need to be evaluated again, not retrained. Inference time
covers forward passes only, so compare it between models on the same hardware.

# A3 model design and comparison

Compare image-only, text-only, concatenation plus MLP, and gated fusion as the
planned modality ablation. The image encoder uses ResNet18 and the text encoder
uses DistilBERT CLS features; projection layers are trainable even when the
backbone is frozen. Pretrained downloads occur on model construction. Configure
the matching image preprocessing and tokenizer in the data pipeline.

A batch is a mapping with `label` and the required modality keys: `image`,
`input_ids`, `attention_mask`. Tokenization and any class-name masking belong
to preprocessing, so raw and masked captions can use the same model. Capture
sample identifiers in the data pipeline for per-sample analysis. Evaluation
exports image/caption IDs, true and predicted labels, confidence and model mode
to a per-run predictions CSV. The text-only run and its limitations are recorded
in [TEXT_ONLY_RESULTS.md](TEXT_ONLY_RESULTS.md).

The existing result system writes config, checkpoint and training history;
evaluation adds accuracy, macro-F1, parameter count, inference time, predictions
and targets, plus per-class metrics and trainable parameter counts. Experiment
name and seed are in config. Record training time from training.json. The
caption-overlap audit and semantic pair-quality review remain important for
interpretation.

## Fusion optimizer settings

Both fusion configurations use Adam with the same three learning rates:
`2e-5` for the pretrained DistilBERT backbone, `1e-4` for the pretrained
ResNet18 backbone, and `1e-3` for the randomly initialized image and text
projection layers and the fusion classification head. The smaller backbone
rates limit updates to pretrained representations, while the new layers can
learn more quickly. These are starting settings, not tuned optimal values.
Frozen backbone parameters are omitted from the optimizer. The text-only
configuration uses `2e-5` for the pretrained text backbone and `1e-3` for its
new projection and classification layers. Checkpoints are selected by validation
accuracy. Antoine should use the same settings for concat and gated runs, record any
changes, and compare choices on validation data rather than the test set.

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

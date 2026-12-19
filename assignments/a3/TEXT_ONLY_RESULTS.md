# A3 text-only baseline

The text-only model was trained and evaluated on the held-out test split on
Kaggle using a Tesla T4. The training run used the shared
image-level RSICD manifest (SHA-256
`77271203e0e09d299b120cc40785b8ca9c942b46e9cfc04308eae5e2ba11b91a`),
the first source caption for each image, seed 42, and 31 scene classes.
There were 8,734 training, 1,094 validation and 1,093 test images.

DistilBERT base uncased was fine-tuned with a 256-dimensional projection and
classification head. The tokenizer uses a maximum length of 64. Training used
batch size 32, Adam, a learning rate of 0.00002, weight decay 0 and a single
cross-entropy classification loss with no auxiliary losses. The model has
66,567,711 total and trainable parameters. The training loop, including
validation and checkpoint writing, took 324.99 seconds for 10 epochs.

The checkpoint was selected by highest validation accuracy, with the first
epoch kept on a tie. Epoch 7 achieved 84.46% validation accuracy. Validation
loss was lowest at epoch 2. On the test split, the selected checkpoint achieved
**86.37% accuracy** and **85.57% macro-F1**. Inference time was
0.99 seconds for 1,093 samples (0.91 ms per sample) on GPU, measured over
model forward passes only. Timing depends on hardware and measurement protocol.

Local outputs:

- `results/a3/text_only/training.json` and `logs/a3/text_only/train.log`
- `results/a3/text_only/evaluation.json`, `predictions.csv` and `per_class_metrics.csv`
- `checkpoints/a3/text_only/best.pt` (not tracked by Git)
- `data/rsicd/processed/caption_label_overlap.csv`

The predictions include stable image and caption IDs, target, prediction,
confidence and model mode. The evaluation verifies the checkpoint config and
dataset metadata before running. The downloaded checkpoint should be backed up
and shared through an appropriate external storage location.
The archived files retain the original experiment name `text_only_macro_f1`
and original checkpoint path in their metadata, although they are stored locally
under `text_only`. Run evaluation with an explicit local checkpoint path; the
config's experiment name directs any new outputs to `text_only_macro_f1`.

## Caption-label overlap

The existing audit script normalizes case, separates CamelCase and underscores
in class names, and checks for the resulting exact phrase at word boundaries.
It found 36,243 of 54,605 captions (66.37%) and 6,905 of 10,921 first captions
(63.23%) containing their own class phrase. For example, one Airport caption
is “the airport is very large .”. The script produces per-class counts in
`caption_label_overlap.csv`.

Among test first captions, 592 contained the matching class phrase; 569 of
those predictions were correct (96.11%). For the 501 without an exact match,
375 were correct (74.85%). This is descriptive, not a causal comparison:
the two groups have different class composition, and exact matching misses
synonyms, inflections and alternate spellings. Descriptive captions can
legitimately name scene features; the audit does not establish artificial
label leakage. A controlled robustness study could mask class phrases in
captions as a separate preprocessing condition, while retaining originals and
holding evaluation sample IDs and model fixed. Define the masking policy before
running and report its limitations and any class imbalance.

## Remaining coordination

Kim should review the overlap findings and semantic pair quality. Antoine should
review prediction export and complete the cross-model comparison, inference
cost and modality-conflict analysis. Khoa should coordinate the image-only,
concat and gated runs using the same split, sample IDs, caption policy and
checkpoint-selection rule. Document differences in encoder initialization,
freezing, training budget and hardware before interpreting comparisons. Do not
tune configurations using test metrics.

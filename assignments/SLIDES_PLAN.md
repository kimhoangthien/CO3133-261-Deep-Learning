# Slide plan: A2 and A3

Working draft for the group. Numbers come from the result files or executed notebooks.
**[TODO]** marks what still depends on missing results. Do not write conclusions before then.

**Course rules for each video:** every member presents part of it; cover problem and data, method, setup,
main results, error analysis and conclusion; A3 also covers modality support and conflict; do not read the
slides aloud. Title: `CO3133-Semester-261 – Group [ID] – Assignment [2/3]`. Visibility: Public or Unlisted.
The handbook sets no duration. Suggestion: about 10 minutes per video.

Speakers follow the report ownership in `TASKS.md`; change them if needed.

---

# Assignment 2: scene classification on RSICD (12 slides)

| # | Slide | Speaker | Status |
| --- | --- | --- | --- |
| 1 | Title | Kim | Ready |
| 2 | Problem and research questions | Kim | Ready |
| 3 | Dataset and split | Kim | Ready |
| 4 | Baseline: Simple CNN | Kim | Ready |
| 5 | ResNet18: frozen and fine-tuned | Khoa | Ready |
| 6 | Controlled experiment and setup | Khoa | Ready |
| 7 | Training behavior | Khoa | Ready |
| 8 | Main results | Antoine | Ready |
| 9 | Accuracy vs. cost | Antoine | Ready |
| 10 | Which classes are confused? | Antoine | Ready |
| 11 | Error examples and causes | Antoine | Manual review needed |
| 12 | Limitations and conclusion | All | Manual review needed |

**1. Title.** Course, group, members, instructor, assignment.

**2. Problem and research questions**
- Input: one aerial image. Output: one of 31 scene classes.
- Q1: How much better is a pretrained ResNet18 than a small CNN trained from scratch?
- Q2: Should we freeze the pretrained backbone or fine-tune all of it?
- *Visual:* 4 to 6 sample images with their class.

**3. Dataset and split**
- RSICD: 10,921 images, 31 classes; 8,734 train / 1,094 validation / 1,093 test.
- Imbalance: 661 images in the largest class (playfields), 240 in the smallest (Church), a ratio of 2.75.
- Same image-level split for every model; images resized to 224 × 224.
- Metrics: accuracy, and macro-F1 because classes are imbalanced.
- *Visual:* class distribution bar chart.

**4. Baseline: Simple CNN**
- 3 convolution blocks (32, 64, 128 filters) with batch norm and ReLU, then average pooling, dropout 0.3, linear layer.
- 97,695 parameters, trained from scratch.
- *Visual:* block diagram.

**5. ResNet18: frozen and fine-tuned**
- Same network, pretrained on ImageNet, with a new 31-class layer: 11,192,415 parameters.
- Frozen: only the new layer is trained (15,903 parameters, 0.14%).
- Fine-tuned: all parameters are trained.
- *Visual:* the same diagram twice, with trained layers highlighted.

**6. Controlled experiment and setup**
- Hypothesis: fine-tuning adapts ImageNet features better to aerial images, at a higher training cost.
- Changed factor: backbone frozen or not. Fixed: data, split, seed 42, Adam, learning rate 0.001, batch size 32, 10 epochs.
- Checkpoint: highest validation accuracy.
- [TODO] hardware and software versions (required by the handbook).

**7. Training behavior**
- Simple CNN: best epoch is the last one (10) and training accuracy is only 54.1%, so it is still underfitting.
- Frozen ResNet18: best epoch 9; final train–validation gap 14.7 points.
- Fine-tuned ResNet18: best epoch 9; final gap 20.7 points, so it overfits more.
- *Visual:* one accuracy plot per model, same axis.

**8. Main results**

| Model | Validation accuracy | Test accuracy | Test macro-F1 |
| --- | --- | --- | --- |
| Simple CNN | 51.2% | 54.6% | 54.4% |
| Frozen ResNet18 | 81.4% | 83.2% | 83.2% |
| Fine-tuned ResNet18 | 78.4% | 81.2% | 81.2% |

- Both ResNets are far above the baseline, but they also differ in depth and architecture, not only in pretraining.
- Frozen is 2.0 points above fine-tuned (22 test images), but this could be chance: exact McNemar test, p = 0.12.
- So the hypothesis "fine-tuning is better" is not supported, and we cannot claim that frozen is better either.
- Both ResNets clearly beat the CNN (p < 0.001).
- One seed per model.

**9. Accuracy vs. cost**
- Training with validation: frozen 69 min, fine-tuned 163 min, on the same CPU.
- Fine-tuning took 2.4 times longer, with no measurable gain in accuracy.
- Inference on one laptop CPU (Intel i7-1260P, batch 32): CNN 15 ms per image, both ResNets about 23 ms.
  Freezing saves training time, not inference time.
- Do not compare the Simple CNN time (3 h): it ran on another computer, and three epochs were abnormally slow.
- *Visual:* small table, not a chart with two axes.

**10. Which classes are confused?**
- Largest confusion for both ResNets: Playground predicted as playfields (15 and 13 of 37 images).
- These two classes overlap: both show sports fields. They are separate lists in the original dataset.
- Buildings and public places stay hard: 25.8% errors for both ResNets, against 61.5% for the CNN.
- About half of the ResNet errors stay within the same broad scene type (48% and 50%), against 38% for the CNN.
- *Visual:* `confusion_matrices.png`, or a zoom on 5 or 6 classes for readability.

**11. Error examples and causes**
- Fine-tuned is overconfident: 32.5% of its errors have over 90% confidence, against 8.7% for frozen.
- 91 images (8.3%) are missed by all three models.
- Show 3 or 4 images from `prediction_examples.png` and `differences_resnet18_finetune_vs_resnet18_frozen.png`.
- Good example of a questionable label: 00703.jpg shows a bridge over a river but is labeled playfields.
- Manual review of 60 random ResNet errors: similar classes 11, several scenes in one image 10, unusual scale or viewpoint 8, questionable label 7.
- Say it openly: 24 of 60 (40%) stay unclear, with no visible cause. One reviewer, so these are judgments.

**12. Limitations and conclusion**
- One seed, 10 epochs, 24 to 66 test images per class.
- Fine-tuning used the same learning rate (0.001) as the new layer, which may be too high for pretrained weights.
  Supporting clue: the A3 image-only ResNet18, configured with 0.0001 for the backbone, reached 85.8% validation accuracy
  against 78.4% here. Its head and hardware also differ, so this is not a proof.
- Two overlapping classes (Playground and playfields) limit the reachable score.
- Q1: the pretrained ResNet18 gains about 27 to 29 points of accuracy over the small CNN.
- Q2: no measurable accuracy difference with one seed; the frozen model is much cheaper to train.

---

# Assignment 3: image and caption classification (13 slides)

| # | Slide | Speaker | Status |
| --- | --- | --- | --- |
| 1 | Title | Kim | Ready |
| 2 | Problem and research questions | Kim | Ready |
| 3 | Paired data and its quality | Kim | Ready |
| 4 | Image-only and text-only models | Khoa | Ready |
| 5 | Simple fusion: concatenation | Antoine | Ready |
| 6 | Improved fusion: learned gate | Antoine | Ready |
| 7 | Setup and hypotheses | Antoine | Ready |
| 8 | Training behavior and cost | Khoa | Ready |
| 9 | Main results and verdicts | Antoine | Test files needed |
| 10 | When modalities support each other or conflict | Antoine | Test files needed |
| 11 | Does the caption give away the answer? | Kim | Test files needed |
| 12 | Error analysis | Antoine | Test files needed |
| 13 | Limitations and conclusion | All | Test files needed |

**1. Title.** Course, group, members, instructor, assignment.

**2. Problem and research questions**
- Input: one aerial image and one caption of the same scene. Output: one of 31 classes.
- Q1: Which modality is more useful alone? Q2: Do both together help? Q3: Does the fusion design matter?
- *Visual:* one image, its caption and its class.

**3. Paired data and its quality**
- Same images and split as A2; five captions per image; no missing image or caption.
- We always use the first caption: median 11 words.
- Quality issue: for 4,853 images (44%), all five captions are identical.
- Misleading captions: 82% of playfields images have a caption with the word "playground", the name of another class.
- Shortcut risk: the first caption contains the exact class name for 63.2% of images.
- *Visual:* one caption that names the class next to one that does not.

**4. Image-only and text-only models**
- Image: ResNet18 pretrained on ImageNet. Text: DistilBERT, pretrained.
- Each encoder outputs 256 features, followed by a classifier.
- 11.3 M and 66.6 M parameters.
- *Visual:* two parallel branches, reused on slides 5 and 6.

**5. Simple fusion: concatenation**
- Intermediate fusion: encode each modality, join the two vectors (512 values), then a small MLP.
- Same weights for every image: it cannot explicitly trust one modality less.
- *Visual:* the two branches joining into one block.

**6. Improved fusion: learned gate**
- For each sample and feature, a gate g between 0 and 1 chooses the mix: h = g × image + (1 − g) × text.
- Adapted from the Gated Multimodal Unit (Arevalo et al., 2017).
- Only 0.17% more parameters than concatenation in the full model.
- The heads also differ in size and nonlinearity, so a gap cannot be credited to the gate alone.
- *Visual:* the slide 5 diagram with the gate added.

**7. Setup and hypotheses**
- H1: text-only beats image-only. H2: each fusion beats the better single modality. H3: gated beats concatenation.
- Written before the image-only and fusion results. A first text-only result was already known.
- Decision: 95% confidence interval of the macro-F1 difference on the same test images (paired bootstrap).
- Fixed: split, first caption, seed 42, batch size 32, 10 epochs, best validation accuracy.
- Learning rates: 0.001 new layers, 0.0001 ResNet18, 0.00002 DistilBERT. [TODO] confirm in the four result files.

**8. Training behavior and cost**

| Model | Best epoch | Validation accuracy | Parameters | Training time |
| --- | --- | --- | --- | --- |
| Image-only | 2 | 85.8% | 11.3 M | 20.5 min* |
| Text-only | 2 | 83.8% | 66.6 M | 5.1 min |
| Concatenation | 8 | 91.8% | 78.0 M | 14.4 min |
| Gated | 7 | 92.1% | 78.1 M | 14.2 min |

- *The first image-only epoch was abnormally slow (about 12 min), so do not compare this time.
- All four models overfit: validation loss is lowest at epoch 1 or 2.
- Validation only. Do not announce a winner here.

**9. Main results and verdicts**
- [TODO] test accuracy and macro-F1 for the four models.
- [TODO] H1, H2, H3: supported, contradicted or inconclusive, with the interval.
- Show a contradicted hypothesis as such; do not rewrite it.

**10. When modalities support each other or conflict** (required for A3)
- [TODO] counts: both correct, only image correct, only text correct, both wrong.
- [TODO] errors repaired and errors created by each fusion.
- *Visual:* `modality_cases.png`, with one support case and two conflict cases.

**11. Does the caption give away the answer?**
- [TODO] accuracy when the caption names the class and when it does not.
- Question to answer: does fusion help most when the caption is vague?

**12. Error analysis**
- [TODO] most confused classes and the 2 or 3 main causes, with counts and one example each.
- [TODO] is an error caused by the image, the caption or the fusion?

**13. Limitations and conclusion**
- One seed; one caption per image; captions often name the class; both modalities are required at prediction time.
- [TODO] short answers to Q1, Q2 and Q3, and whether the gain is worth the extra parameters.

---

# Likely questions
- Why macro-F1 as well as accuracy? *(Antoine)*
- Why can the frozen model beat the fine-tuned one? *(Khoa)*
- Is the comparison between the CNN and ResNet18 fair? *(Kim)*
- Is the text model really understanding the scene, or reading the class name? *(Kim)*
- What does the gate do, and why is its value alone not a measure of importance? *(Antoine)*
- What would you do with more time? *(anyone: several seeds, lower fine-tuning rate, all five captions)*

# Assignment 3 report skeleton

Multimodal Deep Learning

Source template: P4AI_DS_Report (1).zip supplied by the team. Original cover layout, logo, typography and fancyhdr header/footer retained; course, group and members updated. Cover date is December 2026; verify the submission date before submission; Antoine Ansou Wu's student ID (2660057) was confirmed by the team. No old credit-risk content or results retained.

## Compile

From this report directory run `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex`. XeLaTeX is recommended for Vietnamese names. On Overleaf/Prism, upload the contents of this report directory and select `main.tex` and XeLaTeX. Each report is self-contained.

## Editing

Edit the files in `sections/`; tables are in `tables/`. Add actual figures to `figures/`. `main.tex` assembles the sections under the handbook's three parts. Replace all pending markers, verify titles, dataset, metrics and citations against real repository artifacts, and update the AI disclosure before submission. Do not treat this draft as a finished report.

## Section ownership

- `01_problem.tex`: Kim
- `02_dataset.tex`: Kim
- `03_proposal.tex`: Kim
- `04_eda.tex`: Kim
- `05_alignment.tex`: Kim
- `06_data_pipeline.tex`: Kim
- `07_pipeline.tex`: Team / coordinate with relevant owners
- `08_image_encoder.tex`: Kim
- `09_text_encoder.tex`: Khoa
- `10_concat_fusion.tex`: Antoine
- `11_gated_fusion.tex`: Antoine
- `12_loss.tex`: Khoa
- `13_training_setup.tex`: Khoa
- `14_experimental_design.tex`: Khoa
- `15_training_behavior.tex`: Khoa
- `16_quantitative_results.tex`: Antoine
- `17_qualitative_results.tex`: Antoine
- `18_comparison.tex`: Team / coordinate with relevant owners
- `19_ablation.tex`: Antoine
- `20_modality_interaction.tex`: Antoine
- `21_error_analysis.tex`: Antoine
- `22_compute_analysis.tex`: Team / coordinate with relevant owners
- `23_conclusion.tex`: Team / coordinate with relevant owners
- `24_reproducibility.tex`: Kim
- `25_contributions.tex`: Team / coordinate with relevant owners
- `26_ai_disclosure.tex`: Team / coordinate with relevant owners

## Bibliography
The skeleton uses `references_placeholder.tex` so it compiles without BibTeX. `references.bib` is supplied for the final report. After adding verified citations, replace `\input{references_placeholder}` in `main.tex` with `\bibliographystyle{IEEEtran}` and `\bibliography{references}`, then run latexmk with BibTeX available.

## Repository workflow

From the repository root, run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_reports.ps1` or `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_reports.ps1 -Assignment a3`; export a self-contained upload ZIP with `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/export_reports.ps1 -Assignment a3`. Outputs are generated in `dist/reports/`. Upload the ZIP to Prism or Overleaf, set `main.tex` as the entry point and select XeLaTeX. Final writing, review and references remain pending.

Training cost is Khoa?s responsibility; inference cost is Antoine?s. Quantitative results and experimental conclusions remain pending. RSICD proposal approval and license remain unverified; see the A2 dataset provenance documentation for verified counts and split.

The split table uses the image-level counts and 31 source classes documented in the A2 data audit. Dataset approval, license and semantic image-caption alignment remain pending; check the A2 audit before interpreting the counts. No experimental results are claimed.

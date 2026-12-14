# Assignment 1 report skeleton

Foundations of Deep Learning Pipelines and Architectures

Source template: P4AI_DS_Report (1).zip supplied by the team. Original cover layout, logo, typography and fancyhdr header/footer retained; course, group and members updated. Cover date is December 2026; verify the submission date before submission; Antoine Ansou Wu's student ID (2660057) was confirmed by the team. No old credit-risk content or results retained.

## Compile

From this report directory run `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex`. XeLaTeX is recommended for Vietnamese names. On Overleaf/Prism, upload the contents of this report directory and select `main.tex` and XeLaTeX. Each report is self-contained.

## Editing

Edit the files in `sections/`; tables are in `tables/`. Add actual figures to `figures/`. `main.tex` assembles the sections under the handbook's three parts. Replace all pending markers, verify titles, dataset, metrics and citations against real repository artifacts, and update the AI disclosure before submission. Do not treat this draft as a finished report.

## Section ownership

- `01_problem.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `02_dataset.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `03_eda.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `04_data_pipeline.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `05_pipeline.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `06_linear.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `07_mlp.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `08_cnn.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `09_sequence.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `10_transformer.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `11_training_setup.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `12_experimental_design.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `13_training_behavior.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `14_quantitative_results.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `15_qualitative_results.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `16_comparison.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `17_inductive_bias.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `18_error_analysis.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `19_compute_analysis.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `20_conclusion.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `21_reproducibility.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `22_contributions.tex`: Verify ownership from A1 TASKS.md and actual contributions
- `23_ai_disclosure.tex`: Verify ownership from A1 TASKS.md and actual contributions

## Bibliography
The skeleton uses `references_placeholder.tex` so it compiles without BibTeX. `references.bib` is supplied for the final report. After adding verified citations, replace `\input{references_placeholder}` in `main.tex` with `\bibliographystyle{IEEEtran}` and `\bibliography{references}`, then run latexmk with BibTeX available.

## Repository workflow

From the repository root, run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_reports.ps1` or `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_reports.ps1 -Assignment a1`; export a self-contained upload ZIP with `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/export_reports.ps1 -Assignment a1`. Outputs are generated in `dist/reports/`. Upload the ZIP to Prism or Overleaf, set `main.tex` as the entry point and select XeLaTeX. Final writing, review and references remain pending.

Historical allocation in [TASKS.md](../TASKS.md): Kim - data, EDA, Linear, recurrent model and reproducibility; Khoa - MLP, CNN, training and training behavior; Antoine - evaluation, Transformer and error analysis. These are assignments, not verified individual contributions; confirm report authorship with the team.

The dataset split, current model results, curves, confusion matrices and selected prediction examples derive from the [A1 evidence](../evidence/) and [audit](../AUDIT.md). All five results and a warmed single-thread CPU latency benchmark are included. Fit times are not controlled comparisons, and latency is hardware-specific. Report writing and team review are still pending. The figure placeholder macro constrains height as well as width so tall plots remain on the page; layout has not yet been compiled or visually inspected.

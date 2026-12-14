# Assignment 1 report

The modular HCMUT report sources are in this directory; `main.tex` is the entry point. They contain the five-model study, figures, tables and BibTeX references. The report has not been compiled or visually reviewed in the current environment because XeLaTeX and latexmk are unavailable. Team review of contributions, AI disclosure and the full report is still required.

## Compile and export

From this directory run `latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex` with BibTeX installed. Alternatively, from the repository root run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_reports.ps1 -Assignment a1`. Export a self-contained upload project with `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/export_reports.ps1 -Assignment a1`. The ZIP contains `main.tex` at its root; upload it to Overleaf and select XeLaTeX. Confirm references, page layout, names, figures and page numbering in the resulting PDF before submission.

Results and reconstruction instructions are in [the A1 README](../README.md), [evidence](../evidence/) and [audit](../AUDIT.md). Checkpoints are not published. Fit times are not controlled comparisons; forward latency is machine-specific. The historical task allocation is not a verified contribution or approval record.

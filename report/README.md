# Report

[`report.pdf`](report.pdf): *Planning with Stale Eyes: Self-Supervised Latent World Models under Delayed and Noisy
Observations*, 4 pages plus references.

Every result number in the report is generated from the files in [`../results/`](../results/): the text never types
one by hand. `report.tex` looks each number up by key (`\R{jepa-d4-succ}` gives `1/10`) in
[`generated/numbers.tex`](generated/numbers.tex), and includes tables 1 and 2 whole from `generated/table_*.tex`.
`tests/test_report_numbers.py` fails if these files are out of date, if `report.tex` uses a key that does not exist, or
if it types a success count, a number with two decimals or a percentage itself.

| File | Written by | From |
|------|------------|------|
| `generated/numbers.tex`, `generated/table_wall.tex`, `generated/table_fixes.tex` | `scripts/make_report_numbers.py` | `results/week3_summary.csv`, `week5_compensation.csv`, `pointmaze_summary.csv`, `*_drift_seed1_ep10/drift_summary.csv`, the `*_surprise_*` run folders, the DreamerV3 training summary and diagnosis |
| `figures/fig1_delay_noise.pdf`, `figures/fig2_drift_compensation.pdf` | `scripts/make_report_figures.py` | the same summary CSV files |
| `report.pdf` | `latexmk` | `report.tex`, `refs.bib`, the files above |

## Rebuilding

```bash
pip install -e ".[analysis]"
python scripts/make_figures.py            # only if run folders changed: rewrites the summary CSV files
python scripts/make_report_numbers.py
python scripts/make_report_figures.py
cd report && latexmk -pdf report.tex
```

LaTeX: any TeX Live 2022 or later with `latexmk` (on Debian or Ubuntu: `texlive-latex-recommended
texlive-latex-extra texlive-fonts-recommended latexmk`). On Overleaf, upload this folder and compile `report.tex` with
pdfLaTeX. The committed PDF was built with TeX Live 2023 (pdfTeX).

# AAI-521 Final Report (APA 7 LaTeX Template — Group 9)

Modular APA 7 student paper template for **Deliverable 1: Final Report** (`Team09_FinalReport.pdf`), structured for parallel collaboration across three group members.

## Rubric Targets

- **Cover:** 1 page (APA 7 student title page; no Abstract)
- **Written Paper:** 7–10 pages (double-spaced, 12 pt font, inline selected tables/figures)
- **References:** 1 page (APA 7 via `biblatex` + `biber`)
- **Appendix:** No page limit (placed after References in the combined PDF, with an optional standalone wrapper in `Team09_FinalReport-Appendix.tex`)

## Directory Layout

- `Team09_FinalReport.tex` — Primary combined submission build (`Team09_FinalReport.pdf`)
- `Team09_FinalReport-Appendix.tex` — Optional standalone Appendix build (`Team09_FinalReport-Appendix.pdf`)
- `references.bib` — Shared APA 7 bibliography
- `sections/` — Modular paper sections (`01_` through `05_`)
- `appendices/` — Modular appendices (`appendix_a_` through `appendix_e_`)
- `figures/` — Exported figures (includes `visdrone_eda.png` extracted from `notebooks/VisDrone_People_Tracking.ipynb`)

## Local Build Instructions

Requires a local TeX distribution (TeX Live 2023+ or MiKTeX) with `apa7`, `biblatex`, `biblatex-apa`, `biber`, and `newtx`.
Export the executed notebook to `notebooks/VisDrone_People_Tracking.pdf` before building; both report builds embed this PDF in Appendix E. The PDF is not tracked in the repository.

### Option 1: `latexmk` (recommended)

From the `report/` directory:

```powershell
# Windows PowerShell or macOS/Linux
latexmk -pdf -bibtex Team09_FinalReport.tex
```

Optional standalone Appendix PDF:

```powershell
latexmk -pdf -bibtex Team09_FinalReport-Appendix.tex
```

### Option 2: Manual `pdflatex` + `biber`

From the `report/` directory:

```powershell
pdflatex Team09_FinalReport.tex
biber Team09_FinalReport
pdflatex Team09_FinalReport.tex
pdflatex Team09_FinalReport.tex
```

### Cleanup Auxiliary Files

```powershell
latexmk -c
```

## Notes for Collaboration

1. Each teammate can edit separate files under `sections/` and `appendices/` to minimize merge conflicts.
2. Replace the outline bullet items in each `.tex` file with double-spaced APA 7 prose.
3. Once all in-text `\parencite{...}` / `\textcite{...}` citations are in place, remove `\nocite{*}` in `Team09_FinalReport.tex` so only cited works appear in References.
4. Keep the References section to **1 page** (~8–10 key peer-reviewed, dataset, and software entries).

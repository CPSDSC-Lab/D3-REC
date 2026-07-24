# D3-REC Reproducibility Appendix

This directory contains the supplementary data and code appendix supporting
the AAAI reproducibility checklist.

- `ReproducibilityAppendix.tex`: source document.
- `ReproducibilityAppendix.pdf`: compiled supplement.

Compile from the parent `AAAI` directory:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error `
  -output-directory=reproducibility_appendix `
  reproducibility_appendix/ReproducibilityAppendix.tex
```

The appendix documents the ATTR derivation and schema, public code manifest,
complete final configuration, single-run/seed protocol, distributional
summaries, and paired Wilcoxon tests.

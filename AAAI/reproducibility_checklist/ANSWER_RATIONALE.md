# D3-REC Reproducibility Checklist — Answer Rationale

This file records the evidence used to draft `ReproducibilityChecklist.tex`. It is an author-facing review aid and should not be submitted as part of the official checklist.

## Draft status

The checklist is filled conservatively from the current paper (`AAAI/main.tex`) and repository. Every official question is unchanged; only the response placeholders were replaced.

## Evidence by section

### 1. General paper structure

- **1.1 — yes:** Figure 1 and the Method section provide a conceptual outline; the ADM, DDG, SDPR, and training objective are described with equations.
- **1.2 — yes:** Empirical statements are tied to tables/figures, while limitations are presented separately.
- **1.3 — yes:** The Experimental Setup now includes a clearly marked “Reproduction Resources” paragraph directing less-familiar readers to the official GroundingDINO, REC-8K, and FSC-147 repositories for installation, configuration, data acquisition, annotations, splits, and preprocessing guidance.

### 2. Theoretical contributions

- **2.1 — no:** D3-REC is an empirical methodological contribution and does not introduce theorems or formal theoretical results.
- **2.2–2.6:** These questions are conditional on 2.1 being “yes.” Because most do not offer `NA`, they are conservatively filled `no`; 2.7–2.8 use the offered `NA`.

### 3. Dataset usage

- **3.1 — yes:** Experiments use REC-8K and FSC-147 and construct ATTR from the REC-8K test split.
- **3.2 — yes:** The paper identifies REC-8K as the largest public REC benchmark and uses FSC-147 to assess transfer to class-agnostic counting.
- **3.3 — yes:** The supplementary Reproducibility Appendix contains a dedicated ATTR Data Appendix with provenance, deterministic construction steps, released-file schemas, complete composition statistics, and release terms.
- **3.4 — yes:** The authors confirm that ATTR will be made publicly available upon publication under a license permitting free research use. `build_attr_subset.py` also supports reconstruction from REC-8K.
- **3.5 — yes:** REC-8K and FSC-147 are cited in the Experimental Setup.
- **3.6 — yes:** Both existing datasets are described as obtainable from their official public repositories in `README.md`.
- **3.7 — NA:** No non-public external dataset is used.

### 4. Computational experiments

- **4.1 — yes:** The paper reports extensive computational experiments.
- **4.2 — partial:** All final values are listed. The main paper states that hyperparameters shared with prior work were adopted from the corresponding implementations, coefficients introduced by D3-REC were kept fixed across all experiments, and no hyperparameter was selected using the test sets; no search ranges are reported because no additional hyperparameter search was conducted.
- **4.3 — yes:** The code appendix includes the SD-prior and ATTR preprocessing entry points, and the repository README provides executable preprocessing commands and expected inputs/outputs.
- **4.4 — yes:** The accompanying repository is the code appendix and contains preprocessing, training, inference, model, loss, evaluation, metric-reporting, distributional-analysis, and significance-testing source code. Its README documents the end-to-end workflow.
- **4.5 — yes:** The authors confirm that all required source code can be made publicly available. The repository points to a public GitHub origin and includes an MIT License.
- **4.6 — yes:** Every new-method module now has an English header mapping its implementation to the corresponding ADM, DDG, SDPR, or Training Objective subsection; integration and loss files also identify the implemented steps.
- **4.7 — yes:** The paper and appendix state seed 314 and describe the full protocol. Train/test entry points seed Python, NumPy, PyTorch CPU/CUDA, and all CUDA devices, disable cuDNN benchmarking, enable deterministic cuDNN behavior, and request deterministic PyTorch algorithms.
- **4.8 — yes:** The main paper specifies Ubuntu 22.04, Python 3.12, PyTorch 2.8.0, CUDA 12.8, and a single NVIDIA GeForce RTX 5090 with 32 GB of GPU memory. The supplementary Reproducibility Appendix supplies the remaining infrastructure details: an Intel Xeon Platinum 8470 CPU and 90 GB of system memory.
- **4.9 — yes:** MAE/RMSE and localization metrics are described; AD-MAE and APDR are formally defined and motivated as remedies for attribute confusion hidden by standard MAE.
- **4.10 — yes:** The paper and appendix state that every reported table entry is obtained from one run with seed 314.
- **4.11 — yes:** The main paper and appendix report median, interquartile range, and 90th percentile for per-entry absolute count error and per-pair count-gap error, in addition to attribute-type and difficulty breakdowns.
- **4.12 — yes:** Two-sided paired Wilcoxon signed-rank tests compare the full model F1 with component ablation C2 on aligned per-entry and per-pair errors; both reductions are significant, and `report_statistical_tests.py` reproduces the tests.
- **4.13 — yes:** The Reproducibility Appendix lists the complete training, loss, model, Stable Diffusion prior, transfer, evaluation, calibration, and randomness settings used for the reported experiments.

## Author confirmations needed before submission

1. Add an explicit statement to the release materials that ATTR will be public under a research-compatible license.
2. Ensure all preprocessing, training, inference, and analysis code is included in the public MIT-licensed release.

## Build

From the `AAAI` directory, compile with:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=reproducibility_checklist reproducibility_checklist/ReproducibilityChecklist.tex
```

To include the checklist in the paper, place this immediately before `\end{document}` in `AAAI/main.tex`:

```tex
\newcommand{\isChecklistMainFile}{}
\input{reproducibility_checklist/ReproducibilityChecklist}
```

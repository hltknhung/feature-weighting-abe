# Feature Weighting Methods for Analogy-Based Software Effort Estimation

Replication package for the paper *An Empirical Comparison of Feature Weighting Methods for Analogy-Based Software Effort Estimation* (submitted to CSOC 2027).

The package compares four feature weighting strategies for analogy-based estimation (ABE):

| Method | Weights |
|---|---|
| A1 | none (all features weight 1) |
| A2 | absolute Pearson correlation with effort, normalised to sum 1 |
| A3 | PCA (all components retained), then A2 weights on the component scores |
| A4 | mutual information with effort (`mutual_info_regression`, k = 3, seed 42), normalised to sum 1 |

All methods use min–max scaling fitted on the training fold, the weighted Euclidean distance √Σ(wᵢ·Δᵢ)², k = 3 analogies with mean aggregation, and leave-one-out cross-validation. Accuracy measures are MAE, Pred(25) and Standardized Accuracy (reference: LOOCV mean predictor). Each weighted method is compared with A1 by a two-sided Wilcoxon signed-rank test with Holm correction per dataset, the matched-pairs rank-biserial correlation, and a 95 % percentile bootstrap interval of ΔMAE (10 000 resamples, seed 42).

## Data

| Dataset | Source | Projects | Predictors |
|---|---|---|---|
| Desharnais | OpenML 1117 | 77 (4 with missing values removed) | 7 (9 columns; Language one-hot) |
| NASA93 | OpenML 1076 | 93 | 19 (35 columns), see below |
| COCOMO81 | PROMISE repository (not on OpenML) | 63 | 16 (15 effort multipliers + size) |

**NASA93 predictors (19):** the 15 COCOMO cost drivers `rely, data, cplx, time, stor, virt, turn, acap, aexp, pcap, vexp, lexp, modp, tool, sced` (ordinal ratings vl…xh encoded 1–6), size `equivphyskloc`, and the nominal attributes `cat2`, `forg` and `mode` (one-hot). `recordnumber`, `projectname`, `center` and `year` are excluded.

## Running

```bash
pip install -r requirements.txt
python feature_weighting_abe.py                                  # Desharnais and NASA93 (downloaded from OpenML)
python feature_weighting_abe.py --cocomo81 data/cocomo81.arff    # add COCOMO81 from a local PROMISE ARFF file
```

Results are written to `results/` (accuracy, paired comparisons, per-project absolute errors). The notebook `notebooks/colab_rerun_nasa93.ipynb` runs the same analysis in Google Colab and also checks the Desharnais results against the paper.

## Reproducibility notes

* This implementation reproduces all Desharnais results reported in the paper (Tables 2 and 3) exactly.
* The NASA93 results in `results/` are those reported in the paper.
* COCOMO81 is not available on OpenML; to run it, place the PROMISE `cocomo81.arff` file in `data/` and pass `--cocomo81`.
* The random seed (42) affects only the mutual information estimates (A4) and the bootstrap intervals.

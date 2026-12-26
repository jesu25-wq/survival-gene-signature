# Survival-Linked Gene Signature in Lung Adenocarcinoma (TCGA-LUAD -> GSE72094)

End-to-end, reproducible bioinformatics pipeline that derives a compact LASSO-Cox prognostic gene signature from **TCGA-LUAD** RNA-seq data and validates it out-of-sample in an independent microarray cohort (**GSE72094**).

## Key Results
| Cohort | N (Events) | C-index | High vs. Low HR (95% CI) | Log-rank *p* | 1 / 3 / 5-yr AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TCGA-LUAD (Train)** | 502 (182) | 0.737 | 3.30 (2.40–4.54) | 1.06e-14 | 0.784 / 0.763 / 0.769 |
| **GSE72094 (External Val)** | 398 (113) | 0.660 | 2.39 (1.62–3.53) | 6.08e-06 | 0.717 / 0.696 / 0.627 |

## Reproducible Pipeline
1. `python src/01_download_preprocess.py` — Download & z-score harmonize TCGA-LUAD and GSE72094
2. `python src/02_de_and_univariate_cox.py` — Tumor vs. Normal DE + univariate Cox screening
3. `python src/03_lasso_cox_model.py` — 10-fold CV LASSO-Cox signature (Fig 1)
4. `python src/04_evaluate_and_validate.py` — KM curves, risk profiles & 1/3/5-yr ROC (Figs 2–4)
5. `python src/05_pathway_enrichment.py` — GO/KEGG/Reactome enrichment (Fig 5)
6. `python src/06_generate_report.py` — Auto-generate `report/main.tex`

## Outputs
- `results/figures/` — Publication-ready figures (`fig1`–`fig5`)
- `results/tables/` — DEGs, univariate Cox candidates, LASSO signature, validation metrics, pathway enrichment
- `report/main.tex` — Complete Methods, Results, and Limitations manuscript
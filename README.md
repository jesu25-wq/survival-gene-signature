# Survival Gene Signature (TCGA-LUAD / GSE72094)

Differential expression, univariate Cox screening, prognostic gene-signature modeling, and external validation pipeline.

## Datasets
- Discovery / DE / Training: TCGA-LUAD (UCSC Xena)
- External validation: GSE72094 / GPL15048 (NCBI GEO)

Raw and processed expression matrices are excluded via `.gitignore`.

## Pipeline
1. `python src/01_download_preprocess.py`
2. `python src/02_de_and_univariate_cox.py`

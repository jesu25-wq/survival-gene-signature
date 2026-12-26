import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from lifelines import CoxPHFitter

warnings.filterwarnings("ignore")

PROC_DIR = "data/processed"
TABLE_DIR = "results/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

def run_differential_expression():
    tn_expr = pd.read_csv(os.path.join(PROC_DIR, "tcga_tumor_normal_expr.csv.gz"), index_col=0)
    st_df = pd.read_csv(os.path.join(PROC_DIR, "tcga_sample_types.csv"))

    tumor_cols = st_df.loc[st_df["group"] == "Tumor", "sample"].tolist()
    normal_cols = st_df.loc[st_df["group"] == "Normal", "sample"].tolist()

    t_vals = tn_expr[tumor_cols].values
    n_vals = tn_expr[normal_cols].values

    mean_t = np.mean(t_vals, axis=1)
    mean_n = np.mean(n_vals, axis=1)
    log2fc = mean_t - mean_n  # HiSeqV2 is already log2(x + 1)

    t_stat, p_vals = stats.ttest_ind(t_vals, n_vals, axis=1, equal_var=False, nan_policy="omit")
    p_vals = np.nan_to_num(p_vals, nan=1.0)
    _, fdr, _, _ = multipletests(p_vals, method="fdr_bh")

    de_df = pd.DataFrame({
        "gene": tn_expr.index,
        "mean_tumor": mean_t,
        "mean_normal": mean_n,
        "log2FC": log2fc,
        "t_stat": t_stat,
        "p_value": p_vals,
        "FDR": fdr,
    })

    sig_de = de_df[(de_df["FDR"] < 0.05) & (de_df["log2FC"].abs() >= 1.0)].copy()
    sig_de = sig_de.sort_values("FDR")

    de_df.to_csv(os.path.join(TABLE_DIR, "de_all_genes.csv.gz"), index=False, compression="gzip")
    sig_de.to_csv(os.path.join(TABLE_DIR, "de_significant_genes.csv"), index=False)

    print(f"Total genes tested (DE): {len(de_df)}")
    print(f"Significant DEGs (FDR < 0.05, |log2FC| >= 1.0): {len(sig_de)}")
    print(f"  Up-regulated: {(sig_de['log2FC'] > 0).sum()} | Down-regulated: {(sig_de['log2FC'] < 0).sum()}")
    return sig_de["gene"].tolist()

def run_univariate_cox(candidate_genes):
    expr = pd.read_csv(os.path.join(PROC_DIR, "tcga_train_expr.csv.gz"), index_col=0)
    surv = pd.read_csv(os.path.join(PROC_DIR, "tcga_train_surv.csv")).set_index("sample")

    common_samples = expr.index.intersection(surv.index)
    expr = expr.loc[common_samples, candidate_genes]
    surv = surv.loc[common_samples, ["OS.time", "OS"]]

    results = []
    cph = CoxPHFitter()

    for gene in candidate_genes:
        df = pd.DataFrame({
            "OS.time": surv["OS.time"].values,
            "OS": surv["OS"].values,
            "expr": expr[gene].values,
        })
        try:
            cph.fit(df, duration_col="OS.time", event_col="OS")
            row = cph.summary.loc["expr"]
            results.append({
                "gene": gene,
                "coef": row["coef"],
                "HR": row["exp(coef)"],
                "HR_lower_95": row["exp(coef) lower 95%"],
                "HR_upper_95": row["exp(coef) upper 95%"],
                "p_value": row["p"],
            })
        except Exception:
            continue

    cox_df = pd.DataFrame(results).sort_values("p_value")
    _, cox_df["FDR"], _, _ = multipletests(cox_df["p_value"], method="fdr_bh")

    sig_cox = cox_df[cox_df["p_value"] < 0.05].copy()
    cox_df.to_csv(os.path.join(TABLE_DIR, "univariate_cox_all_degs.csv"), index=False)
    sig_cox.to_csv(os.path.join(TABLE_DIR, "univariate_cox_candidates.csv"), index=False)

    print(f"\nUnivariate Cox screened: {len(cox_df)} DEGs")
    print(f"Survival-associated candidates (p < 0.05): {len(sig_cox)}")
    print("\nTop 10 Univariate Cox Candidates:")
    print(sig_cox[["gene", "HR", "p_value", "FDR"]].head(10).to_string(index=False))

def main():
    de_genes = run_differential_expression()
    run_univariate_cox(de_genes)

if __name__ == "__main__":
    main()
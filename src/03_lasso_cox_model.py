import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

warnings.filterwarnings("ignore")

PROC_DIR = "data/processed"
TABLE_DIR = "results/tables"
FIG_DIR = "results/figures"
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    expr = pd.read_csv(os.path.join(PROC_DIR, "tcga_train_expr.csv.gz"), index_col=0)
    surv = pd.read_csv(os.path.join(PROC_DIR, "tcga_train_surv.csv")).set_index("sample")
    cand = pd.read_csv(os.path.join(TABLE_DIR, "univariate_cox_candidates.csv"))

    common_samples = expr.index.intersection(surv.index)
    genes = [g for g in cand["gene"] if g in expr.columns]

    X = expr.loc[common_samples, genes].values
    y_time = surv.loc[common_samples, "OS.time"].values
    y_event = surv.loc[common_samples, "OS"].values.astype(bool)
    y = Surv.from_arrays(event=y_event, time=y_time)

    # Fit full LASSO-Cox path to obtain alpha grid
    base_model = CoxnetSurvivalAnalysis(
        l1_ratio=1.0, alpha_min_ratio=0.05, n_alphas=100, max_iter=100000
    )
    base_model.fit(X, y)
    alphas = base_model.alphas_

    # 10-fold stratified cross-validation (stratified by event status)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = np.full((10, len(alphas)), np.nan)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_event.astype(int))):
        model = CoxnetSurvivalAnalysis(
            l1_ratio=1.0, alphas=alphas, max_iter=100000
        )
        model.fit(X[tr_idx], y[tr_idx])
        for j in range(len(model.alphas_)):
            coef_j = model.coef_[:, j]
            if np.all(coef_j == 0):
                cv_scores[fold, j] = 0.5
            else:
                pred = X[va_idx] @ coef_j
                c_idx = concordance_index_censored(
                    y_event[va_idx], y_time[va_idx], pred
                )[0]
                cv_scores[fold, j] = c_idx

    mean_c = np.nanmean(cv_scores, axis=0)
    se_c = np.nanstd(cv_scores, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(cv_scores), axis=0))
    n_nonzero = np.sum(base_model.coef_ != 0, axis=0)

    best_idx = int(np.nanargmax(mean_c))
    threshold_1se = mean_c[best_idx] - se_c[best_idx]
    # Largest alpha (smallest index) within 1 SE of max C-index that has >= 4 genes
    valid_1se = np.where((mean_c >= threshold_1se) & (n_nonzero >= 4))[0]
    if len(valid_1se) > 0:
        chosen_idx = int(valid_1se[0])
        rule = "1-SE rule"
    else:
        chosen_idx = best_idx
        rule = "max CV C-index"

    chosen_alpha = alphas[chosen_idx]
    chosen_coefs = base_model.coef_[:, chosen_idx]
    sel_mask = chosen_coefs != 0

    sig_df = pd.DataFrame({
        "gene": np.array(genes)[sel_mask],
        "lasso_coef": chosen_coefs[sel_mask],
    }).merge(cand[["gene", "HR", "p_value", "FDR"]], on="gene", how="left")
    sig_df = sig_df.reindex(sig_df["lasso_coef"].abs().sort_values(ascending=False).index)

    sig_df.to_csv(os.path.join(TABLE_DIR, "lasso_signature.csv"), index=False)

    print(f"Best CV C-index : {mean_c[best_idx]:.4f} (alpha={alphas[best_idx]:.5f}, k={n_nonzero[best_idx]})")
    print(f"Selected ({rule}): C-index={mean_c[chosen_idx]:.4f} (alpha={chosen_alpha:.5f}, k={len(sig_df)})")
    print("\nFinal LASSO-Cox Signature:")
    print(sig_df.to_string(index=False))

    # Figure 1: 2-panel LASSO CV & Coefficient Path
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    log_a = np.log10(alphas)

    # Panel A: CV C-index
    ax = axes[0]
    ax.errorbar(log_a, mean_c, yerr=se_c, fmt="o-", markersize=3, color="#1f77b4",
                ecolor="#aec7e8", elinewidth=1, capsize=2, label="10-fold CV C-index")
    ax.axvline(np.log10(alphas[best_idx]), color="gray", linestyle="--", lw=1.2,
               label=f"Max C-index (k={n_nonzero[best_idx]})")
    ax.axvline(np.log10(chosen_alpha), color="#d62728", linestyle="-", lw=1.5,
               label=f"Selected ({rule}, k={len(sig_df)})")
    ax.set_xlabel(r"$\log_{10}(\alpha)$")
    ax.set_ylabel("10-Fold CV Concordance Index")
    ax.set_title("A. LASSO-Cox Cross-Validation")
    ax.invert_xaxis()
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: Coefficient paths
    ax = axes[1]
    for i in range(base_model.coef_.shape[0]):
        if sel_mask[i]:
            ax.plot(log_a, base_model.coef_[i, :], lw=1.4, label=genes[i])
        else:
            ax.plot(log_a, base_model.coef_[i, :], lw=0.5, color="lightgray", alpha=0.5)
    ax.axvline(np.log10(chosen_alpha), color="#d62728", linestyle="-", lw=1.5)
    ax.axhline(0, color="black", lw=0.8, linestyle=":")
    ax.set_xlabel(r"$\log_{10}(\alpha)$")
    ax.set_ylabel("LASSO Coefficient")
    ax.set_title("B. LASSO Coefficient Profiles")
    ax.invert_xaxis()
    if len(sig_df) <= 15:
        ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="best")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "fig1_lasso_cv.png")
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_fig}")


if __name__ == "__main__":
    main()
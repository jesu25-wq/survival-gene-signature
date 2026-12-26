import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from sklearn.metrics import roc_curve, auc
from sksurv.metrics import concordance_index_censored

warnings.filterwarnings("ignore")

PROC_DIR = "data/processed"
TABLE_DIR = "results/tables"
FIG_DIR = "results/figures"
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def compute_ipcw_roc(times, events, scores, eval_time):
    """Cumulative/dynamic time-dependent ROC using Kaplan-Meier IPCW weights."""
    km_cens = KaplanMeierFitter()
    km_cens.fit(times, event_observed=1 - events)

    def g_prob(t):
        val = float(km_cens.predict(t))
        return max(val, 1e-6)

    y_true, y_score, weights = [], [], []
    g_eval = g_prob(eval_time)

    for t, e, s in zip(times, events, scores):
        if t <= eval_time and e == 1:
            y_true.append(1)
            y_score.append(s)
            weights.append(1.0 / g_prob(max(t - 1e-6, 0.0)))
        elif t > eval_time:
            y_true.append(0)
            y_score.append(s)
            weights.append(1.0 / g_eval)

    fpr, tpr, _ = roc_curve(y_true, y_score, sample_weight=weights)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc


def evaluate_cohort(name, expr_path, surv_path, sig_df, cutoff=None):
    expr = pd.read_csv(expr_path, index_col=0)
    surv = pd.read_csv(surv_path).set_index("sample")
    common = expr.index.intersection(surv.index)

    genes = sig_df["gene"].tolist()
    coefs = sig_df["lasso_coef"].values

    X = expr.loc[common, genes].values
    risk_score = X @ coefs

    df = surv.loc[common, ["OS.time", "OS"]].copy()
    df["risk_score"] = risk_score
    if cutoff is None:
        cutoff = float(np.median(risk_score))
    df["risk_group"] = np.where(df["risk_score"] >= cutoff, "High", "Low")

    # C-index
    c_idx = concordance_index_censored(
        df["OS"].astype(bool).values, df["OS.time"].values, df["risk_score"].values
    )[0]

    # Log-rank test
    hi = df[df["risk_group"] == "High"]
    lo = df[df["risk_group"] == "Low"]
    lr = logrank_test(hi["OS.time"], lo["OS.time"], event_observed_A=hi["OS"], event_observed_B=lo["OS"])

    # Cox HR (High vs Low)
    cph = CoxPHFitter()
    cox_df = pd.DataFrame({
        "OS.time": df["OS.time"].values,
        "OS": df["OS"].values,
        "high_risk": (df["risk_group"] == "High").astype(int).values,
    })
    cph.fit(cox_df, duration_col="OS.time", event_col="OS")
    row = cph.summary.loc["high_risk"]

    # 1-, 3-, 5-year ROC
    roc_data = {}
    for yr in [1, 3, 5]:
        fpr, tpr, auc_val = compute_ipcw_roc(
            df["OS.time"].values, df["OS"].values, df["risk_score"].values, yr * 365.25
        )
        roc_data[yr] = (fpr, tpr, auc_val)

    metrics = {
        "cohort": name,
        "N": len(df),
        "events": int(df["OS"].sum()),
        "N_high": len(hi),
        "N_low": len(lo),
        "C_index": c_idx,
        "HR_high_vs_low": row["exp(coef)"],
        "HR_lower_95": row["exp(coef) lower 95%"],
        "HR_upper_95": row["exp(coef) upper 95%"],
        "logrank_p": lr.p_value,
        "AUC_1yr": roc_data[1][2],
        "AUC_3yr": roc_data[3][2],
        "AUC_5yr": roc_data[5][2],
    }
    return df, cutoff, metrics, roc_data


def plot_risk_profiles(tcga_df, geo_df, cutoff):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=300, sharex="col")
    datasets = [("TCGA-LUAD (Training)", tcga_df), ("GSE72094 (External Validation)", geo_df)]

    for col_idx, (title, df) in enumerate(datasets):
        s = df.sort_values("risk_score").reset_index(drop=True)
        x = np.arange(len(s))
        split_x = int(np.sum(s["risk_score"] < cutoff))

        # Top: Risk score curve
        ax = axes[0, col_idx]
        ax.scatter(x[s["risk_group"] == "Low"], s.loc[s["risk_group"] == "Low", "risk_score"],
                   s=8, color="#1f77b4", label="Low Risk", alpha=0.8)
        ax.scatter(x[s["risk_group"] == "High"], s.loc[s["risk_group"] == "High", "risk_score"],
                   s=8, color="#d62728", label="High Risk", alpha=0.8)
        ax.axvline(split_x, color="black", linestyle="--", lw=1)
        ax.axhline(cutoff, color="gray", linestyle=":", lw=1)
        ax.set_ylabel("Risk Score")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.2)

        # Bottom: Survival time & status
        ax = axes[1, col_idx]
        alive = s["OS"] == 0
        dead = s["OS"] == 1
        ax.scatter(x[alive], s.loc[alive, "OS.time"] / 365.25, s=10, color="#2ca02c", alpha=0.65, label="Alive (Censored)")
        ax.scatter(x[dead], s.loc[dead, "OS.time"] / 365.25, s=12, color="#d62728", alpha=0.8, label="Deceased")
        ax.axvline(split_x, color="black", linestyle="--", lw=1)
        ax.set_xlabel("Patients (Ordered by Risk Score)")
        ax.set_ylabel("Overall Survival (Years)")
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.grid(alpha=0.2)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_risk_profile.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_km(tcga_df, tcga_m, geo_df, geo_m):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), dpi=300, sharey=True)
    items = [
        ("A. TCGA-LUAD (Training)", tcga_df, tcga_m),
        ("B. GSE72094 (External Validation)", geo_df, geo_m),
    ]

    for ax, (title, df, m) in zip(axes, items):
        kmf = KaplanMeierFitter()
        for grp, color in [("Low", "#1f77b4"), ("High", "#d62728")]:
            sub = df[df["risk_group"] == grp]
            kmf.fit(sub["OS.time"] / 365.25, event_observed=sub["OS"],
                    label=f"{grp} Risk (n={len(sub)}, events={int(sub['OS'].sum())})")
            kmf.plot_survival_function(ax=ax, ci_show=True, color=color, lw=2)

        p_str = f"{m['logrank_p']:.2e}" if m["logrank_p"] < 0.001 else f"{m['logrank_p']:.4f}"
        stats_txt = (
            f"Log-rank p = {p_str}\n"
            f"HR = {m['HR_high_vs_low']:.2f} (95% CI: {m['HR_lower_95']:.2f}–{m['HR_upper_95']:.2f})\n"
            f"C-index = {m['C_index']:.3f}"
        )
        ax.text(0.04, 0.06, stats_txt, transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85, edgecolor="lightgray"))
        ax.set_title(title)
        ax.set_xlabel("Time (Years)")
        ax.set_ylabel("Overall Survival Probability")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_km_curves.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_roc(tcga_roc, geo_roc):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    colors = {1: "#1f77b4", 3: "#ff7f0e", 5: "#2ca02c"}
    items = [
        ("A. TCGA-LUAD (Training)", tcga_roc),
        ("B. GSE72094 (External Validation)", geo_roc),
    ]

    for ax, (title, rdata) in zip(axes, items):
        for yr in [1, 3, 5]:
            fpr, tpr, auc_val = rdata[yr]
            ax.plot(fpr, tpr, lw=2, color=colors[yr], label=f"{yr}-Year AUC = {auc_val:.3f}")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.legend(frameon=False, loc="lower right", fontsize=9.5)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_time_roc.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main():
    sig_df = pd.read_csv(os.path.join(TABLE_DIR, "lasso_signature.csv"))

    tcga_df, cutoff, tcga_m, tcga_roc = evaluate_cohort(
        "TCGA-LUAD (Train)",
        os.path.join(PROC_DIR, "tcga_train_expr.csv.gz"),
        os.path.join(PROC_DIR, "tcga_train_surv.csv"),
        sig_df,
        cutoff=None,
    )
    geo_df, _, geo_m, geo_roc = evaluate_cohort(
        "GSE72094 (External Val)",
        os.path.join(PROC_DIR, "geo_val_expr.csv.gz"),
        os.path.join(PROC_DIR, "geo_val_surv.csv"),
        sig_df,
        cutoff=cutoff,
    )

    metrics_df = pd.DataFrame([tcga_m, geo_m])
    metrics_df.to_csv(os.path.join(TABLE_DIR, "validation_metrics.csv"), index=False)

    print("\n--- Validation Summary ---")
    print(metrics_df.to_string(index=False))
    print(f"\nTraining Risk Score Cutoff (Median): {cutoff:.4f}")

    plot_risk_profiles(tcga_df, geo_df, cutoff)
    plot_km(tcga_df, tcga_m, geo_df, geo_m)
    plot_roc(tcga_roc, geo_roc)


if __name__ == "__main__":
    main()
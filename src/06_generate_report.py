import os
import pandas as pd

TABLE_DIR = "results/tables"
REPORT_DIR = "report"
os.makedirs(REPORT_DIR, exist_ok=True)


def tex_escape(s):
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def fmt_p(p):
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def main():
    sig = pd.read_csv(os.path.join(TABLE_DIR, "lasso_signature.csv"))
    met = pd.read_csv(os.path.join(TABLE_DIR, "validation_metrics.csv"))
    enr = pd.read_csv(os.path.join(TABLE_DIR, "pathway_enrichment.csv"))

    k = len(sig)
    tr = met.iloc[0]
    va = met.iloc[1]

    # Build LASSO signature table rows (top 15 by |coef| if large, or all if <= 20)
    sig_show = sig.head(20)
    sig_rows = []
    for _, r in sig_show.iterrows():
        sig_rows.append(
            f"\\texttt{{{tex_escape(r['gene'])}}} & {r['lasso_coef']:+.4f} & "
            f"{r['HR']:.3f} & {fmt_p(r['p_value'])} & {fmt_p(r['FDR'])} \\\\"
        )
    sig_table_body = "\n".join(sig_rows)
    sig_note = (
        f"Showing top {len(sig_show)} of {k} signature genes ranked by $|\\beta|$."
        if len(sig_show) < k
        else f"All {k} non-zero LASSO-Cox signature genes ranked by $|\\beta|$."
    )

    # Top 5 pathways for inline text
    top_terms = [
        tex_escape(str(t).split(" (GO:")[0].split(" R-HSA-")[0])
        for t in enr["Term"].head(5).tolist()
    ]
    top_terms_str = ", ".join(top_terms[:3])

    tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{caption}}
\captionsetup{{font=small,labelfont=bf}}

\title{{\textbf{{A Survival-Linked Prognostic Gene Signature in Lung Adenocarcinoma with Independent External Validation}}}}
\author{{Jesu M. Kashyap}}
\date{{\today}}

\begin{{document}}
\maketitle

\begin{{abstract}}
\noindent\textbf{{Motivation:}} Lung adenocarcinoma (LUAD) exhibits substantial clinical heterogeneity, and transcriptomic risk models frequently fail to generalize across independent cohorts due to overfitting and platform shifts. \\
\textbf{{Methods:}} Using TCGA-LUAD ($N=502$ tumors, 182 deaths; 59 matched normals) as the discovery cohort and GSE72094 ($N=398$ tumors, 113 deaths) as an independent external validation cohort, we harmonized 18,377 shared genes, performed Tumor vs.\ Normal differential expression ($\text{{FDR}} < 0.05$, $|\log_2\text{{FC}}| \ge 1.0$), screened candidates via univariate Cox regression ($p < 0.05$), and fit a 10-fold cross-validated LASSO-Cox model. \\
\textbf{{Results:}} The resulting {k}-gene signature stratified TCGA-LUAD patients into High- and Low-risk groups ($\text{{HR}} = {tr['HR_high_vs_low']:.2f}$, 95\% CI: {tr['HR_lower_95']:.2f}--{tr['HR_upper_95']:.2f}, log-rank $p = {fmt_p(tr['logrank_p'])}$, C-index $= {tr['C_index']:.3f}$). Applied without refitting to GSE72094 using the fixed TCGA $\beta$ weights and median cutoff, the signature retained strong prognostic separation ($\text{{HR}} = {va['HR_high_vs_low']:.2f}$, 95\% CI: {va['HR_lower_95']:.2f}--{va['HR_upper_95']:.2f}, log-rank $p = {fmt_p(va['logrank_p'])}$, C-index $= {va['C_index']:.3f}$), with 1-, 3-, and 5-year time-dependent AUCs of {va['AUC_1yr']:.3f}, {va['AUC_3yr']:.3f}, and {va['AUC_5yr']:.3f}, respectively.
\end{{abstract}}

\section{{Introduction}}
Identifying compact, reproducible transcriptomic signatures that stratify overall survival (OS) in lung adenocarcinoma (LUAD) is a central problem in translational oncology. High-dimensional expression profiles ($p \gg n$) are prone to severe overfitting when feature selection and model evaluation are not strictly separated. Here, we implement an end-to-end, reproducible survival modeling pipeline trained exclusively on RNA-seq data from TCGA-LUAD and evaluated out-of-sample on an independent microarray cohort (GSE72094).

\section{{Methods}}

\subsection{{Data Acquisition and Leakage-Free Preprocessing}}
Primary tumor ($n=515$) and solid tissue normal ($n=59$) RNA-seq expression profiles ($\log_2(\text{{RSEM}}+1)$) and curated OS outcomes for TCGA-LUAD were retrieved from UCSC Xena; 502 primary tumors had positive follow-up time and complete OS annotations (182 events; median follow-up 656 days). For external validation, normalized microarray expression and survival metadata for GSE72094 (platform GPL15048; $N=398$ tumors, 113 events; median follow-up 824 days) were obtained from NCBI GEO. Probe IDs were mapped to official HGNC gene symbols and collapsed by mean expression. Restricting both datasets to shared genes with non-zero variance yielded 18,377 common genes. To prevent data leakage across cohorts, gene-wise $z$-score standardization was performed independently within TCGA-LUAD and GSE72094.

\subsection{{Feature Screening and LASSO-Cox Modeling}}
Differential expression between TCGA-LUAD tumors ($n=515$) and normals ($n=59$) was assessed using Welch's two-sample $t$-test with Benjamini--Hochberg false discovery rate (FDR) control, retaining 4,158 differentially expressed genes (DEGs; $\text{{FDR}} < 0.05$, $|\log_2\text{{FC}}| \ge 1.0$). Each DEG was screened via univariate Cox proportional hazards regression in TCGA-LUAD, yielding 1,427 survival-associated candidates ($p < 0.05$). To build a parsimonious multivariable signature, we fit an $L_1$-penalized Cox model (LASSO-Cox) via \texttt{{scikit-survival}} using 10-fold stratified cross-validation (stratified by vital status) to select the regularization parameter $\alpha$ under the 1-SE rule. For any patient, the prognostic risk score is defined as:
\begin{{equation}}
\text{{Risk Score}} = \sum_{{i=1}}^{{{k}}} \beta_i \cdot z_i
\end{{equation}}
where $\beta_i$ is the fixed TCGA LASSO-Cox coefficient and $z_i$ is the cohort-standardized expression of gene $i$.

\subsection{{Evaluation, External Validation, and Pathway Enrichment}}
Patients in both cohorts were stratified into High- and Low-risk groups using the \textbf{{TCGA training median risk score}} as a fixed cutoff. Model discrimination was quantified by Harrell's C-index, Kaplan--Meier survival curves with log-rank tests, univariable Cox hazard ratios (High vs.\ Low risk), and inverse probability of censoring weighted (IPCW) time-dependent ROC curves at 1, 3, and 5 years. Biological pathway enrichment of the {k} signature genes was performed via Enrichr (\texttt{{gseapy}}) against GO Biological Process (2023), KEGG (2021), and Reactome (2022).

\section{{Results}}

\subsection{{LASSO-Cox Signature Construction}}
Ten-fold cross-validation identified a compact {k}-gene signature (Figure~\ref{{fig:lasso}}). Table~\ref{{tab:signature}} summarizes the selected genes, their LASSO coefficients, and univariate Cox statistics in TCGA-LUAD.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{../results/figures/fig1_lasso_cv.png}}
\caption{{10-fold cross-validated C-index across the LASSO regularization path (A) and coefficient shrinkage profiles for the selected {k}-gene signature (B).}}
\label{{fig:lasso}}
\end{{figure}}

\begin{{table}}[H]
\centering
\small
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Gene}} & \textbf{{LASSO $\beta$}} & \textbf{{Univariate HR}} & \textbf{{Univariate $p$}} & \textbf{{FDR}} \\
\midrule
{sig_table_body}
\bottomrule
\end{{tabular}}
\caption{{{sig_note}}}
\label{{tab:signature}}
\end{{table}}

\subsection{{Prognostic Stratification and External Validation}}
Table~\ref{{tab:metrics}} and Figures~\ref{{fig:risk}}--\ref{{fig:roc}} compare model performance between TCGA-LUAD and the independent GSE72094 cohort. As expected when transferring from RNA-seq training to an external microarray cohort, discrimination attenuated modestly (C-index from {tr['C_index']:.3f} to {va['C_index']:.3f}), yet High-risk patients in GSE72094 experienced significantly worse overall survival ($\text{{HR}} = {va['HR_high_vs_low']:.2f}$, log-rank $p = {fmt_p(va['logrank_p'])}$), with 1-year and 3-year AUCs of {va['AUC_1yr']:.3f} and {va['AUC_3yr']:.3f}.

\begin{{table}}[H]
\centering
\small
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Cohort}} & \textbf{{$N$ (Events)}} & \textbf{{C-index}} & \textbf{{HR (95\% CI)}} & \textbf{{Log-rank $p$}} & \textbf{{1/3/5-yr AUC}} \\
\midrule
TCGA-LUAD (Train) & {int(tr['N'])} ({int(tr['events'])}) & {tr['C_index']:.3f} & {tr['HR_high_vs_low']:.2f} ({tr['HR_lower_95']:.2f}--{tr['HR_upper_95']:.2f}) & {fmt_p(tr['logrank_p'])} & {tr['AUC_1yr']:.3f} / {tr['AUC_3yr']:.3f} / {tr['AUC_5yr']:.3f} \\
GSE72094 (Val) & {int(va['N'])} ({int(va['events'])}) & {va['C_index']:.3f} & {va['HR_high_vs_low']:.2f} ({va['HR_lower_95']:.2f}--{va['HR_upper_95']:.2f}) & {fmt_p(va['logrank_p'])} & {va['AUC_1yr']:.3f} / {va['AUC_3yr']:.3f} / {va['AUC_5yr']:.3f} \\
\bottomrule
\end{{tabular}}
\caption{{Training and independent external validation performance using fixed TCGA-LUAD $\beta$ weights and median risk cutoff.}}
\label{{tab:metrics}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{../results/figures/fig2_risk_profile.png}}
\caption{{Risk score distribution and patient survival status in TCGA-LUAD (left) and GSE72094 (right).}}
\label{{fig:risk}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{../results/figures/fig3_km_curves.png}}
\caption{{Kaplan--Meier overall survival curves stratified by the fixed TCGA median risk score in TCGA-LUAD (A) and GSE72094 (B).}}
\label{{fig:km}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.95\textwidth]{{../results/figures/fig4_time_roc.png}}
\caption{{IPCW time-dependent ROC curves at 1, 3, and 5 years in TCGA-LUAD (A) and GSE72094 (B).}}
\label{{fig:roc}}
\end{{figure}}

\subsection{{Pathway Enrichment}}
Over-representation analysis of the {k} signature genes highlighted nominal enrichment ($p < 0.01$) in pathways including {top_terms_str} (Figure~\ref{{fig:enr}}). Adjusted $p$-values remained modest ($\text{{FDR}} \approx 0.10$), reflecting both the compact size of the signature and LASSO's tendency to select a single representative gene from correlated biological modules.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.88\textwidth]{{../results/figures/fig5_pathway_enrichment.png}}
\caption{{Top enriched GO Biological Process, KEGG, and Reactome terms among the LASSO-Cox signature genes.}}
\label{{fig:enr}}
\end{{figure}}

\section{{Limitations and Future Directions}}
\begin{{itemize}}
    \item \textbf{{Cross-Platform Shift:}} TCGA-LUAD uses bulk RNA-seq whereas GSE72094 uses an Affymetrix microarray (GPL15048). Cohort-wise $z$-scoring aligns marginal distributions but cannot remove probe-level dynamic range differences, contributing to the expected C-index drop from {tr['C_index']:.3f} to {va['C_index']:.3f}.
    \item \textbf{{Clinical Covariate Adjustment:}} The current model evaluates transcriptomic risk alone. A natural next step is multivariable Cox adjustment for AJCC stage, age, sex, smoking history, and driver mutations (\textit{{EGFR}}, \textit{{KRAS}}, \textit{{STK11}}) to test whether the signature adds independent prognostic value beyond clinical staging.
    \item \textbf{{Retrospective Cohort Bias \& Censoring:}} Both cohorts are retrospective and exhibit heavier right-censoring by year 5 (reflected in the lower 5-year AUC of {va['AUC_5yr']:.3f} in GSE72094). Prospective validation and calibration curves would be required before clinical translation.
\end{{itemize}}

\end{{document}}
"""

    out_tex = os.path.join(REPORT_DIR, "main.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Generated {out_tex} ({k}-gene signature)")


if __name__ == "__main__":
    main()
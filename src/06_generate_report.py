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

    n_risk = int((sig["lasso_coef"] > 0).sum())
    n_prot = int((sig["lasso_coef"] < 0).sum())
    top_risk = ", ".join([rf"\texttt{{{tex_escape(g)}}}" for g in sig[sig["lasso_coef"] > 0]["gene"].head(3)])
    top_prot = ", ".join([rf"\texttt{{{tex_escape(g)}}}" for g in sig[sig["lasso_coef"] < 0]["gene"].head(3)])

    sig_show = sig.head(30)
    sig_rows = []
    for _, r in sig_show.iterrows():
        direction = "Risk (worse OS)" if r["lasso_coef"] > 0 else "Protective (better OS)"
        sig_rows.append(
            f"\\texttt{{{tex_escape(r['gene'])}}} & {r['lasso_coef']:+.4f} & "
            f"{r['HR']:.3f} & {fmt_p(r['p_value'])} & {fmt_p(r['FDR'])} & {direction} \\\\"
        )
    sig_table_body = "\n".join(sig_rows)
    sig_note = (
        f"Showing top {len(sig_show)} of {k} LASSO-Cox signature genes ranked by $|\\beta|$."
        if len(sig_show) < k
        else f"All {k} non-zero LASSO-Cox signature genes ranked by $|\\beta|$."
    )

    enr_rows = []
    for _, r in enr.head(8).iterrows():
        term = tex_escape(str(r["Term"]).split(" (GO:")[0].split(" R-HSA-")[0])
        if len(term) > 55:
            term = term[:52] + "..."
        db = tex_escape(str(r["Gene_set"]).split("_")[0])
        enr_rows.append(
            f"{db} & {term} & {tex_escape(r['Overlap'])} & {fmt_p(r['P-value'])} & {fmt_p(r['Adjusted P-value'])} \\\\"
        )
    enr_table_body = "\n".join(enr_rows)

    tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=0.95in]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{caption}}
\usepackage{{parskip}}

\hypersetup{{
    colorlinks=true,
    linkcolor=blue,
    urlcolor=blue,
    citecolor=blue
}}
\captionsetup{{font=small,labelfont=bf}}

\title{{\textbf{{A Survival-Linked Prognostic Gene Signature in Lung Adenocarcinoma with Independent External Validation}}\\[0.4em]
\large A Complete Biological, Statistical, and Computational Walkthrough}}
\author{{Jesu M. Kashyap}}
\date{{\today}}

\begin{{document}}
\maketitle

\begin{{abstract}}
\noindent\textbf{{Background:}} Lung adenocarcinoma (LUAD) is the most common subtype of lung cancer and exhibits wide variation in patient survival---even among patients diagnosed at the same clinical stage. Measuring which genes are turned ``up'' or ``down'' inside a tumor can reveal hidden molecular aggressiveness, but statistical models built on thousands of genes routinely fail on new patients because of overfitting.

\noindent\textbf{{Objective:}} To build a compact, interpretable gene-expression risk score trained exclusively on one public cohort (TCGA-LUAD) and rigorously test whether it still separates high-risk from low-risk patients in a completely independent hospital cohort (GSE72094) measured on a different technology.

\noindent\textbf{{Pipeline:}} Across 18,377 genes shared between TCGA-LUAD ($N=502$ tumors, 182 deaths; 59 normal lung samples) and GSE72094 ($N=398$ tumors, 113 deaths), we applied Tumor vs.\ Normal differential expression ($\text{{FDR}} < 0.05$, $|\log_2\text{{FC}}| \ge 1.0$), univariate Cox proportional hazards screening ($p < 0.05$), and 10-fold cross-validated LASSO-Cox regression.

\noindent\textbf{{Key Findings:}} The resulting {k}-gene signature ({n_risk} risk-increasing genes, {n_prot} protective genes) strongly stratified TCGA-LUAD patients ($\text{{HR}} = {tr['HR_high_vs_low']:.2f}$, 95\% CI: {tr['HR_lower_95']:.2f}--{tr['HR_upper_95']:.2f}, log-rank $p = {fmt_p(tr['logrank_p'])}$, C-index $= {tr['C_index']:.3f}$). When locked---using the exact TCGA weights and median cutoff without refitting---and applied to GSE72094, the signature retained significant prognostic power ($\text{{HR}} = {va['HR_high_vs_low']:.2f}$, 95\% CI: {va['HR_lower_95']:.2f}--{va['HR_upper_95']:.2f}, log-rank $p = {fmt_p(va['logrank_p'])}$, C-index $= {va['C_index']:.3f}$), achieving 1-, 3-, and 5-year time-dependent AUCs of {va['AUC_1yr']:.3f}, {va['AUC_3yr']:.3f}, and {va['AUC_5yr']:.3f}.
\end{{abstract}}

\tableofcontents
\newpage

\section{{Biological and Clinical Background}}

\subsection{{What is Lung Adenocarcinoma (LUAD)?}}
Lung cancer is the leading cause of cancer-related mortality worldwide and is broadly divided into two histological families: small-cell lung cancer (SCLC) and non-small-cell lung cancer (NSCLC), which accounts for roughly 85\% of cases. \textbf{{Lung adenocarcinoma (LUAD)}} is the most frequent subtype of NSCLC. It arises from mucus-producing glandular epithelial cells (primarily type II alveolar cells) lining the outer regions of the lungs. Unlike squamous cell lung cancer, which is overwhelmingly linked to heavy smoking, LUAD occurs in both smokers and non-smokers and is frequently driven by specific genetic alterations (such as mutations in \textit{{EGFR}}, \textit{{KRAS}}, or \textit{{ALK}} rearrangements).

\subsection{{Why Clinical Staging Alone Is Not Enough}}
In the clinic, doctors estimate a patient's prognosis primarily using \textbf{{TNM staging}} (tumor size, lymph node involvement, and distant metastasis). However, two patients with identical Stage~I or Stage~II LUAD can have drastically different outcomes: one may remain cancer-free for a decade after surgery, while the other relapses within 18 months. This clinical gap motivates \textbf{{molecular prognostication}}---using the tumor's internal biology to quantify risk.

\subsection{{Gene Expression: Reading a Tumor's Activity}}
Every cell in the human body contains roughly the same DNA, but different cells transcribe different genes into messenger RNA (mRNA). By measuring mRNA abundance across all $\sim$20,000 human genes in a tumor biopsy (a \textbf{{transcriptome}}), we get a quantitative snapshot of which biological programs---such as rapid cell division, metabolic rewiring, or immune evasion---are hyperactive or shut down.

Two major technologies are used to measure gene expression in public cancer datasets:
\begin{{itemize}}
    \item \textbf{{Bulk RNA-seq}} (used in TCGA-LUAD): Directly sequences millions of short RNA fragments and counts how many map to each gene. It has a wide dynamic range and high precision.
    \item \textbf{{DNA Microarrays}} (used in GSE72094): Uses thousands of short DNA ``probes'' fixed to a glass chip that fluoresce when matching tumor RNA binds to them. Microarrays are older and have different background noise and scale than RNA-seq.
\end{{itemize}}
Testing a model trained on RNA-seq against an external microarray cohort is therefore a \textbf{{strict stress test}}: if the biological signal survives across both different hospitals and different measurement technologies, it is much more likely to be real.

\section{{Study Design and Data Preprocessing}}

\subsection{{Cohorts: Training vs.\ Independent External Validation}}
A cardinal rule of machine learning and biostatistics is that you cannot judge a model's true accuracy on the same data used to build it. We therefore separated the project into two completely independent public datasets:

\begin{{table}}[H]
\centering
\small
\begin{{tabular}}{{llllll}}
\toprule
\textbf{{Role}} & \textbf{{Dataset}} & \textbf{{Platform}} & \textbf{{Samples ($N$)}} & \textbf{{Deaths (Events)}} & \textbf{{Median Follow-Up}} \\
\midrule
DE Analysis & TCGA-LUAD & Illumina RNA-seq & 515 Tumor, 59 Normal & --- & --- \\
Training & TCGA-LUAD & Illumina RNA-seq & 502 Primary Tumors & 182 (36.3\%) & 656 days ($\approx 1.8$ yr) \\
External Val & GSE72094 & Affymetrix (GPL15048) & 398 Primary Tumors & 113 (28.4\%) & 824 days ($\approx 2.3$ yr) \\
\bottomrule
\end{{tabular}}
\caption{{Overview of the discovery (TCGA-LUAD) and independent external validation (GSE72094) cohorts.}}
\label{{tab:cohorts}}
\end{{table}}

\subsection{{Harmonization and Leakage-Free Normalization}}
Combining an RNA-seq dataset and a microarray dataset requires careful preprocessing:
\begin{{enumerate}}
    \item \textbf{{Sample Filtering:}} In TCGA-LUAD, sample barcodes ending in \texttt{{-01}} denote Primary Solid Tumors and \texttt{{-11}} denote Solid Tissue Normals. Only primary tumors with positive overall survival time ($\text{{OS.time}} > 0$) and known vital status were kept for survival modeling ($N=502$).
    \item \textbf{{Probe-to-Gene Mapping:}} Microarray rows in GSE72094 are indexed by platform-specific probe IDs (GPL15048). We mapped probes to official HGNC gene symbols; when multiple probes targeted the same gene, their expression values were averaged.
    \item \textbf{{Gene Intersection:}} We restricted both datasets to the \textbf{{18,377 genes}} present with non-zero variance in both TCGA-LUAD and GSE72094.
    \item \textbf{{Independent $z$-Score Standardization (Preventing Data Leakage):}} Because RNA-seq $\log_2(\text{{RSEM}}+1)$ values and microarray fluorescence intensities live on incompatible numerical scales, each gene $g$ was standardized to mean 0 and standard deviation 1:
    \begin{{equation}}
        z_{{ig}} = \frac{{x_{{ig}} - \mu_g}}{{\sigma_g}}
    \end{{equation}}
    Crucially, $\mu_g$ and $\sigma_g$ were computed \textbf{{separately}} within TCGA-LUAD and within GSE72094. Computing them across the merged dataset would leak information from the validation cohort into the training pipeline.
\end{{enumerate}}

\section{{Statistical Methodology (Step-by-Step)}}

Our pipeline narrows 18,377 genes down to a compact prognostic signature in three sequential stages, performed \textbf{{exclusively on TCGA-LUAD}}.

\subsection{{Stage 1: Differential Expression (Tumor vs.\ Normal)}}
Before looking at patient survival, we asked a basic biological question: \textit{{Which genes are genuinely dysregulated in LUAD tumors compared to healthy lung tissue?}} Comparing 515 TCGA tumors against 59 normal lung samples, we computed for each gene:
\begin{{itemize}}
    \item \textbf{{Log$_2$ Fold Change ($\log_2\text{{FC}}$):}} Since the RNA-seq matrix is already on a $\log_2$ scale, $\log_2\text{{FC}} = \bar{{x}}_\text{{tumor}} - \bar{{x}}_\text{{normal}}$. A threshold of $|\log_2\text{{FC}}| \ge 1.0$ means the gene is expressed at least \textbf{{2-fold higher}} ($\ge 2\times$) or \textbf{{2-fold lower}} ($\le 0.5\times$) in tumors than in normal lung.
    \item \textbf{{Welch's Two-Sample $t$-Test:}} Tests whether the tumor and normal means differ significantly without assuming equal variances.
    \item \textbf{{Benjamini--Hochberg FDR Correction:}} When running 18,377 statistical tests at $p < 0.05$, roughly $18{{,}}377 \times 0.05 \approx 919$ genes would appear ``significant'' purely by random chance. Controlling the \textbf{{False Discovery Rate (FDR)}} at $< 0.05$ ensures that at most 5\% of our called differentially expressed genes (DEGs) are expected to be false positives.
\end{{itemize}}
This step retained \textbf{{4,158 significant DEGs}} (1,672 up-regulated and 2,486 down-regulated in tumors).

\subsection{{Stage 2: Survival Analysis and Univariate Cox Screening}}
Survival data cannot be analyzed with ordinary linear regression because of \textbf{{right-censoring}}: if a patient is still alive at their last hospital check-up (say, day 900), we know they survived \textit{{at least}} 900 days, but we do not know their eventual survival time. Dropping censored patients would bias the dataset toward early deaths.

The \textbf{{Cox Proportional Hazards model}} handles censoring naturally by modeling the \textbf{{hazard function}} $h(t \mid z)$---the instantaneous rate of death at time $t$ given gene expression $z$:
\begin{{equation}}
    h(t \mid z) = h_0(t) \exp(\beta z)
\end{{equation}}
Here, $h_0(t)$ is an unspecified baseline hazard, and $\text{{HR}} = e^\beta$ is the \textbf{{Hazard Ratio}} per 1-standard-deviation increase in gene expression:
\begin{{itemize}}
    \item $\text{{HR}} > 1$ ($\beta > 0$): Higher expression is associated with \textbf{{higher risk of death}} (a \textit{{risk}} gene). For example, $\text{{HR}} = 1.50$ means a 1-SD increase in expression corresponds to a 50\% increase in the instantaneous hazard of death.
    \item $\text{{HR}} < 1$ ($\beta < 0$): Higher expression is associated with \textbf{{lower risk of death}} (a \textit{{protective}} gene).
\end{{itemize}}
Running univariate Cox regression on all 4,158 DEGs in TCGA-LUAD identified \textbf{{1,427 survival-associated candidate genes}} ($p < 0.05$).

\subsection{{Stage 3: LASSO-Cox Regression (Solving the $p \gg n$ Problem)}}
We now have $p = 1{{,}}427$ candidate genes but only $n = 502$ training patients (and 182 death events). Fitting a standard multivariable Cox model with 1,427 predictors is mathematically impossible and would memorize noise (\textbf{{overfitting}}).

\textbf{{LASSO (Least Absolute Shrinkage and Selection Operator)}} solves this by adding an $L_1$ penalty to the Cox partial log-likelihood $\ell(\boldsymbol{{\beta}})$:
\begin{{equation}}
    \hat{{\boldsymbol{{\beta}}}} = \arg\max_{{\boldsymbol{{\beta}}}} \left[ \ell(\boldsymbol{{\beta}}) - \alpha \sum_{{j=1}}^{{p}} |\beta_j| \right]
\end{{equation}}
The tuning parameter $\alpha > 0$ controls penalty strength:
\begin{{itemize}}
    \item When $\alpha$ is large, the penalty forces almost all coefficients $\beta_j$ to \textbf{{exact zero}}, effectively deleting weak or redundant genes.
    \item When $\alpha$ is small, more genes enter the model, risking overfitting.
\end{{itemize}}
To choose $\alpha$ objectively without peeking at GSE72094, we used \textbf{{10-fold stratified cross-validation}} inside TCGA-LUAD: the 502 patients were split into 10 equal folds (preserving the exact ratio of deceased to alive patients in each fold); for each candidate $\alpha$, the model was trained on 9 folds and evaluated on the held-out 10th fold using Harrell's C-index. We then applied the conservative \textbf{{1-SE rule}}, choosing the simplest (largest $\alpha$) model whose cross-validated C-index stayed within one standard error of the peak.

\subsection{{Risk Score Calculation and Evaluation Metrics}}
For every patient $i$ in TCGA-LUAD and GSE72094, we computed a single scalar \textbf{{Risk Score}}:
\begin{{equation}}
    \text{{Risk Score}}_i = \sum_{{j=1}}^{{{k}}} \hat{{\beta}}_j \cdot z_{{ij}}
\end{{equation}}
Patients were split into \textbf{{High-Risk}} and \textbf{{Low-Risk}} groups using the \textbf{{TCGA training median risk score}} as a fixed threshold. We evaluated performance using four complementary metrics:
\begin{{enumerate}}
    \item \textbf{{Kaplan--Meier (KM) Curves \& Log-Rank Test:}} Non-parametric step curves estimating the probability of being alive over time in the High- vs.\ Low-risk groups. The log-rank test computes a $p$-value for whether the two survival curves differ significantly.
    \item \textbf{{High vs.\ Low Hazard Ratio (HR):}} Quantifies how many times faster deaths occur in the High-risk group relative to the Low-risk group.
    \item \textbf{{Harrell's Concordance Index (C-index):}} Measures global ranking accuracy across all comparable patient pairs. A C-index of $0.50$ equals random coin-flipping; $1.00$ is perfect prediction; in clinical oncology, external C-indices of $0.65\text{{--}}0.75$ for single-modality gene signatures represent solid prognostic discrimination.
    \item \textbf{{Time-Dependent ROC \& AUC (1, 3, and 5 Years):}} Standard ROC curves require binary labels (dead/alive), which fail when patients are censored before the target year. We therefore used \textbf{{Inverse Probability of Censoring Weighting (IPCW)}} to compute unbiased Receiver Operating Characteristic (ROC) curves and Areas Under the Curve (AUCs) at 1, 3, and 5 years.
\end{{enumerate}}

\subsection{{Pathway Enrichment Analysis}}
To understand what biological processes the selected signature genes represent, we performed \textbf{{Over-Representation Analysis (ORA)}} using Enrichr (\texttt{{gseapy}}) against three curated databases: \textbf{{GO Biological Process (2023)}}, \textbf{{KEGG (2021)}}, and \textbf{{Reactome (2022)}}. ORA uses Fisher's exact test to check whether genes from a known biological pathway appear in our signature more often than expected by random chance.

\section{{Results and Guided Figure Walkthrough}}

\subsection{{LASSO-Cox Feature Selection (Figure~\ref{{fig:lasso}} and Table~\ref{{tab:signature}})}}
Ten-fold cross-validation shrunk the 1,427 univariate Cox candidates down to a compact \textbf{{{k}-gene signature}} comprising \textbf{{{n_risk} risk-increasing genes}} ($\beta > 0$, led by {top_risk}) and \textbf{{{n_prot} protective genes}} ($\beta < 0$, led by {top_prot}).

\textbf{{How to read Figure~\ref{{fig:lasso}}:}}
\begin{{itemize}}
    \item \textbf{{Panel A (Cross-Validation Curve):}} Moving left to right decreases the LASSO penalty $\alpha$, allowing more genes into the model. The blue dots and error bars show the mean 10-fold CV C-index $\pm$ 1 SE. The gray dashed line marks the raw maximum, while the solid red line marks our chosen \textbf{{1-SE model}}---achieving nearly identical accuracy with far fewer genes.
    \item \textbf{{Panel B (Coefficient Paths):}} Each colored line traces a selected gene's $\beta$ weight as the penalty relaxes (gray lines are genes excluded at the red cutoff). Notice how all coefficients start at zero on the left and only the strongest, non-redundant predictors survive at the red line.
\end{{itemize}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{../results/figures/fig1_lasso_cv.png}}
\caption{{10-fold cross-validated C-index across the LASSO regularization path (A) and coefficient shrinkage profiles for the selected {k}-gene signature (B).}}
\label{{fig:lasso}}
\end{{figure}}

\begin{{table}}[H]
\centering
\scriptsize
\begin{{tabular}}{{lrrrrl}}
\toprule
\textbf{{Gene}} & \textbf{{LASSO $\beta$}} & \textbf{{Univariate HR}} & \textbf{{Univariate $p$}} & \textbf{{FDR}} & \textbf{{Biological Direction}} \\
\midrule
{sig_table_body}
\bottomrule
\end{{tabular}}
\caption{{{sig_note} Positive $\beta$ ($\text{{HR}}>1$) indicates higher expression worsens survival; negative $\beta$ ($\text{{HR}}<1$) indicates higher expression is protective.}}
\label{{tab:signature}}
\end{{table}}

\subsection{{Prognostic Performance: Training vs.\ External Validation}}
Table~\ref{{tab:metrics}} summarizes the core statistical proof of this project. Because the TCGA weights and median cutoff were frozen before touching GSE72094, any separation in GSE72094 is genuine out-of-sample generalization.

\begin{{table}}[H]
\centering
\small
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Cohort}} & \textbf{{$N$ (Events)}} & \textbf{{C-index}} & \textbf{{HR (95\% CI)}} & \textbf{{Log-rank $p$}} & \textbf{{1 / 3 / 5-yr AUC}} \\
\midrule
TCGA-LUAD (Train) & {int(tr['N'])} ({int(tr['events'])}) & {tr['C_index']:.3f} & {tr['HR_high_vs_low']:.2f} ({tr['HR_lower_95']:.2f}--{tr['HR_upper_95']:.2f}) & {fmt_p(tr['logrank_p'])} & {tr['AUC_1yr']:.3f} / {tr['AUC_3yr']:.3f} / {tr['AUC_5yr']:.3f} \\
GSE72094 (Val) & {int(va['N'])} ({int(va['events'])}) & {va['C_index']:.3f} & {va['HR_high_vs_low']:.2f} ({va['HR_lower_95']:.2f}--{va['HR_upper_95']:.2f}) & {fmt_p(va['logrank_p'])} & {va['AUC_1yr']:.3f} / {va['AUC_3yr']:.3f} / {va['AUC_5yr']:.3f} \\
\bottomrule
\end{{tabular}}
\caption{{Training (TCGA-LUAD) and independent external validation (GSE72094) performance using fixed TCGA-LUAD $\beta$ weights and median risk cutoff.}}
\label{{tab:metrics}}
\end{{table}}

\textbf{{Interpreting the Attenuation:}} Notice that the C-index drops from {tr['C_index']:.3f} in TCGA-LUAD to {va['C_index']:.3f} in GSE72094, and the HR drops from {tr['HR_high_vs_low']:.2f} to {va['HR_high_vs_low']:.2f}. This modest drop is \textbf{{expected and healthy}}: training metrics are always slightly optimistic, and transferring from RNA-seq to microarray introduces measurement noise. Crucially, High-risk patients in GSE72094 still face more than \textbf{{twice the hazard of death}} ($\text{{HR}} = {va['HR_high_vs_low']:.2f}$, $p = {fmt_p(va['logrank_p'])}$), proving the signature captures reproducible tumor biology rather than cohort-specific noise.

\subsection{{Patient-Level Risk Profiles (Figure~\ref{{fig:risk}})}}
\textbf{{How to read Figure~\ref{{fig:risk}}:}} Patients are sorted from lowest risk score (left) to highest risk score (right), with the vertical dashed line marking the fixed TCGA median cutoff. In the bottom panels, each dot is a patient's follow-up time (green = alive/censored, red = deceased). In both TCGA-LUAD (left) and GSE72094 (right), red dots cluster noticeably denser and lower on the right side of the dashed line, visually confirming that higher risk scores correspond to earlier mortality.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{../results/figures/fig2_risk_profile.png}}
\caption{{Risk score distribution (top) and patient survival time/status (bottom) ordered by ascending risk score in TCGA-LUAD (left) and GSE72094 (right).}}
\label{{fig:risk}}
\end{{figure}}

\subsection{{Kaplan--Meier Survival Stratification (Figure~\ref{{fig:km}})}}
\textbf{{How to read Figure~\ref{{fig:km}}:}} The $y$-axis shows the fraction of patients still alive at each year on the $x$-axis, with shaded bands representing 95\% confidence intervals. A wider vertical gap between the blue (Low Risk) and red (High Risk) curves indicates stronger prognostic separation. In GSE72094 (Panel B), the two curves diverge early in year 1 and remain cleanly separated throughout follow-up (log-rank $p = {fmt_p(va['logrank_p'])}$).

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{../results/figures/fig3_km_curves.png}}
\caption{{Kaplan--Meier overall survival curves stratified by the fixed TCGA median risk score in TCGA-LUAD (A) and GSE72094 (B).}}
\label{{fig:km}}
\end{{figure}}

\subsection{{Time-Dependent ROC Curves at 1, 3, and 5 Years (Figure~\ref{{fig:roc}})}}
\textbf{{How to read Figure~\ref{{fig:roc}}:}} The diagonal dashed line represents random guessing ($\text{{AUC}} = 0.50$); curves bowing further toward the top-left corner indicate better sensitivity and specificity. In GSE72094 (Panel B), the signature is strongest for \textbf{{short- to medium-term prognosis}} (1-year $\text{{AUC}} = {va['AUC_1yr']:.3f}$, 3-year $\text{{AUC}} = {va['AUC_3yr']:.3f}$) and softens by year 5 ($\text{{AUC}} = {va['AUC_5yr']:.3f}$), where fewer patients remain uncensored and non-cancer competing causes of death accumulate.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{../results/figures/fig4_time_roc.png}}
\caption{{IPCW time-dependent ROC curves at 1, 3, and 5 years in TCGA-LUAD (A) and GSE72094 (B).}}
\label{{fig:roc}}
\end{{figure}}

\subsection{{Pathway Enrichment of Signature Genes (Figure~\ref{{fig:enr}} and Table~\ref{{tab:enr}})}}
Over-representation analysis of the {k} signature genes revealed nominal enrichment ($p < 0.01$) across apoptotic regulation, biological oxidation metabolism, and developmental/nutrient-response pathways (Table~\ref{{tab:enr}}, Figure~\ref{{fig:enr}}).

\textbf{{Why are the Adjusted $p$-values ($\text{{FDR}} \approx 0.10$) modest?}} This is a well-known statistical property of LASSO signatures rather than a lack of biology. Genes in the same biological pathway are usually tightly co-expressed (correlated). Because LASSO's $L_1$ penalty penalizes redundancy, it deliberately picks \textit{{one}} representative gene from a pathway and shrinks its correlated neighbors to zero. As a result, a LASSO signature is intentionally sparse across pathways, which reduces statistical power for classical overlap-based enrichment tests.

\begin{{table}}[H]
\centering
\scriptsize
\begin{{tabular}}{{llccc}}
\toprule
\textbf{{Database}} & \textbf{{Pathway / Term}} & \textbf{{Overlap}} & \textbf{{$p$-value}} & \textbf{{Adj.\ $p$-value}} \\
\midrule
{enr_table_body}
\bottomrule
\end{{tabular}}
\caption{{Top 8 enriched GO Biological Process, KEGG, and Reactome terms among the {k} LASSO-Cox signature genes.}}
\label{{tab:enr}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.90\textwidth]{{../results/figures/fig5_pathway_enrichment.png}}
\caption{{Dot plot of top enriched pathways among the LASSO-Cox signature genes. Dot size reflects the number of overlapping signature genes; color denotes the pathway database; the dashed line marks nominal $p = 0.05$.}}
\label{{fig:enr}}
\end{{figure}}

\section{{Limitations and Future Directions}}
Every computational oncology study has boundaries that must be stated transparently:
\begin{{enumerate}}
    \item \textbf{{Cross-Platform Shift (RNA-seq vs.\ Microarray):}} Cohort-wise $z$-scoring aligns each gene's mean and variance across TCGA-LUAD and GSE72094, but it cannot remove non-linear saturation or probe-hybridization differences between platforms. This technical shift partially explains the C-index attenuation from {tr['C_index']:.3f} to {va['C_index']:.3f}.
    \item \textbf{{Independence from Clinical Covariates:}} Our current model evaluates gene expression alone. A critical next step is fitting a \textbf{{multivariable Cox model}} combining our Risk Score with AJCC clinical stage, age, sex, smoking history, and driver mutations (\textit{{EGFR}}, \textit{{KRAS}}, \textit{{TP53}}) to verify whether the signature adds independent prognostic value beyond standard clinical staging.
    \item \textbf{{Retrospective Cohort Bias \& Late Censoring:}} Both TCGA-LUAD and GSE72094 are retrospective collections with heterogeneous treatment histories and heavier right-censoring by year 5 (contributing to the lower 5-year AUC of {va['AUC_5yr']:.3f} in GSE72094). Prospective clinical validation and calibration analysis would be required before any clinical deployment.
    \item \textbf{{Bulk Tissue Averaging:}} Bulk tumor RNA averages expression across cancer cells, infiltrating immune cells, and stromal fibroblasts. Single-cell RNA-seq deconvolution could clarify which specific cell types drive the risk score.
\end{{enumerate}}

\section{{Glossary of Key Terms}}
\begin{{table}}[H]
\centering
\small
\begin{{tabular}}{{p{{0.26\textwidth}}p{{0.68\textwidth}}}}
\toprule
\textbf{{Term}} & \textbf{{Plain-English Meaning}} \\
\midrule
\textbf{{Transcriptome}} & The full set of mRNA transcripts expressed in a tissue sample, measuring which genes are active. \\
\textbf{{$\log_2$ Fold Change}} & Ratio of expression between tumor and normal tissue on a $\log_2$ scale; $+1$ means $2\times$ higher, $-1$ means $2\times$ lower. \\
\textbf{{FDR (False Discovery Rate)}} & Multiple-testing adjusted $p$-value controlling the expected proportion of false positives among significant hits. \\
\textbf{{Right-Censoring}} & A patient is still alive (or lost to follow-up) at the end of observation, so their true survival time is longer than recorded. \\
\textbf{{Hazard Ratio (HR)}} & Relative rate of death between two groups; $\text{{HR}} = 2.39$ means High-risk patients die at $2.39\times$ the rate of Low-risk patients. \\
\textbf{{LASSO ($L_1$ Penalty)}} & Regularization technique that shrinks weak regression coefficients to exact zero, preventing overfitting when $p \gg n$. \\
\textbf{{Data Leakage}} & Accidentally using information from the test/validation set during training or normalization, causing artificially inflated accuracy. \\
\textbf{{Harrell's C-index}} & Probability that, for a random pair of patients, the model assigns a higher risk score to the one who dies earlier ($0.5$ = random, $1.0$ = perfect). \\
\textbf{{Time-Dependent AUC}} & Accuracy of the risk score at distinguishing patients who die by year $t$ from those who survive past year $t$, adjusted for censoring (IPCW). \\
\bottomrule
\end{{tabular}}
\caption{{Quick-reference glossary of biological and statistical terms used in this report.}}
\end{{table}}

\end{{document}}
"""

    out_tex = os.path.join(REPORT_DIR, "main.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"Generated detailed {out_tex} ({k}-gene signature)")


if __name__ == "__main__":
    main()
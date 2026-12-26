import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gseapy as gp

warnings.filterwarnings("ignore")

TABLE_DIR = "results/tables"
FIG_DIR = "results/figures"
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    sig_df = pd.read_csv(os.path.join(TABLE_DIR, "lasso_signature.csv"))
    genes = sig_df["gene"].dropna().astype(str).unique().tolist()
    print(f"Running pathway enrichment on {len(genes)} LASSO signature genes...")

    gene_sets = [
        "GO_Biological_Process_2023",
        "KEGG_2021_Human",
        "Reactome_2022",
    ]

    enr = gp.enrichr(
        gene_list=genes,
        gene_sets=gene_sets,
        organism="human",
        outdir=None,
    )

    res = enr.results.copy()
    if res.empty:
        print("No enriched terms returned.")
        return

    res["Overlap_Count"] = res["Overlap"].apply(lambda x: int(str(x).split("/")[0]))
    res["neg_log10_p"] = -np.log10(res["P-value"].clip(lower=1e-300))
    res = res.sort_values(["P-value", "Combined Score"], ascending=[True, False]).reset_index(drop=True)

    out_csv = os.path.join(TABLE_DIR, "pathway_enrichment.csv")
    res.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(res)} total terms)")

    print("\nTop 10 Enriched Pathways:")
    print(res[["Gene_set", "Term", "Overlap", "P-value", "Adjusted P-value"]].head(10).to_string(index=False))

    # Plot top 12 pathways (prioritizing terms with >= 2 overlapping genes if available)
    multi = res[res["Overlap_Count"] >= 2]
    top = multi.head(12).copy() if len(multi) >= 5 else res.head(12).copy()
    top = top.iloc[::-1].reset_index(drop=True)

    def clean_term(t):
        t = str(t).split(" (GO:")[0].split(" R-HSA-")[0]
        return t if len(t) <= 52 else t[:49] + "..."

    top["Clean_Term"] = top["Term"].apply(clean_term)
    db_colors = {
        "GO_Biological_Process_2023": "#1f77b4",
        "KEGG_2021_Human": "#d62728",
        "Reactome_2022": "#2ca02c",
    }
    colors = [db_colors.get(gs, "#7f7f7f") for gs in top["Gene_set"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    ax.scatter(
        top["neg_log10_p"],
        np.arange(len(top)),
        s=top["Overlap_Count"] * 75 + 40,
        c=colors,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.6,
    )
    ax.axvline(-np.log10(0.05), color="gray", linestyle="--", lw=1, label="p = 0.05")
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(top["Clean_Term"], fontsize=9)
    ax.set_xlabel(r"$-\log_{10}(\mathrm{P\text{-}value})$")
    ax.set_title("Pathway Enrichment of LASSO-Cox Signature Genes")
    ax.grid(axis="x", alpha=0.25)

    # Legend for databases
    for gs, col in db_colors.items():
        short = gs.split("_")[0]
        ax.scatter([], [], c=col, s=70, edgecolors="black", linewidths=0.6, label=short)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "fig5_pathway_enrichment.png")
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_fig}")


if __name__ == "__main__":
    main()
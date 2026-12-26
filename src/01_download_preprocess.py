import gzip
import io
import os
import requests
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

URLS = {
    "tcga_expr": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LUAD.sampleMap%2FHiSeqV2.gz",
    "tcga_surv": "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/survival%2FLUAD_survival.txt",
    "geo_matrix": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE72nnn/GSE72094/matrix/GSE72094_series_matrix.txt.gz",
    "gpl_annot": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL15048&targ=self&form=text&view=full",
}

def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Already exists: {dest}")
        return
    print(f"Downloading {dest}...")
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

def load_tcga():
    expr_path = os.path.join(RAW_DIR, "tcga_luad_expr.gz")
    surv_path = os.path.join(RAW_DIR, "tcga_luad_surv.txt")
    download_file(URLS["tcga_expr"], expr_path)
    download_file(URLS["tcga_surv"], surv_path)

    expr = pd.read_csv(expr_path, sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip()
    expr = expr[~expr.index.duplicated(keep="first")]

    sample_types = []
    for col in expr.columns:
        code = col.split("-")[-1] if "-" in col else ""
        if code.startswith("01"):
            sample_types.append((col, "Tumor"))
        elif code.startswith("11"):
            sample_types.append((col, "Normal"))
    st_df = pd.DataFrame(sample_types, columns=["sample", "group"])
    tn_expr = expr[st_df["sample"]]

    surv = pd.read_csv(surv_path, sep="\t")
    surv = surv[["sample", "OS", "OS.time"]].dropna()
    surv["OS"] = surv["OS"].astype(int)
    surv["OS.time"] = surv["OS.time"].astype(float)
    surv = surv[surv["OS.time"] > 0]

    tumor_samples = set(st_df.loc[st_df["group"] == "Tumor", "sample"])
    surv = surv[surv["sample"].isin(tumor_samples)].drop_duplicates(subset="sample")

    train_expr = expr[surv["sample"]].T
    return tn_expr, st_df, train_expr, surv.reset_index(drop=True)

def load_gpl15048():
    gpl_path = os.path.join(RAW_DIR, "GPL15048.txt")
    download_file(URLS["gpl_annot"], gpl_path)

    lines = []
    in_table = False
    with open(gpl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                lines.append(line)

    gpl = pd.read_csv(io.StringIO("".join(lines)), sep="\t", low_memory=False)
    id_col = "ID"
    sym_col = next(c for c in gpl.columns if "symbol" in c.lower())
    mapping = gpl[[id_col, sym_col]].dropna()
    mapping[sym_col] = mapping[sym_col].astype(str).str.strip()
    mapping = mapping[(mapping[sym_col] != "") & (mapping[sym_col] != "---")]
    mapping[sym_col] = mapping[sym_col].str.split("///").str[0].str.strip()
    return dict(zip(mapping[id_col].astype(str), mapping[sym_col]))

def load_geo():
    mat_path = os.path.join(RAW_DIR, "GSE72094_series_matrix.txt.gz")
    download_file(URLS["geo_matrix"], mat_path)
    probe_to_gene = load_gpl15048()

    accessions = []
    char_rows = []
    expr_lines = []
    in_table = False

    with gzip.open(mat_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                accessions = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip().strip('"') for x in line.strip().split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                expr_lines.append(line)

    records = []
    for i, gsm in enumerate(accessions):
        status, days = np.nan, np.nan
        for row in char_rows:
            if i >= len(row):
                continue
            val = row[i]
            low = val.lower()
            if "vital_status:" in low:
                s = val.split(":", 1)[1].strip().lower()
                if s == "dead":
                    status = 1
                elif s == "alive":
                    status = 0
            elif "survival_time_in_days:" in low:
                try:
                    days = float(val.split(":", 1)[1].strip())
                except ValueError:
                    pass
        records.append({"sample": gsm, "OS": status, "OS.time": days})

    surv = pd.DataFrame(records).dropna()
    surv["OS"] = surv["OS"].astype(int)
    surv = surv[surv["OS.time"] > 0].reset_index(drop=True)

    expr = pd.read_csv(io.StringIO("".join(expr_lines)), sep="\t", index_col=0)
    expr.index = expr.index.astype(str).str.strip()
    expr["gene"] = expr.index.map(probe_to_gene)
    expr = expr.dropna(subset=["gene"])
    expr = expr.groupby("gene").mean()

    val_expr = expr[surv["sample"]].T
    return val_expr, surv

def zscore_df(df):
    std = df.std(axis=0).replace(0, np.nan)
    z = (df - df.mean(axis=0)) / std
    return z.dropna(axis=1)

def main():
    tn_expr, st_df, tcga_expr, tcga_surv = load_tcga()
    geo_expr, geo_surv = load_geo()

    common_genes = sorted(set(tcga_expr.columns).intersection(geo_expr.columns))
    print(f"Common genes between TCGA-LUAD and GSE72094: {len(common_genes)}")

    tcga_z = zscore_df(tcga_expr[common_genes])
    geo_z = zscore_df(geo_expr[common_genes])
    final_genes = sorted(set(tcga_z.columns).intersection(geo_z.columns))

    tcga_z = tcga_z[final_genes]
    geo_z = geo_z[final_genes]
    tn_expr = tn_expr.loc[final_genes]

    tn_expr.to_csv(os.path.join(PROC_DIR, "tcga_tumor_normal_expr.csv.gz"), compression="gzip")
    st_df.to_csv(os.path.join(PROC_DIR, "tcga_sample_types.csv"), index=False)
    tcga_z.to_csv(os.path.join(PROC_DIR, "tcga_train_expr.csv.gz"), compression="gzip")
    tcga_surv.to_csv(os.path.join(PROC_DIR, "tcga_train_surv.csv"), index=False)
    geo_z.to_csv(os.path.join(PROC_DIR, "geo_val_expr.csv.gz"), compression="gzip")
    geo_surv.to_csv(os.path.join(PROC_DIR, "geo_val_surv.csv"), index=False)

    print("\n--- Cohort Summary ---")
    print(f"TCGA-LUAD DE set: {(st_df['group']=='Tumor').sum()} Tumor, {(st_df['group']=='Normal').sum()} Normal")
    print(f"TCGA-LUAD Train : N={len(tcga_surv)}, Events={tcga_surv['OS'].sum()}, Median OS.time={tcga_surv['OS.time'].median():.0f} days")
    print(f"GSE72094 Val    : N={len(geo_surv)}, Events={geo_surv['OS'].sum()}, Median OS.time={geo_surv['OS.time'].median():.0f} days")
    print(f"Final shared genes: {len(final_genes)}")

if __name__ == "__main__":
    main()

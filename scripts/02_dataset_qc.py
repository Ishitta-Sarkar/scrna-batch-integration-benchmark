#!/usr/bin/env python3
"""Dataset QC summary, batch-by-cell-type composition, and HVG selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integration_bench.data import FIGSHARE_DOI, FIGSHARE_URL, load_pancreas  # noqa: E402

RESULTS = ROOT / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    adata, X_hvg, hvg_names = load_pancreas(ROOT / "data" / "raw", n_top_genes=2000)
    obs = adata.obs

    # Batch summary
    counts_mat = adata.layers["counts"]
    lib_size = np.asarray(counts_mat.sum(axis=1)).ravel()
    genes_det = np.asarray((counts_mat > 0).sum(axis=1)).ravel()
    obs = obs.assign(library_size=lib_size, genes_detected=genes_det)

    batch_rows = []
    for batch, sub in obs.groupby("batch"):
        batch_rows.append({
            "batch": batch,
            "platform": sub["platform"].iloc[0],
            "n_cells": int(len(sub)),
            "n_celltypes_present": int(sub["celltype"].nunique()),
            "median_library_size": float(sub["library_size"].median()),
            "median_genes_detected": float(sub["genes_detected"].median()),
        })
    batch_df = pd.DataFrame(batch_rows).sort_values("batch")
    batch_df.to_csv(RESULTS / "qc_batch_summary.csv", index=False)

    ct_rows = []
    for ct, sub in obs.groupby("celltype"):
        ct_rows.append({
            "celltype": ct,
            "n_cells": int(len(sub)),
            "n_batches_present": int(sub["batch"].nunique()),
            "n_platforms_present": int(sub["platform"].nunique()),
            "is_rare": bool(len(sub) < 100),
        })
    ct_df = pd.DataFrame(ct_rows).sort_values("n_cells", ascending=False)
    ct_df.to_csv(RESULTS / "qc_celltype_summary.csv", index=False)

    crosstab = pd.crosstab(obs["celltype"], obs["batch"])
    crosstab.to_csv(RESULTS / "qc_celltype_by_batch.csv")

    pd.DataFrame({"gene": hvg_names}).to_csv(RESULTS / "selected_hvgs.csv", index=False)

    summary = {
        "dataset": "scIB human pancreas multi-technology benchmark (Luecken et al., Nature Methods 2022)",
        "figshare_doi": FIGSHARE_DOI,
        "download_url": FIGSHARE_URL,
        "primary_accessions": ["GSE84133", "GSE85241", "E-MTAB-5061", "GSE83139", "GSE81608", "GSE81076"],
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_hvgs": int(len(hvg_names)),
        "n_batches": int(obs["batch"].nunique()),
        "n_platforms": int(obs["platform"].nunique()),
        "n_celltypes": int(obs["celltype"].nunique()),
        "rare_celltypes_lt100": sorted(ct_df.loc[ct_df["is_rare"], "celltype"].tolist()),
        "batches": sorted(obs["batch"].unique().tolist()),
        "platforms": sorted(obs["platform"].unique().tolist()),
    }
    with open(RESULTS / "qc_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print(batch_df.to_string(index=False))
    print(ct_df.to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unseen cell-type ablation: embedding over-correction and out-of-distribution rejection.

Across 8 non-independent ablation scenarios (2 query platforms x 4 held-out cell types
drawn from the same pancreas atlas), all cells of the target type are removed from
reference batches while kept in the query platform.
We measure:
  1. Embedding over-correction: reference-intrusion rate for unseen query cells,
     matched seen-type reference-neighbour rate in the same embedding, their ratio
     and difference, and unseen-type cohesion in the 15-NN graph.
  2. OOD rejection: AUROC and FPR at 80% TPR for separating unseen-type query
     cells from seen-type query cells across kNN distance and L2 LogReg uncertainty
     on all 5 embeddings plus direct HVG classifiers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integration_bench.data import load_pancreas  # noqa: E402
from integration_bench.methods import (  # noqa: E402
    cosine_centroid_predict_and_ood,
    knn_predict_and_ood,
    logreg_predict_and_ood,
    run_all_embeddings,
)
from integration_bench.metrics import evaluate_ood_detection, evaluate_unseen_ablation  # noqa: E402

RESULTS = ROOT / "results"
QUERY_PLATFORMS = ["Smart-Seq2", "CEL-Seq2"]
HELD_OUT_TYPES = ["delta", "gamma", "ductal", "activated_stellate"]

EMB_LABELS = {
    "pca": "Unintegrated PCA",
    "ols": "Linear OLS",
    "combat": "ComBat",
    "mnn": "MNN-style (cosine PCA)",
    "harmony": "Harmony (harmonypy)",
}
OOD_LABELS = {
    "knn_pca": "kNN dist (PCA)",
    "knn_ols": "kNN dist (OLS)",
    "knn_combat": "kNN dist (ComBat)",
    "knn_mnn": "kNN dist (MNN-style)",
    "knn_harmony": "kNN dist (Harmony)",
    "logreg_pca": "1 - max P (LogReg PCA)",
    "logreg_ols": "1 - max P (LogReg OLS)",
    "logreg_combat": "1 - max P (LogReg ComBat)",
    "logreg_mnn": "1 - max P (LogReg MNN-style)",
    "logreg_harmony": "1 - max P (LogReg Harmony)",
    "logreg_hvg": "1 - max P (LogReg HVGs)",
    "cosine_centroid": "1 - max cos (Centroid HVGs)",
}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    adata, X_hvg, _ = load_pancreas(ROOT / "data" / "raw", n_top_genes=2000)
    batches = adata.obs["batch"].to_numpy(dtype=str)
    platforms = adata.obs["platform"].to_numpy(dtype=str)
    celltypes = adata.obs["celltype"].to_numpy(dtype=str)

    emb_rows = []
    ood_rows = []

    for plat in QUERY_PLATFORMS:
        for held_ct in HELD_OUT_TYPES:
            is_qry_all = platforms == plat
            keep = is_qry_all | (celltypes != held_ct)
            Xk = X_hvg[keep]
            bk = batches[keep]
            pk = platforms[keep]
            ctk = celltypes[keep]

            is_qry = pk == plat
            is_ref = ~is_qry
            is_unseen = is_qry & (ctk == held_ct)
            ref_types = set(np.unique(ctk[is_ref]))
            is_seen_qry = is_qry & (~is_unseen) & np.isin(ctk, list(ref_types))

            qry_ct = ctk[is_qry]
            qry_is_unseen = qry_ct == held_ct
            qry_valid = qry_is_unseen | np.isin(qry_ct, list(ref_types))

            embeddings = run_all_embeddings(Xk, bk, n_pcs=30, seed=42)
            for key, Z in embeddings.items():
                ov = evaluate_unseen_ablation(
                    Z, is_query=is_qry, is_unseen=is_unseen, is_seen_query=is_seen_qry, k=15
                )
                emb_rows.append({
                    "query_platform": plat,
                    "held_out_celltype": held_ct,
                    "n_unseen_query": int(is_unseen.sum()),
                    "n_seen_query": int(is_seen_qry.sum()),
                    "method": key,
                    "label": EMB_LABELS[key],
                    **ov,
                })
                _, ood_knn = knn_predict_and_ood(Z[is_ref], ctk[is_ref], Z[is_qry], k=15)
                od_knn = evaluate_ood_detection(qry_is_unseen[qry_valid], ood_knn[qry_valid])
                ood_rows.append({
                    "query_platform": plat,
                    "held_out_celltype": held_ct,
                    "n_unseen_query": int(is_unseen.sum()),
                    "method": f"knn_{key}",
                    "label": OOD_LABELS[f"knn_{key}"],
                    **od_knn,
                })
                _, ood_lr_emb = logreg_predict_and_ood(Z[is_ref], ctk[is_ref], Z[is_qry], seed=42)
                od_lr_emb = evaluate_ood_detection(qry_is_unseen[qry_valid], ood_lr_emb[qry_valid])
                ood_rows.append({
                    "query_platform": plat,
                    "held_out_celltype": held_ct,
                    "n_unseen_query": int(is_unseen.sum()),
                    "method": f"logreg_{key}",
                    "label": OOD_LABELS[f"logreg_{key}"],
                    **od_lr_emb,
                })

            _, ood_lr = logreg_predict_and_ood(Xk[is_ref], ctk[is_ref], Xk[is_qry], seed=42)
            ood_rows.append({
                "query_platform": plat,
                "held_out_celltype": held_ct,
                "n_unseen_query": int(is_unseen.sum()),
                "method": "logreg_hvg",
                "label": OOD_LABELS["logreg_hvg"],
                **evaluate_ood_detection(qry_is_unseen[qry_valid], ood_lr[qry_valid]),
            })
            _, ood_cc = cosine_centroid_predict_and_ood(Xk[is_ref], ctk[is_ref], Xk[is_qry])
            ood_rows.append({
                "query_platform": plat,
                "held_out_celltype": held_ct,
                "n_unseen_query": int(is_unseen.sum()),
                "method": "cosine_centroid",
                "label": OOD_LABELS["cosine_centroid"],
                **evaluate_ood_detection(qry_is_unseen[qry_valid], ood_cc[qry_valid]),
            })
            print(f"Ablation done: {plat} / held-out {held_ct} (n_unseen={int(is_unseen.sum())})", flush=True)

    emb_df = pd.DataFrame(emb_rows)
    emb_df.to_csv(RESULTS / "unseen_overcorrection_per_ablation.csv", index=False, float_format="%.6f")

    emb_summary = (
        emb_df.groupby(["method", "label"], sort=False)
        .agg(
            mean_ref_intrusion=("ref_intrusion_rate", "mean"),
            max_ref_intrusion=("ref_intrusion_rate", "max"),
            mean_seen_ref_neighbor=("seen_ref_neighbor_rate", "mean"),
            mean_intrusion_to_seen_ratio=("intrusion_to_seen_ratio", "mean"),
            mean_intrusion_minus_seen=("intrusion_minus_seen", "mean"),
            mean_unseen_cohesion=("unseen_cohesion", "mean"),
            min_unseen_cohesion=("unseen_cohesion", "min"),
        )
        .reset_index()
    )
    emb_summary.to_csv(RESULTS / "unseen_overcorrection_summary.csv", index=False, float_format="%.6f")

    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(RESULTS / "unseen_ood_per_ablation.csv", index=False, float_format="%.6f")

    ood_summary = (
        ood_df.groupby(["method", "label"], sort=False)
        .agg(
            mean_ood_auroc=("ood_auroc", "mean"),
            min_ood_auroc=("ood_auroc", "min"),
            max_ood_auroc=("ood_auroc", "max"),
            mean_fpr_at_80_tpr=("fpr_at_80_tpr", "mean"),
        )
        .reset_index()
    )
    ood_summary.to_csv(RESULTS / "unseen_ood_summary.csv", index=False, float_format="%.6f")

    with open(RESULTS / "unseen_ablation.json", "w") as fh:
        json.dump(
            {
                "query_platforms": QUERY_PLATFORMS,
                "held_out_celltypes": HELD_OUT_TYPES,
                "n_ablations": len(QUERY_PLATFORMS) * len(HELD_OUT_TYPES),
                "note": "The 8 ablation scenarios share the same underlying pancreas atlas and are not independent replicates.",
                "overcorrection_summary": emb_summary.to_dict(orient="records"),
                "ood_summary": ood_summary.to_dict(orient="records"),
            },
            fh,
            indent=2,
        )
        fh.write("\n")

    print("\n=== OVERCORRECTION ===")
    print(emb_summary.to_string(index=False))
    print("\n=== OOD DETECTION ===")
    print(ood_summary.to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Leave-one-technology-out (LOTO) cross-platform cell-type label transfer benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integration_bench.data import load_pancreas  # noqa: E402
from integration_bench.methods import (  # noqa: E402
    cosine_centroid_predict_and_ood,
    knn_predict_and_ood,
    logreg_predict_and_ood,
    run_all_embeddings,
)
from integration_bench.metrics import evaluate_classification  # noqa: E402

RESULTS = ROOT / "results"
EMB_KEYS = ["pca", "ols", "combat", "mnn", "harmony"]
CLASSIFIERS = [
    ("knn_pca", "kNN on PCA"),
    ("knn_ols", "kNN on OLS"),
    ("knn_combat", "kNN on ComBat"),
    ("knn_mnn", "kNN on MNN-style"),
    ("knn_harmony", "kNN on Harmony"),
    ("logreg_pca", "L2 LogReg on PCA"),
    ("logreg_ols", "L2 LogReg on OLS"),
    ("logreg_combat", "L2 LogReg on ComBat"),
    ("logreg_mnn", "L2 LogReg on MNN-style"),
    ("logreg_harmony", "L2 LogReg on Harmony"),
    ("logreg_hvg", "L2 LogReg (HVGs)"),
    ("cosine_centroid", "Cosine Centroid (HVGs)"),
]

PAIRED_CHECKS = [
    ("logreg_hvg", "knn_harmony"),
    ("logreg_hvg", "logreg_harmony"),
    ("logreg_harmony", "knn_harmony"),
    ("logreg_pca", "knn_pca"),
    ("knn_harmony", "knn_pca"),
    ("logreg_harmony", "logreg_pca"),
]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    adata, X_hvg, _ = load_pancreas(ROOT / "data" / "raw", n_top_genes=2000)
    batches = adata.obs["batch"].to_numpy(dtype=str)
    platforms = adata.obs["platform"].to_numpy(dtype=str)
    celltypes = adata.obs["celltype"].to_numpy(dtype=str)

    # Run all 5 transductive embeddings once (unsupervised: no cell-type labels used).
    embeddings = run_all_embeddings(X_hvg, batches, n_pcs=30, seed=42)

    fold_rows = []
    per_ct_rows = []

    for plat in sorted(np.unique(platforms)):
        is_qry = platforms == plat
        is_ref = ~is_qry
        y_ref = celltypes[is_ref]
        y_qry = celltypes[is_qry]
        seen_in_ref = np.isin(y_qry, np.unique(y_ref))
        n_unseen_excluded = int((~seen_in_ref).sum())

        preds_map = {}
        for emb_key in EMB_KEYS:
            Z = embeddings[emb_key]
            preds_knn, _ = knn_predict_and_ood(Z[is_ref], y_ref, Z[is_qry], k=15)
            preds_map[f"knn_{emb_key}"] = preds_knn
            preds_lr_emb, _ = logreg_predict_and_ood(Z[is_ref], y_ref, Z[is_qry], seed=42)
            preds_map[f"logreg_{emb_key}"] = preds_lr_emb

        preds_lr, _ = logreg_predict_and_ood(X_hvg[is_ref], y_ref, X_hvg[is_qry], seed=42)
        preds_map["logreg_hvg"] = preds_lr
        preds_cc, _ = cosine_centroid_predict_and_ood(X_hvg[is_ref], y_ref, X_hvg[is_qry])
        preds_map["cosine_centroid"] = preds_cc

        yt = y_qry[seen_in_ref]
        present_types = sorted(np.unique(yt))

        for clf_key, clf_label in CLASSIFIERS:
            yp = preds_map[clf_key][seen_in_ref]
            m = evaluate_classification(yt, yp)
            fold_rows.append({
                "held_out_platform": plat,
                "method": clf_key,
                "label": clf_label,
                "n_query_evaluated": int(len(yt)),
                "n_query_unseen_excluded": n_unseen_excluded,
                "n_celltypes_evaluated": int(len(present_types)),
                **m,
            })
            f1s = f1_score(yt, yp, labels=present_types, average=None, zero_division=0)
            for ct, f1_val in zip(present_types, f1s):
                per_ct_rows.append({
                    "held_out_platform": plat,
                    "method": clf_key,
                    "celltype": ct,
                    "n_cells": int(np.sum(yt == ct)),
                    "f1": float(f1_val),
                })
        print(f"LOTO done: {plat} (n={len(yt)}, excluded_unseen={n_unseen_excluded})", flush=True)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(RESULTS / "loto_per_platform.csv", index=False, float_format="%.6f")

    ct_df = pd.DataFrame(per_ct_rows)
    ct_df.to_csv(RESULTS / "loto_per_celltype.csv", index=False, float_format="%.6f")

    summary = (
        fold_df.groupby(["method", "label"], sort=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            sd_accuracy=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            sd_macro_f1=("macro_f1", "std"),
            mean_weighted_f1=("weighted_f1", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            min_macro_f1=("macro_f1", "min"),
            max_macro_f1=("macro_f1", "max"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "loto_summary.csv", index=False, float_format="%.6f")

    # Paired fold-level comparisons across the 6 held-out platforms
    piv = fold_df.pivot(index="held_out_platform", columns="method", values="macro_f1")
    label_map = dict(CLASSIFIERS)
    paired_rows = []
    for a, b in PAIRED_CHECKS:
        diff = piv[a] - piv[b]
        if np.allclose(diff, 0.0):
            pval = 1.0
        else:
            pval = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
        paired_rows.append({
            "method_a": a,
            "label_a": label_map[a],
            "method_b": b,
            "label_b": label_map[b],
            "mean_delta_macro_f1": float(diff.mean()),
            "sd_delta_macro_f1": float(diff.std(ddof=1)),
            "min_delta_macro_f1": float(diff.min()),
            "max_delta_macro_f1": float(diff.max()),
            "wins_a": int((diff > 0).sum()),
            "wins_b": int((diff < 0).sum()),
            "n_folds": int(len(diff)),
            "wilcoxon_p": pval,
        })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(RESULTS / "loto_paired_comparisons.csv", index=False, float_format="%.6f")

    ct_summary = (
        ct_df.groupby(["celltype", "method"])
        .agg(mean_f1=("f1", "mean"), total_cells=("n_cells", "sum"), n_platforms=("held_out_platform", "nunique"))
        .reset_index()
    )
    ct_summary.to_csv(RESULTS / "loto_celltype_summary.csv", index=False, float_format="%.6f")

    with open(RESULTS / "loto_summary.json", "w") as fh:
        json.dump(
            {
                "n_platforms": int(len(np.unique(platforms))),
                "platforms": sorted(np.unique(platforms).tolist()),
                "knn_k": 15,
                "summary": summary.to_dict(orient="records"),
                "paired_comparisons": paired_rows,
            },
            fh,
            indent=2,
        )
        fh.write("\n")

    print("\n=== LOTO SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== PAIRED COMPARISONS (6 folds) ===")
    print(paired_df[["label_a", "label_b", "mean_delta_macro_f1", "sd_delta_macro_f1", "wins_a", "wilcoxon_p"]].to_string(index=False))


if __name__ == "__main__":
    main()

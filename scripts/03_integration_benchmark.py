#!/usr/bin/env python3
"""Benchmark 5 batch integration embeddings on mixing, biological conservation, and UMAP layout."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import umap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from integration_bench.data import load_pancreas  # noqa: E402
from integration_bench.methods import run_all_embeddings  # noqa: E402
from integration_bench.metrics import evaluate_embedding  # noqa: E402

RESULTS = ROOT / "results"
METHOD_LABELS = {
    "pca": "Unintegrated PCA",
    "ols": "Linear OLS",
    "combat": "ComBat",
    "mnn": "MNN-style (cosine PCA)",
    "harmony": "Harmony (harmonypy)",
}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    adata, X_hvg, _ = load_pancreas(ROOT / "data" / "raw", n_top_genes=2000)
    batches = adata.obs["batch"].to_numpy(dtype=str)
    platforms = adata.obs["platform"].to_numpy(dtype=str)
    celltypes = adata.obs["celltype"].to_numpy(dtype=str)

    t0 = time.time()
    embeddings = run_all_embeddings(X_hvg, batches, n_pcs=30, seed=42)
    print(f"Computed 5 embeddings in {time.time() - t0:.1f}s", flush=True)

    rows = []
    for key, Z in embeddings.items():
        m = evaluate_embedding(Z, batches, celltypes, k=90)
        rows.append({"method": key, "label": METHOD_LABELS[key], **m})
        print(
            f"{METHOD_LABELS[key]:24s} | iLISI={m['ilisi_median']:.3f} | "
            f"cLISI(med/mean/p90)={m['clisi_median']:.3f}/{m['clisi_mean']:.3f}/{m['clisi_p90']:.3f} | "
            f"ASW_ct={m['celltype_asw']:.3f} | ARI={m['kmeans_ari']:.3f} | "
            f"Batch={m['batch_score']:.3f} | Bio={m['bio_score']:.3f} | Overall={m['overall_score']:.3f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "integration_metrics.csv", index=False, float_format="%.6f")
    with open(RESULTS / "integration_metrics.json", "w") as fh:
        json.dump(rows, fh, indent=2)
        fh.write("\n")

    # Compute 2D UMAPs for 4 representative embeddings for Fig. 1c
    umap_rows = []
    for key in ["pca", "combat", "mnn", "harmony"]:
        t1 = time.time()
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)
        coords = reducer.fit_transform(embeddings[key])
        umap_rows.append(
            pd.DataFrame({
                "method": key,
                "platform": platforms,
                "celltype": celltypes,
                "umap1": np.round(coords[:, 0], 4),
                "umap2": np.round(coords[:, 1], 4),
            })
        )
        print(f"UMAP {key} done in {time.time() - t1:.1f}s", flush=True)
    pd.concat(umap_rows, ignore_index=True).to_csv(
        RESULTS / "umap_embeddings.csv.gz", index=False, compression="gzip"
    )


if __name__ == "__main__":
    main()

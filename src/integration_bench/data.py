"""Loading and verifying the human pancreas multi-technology benchmark dataset."""
from __future__ import annotations

import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

FIGSHARE_URL = "https://ndownloader.figshare.com/files/24539828"
FIGSHARE_DOI = "10.6084/m9.figshare.12420968.v8"
FILENAME = "human_pancreas_norm_complexBatch.h5ad"
EXPECTED_MD5 = "5aa155652b998c90395a0c9bd731b4b3"
EXPECTED_SHA256 = "97e6dfd65553e4d10aa3ef5d904362970a75c677c31d70fabc9234191a09db8c"

# Mapping from the 9 deposited batches to the 6 sequencing platforms.
TECH_TO_PLATFORM = {
    "inDrop1": "inDrop",
    "inDrop2": "inDrop",
    "inDrop3": "inDrop",
    "inDrop4": "inDrop",
    "celseq": "CEL-Seq",
    "celseq2": "CEL-Seq2",
    "fluidigmc1": "Fluidigm C1",
    "smarter": "SMARTer",
    "smartseq2": "Smart-Seq2",
}


def file_hash(path: str | Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pancreas(raw_dir: str | Path, n_top_genes: int = 2000):
    """Load the scIB human pancreas AnnData and select batch-aware HVGs.

    Returns
    -------
    adata : AnnData (full 16,382 x 19,093 object with platform column added)
    X_hvg : ndarray (n_cells, n_top_genes) float64 log-normalised expression
    hvg_names : ndarray of selected gene names
    """
    raw_dir = Path(raw_dir)
    path = raw_dir / FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run scripts/01_download_data.py first.")
    adata = ad.read_h5ad(path)
    adata.obs["batch"] = adata.obs["tech"].astype(str)
    adata.obs["platform"] = adata.obs["batch"].map(TECH_TO_PLATFORM)
    adata.obs["celltype"] = adata.obs["celltype"].astype(str)
    if adata.obs["platform"].isna().any():
        raise ValueError("Unmapped batch label in dataset")

    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, batch_key="batch", subset=False)
    hvg_mask = adata.var["highly_variable"].values
    X = adata.X[:, hvg_mask]
    if hasattr(X, "toarray"):
        X = X.toarray()
    X_hvg = np.asarray(X, dtype=np.float64)
    hvg_names = adata.var_names[hvg_mask].to_numpy()
    return adata, X_hvg, hvg_names

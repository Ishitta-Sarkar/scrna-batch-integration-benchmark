"""Batch integration methods and cross-platform cell-type classifiers."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def l2_normalise(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def scale_and_pca(X: np.ndarray, n_pcs: int = 30, clip: float = 10.0, seed: int = 42) -> np.ndarray:
    """Standardise genes to zero mean / unit variance, clip extremes, and compute PCA."""
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-8)
    Xs = np.clip((X - mean) / std, -clip, clip)
    n_comp = min(n_pcs, Xs.shape[0] - 1, Xs.shape[1])
    return PCA(n_components=n_comp, random_state=seed).fit_transform(Xs)


def integrate_pca(X: np.ndarray, batches: np.ndarray, n_pcs: int = 30, seed: int = 42) -> np.ndarray:
    """Unintegrated PCA baseline."""
    del batches
    return scale_and_pca(X, n_pcs=n_pcs, seed=seed)


def integrate_ols(X: np.ndarray, batches: np.ndarray, n_pcs: int = 30, seed: int = 42) -> np.ndarray:
    """Per-gene ordinary least squares batch mean removal followed by PCA."""
    batches = np.asarray(batches).astype(str)
    uniq = np.unique(batches)
    X_corr = X.copy()
    grand_mean = X.mean(axis=0)
    for b in uniq:
        m = batches == b
        X_corr[m] = X_corr[m] - X_corr[m].mean(axis=0) + grand_mean
    return scale_and_pca(X_corr, n_pcs=n_pcs, seed=seed)


def integrate_combat(X: np.ndarray, batches: np.ndarray, n_pcs: int = 30, seed: int = 42) -> np.ndarray:
    """Empirical Bayes gene-level batch correction via scanpy.pp.combat followed by PCA."""
    import anndata as ad
    import scanpy as sc

    obs = pd.DataFrame({"batch": pd.Categorical(np.asarray(batches).astype(str))})
    var = pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])])
    ad_tmp = ad.AnnData(X=np.asarray(X, dtype=np.float64).copy(), obs=obs, var=var)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sc.pp.combat(ad_tmp, key="batch")
    Xc = np.nan_to_num(np.asarray(ad_tmp.X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return scale_and_pca(Xc, n_pcs=n_pcs, seed=seed)


def integrate_mnn(
    Z_pca: np.ndarray,
    batches: np.ndarray,
    k: int = 20,
    sigma: float = 0.5,
    k_smooth: int = 30,
) -> np.ndarray:
    """Sequential cosine-normalised mutual nearest neighbours (MNN-style) in PCA space.

    Inspired by Haghverdi et al. (Nature Biotechnology, 2018); this is a standalone
    Python MNN-style implementation in 30-PC space rather than Bioconductor
    batchelor::fastMNN. Batches are merged sequentially in descending order of cell count.
    """
    batches = np.asarray(batches).astype(str)
    uniq_b, counts_b = np.unique(batches, return_counts=True)
    order = uniq_b[np.argsort(-counts_b, kind="mergesort")]
    Z_out = np.asarray(Z_pca, dtype=np.float64).copy()
    ref_idx = np.where(batches == order[0])[0]

    for b in order[1:]:
        qry_idx = np.where(batches == b)[0]
        R_cos = l2_normalise(Z_out[ref_idx])
        Q_cos = l2_normalise(Z_out[qry_idx])
        kr = min(k, len(ref_idx))
        kq = min(k, len(qry_idx))
        nn_r = NearestNeighbors(n_neighbors=kr, n_jobs=-1).fit(R_cos)
        nn_q = NearestNeighbors(n_neighbors=kq, n_jobs=-1).fit(Q_cos)
        _, idx_q2r = nn_r.kneighbors(Q_cos)
        _, idx_r2q = nn_q.kneighbors(R_cos)
        r2q_sets = [set(row) for row in idx_r2q]

        pairs_q, pairs_r = [], []
        for qi in range(len(qry_idx)):
            for ri in idx_q2r[qi]:
                if qi in r2q_sets[ri]:
                    pairs_q.append(qi)
                    pairs_r.append(ri)

        if pairs_q:
            pq = np.asarray(pairs_q, dtype=np.int64)
            pr = np.asarray(pairs_r, dtype=np.int64)
            uniq_pq, inv = np.unique(pq, return_inverse=True)
            diffs = Z_out[ref_idx[pr]] - Z_out[qry_idx[pq]]
            mnn_vecs = np.zeros((len(uniq_pq), Z_out.shape[1]), dtype=np.float64)
            np.add.at(mnn_vecs, inv, diffs)
            mnn_vecs /= np.bincount(inv)[:, None]

            ks = min(k_smooth, len(uniq_pq))
            nn_m = NearestNeighbors(n_neighbors=ks, n_jobs=-1).fit(Q_cos[uniq_pq])
            dists, idxs = nn_m.kneighbors(Q_cos)
            weights = np.exp(-(dists ** 2) / (2.0 * (sigma ** 2)))
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
            Z_out[qry_idx] = Z_out[qry_idx] + np.einsum("ij,ijd->id", weights, mnn_vecs[idxs])

        ref_idx = np.concatenate([ref_idx, qry_idx])
    return Z_out


def integrate_harmony(
    Z_pca: np.ndarray,
    batches: np.ndarray,
    max_iter: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Harmony integration via the maintained harmonypy package (Korsunsky et al., 2019).

    Checks output orientation explicitly so the returned array always has shape
    (n_cells, n_pcs) across harmonypy versions.
    """
    import harmonypy

    Z = np.asarray(Z_pca, dtype=np.float64)
    batches = np.asarray(batches).astype(str)
    if len(np.unique(batches)) <= 1:
        return Z.copy()

    meta = pd.DataFrame({"batch": batches})
    ho = harmonypy.run_harmony(
        Z,
        meta,
        "batch",
        max_iter_harmony=max_iter,
        random_state=seed,
        verbose=False,
    )
    Z_corr = np.asarray(ho.Z_corr, dtype=np.float64)
    if Z_corr.shape == (Z.shape[1], Z.shape[0]) and Z.shape[0] != Z.shape[1]:
        Z_corr = Z_corr.T
    if Z_corr.shape != Z.shape:
        raise ValueError(f"Unexpected harmonypy Z_corr shape {Z_corr.shape}; expected {Z.shape}")
    return Z_corr


def run_all_embeddings(X: np.ndarray, batches: np.ndarray, n_pcs: int = 30, seed: int = 42) -> dict[str, np.ndarray]:
    """Run all five embedding methods on the same HVG matrix."""
    Z_pca = integrate_pca(X, batches, n_pcs=n_pcs, seed=seed)
    return {
        "pca": Z_pca,
        "ols": integrate_ols(X, batches, n_pcs=n_pcs, seed=seed),
        "combat": integrate_combat(X, batches, n_pcs=n_pcs, seed=seed),
        "mnn": integrate_mnn(Z_pca, batches),
        "harmony": integrate_harmony(Z_pca, batches, seed=seed),
    }


def knn_predict_and_ood(Z_ref: np.ndarray, y_ref: np.ndarray, Z_qry: np.ndarray, k: int = 15):
    """Predict query labels by kNN vote in embedding space and return mean kNN distance as OOD score."""
    k_eff = min(k, len(Z_ref))
    nn = NearestNeighbors(n_neighbors=k_eff, n_jobs=-1).fit(Z_ref)
    dists, idxs = nn.kneighbors(Z_qry)
    y_ref = np.asarray(y_ref).astype(str)
    nbr_labels = y_ref[idxs]
    preds = []
    for row in nbr_labels:
        vals, cnts = np.unique(row, return_counts=True)
        preds.append(vals[np.argmax(cnts)])
    ood_score = dists.mean(axis=1)
    return np.asarray(preds, dtype=str), ood_score


def logreg_predict_and_ood(X_ref: np.ndarray, y_ref: np.ndarray, X_qry: np.ndarray, seed: int = 42):
    """L2-regularised multinomial logistic regression on standardised features (HVGs or PCs)."""
    mean = X_ref.mean(axis=0)
    std = np.maximum(X_ref.std(axis=0), 1e-8)
    Xr = np.clip((X_ref - mean) / std, -10.0, 10.0)
    Xq = np.clip((X_qry - mean) / std, -10.0, 10.0)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(Xr, np.asarray(y_ref).astype(str))
    probs = clf.predict_proba(Xq)
    preds = clf.classes_[np.argmax(probs, axis=1)]
    ood_score = 1.0 - probs.max(axis=1)
    return preds.astype(str), ood_score


def cosine_centroid_predict_and_ood(X_ref: np.ndarray, y_ref: np.ndarray, X_qry: np.ndarray):
    """Nearest cosine centroid classifier on log-normalised HVGs (SingleR-style baseline)."""
    y_ref = np.asarray(y_ref).astype(str)
    classes = np.unique(y_ref)
    centroids = np.vstack([X_ref[y_ref == c].mean(axis=0) for c in classes])
    C_norm = l2_normalise(centroids)
    Q_norm = l2_normalise(X_qry)
    sims = Q_norm @ C_norm.T
    best = np.argmax(sims, axis=1)
    preds = classes[best]
    ood_score = 1.0 - sims[np.arange(len(Q_norm)), best]
    return preds.astype(str), ood_score

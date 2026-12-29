"""scIB-inspired batch mixing, biological conservation, clustering, and over-correction metrics.

Notes on reference differences relative to scIB (Luecken et al., Nature Methods 2022):
- lisi_scores uses an unweighted k-NN inverse Simpson's index (k = 90) rather than
  Gaussian-kernel perplexity-based LISI.
- clustering_agreement uses fixed-k k-means (k = n_celltypes, mean over 3 seeds)
  rather than resolution-optimised Leiden/Louvain graph clustering.
- celltype_asw_summary evaluates (ASW + 1) / 2 on a stratified subsample of up to
  8,000 cells (retaining all rare cell types with < 100 cells).
- batch_asw_within_celltype computes 1 - |silhouette(batch)| within each cell type.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_samples,
)
from sklearn.neighbors import NearestNeighbors


def lisi_scores(Z: np.ndarray, labels: np.ndarray, k: int = 90) -> np.ndarray:
    """Unweighted k-NN inverse Simpson's index (LISI approximation) in each cell's k-NN."""
    k_eff = min(k, len(Z) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(Z)
    _, idxs = nn.kneighbors(Z)
    nbrs = idxs[:, 1:]
    uniq, inv = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    lab_nbrs = inv[nbrs]
    counts = np.zeros((len(Z), len(uniq)), dtype=np.float64)
    for c in range(len(uniq)):
        counts[:, c] = (lab_nbrs == c).sum(axis=1)
    probs = counts / float(k_eff)
    simpson = (probs ** 2).sum(axis=1)
    return 1.0 / np.maximum(simpson, 1e-12)


def knn_batch_entropy(Z: np.ndarray, batches: np.ndarray, k: int = 90) -> float:
    """Mean Shannon entropy of batch labels in k-NN neighbourhoods, normalised to [0, 1]."""
    k_eff = min(k, len(Z) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(Z)
    _, idxs = nn.kneighbors(Z)
    nbrs = idxs[:, 1:]
    uniq, inv = np.unique(np.asarray(batches).astype(str), return_inverse=True)
    B = len(uniq)
    if B <= 1:
        return 1.0
    lab_nbrs = inv[nbrs]
    counts = np.zeros((len(Z), B), dtype=np.float64)
    for c in range(B):
        counts[:, c] = (lab_nbrs == c).sum(axis=1)
    probs = counts / float(k_eff)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1)
    return float(np.mean(ent) / np.log(B))


def batch_asw_within_celltype(Z: np.ndarray, batches: np.ndarray, celltypes: np.ndarray) -> float:
    """scIB-style batch ASW: mean of 1 - |silhouette(batch)| computed within each cell type."""
    batches = np.asarray(batches).astype(str)
    celltypes = np.asarray(celltypes).astype(str)
    scores = []
    for ct in np.unique(celltypes):
        m = celltypes == ct
        b_sub = batches[m]
        if len(np.unique(b_sub)) < 2 or m.sum() < 10:
            continue
        vals, cnts = np.unique(b_sub, return_counts=True)
        keep_b = vals[cnts >= 2]
        if len(keep_b) < 2:
            continue
        mk = m & np.isin(batches, keep_b)
        s = silhouette_samples(Z[mk], batches[mk])
        scores.append(float(np.mean(1.0 - np.abs(s))))
    return float(np.mean(scores)) if scores else np.nan


def celltype_asw_summary(
    Z: np.ndarray,
    celltypes: np.ndarray,
    rare_threshold: int = 100,
    max_cells: int = 8000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return (overall scaled ASW, rare-cell-type scaled ASW), both in [0, 1]."""
    celltypes = np.asarray(celltypes).astype(str)
    vals, cnts = np.unique(celltypes, return_counts=True)
    rare_types = set(vals[cnts < rare_threshold])

    if len(Z) > max_cells:
        rng = np.random.default_rng(seed)
        idx = []
        rare_mask = np.isin(celltypes, list(rare_types))
        rare_idx = np.where(rare_mask)[0]
        idx.extend(rare_idx.tolist())
        rem = max_cells - len(rare_idx)
        abund_idx = np.where(~rare_mask)[0]
        if rem > 0 and len(abund_idx) > 0:
            pick = rng.choice(abund_idx, size=min(rem, len(abund_idx)), replace=False)
            idx.extend(pick.tolist())
        idx = np.sort(np.asarray(idx, dtype=np.int64))
        Zs, cts = Z[idx], celltypes[idx]
    else:
        Zs, cts = Z, celltypes

    s = silhouette_samples(Zs, cts)
    scaled = (s + 1.0) / 2.0
    overall = float(np.mean(scaled))
    rare_mask = np.isin(cts, list(rare_types))
    rare = float(np.mean(scaled[rare_mask])) if rare_mask.any() else np.nan
    return overall, rare


def clustering_agreement(Z: np.ndarray, celltypes: np.ndarray, seeds: tuple[int, ...] = (0, 1, 2)) -> tuple[float, float]:
    """Mean (NMI, ARI) of fixed-k k-means clustering (k = number of cell types) across seeds."""
    celltypes = np.asarray(celltypes).astype(str)
    k = len(np.unique(celltypes))
    nmis, aris = [], []
    for sd in seeds:
        pred = KMeans(n_clusters=k, n_init=5, random_state=sd).fit_predict(Z)
        nmis.append(normalized_mutual_info_score(celltypes, pred))
        aris.append(adjusted_rand_score(celltypes, pred))
    return float(np.mean(nmis)), float(np.mean(aris))


def evaluate_embedding(Z: np.ndarray, batches: np.ndarray, celltypes: np.ndarray, k: int = 90) -> dict[str, float]:
    """Compute scIB-inspired batch mixing and biological conservation metrics.

    Note: median cLISI saturates at 1.000 across all methods on well-separated
    pancreatic lineages and is therefore reported alongside mean and 90th-percentile
    cLISI, while excluded from bio_score so that a constant 1.000 term does not
    compress biological conservation differences.
    """
    batches = np.asarray(batches).astype(str)
    celltypes = np.asarray(celltypes).astype(str)
    n_batches = len(np.unique(batches))
    n_types = len(np.unique(celltypes))

    ilisi_vals = lisi_scores(Z, batches, k=k)
    clisi_vals = lisi_scores(Z, celltypes, k=k)
    ilisi_raw = float(np.median(ilisi_vals))
    clisi_med = float(np.median(clisi_vals))
    clisi_mean = float(np.mean(clisi_vals))
    clisi_p90 = float(np.quantile(clisi_vals, 0.90))
    ilisi_norm = (ilisi_raw - 1.0) / max(n_batches - 1, 1)
    clisi_norm_mean = (n_types - clisi_mean) / max(n_types - 1, 1)

    batch_ent = knn_batch_entropy(Z, batches, k=k)
    asw_batch = batch_asw_within_celltype(Z, batches, celltypes)
    asw_ct, asw_rare = celltype_asw_summary(Z, celltypes)
    nmi, ari = clustering_agreement(Z, celltypes)

    batch_score = float(np.mean([ilisi_norm, batch_ent, asw_batch]))
    bio_components = [asw_ct, nmi, ari]
    if not np.isnan(asw_rare):
        bio_components.append(asw_rare)
    bio_score = float(np.mean(bio_components))
    overall = 0.4 * batch_score + 0.6 * bio_score
    return {
        "ilisi_median": ilisi_raw,
        "ilisi_norm": float(ilisi_norm),
        "batch_entropy": float(batch_ent),
        "batch_asw": float(asw_batch),
        "clisi_median": clisi_med,
        "clisi_mean": clisi_mean,
        "clisi_p90": clisi_p90,
        "clisi_norm_mean": float(clisi_norm_mean),
        "celltype_asw": float(asw_ct),
        "rare_celltype_asw": float(asw_rare),
        "kmeans_nmi": float(nmi),
        "kmeans_ari": float(ari),
        "batch_score": float(batch_score),
        "bio_score": float(bio_score),
        "overall_score": float(overall),
    }


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    labels = np.unique(y_true)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def evaluate_unseen_ablation(
    Z: np.ndarray,
    is_query: np.ndarray,
    is_unseen: np.ndarray,
    is_seen_query: np.ndarray | None = None,
    k: int = 15,
) -> dict[str, float]:
    """Measure over-correction of unseen query cells alongside a matched seen-type control.

    - ref_intrusion_rate: fraction of an unseen query cell's k nearest neighbours
      (excluding itself) that belong to reference cells (all of which carry wrong labels).
    - seen_ref_neighbor_rate: matched control — the same reference-neighbour fraction
      computed for seen query cells (query cell types present in the reference) in the
      same integrated embedding.
    - intrusion_to_seen_ratio: ref_intrusion_rate / seen_ref_neighbor_rate.
    - intrusion_minus_seen: ref_intrusion_rate - seen_ref_neighbor_rate.
    - unseen_cohesion: fraction of an unseen query cell's k nearest neighbours that
      also belong to the unseen query population.
    """
    is_query = np.asarray(is_query, dtype=bool)
    is_unseen = np.asarray(is_unseen, dtype=bool)
    if is_seen_query is None:
        is_seen_query = is_query & (~is_unseen)
    else:
        is_seen_query = np.asarray(is_seen_query, dtype=bool)

    unseen_idx = np.where(is_unseen)[0]
    seen_idx = np.where(is_seen_query)[0]
    k_eff = min(k, len(Z) - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(Z)

    _, idxs_u = nn.kneighbors(Z[unseen_idx])
    nbrs_u = idxs_u[:, 1:]
    ref_intrusion = float(np.mean(~is_query[nbrs_u]))
    cohesion = float(np.mean(is_unseen[nbrs_u]))

    if len(seen_idx) > 0:
        _, idxs_s = nn.kneighbors(Z[seen_idx])
        nbrs_s = idxs_s[:, 1:]
        seen_ref_rate = float(np.mean(~is_query[nbrs_s]))
    else:
        seen_ref_rate = float("nan")

    ratio = float(ref_intrusion / seen_ref_rate) if (not np.isnan(seen_ref_rate) and seen_ref_rate > 0) else float("nan")
    diff = float(ref_intrusion - seen_ref_rate) if not np.isnan(seen_ref_rate) else float("nan")
    return {
        "ref_intrusion_rate": ref_intrusion,
        "seen_ref_neighbor_rate": seen_ref_rate,
        "intrusion_to_seen_ratio": ratio,
        "intrusion_minus_seen": diff,
        "unseen_cohesion": cohesion,
    }


def evaluate_ood_detection(is_unseen_query: np.ndarray, ood_score: np.ndarray) -> dict[str, float]:
    """AUROC and FPR at 80% TPR for detecting unseen cell types among query cells."""
    y = np.asarray(is_unseen_query, dtype=int)
    s = np.asarray(ood_score, dtype=np.float64)
    auroc = float(roc_auc_score(y, s))
    pos_scores = s[y == 1]
    neg_scores = s[y == 0]
    thresh = float(np.quantile(pos_scores, 0.20))
    fpr80 = float(np.mean(neg_scores >= thresh))
    return {"ood_auroc": auroc, "fpr_at_80_tpr": fpr80}

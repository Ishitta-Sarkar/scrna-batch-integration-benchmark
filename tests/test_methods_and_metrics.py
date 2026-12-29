import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from integration_bench.methods import (  # noqa: E402
    cosine_centroid_predict_and_ood,
    integrate_harmony,
    integrate_mnn,
    integrate_ols,
    integrate_pca,
    knn_predict_and_ood,
    logreg_predict_and_ood,
)
from integration_bench.metrics import (  # noqa: E402
    batch_asw_within_celltype,
    evaluate_classification,
    evaluate_embedding,
    evaluate_ood_detection,
    evaluate_unseen_ablation,
    knn_batch_entropy,
    lisi_scores,
)


def _synthetic_batches(seed=0):
    rng = np.random.default_rng(seed)
    n_per = 60
    d = 25
    mu_ct = np.zeros((2, d))
    mu_ct[0, :5] = 4.0
    mu_ct[1, 5:10] = 4.0
    batch_shift = np.zeros(d)
    batch_shift[10:15] = 2.2

    X_list, b_list, ct_list = [], [], []
    for b_name, shift in [("b1", np.zeros(d)), ("b2", batch_shift)]:
        for c_idx, c_name in enumerate(["ctA", "ctB"]):
            X_list.append(rng.normal(loc=mu_ct[c_idx] + shift, scale=0.6, size=(n_per, d)))
            b_list.extend([b_name] * n_per)
            ct_list.extend([c_name] * n_per)
    return np.vstack(X_list), np.array(b_list), np.array(ct_list)


def test_integration_improves_batch_mixing_on_synthetic_shift():
    X, batches, celltypes = _synthetic_batches()
    Z_pca = integrate_pca(X, batches, n_pcs=10, seed=0)
    Z_ols = integrate_ols(X, batches, n_pcs=10, seed=0)
    Z_mnn = integrate_mnn(Z_pca, batches, k=15, sigma=0.5)
    Z_har = integrate_harmony(Z_pca, batches, max_iter=8, seed=0)

    assert Z_har.shape == Z_pca.shape
    ilisi_pca = float(np.median(lisi_scores(Z_pca, batches, k=30)))
    ent_pca = knn_batch_entropy(Z_pca, batches, k=30)
    for Z in (Z_ols, Z_mnn, Z_har):
        assert float(np.median(lisi_scores(Z, batches, k=30))) > ilisi_pca
        assert float(np.median(lisi_scores(Z, celltypes, k=30))) < 1.15
        assert batch_asw_within_celltype(Z, batches, celltypes) > 0.7
        assert knn_batch_entropy(Z, batches, k=30) > ent_pca

    ev = evaluate_embedding(Z_har, batches, celltypes, k=30)
    for key in ("clisi_median", "clisi_mean", "clisi_p90", "batch_score", "bio_score", "overall_score"):
        assert key in ev and np.isfinite(ev[key])


def test_classifiers_and_ood_scores_behave_sensibly():
    X, batches, celltypes = _synthetic_batches(seed=1)
    is_ref = batches == "b1"
    is_qry = ~is_ref
    Z_ols = integrate_ols(X, batches, n_pcs=10, seed=0)

    for pred, ood in [
        knn_predict_and_ood(Z_ols[is_ref], celltypes[is_ref], Z_ols[is_qry], k=10),
        logreg_predict_and_ood(Z_ols[is_ref], celltypes[is_ref], Z_ols[is_qry], seed=0),
        logreg_predict_and_ood(X[is_ref], celltypes[is_ref], X[is_qry], seed=0),
        cosine_centroid_predict_and_ood(X[is_ref], celltypes[is_ref], X[is_qry]),
    ]:
        m = evaluate_classification(celltypes[is_qry], pred)
        assert m["accuracy"] > 0.95
        assert m["macro_f1"] > 0.95
        assert len(ood) == int(is_qry.sum())


def test_unseen_ablation_matched_control_and_ood_auroc():
    rng = np.random.default_rng(2)
    Z_ref = rng.normal(loc=0.0, scale=0.5, size=(100, 5))
    Z_qry_seen = rng.normal(loc=0.0, scale=0.5, size=(50, 5))
    Z_qry_unseen = rng.normal(loc=8.0, scale=0.5, size=(40, 5))
    Z = np.vstack([Z_ref, Z_qry_seen, Z_qry_unseen])
    is_qry = np.array([False] * 100 + [True] * 90)
    is_unseen = np.array([False] * 150 + [True] * 40)
    is_seen_qry = is_qry & (~is_unseen)

    ov = evaluate_unseen_ablation(Z, is_query=is_qry, is_unseen=is_unseen, is_seen_query=is_seen_qry, k=15)
    assert ov["ref_intrusion_rate"] == 0.0
    assert ov["unseen_cohesion"] == 1.0
    assert ov["seen_ref_neighbor_rate"] > 0.4
    assert ov["intrusion_to_seen_ratio"] == 0.0
    assert ov["intrusion_minus_seen"] < -0.4

    _, ood_scores = knn_predict_and_ood(Z_ref, np.array(["A"] * 100), Z[is_qry], k=15)
    od = evaluate_ood_detection(is_unseen[is_qry], ood_scores)
    assert od["ood_auroc"] > 0.99
    assert od["fpr_at_80_tpr"] < 0.05

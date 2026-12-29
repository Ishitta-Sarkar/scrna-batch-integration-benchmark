"""Publication figures generated from the recorded result tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

EMB_ORDER = ["pca", "ols", "combat", "mnn", "harmony"]
EMB_LABELS = {
    "pca": "Unintegrated PCA",
    "ols": "Linear OLS",
    "combat": "ComBat",
    "mnn": "MNN-style (PCA)",
    "harmony": "Harmony (harmonypy)",
}
EMB_COLORS = {
    "pca": "#666666",
    "ols": "#CC79A7",
    "combat": "#E69F00",
    "mnn": "#56B4E9",
    "harmony": "#0072B2",
}

CLF_ORDER = [
    "knn_pca",
    "knn_ols",
    "knn_combat",
    "knn_mnn",
    "knn_harmony",
    "logreg_pca",
    "logreg_ols",
    "logreg_combat",
    "logreg_mnn",
    "logreg_harmony",
    "logreg_hvg",
    "cosine_centroid",
]
CLF_LABELS = {
    "knn_pca": "kNN (PCA)",
    "knn_ols": "kNN (OLS)",
    "knn_combat": "kNN (ComBat)",
    "knn_mnn": "kNN (MNN-style)",
    "knn_harmony": "kNN (Harmony)",
    "logreg_pca": "LogReg (PCA)",
    "logreg_ols": "LogReg (OLS)",
    "logreg_combat": "LogReg (ComBat)",
    "logreg_mnn": "LogReg (MNN-style)",
    "logreg_harmony": "LogReg (Harmony)",
    "logreg_hvg": "LogReg (HVGs)",
    "cosine_centroid": "Cosine Centroid (HVGs)",
}
CLF_COLORS = {
    "knn_pca": "#888888",
    "knn_ols": "#CC79A7",
    "knn_combat": "#E69F00",
    "knn_mnn": "#56B4E9",
    "knn_harmony": "#0072B2",
    "logreg_pca": "#4D4D4D",
    "logreg_ols": "#9E4F7D",
    "logreg_combat": "#B37700",
    "logreg_mnn": "#2B8CBE",
    "logreg_harmony": "#004C7A",
    "logreg_hvg": "#009E73",
    "cosine_centroid": "#D55E00",
}

PLAT_COLORS = {
    "inDrop": "#0072B2",
    "CEL-Seq": "#E69F00",
    "CEL-Seq2": "#009E73",
    "Fluidigm C1": "#CC79A7",
    "SMARTer": "#D55E00",
    "Smart-Seq2": "#56B4E9",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
    "svg.fonttype": "none",
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def panel_label(ax, label: str, x: float = -0.14, y: float = 1.09) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="top")


def fig1_integration_tradeoff() -> None:
    df = pd.read_csv(RESULTS / "integration_metrics.csv").set_index("method").loc[EMB_ORDER].reset_index()
    um = pd.read_csv(RESULTS / "umap_embeddings.csv.gz")

    fig = plt.figure(figsize=(11.8, 7.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.46, wspace=0.36)

    # Panel a: Batch mixing vs biological conservation scatter
    ax = fig.add_subplot(gs[0, :2])
    offsets = {
        "pca": (0.010, 0.004),
        "ols": (0.010, 0.006),
        "combat": (0.010, -0.014),
        "mnn": (0.010, -0.014),
        "harmony": (-0.115, -0.016),
    }
    for row in df.itertuples():
        ax.scatter(
            row.batch_score,
            row.bio_score,
            s=95,
            color=EMB_COLORS[row.method],
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
        )
        dx, dy = offsets[row.method]
        ax.text(row.batch_score + dx, row.bio_score + dy, EMB_LABELS[row.method], fontsize=7.9)
    ax.set_xlabel("Batch mixing score (mean of norm. iLISI, batch entropy, batch ASW)")
    ax.set_ylabel("Biological conservation score\n(mean of ASW, rare ASW, NMI, ARI)")
    ax.set_xlim(0.32, 0.72)
    ax.set_ylim(0.61, 0.78)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
    ax.set_title("Batch mixing versus biological conservation")
    panel_label(ax, "a", x=-0.15, y=1.10)

    # Panel b: Composite scores bar chart
    ax = fig.add_subplot(gs[0, 2:])
    x = np.arange(len(EMB_ORDER))
    w = 0.26
    ax.bar(x - w, df["batch_score"], width=w, color="#56B4E9", label="Batch score")
    ax.bar(x, df["bio_score"], width=w, color="#009E73", label="Bio score")
    ax.bar(x + w, df["overall_score"], width=w, color="#0072B2", label="Overall (0.4/0.6)")
    for i, val in enumerate(df["overall_score"]):
        ax.text(i + w, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([EMB_LABELS[m].replace(" ", "\n", 1) for m in EMB_ORDER], fontsize=7.5)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Score (0 to 1)")
    ax.legend(ncol=3, fontsize=7.5, loc="upper left")
    ax.set_title("scIB-inspired composite scores across 9 batches")
    panel_label(ax, "b", x=-0.12)

    # Bottom row: UMAPs coloured by sequencing platform
    umap_methods = ["pca", "combat", "mnn", "harmony"]
    plats = list(PLAT_COLORS.keys())
    for idx, m in enumerate(umap_methods):
        ax = fig.add_subplot(gs[1, idx])
        sub = um[um["method"] == m]
        for pl in plats:
            ps = sub[sub["platform"] == pl]
            ax.scatter(
                ps["umap1"],
                ps["umap2"],
                s=2.2,
                color=PLAT_COLORS[pl],
                alpha=0.55,
                linewidth=0,
                label=pl if idx == 0 else None,
                rasterized=True,
            )
        ilisi = df.loc[df["method"] == m, "ilisi_median"].iloc[0]
        ax.set_title(f"{EMB_LABELS[m]}\n(median iLISI = {ilisi:.2f})", fontsize=8.6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1", fontsize=7.8)
        if idx == 0:
            ax.set_ylabel("UMAP 2", fontsize=7.8)
            panel_label(ax, "c", x=-0.18)

    handles, labels = fig.axes[2].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        markerscale=4.0,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Cross-platform batch integration of human pancreas scRNA-seq (16,382 cells, 9 batches, 6 platforms)",
        fontsize=10.8,
        y=0.99,
    )
    save(fig, "fig1_integration_tradeoff")


def fig2_loto_label_transfer() -> None:
    fold = pd.read_csv(RESULTS / "loto_per_platform.csv")
    summ = pd.read_csv(RESULTS / "loto_summary.csv").set_index("method").loc[CLF_ORDER].reset_index()
    ct_sum = pd.read_csv(RESULTS / "loto_celltype_summary.csv")

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.34)

    # Panel a: LOTO macro-F1 across 6 held-out platforms (12 classifiers)
    ax = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(CLF_ORDER))
    ax.barh(
        y_pos,
        summ["mean_macro_f1"],
        color=[CLF_COLORS[m] for m in CLF_ORDER],
        alpha=0.82,
        height=0.66,
        edgecolor="black",
        linewidth=0.4,
    )
    rng = np.random.default_rng(7)
    for i, m in enumerate(CLF_ORDER):
        vals = fold.loc[fold["method"] == m, "macro_f1"].values
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jit, s=16, color="white", edgecolor="black", linewidth=0.55, zorder=4)
        mean_v = summ.loc[i, "mean_macro_f1"]
        sd_v = summ.loc[i, "sd_macro_f1"]
        ax.text(1.008, i, f"{mean_v:.3f} ± {sd_v:.3f}", va="center", ha="left", fontsize=7.2)
    ax.axhline(4.5, color="#999999", linestyle=":", linewidth=0.8)
    ax.axhline(9.5, color="#999999", linestyle=":", linewidth=0.8)
    ax.text(1.008, -0.68, "Mean ± SD", va="bottom", ha="left", fontsize=7.3, color="#333333")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([CLF_LABELS[m] for m in CLF_ORDER], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 1.145)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Macro-F1 across 6 held-out sequencing platforms\n(bars: 6-platform mean; dots: individual platforms)")
    ax.set_title("Leave-one-technology-out label transfer (kNN vs LogReg)")
    panel_label(ax, "a", x=-0.30)

    # Panel b: Per-cell-type F1 heatmap across all 12 classifiers
    ax = fig.add_subplot(gs[0, 1])
    piv = ct_sum.pivot(index="celltype", columns="method", values="mean_f1")
    ct_order = ct_sum.groupby("celltype")["total_cells"].first().sort_values(ascending=False).index.tolist()
    mat = piv.loc[ct_order, CLF_ORDER].to_numpy()
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.2, vmax=1.0)
    ax.set_xticks(np.arange(len(CLF_ORDER)))
    ax.set_xticklabels([CLF_LABELS[m] for m in CLF_ORDER], rotation=40, ha="right", rotation_mode="anchor", fontsize=7.0)
    totals = ct_sum.groupby("celltype")["total_cells"].first()
    ax.set_yticks(np.arange(len(ct_order)))
    ax.set_yticklabels([f"{ct} (n={int(totals[ct])})" for ct in ct_order], fontsize=7.4)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.9,
                    color="white" if v > 0.72 else "black")
    n_abund = sum(1 for ct in ct_order if totals[ct] >= 100)
    ax.axhline(n_abund - 0.5, color="#D55E00", linestyle="--", linewidth=1.1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Mean F1 across platforms", fontsize=8)
    ax.set_title("Per-cell-type transfer F1 (dashed line: rare <100 cells below)", fontsize=9)
    panel_label(ax, "b", x=-0.22)

    fig.suptitle(
        "Cross-platform label transfer across 6 held-out platforms: top methods differ little relative to fold variance",
        fontsize=10.6,
        y=1.01,
    )
    save(fig, "fig2_loto_label_transfer")


def fig3_unseen_overcorrection() -> None:
    ov_per = pd.read_csv(RESULTS / "unseen_overcorrection_per_ablation.csv")
    ov_sum = pd.read_csv(RESULTS / "unseen_overcorrection_summary.csv").set_index("method").loc[EMB_ORDER].reset_index()
    ood_per = pd.read_csv(RESULTS / "unseen_ood_per_ablation.csv")
    ood_sum = pd.read_csv(RESULTS / "unseen_ood_summary.csv").set_index("method").loc[CLF_ORDER].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), gridspec_kw={"wspace": 0.38})
    rng = np.random.default_rng(11)

    # Panel a: Unseen ref-intrusion vs matched seen-type ref-neighbour control
    ax = axes[0]
    x = np.arange(len(EMB_ORDER))
    w = 0.36
    ax.bar(
        x - w / 2,
        ov_sum["mean_ref_intrusion"],
        width=w,
        color=[EMB_COLORS[m] for m in EMB_ORDER],
        alpha=0.90,
        edgecolor="black",
        linewidth=0.45,
        label="Unseen cell type (intrusion)",
    )
    ax.bar(
        x + w / 2,
        ov_sum["mean_seen_ref_neighbor"],
        width=w,
        color=[EMB_COLORS[m] for m in EMB_ORDER],
        alpha=0.30,
        edgecolor="black",
        linewidth=0.45,
        hatch="///",
        label="Seen cell types (matched control)",
    )
    for i, m in enumerate(EMB_ORDER):
        vals_u = ov_per.loc[ov_per["method"] == m, "ref_intrusion_rate"].values
        jit = rng.uniform(-0.08, 0.08, size=len(vals_u))
        ax.scatter(np.full(len(vals_u), i - w / 2) + jit, vals_u, s=16, color="white", edgecolor="black", linewidth=0.55, zorder=4)
        ratio = ov_sum.loc[i, "mean_intrusion_to_seen_ratio"]
        top_y = max(ov_sum.loc[i, "mean_seen_ref_neighbor"], float(vals_u.max())) + 0.025
        ax.text(i, top_y, f"ratio {ratio:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([EMB_LABELS[m].replace(" ", "\n", 1) for m in EMB_ORDER], fontsize=7.7)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Reference-neighbour fraction in 15-NN graph")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.set_title("Unseen intrusion vs matched seen-type control\n(8 non-independent ablations: 4 types x 2 platforms)")
    panel_label(ax, "a", x=-0.15)

    # Panel b: OOD detection AUROC across all 12 methods
    ax = axes[1]
    y = np.arange(len(CLF_ORDER))
    ax.barh(
        y,
        ood_sum["mean_ood_auroc"],
        color=[CLF_COLORS[m] for m in CLF_ORDER],
        alpha=0.82,
        height=0.66,
        edgecolor="black",
        linewidth=0.45,
    )
    for i, m in enumerate(CLF_ORDER):
        vals = ood_per.loc[ood_per["method"] == m, "ood_auroc"].values
        jit = rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jit, s=15, color="white", edgecolor="black", linewidth=0.55, zorder=4)
        ax.text(1.012, i, f"{ood_sum.loc[i, 'mean_ood_auroc']:.3f}",
                va="center", ha="left", fontsize=7.4, fontweight="bold")
    ax.axhline(4.5, color="#999999", linestyle=":", linewidth=0.8)
    ax.axhline(9.5, color="#999999", linestyle=":", linewidth=0.8)
    ax.text(1.012, -0.68, "Mean", va="bottom", ha="left", fontsize=7.3, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels([CLF_LABELS[m] for m in CLF_ORDER], fontsize=7.7)
    ax.invert_yaxis()
    ax.set_xlim(0.35, 1.095)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("OOD detection AUROC for unseen cell types\n(bars: 8-scenario mean; dots: individual scenarios)")
    ax.set_title("Out-of-distribution unseen cell-type detection")
    panel_label(ax, "b", x=-0.30)

    fig.suptitle(
        "Unseen cell-type ablation: matched control and OOD detection across 8 non-independent scenarios",
        fontsize=10.6,
        y=1.01,
    )
    save(fig, "fig3_unseen_overcorrection")


def main() -> None:
    fig1_integration_tradeoff()
    fig2_loto_label_transfer()
    fig3_unseen_overcorrection()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def parse_md_tables(text: str) -> list[list[list[str]]]:
    tables = []
    cur = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return tables


TABLES = parse_md_tables(README)


def find_table(header_prefix: list[str]) -> list[list[str]]:
    for t in TABLES:
        if t and t[0][: len(header_prefix)] == header_prefix:
            return t
    raise AssertionError(f"Could not find table starting with {header_prefix}")


def close(a: float, b: float, tol: float = 0.0015) -> bool:
    return abs(a - b) <= tol


def test_integration_table():
    t = find_table(["Method", "Median iLISI"])
    df = pd.read_csv(RESULTS / "integration_metrics.csv").set_index("label")
    assert len(t) - 1 == len(df)
    cols = [
        "ilisi_median", "batch_entropy", "batch_asw",
        "clisi_median", "clisi_mean", "clisi_p90",
        "celltype_asw", "rare_celltype_asw", "kmeans_nmi", "kmeans_ari",
        "batch_score", "bio_score", "overall_score",
    ]
    for row in t[1:]:
        r = df.loc[row[0]]
        for idx, col in enumerate(cols, start=1):
            assert close(float(row[idx]), r[col]), f"{row[0]} {col}: {row[idx]} vs {r[col]}"


def test_loto_table():
    t = find_table(["Classifier", "Mean accuracy"])
    df = pd.read_csv(RESULTS / "loto_summary.csv").set_index("label")
    assert len(t) - 1 == len(df)
    cols = [
        "mean_accuracy", "sd_accuracy", "mean_macro_f1", "sd_macro_f1",
        "mean_weighted_f1", "mean_balanced_accuracy", "min_macro_f1", "max_macro_f1",
    ]
    for row in t[1:]:
        r = df.loc[row[0]]
        for idx, col in enumerate(cols, start=1):
            assert close(float(row[idx]), r[col]), f"{row[0]} {col}: {row[idx]} vs {r[col]}"


def test_loto_paired_table():
    t = find_table(["Method A", "Method B"])
    df = pd.read_csv(RESULTS / "loto_paired_comparisons.csv")
    assert len(t) - 1 == len(df)
    for row, (_, r) in zip(t[1:], df.iterrows()):
        assert row[0] == r["label_a"]
        assert row[1] == r["label_b"]
        assert close(float(row[2]), r["mean_delta_macro_f1"])
        assert close(float(row[3]), r["sd_delta_macro_f1"])
        assert int(row[4]) == int(r["wins_a"])
        assert close(float(row[5]), r["wilcoxon_p"])


def test_unseen_overcorrection_table():
    t = find_table(["Embedding", "Mean ref-intrusion (unseen)"])
    df = pd.read_csv(RESULTS / "unseen_overcorrection_summary.csv").set_index("label")
    assert len(t) - 1 == len(df)
    cols = [
        "mean_ref_intrusion", "max_ref_intrusion", "mean_seen_ref_neighbor",
        "mean_intrusion_to_seen_ratio", "mean_intrusion_minus_seen",
        "mean_unseen_cohesion", "min_unseen_cohesion",
    ]
    for row in t[1:]:
        r = df.loc[row[0]]
        for idx, col in enumerate(cols, start=1):
            assert close(float(row[idx]), r[col]), f"{row[0]} {col}: {row[idx]} vs {r[col]}"


def test_unseen_ood_table():
    t = find_table(["OOD detector", "Mean AUROC"])
    df = pd.read_csv(RESULTS / "unseen_ood_summary.csv").set_index("label")
    assert len(t) - 1 == len(df)
    cols = ["mean_ood_auroc", "min_ood_auroc", "max_ood_auroc", "mean_fpr_at_80_tpr"]
    for row in t[1:]:
        r = df.loc[row[0]]
        for idx, col in enumerate(cols, start=1):
            assert close(float(row[idx]), r[col]), f"{row[0]} {col}: {row[idx]} vs {r[col]}"


def test_figures_exist_and_referenced():
    for name in ["fig1_integration_tradeoff", "fig2_loto_label_transfer", "fig3_unseen_overcorrection"]:
        assert (ROOT / "figures" / f"{name}.png").stat().st_size > 10_000
        assert (ROOT / "figures" / f"{name}.svg").stat().st_size > 10_000
        assert f"figures/{name}.png" in README

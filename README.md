# Cross-platform single-cell RNA-seq batch integration: mixing, label transfer, and unseen cell-type over-correction

## Aim

Single-cell reference atlases combine datasets sequenced on different platforms, from droplet UMI protocols to full-length plate-based assays. Batch integration methods are commonly evaluated by how well they mix batches while preserving known cell-type clusters. This repository extends that comparison on a public human pancreas dataset to two downstream tasks relevant to query-to-reference mapping: cross-platform cell-type label transfer and preservation of query cell types absent from the reference.

We evaluate five embedding methods and two direct gene-space classifiers on the multi-technology human pancreas benchmark from Luecken et al. (*Nature Methods*, 2022; 16,382 cells across 9 batches, 6 sequencing platforms, and 14 cell types):

1. **Unsupervised integration trade-off.** Batch mixing and biological conservation across Unintegrated PCA, Linear OLS, ComBat (`scanpy==1.11.5`), an MNN-style sequential cosine correction in PCA space, and Harmony (`harmonypy==2.1.0`), using scIB-inspired approximations.
2. **Leave-one-technology-out (LOTO) label transfer.** Holding out each of the 6 sequencing platforms in turn and evaluating both 15-NN and L2-regularised logistic regression on all five embeddings alongside direct HVG classifiers, so that classifier effects and embedding effects can be separated.
3. **Unseen cell-type ablation and over-correction.** Across 8 non-independent scenarios (2 query platforms x 4 held-out cell types), comparing unseen-cell reference intrusion against a matched seen-type reference-neighbour control in the same embedding, and evaluating out-of-distribution (OOD) detection across all 12 classifiers.

## Dataset

| Item | Value |
| --- | --- |
| Benchmark | scIB human pancreas integration task (Luecken et al., *Nature Methods* 19, 41-50, 2022) |
| Accession / DOI | Figshare [10.6084/m9.figshare.12420968.v8](https://doi.org/10.6084/m9.figshare.12420968.v8) |
| Primary studies | GSE84133 (Baron, inDrop), GSE85241 (Muraro, CEL-Seq2), E-MTAB-5061 (Segerstolpe, Smart-Seq2), GSE83139 (Wang, Fluidigm C1), GSE81608 (Xin, SMARTer), GSE81076 (Grun, CEL-Seq) |
| Download | https://ndownloader.figshare.com/files/24539828 |
| Cells | 16,382 across 9 batches and 6 sequencing platforms |
| Genes | 19,093 total; 2,000 batch-aware highly variable genes selected across all 9 batches |
| Cell types | 14 harmonised pancreatic types (9 abundant with >= 100 cells; 5 rare with < 100 cells: macrophage, mast, epsilon, schwann, t_cell) |

The deposited AnnData object contains harmonised cell-type annotations, log-normalised expression (`X`), and raw counts (`layers["counts"]`). Input integrity is verified by MD5 and SHA-256 checksums in `scripts/01_download_data.py`. Batch composition is imbalanced: `smarter` (1,492 cells) contains only four islet endocrine lineages (`alpha`, `beta`, `delta`, `gamma`), whereas `t_cell` (7 cells) occurs only in the four `inDrop` batches.

## Methods

**Feature selection.** 2,000 batch-aware highly variable genes (HVGs) are selected across all 9 batches using `scanpy.pp.highly_variable_genes(n_top_genes=2000, batch_key="batch")` (`scanpy==1.11.5`). Every method operates on this identical 2,000-gene matrix. Selecting HVGs on all batches matches standard joint atlas construction, but introduces mild transductive feature-selection leakage into the LOTO and unseen-ablation evaluations where reference-only HVG selection would be stricter.

**Embedding methods (30 PCs each):**
- **Unintegrated PCA:** gene-wise z-scoring clipped to `[-10, 10]`, followed by 30-component PCA (`scikit-learn==1.9.1`).
- **Linear OLS:** per-gene batch mean removal followed by z-scoring and 30-component PCA.
- **ComBat:** empirical Bayes location-scale batch correction via `scanpy.pp.combat` (`scanpy==1.11.5`), followed by z-scoring and 30-component PCA.
- **MNN-style (cosine PCA):** sequential cosine-normalised mutual nearest neighbours (`k = 20`, Gaussian kernel smoothing `sigma = 0.5`, `k_smooth = 30`) in 30-PC space, merging batches in descending order of cell count. This is a standalone Python MNN-style implementation inspired by Haghverdi et al. (*Nature Biotechnology*, 2018), not Bioconductor `batchelor::fastMNN`.
- **Harmony (harmonypy):** soft-clustering diversity-penalised linear correction run via the maintained `harmonypy==2.1.0` package (`harmonypy.run_harmony`, `max_iter_harmony=10`, `random_state=42`) on the 30-PC matrix, with explicit shape verification so the corrected embedding is oriented as `(n_cells, n_pcs)`.

**Integration metrics (scIB-inspired approximations).** Rather than depending on the full `scib` / `scib-metrics` stack, we compute lightweight approximations whose definitions differ in specific ways from Luecken et al. (2022):
- **Batch mixing:** unweighted 90-NN inverse Simpson's index as a median iLISI approximation (normalised to `[0, 1]`; reference scIB uses Gaussian-kernel perplexity-based LISI), normalised 90-NN Shannon batch entropy, and within-cell-type batch ASW (`1 - |silhouette(batch)|` averaged over cell types present in at least two batches with >= 2 cells per batch).
- **Biological conservation:** cell-type ASW (`(ASW + 1) / 2` on an 8,000-cell stratified subsample retaining all rare cells with < 100 cells), rare-type ASW (on the 5 rare cell types), and fixed-k k-means (`k = 14`, mean over 3 seeds) NMI and ARI (an approximation to scIB's resolution-optimised Leiden/Louvain clustering).
- **cLISI handling and composite score:** median unweighted 90-NN cLISI is exactly `1.000` for all five methods because more than half of cells in well-separated pancreatic lineages have pure 90-NN neighbourhoods. We report median, mean, and 90th-percentile cLISI for transparency, and exclude the saturated median cLISI from `bio_score` so that a constant `1.000` term does not dilute biological conservation differences. `batch_score` averages normalised iLISI, batch entropy, and batch ASW; `bio_score` averages cell-type ASW, rare-type ASW, k-means NMI, and k-means ARI; `overall_score = 0.4 * batch_score + 0.6 * bio_score`.

**Leave-one-technology-out (LOTO) label transfer.** Each of the 6 sequencing platforms is held out in turn (grouping `inDrop1-4` as `inDrop`). To avoid confounding classifier choice with embedding choice, we evaluate both **15-NN** and **L2-regularised multinomial logistic regression** (`C = 1.0`, standardised using reference mean and SD) on all five 30-PC embeddings (integrated transductively without query labels), alongside two direct classifiers on uncorrected log-normalised HVGs: L2 logistic regression (`C = 1.0`) and nearest cosine centroid. Evaluation is restricted to query cells whose true label exists in the reference set (excluding the 7 `t_cell` cells when `inDrop` is held out). We report mean, SD, min, and max macro-F1 across the 6 platforms and paired fold-level differences (with exact two-sided Wilcoxon signed-rank p-values, noting that `n = 6` folds has minimal statistical power).

**Unseen cell-type ablation.** Across 8 non-independent ablation scenarios (2 query platforms: Smart-Seq2 and CEL-Seq2; 4 held-out cell types: `delta`, `gamma`, `ductal`, `activated_stellate`), all cells of the target type are removed from the reference batches while retained in the query platform, and each integration method is rerun without labels. Because all 8 scenarios draw from the same pancreas atlas with overlapping reference cells, they are descriptive rather than independent replicates. To avoid misleading raw comparisons against unintegrated PCA (which keeps query cells separated from reference cells in general), we pair each unseen cell type's **reference-intrusion rate** (mean fraction of 15-NN in reference batches) with a **matched seen-type control** (`seen_ref_neighbor_rate`: the same 15-NN reference-neighbour fraction for *seen* query cell types in the same embedding), and report both the **intrusion-to-seen ratio** and the **unseen minus seen difference**, alongside **unseen-type cohesion**. OOD detection (AUROC and FPR at 80% TPR) is evaluated across all 12 classifiers using mean 15-NN reference distance for kNN detectors, `1 - max P(y|x)` for L2 logistic regression on embeddings and HVGs, and `1 - max cosine` for the centroid classifier.

## Results

### 1. Unsupervised batch integration across 9 batches and 6 platforms

![Integration trade-off and UMAPs](figures/fig1_integration_tradeoff.png)

| Method | Median iLISI | Batch entropy | Batch ASW | Median cLISI | Mean cLISI | 90th-pct cLISI | Cell-type ASW | Rare-type ASW | k-means NMI | k-means ARI | Batch score | Bio score | Overall (0.4/0.6) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unintegrated PCA | 1.172 | 0.212 | 0.817 | 1.000 | 1.075 | 1.069 | 0.600 | 0.669 | 0.706 | 0.561 | 0.350 | 0.634 | 0.521 |
| Linear OLS | 1.227 | 0.238 | 0.854 | 1.000 | 1.075 | 1.093 | 0.620 | 0.677 | 0.814 | 0.778 | 0.373 | 0.723 | 0.583 |
| ComBat | 1.945 | 0.382 | 0.877 | 1.000 | 1.077 | 1.094 | 0.636 | 0.680 | 0.799 | 0.752 | 0.459 | 0.717 | 0.613 |
| MNN-style (cosine PCA) | 2.765 | 0.532 | 0.885 | 1.000 | 1.080 | 1.142 | 0.642 | 0.694 | 0.793 | 0.716 | 0.546 | 0.711 | 0.645 |
| Harmony (harmonypy) | 4.175 | 0.706 | 0.892 | 1.000 | 1.088 | 1.142 | 0.685 | 0.683 | 0.837 | 0.791 | 0.665 | 0.749 | 0.716 |

On these scIB-inspired unsupervised metrics, Harmony (`harmonypy==2.1.0`) ranks highest on both batch mixing (median iLISI 4.175 vs 1.172 for Unintegrated PCA; batch score 0.665) and biological conservation (cell-type ASW 0.685, k-means ARI 0.791, bio score 0.749), yielding the highest composite score (0.716). MNN-style (cosine PCA) ranks second (0.645), followed by ComBat (0.613), Linear OLS (0.583), and Unintegrated PCA (0.521). While median cLISI is saturated at 1.000 for all methods, mean cLISI (1.075 to 1.088) and 90th-percentile cLISI (1.069 for PCA up to 1.142 for MNN-style and Harmony) indicate modest local cell-type mixing in the upper tail as batch alignment strengthens.

### 2. Leave-one-technology-out cell-type label transfer

![LOTO label transfer](figures/fig2_loto_label_transfer.png)

| Classifier | Mean accuracy | SD accuracy | Mean macro-F1 | SD macro-F1 | Mean weighted-F1 | Mean balanced accuracy | Min macro-F1 | Max macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kNN on PCA | 0.973 | 0.018 | 0.918 | 0.059 | 0.972 | 0.908 | 0.823 | 0.984 |
| kNN on OLS | 0.969 | 0.019 | 0.915 | 0.050 | 0.969 | 0.905 | 0.842 | 0.982 |
| kNN on ComBat | 0.965 | 0.016 | 0.936 | 0.043 | 0.966 | 0.927 | 0.855 | 0.972 |
| kNN on MNN-style | 0.965 | 0.015 | 0.903 | 0.060 | 0.965 | 0.906 | 0.841 | 0.979 |
| kNN on Harmony | 0.951 | 0.059 | 0.860 | 0.143 | 0.961 | 0.881 | 0.597 | 0.986 |
| L2 LogReg on PCA | 0.933 | 0.068 | 0.834 | 0.147 | 0.938 | 0.850 | 0.592 | 0.983 |
| L2 LogReg on OLS | 0.968 | 0.017 | 0.897 | 0.074 | 0.968 | 0.895 | 0.780 | 0.984 |
| L2 LogReg on ComBat | 0.958 | 0.026 | 0.928 | 0.034 | 0.960 | 0.925 | 0.886 | 0.983 |
| L2 LogReg on MNN-style | 0.960 | 0.023 | 0.907 | 0.071 | 0.960 | 0.909 | 0.787 | 0.983 |
| L2 LogReg on Harmony | 0.957 | 0.037 | 0.883 | 0.122 | 0.962 | 0.894 | 0.649 | 0.985 |
| L2 LogReg (HVGs) | 0.978 | 0.012 | 0.938 | 0.058 | 0.978 | 0.945 | 0.836 | 0.986 |
| Cosine Centroid (HVGs) | 0.971 | 0.012 | 0.919 | 0.065 | 0.971 | 0.910 | 0.829 | 0.987 |

**Paired fold-level macro-F1 comparisons across the 6 held-out platforms:**

| Method A | Method B | Mean delta (A - B) | SD delta | Fold wins (A / 6) | Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| L2 LogReg (HVGs) | kNN on Harmony | 0.077 | 0.134 | 4 | 0.312 |
| L2 LogReg (HVGs) | L2 LogReg on Harmony | 0.055 | 0.110 | 5 | 0.219 |
| L2 LogReg on Harmony | kNN on Harmony | 0.023 | 0.033 | 3 | 0.438 |
| L2 LogReg on PCA | kNN on PCA | -0.084 | 0.166 | 2 | 0.438 |
| kNN on Harmony | kNN on PCA | -0.058 | 0.159 | 3 | 0.688 |
| L2 LogReg on Harmony | L2 LogReg on PCA | 0.049 | 0.069 | 5 | 0.156 |

Across the 6 held-out platforms, differences among the top methods are small relative to fold-to-fold spread: L2 LogReg on HVGs (mean macro-F1 0.938 ± 0.058 SD), kNN on ComBat (0.936 ± 0.043 SD), and L2 LogReg on ComBat (0.928 ± 0.034 SD, highest worst-fold macro-F1 at 0.886) perform comparably, and the 0.001 gap between L2 LogReg on HVGs and kNN on ComBat is negligible. None of the six paired comparisons reaches two-sided Wilcoxon p < 0.05 (all p >= 0.156 across n = 6 folds). Separating classifier from embedding shows no uniform advantage for logistic regression over kNN on a fixed embedding: L2 LogReg slightly improves over kNN on Harmony (+0.023, 3/6 folds) and MNN-style (+0.003), but trails kNN on unintegrated PCA (-0.084, 2/6 folds) and ComBat (-0.008). Notably, Harmony's higher unsupervised batch mixing does not translate into higher LOTO macro-F1 (0.860 ± 0.143 for kNN; 0.883 ± 0.122 for L2 LogReg), driven largely by a drop on the smallest held-out platform, Fluidigm C1 (n = 638; macro-F1 0.597 for kNN, 0.649 for L2 LogReg).

Per-cell-type F1 values show that all methods exceed 0.90 F1 on abundant lineages (`alpha`, `beta`, `gamma`, `activated_stellate`), whereas rare populations diverge across methods: on `epsilon` (n = 32) and `schwann` (n = 25), direct HVG classifiers reach 0.91–1.00 F1 while Harmony classifiers drop to 0.50–0.71, whereas on `mast` (n = 42), kNN on ComBat/OLS (0.93) and L2 LogReg on ComBat (0.85) exceed L2 LogReg on HVGs (0.56).

### 3. Unseen cell-type over-correction and OOD detection

![Unseen cell-type ablation](figures/fig3_unseen_overcorrection.png)

**Embedding over-correction with matched seen-type control across 8 non-independent scenarios (4 held-out cell types x 2 query platforms):**

| Embedding | Mean ref-intrusion (unseen) | Max ref-intrusion | Mean seen ref-neighbour (control) | Mean intrusion / seen ratio | Mean (unseen - seen) | Mean unseen cohesion | Min unseen cohesion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unintegrated PCA | 0.009 | 0.027 | 0.053 | 0.171 | -0.044 | 0.979 | 0.965 |
| Linear OLS | 0.021 | 0.039 | 0.093 | 0.255 | -0.072 | 0.969 | 0.952 |
| ComBat | 0.035 | 0.053 | 0.237 | 0.161 | -0.202 | 0.957 | 0.934 |
| MNN-style (cosine PCA) | 0.148 | 0.261 | 0.567 | 0.257 | -0.420 | 0.832 | 0.736 |
| Harmony (harmonypy) | 0.190 | 0.367 | 0.597 | 0.318 | -0.407 | 0.799 | 0.632 |

**Out-of-distribution unseen cell-type detection across the same 8 non-independent scenarios:**

| OOD detector | Mean AUROC | Min AUROC | Max AUROC | Mean FPR at 80% TPR |
| --- | --- | --- | --- | --- |
| kNN dist (PCA) | 0.931 | 0.836 | 0.998 | 0.116 |
| 1 - max P (LogReg PCA) | 0.837 | 0.395 | 0.975 | 0.252 |
| kNN dist (OLS) | 0.924 | 0.829 | 0.998 | 0.129 |
| 1 - max P (LogReg OLS) | 0.894 | 0.762 | 0.962 | 0.168 |
| kNN dist (ComBat) | 0.882 | 0.738 | 0.997 | 0.166 |
| 1 - max P (LogReg ComBat) | 0.925 | 0.817 | 0.975 | 0.117 |
| kNN dist (MNN-style) | 0.878 | 0.721 | 0.992 | 0.184 |
| 1 - max P (LogReg MNN-style) | 0.904 | 0.877 | 0.936 | 0.151 |
| kNN dist (Harmony) | 0.849 | 0.706 | 0.976 | 0.212 |
| 1 - max P (LogReg Harmony) | 0.787 | 0.569 | 0.944 | 0.356 |
| 1 - max P (LogReg HVGs) | 0.972 | 0.932 | 0.987 | 0.038 |
| 1 - max cos (Centroid HVGs) | 0.958 | 0.892 | 0.994 | 0.049 |

Comparing unseen reference intrusion against the matched seen-type control clarifies how much over-correction is simply a consequence of stronger cross-batch mixing. Unintegrated PCA has a very low raw unseen reference-intrusion rate (0.009) largely because it barely mixes *seen* query cells with the reference either (matched control 0.053; ratio 0.171). ComBat increases seen-cell reference mixing to 0.237 while keeping unseen intrusion at 0.035, giving the lowest mean intrusion-to-seen ratio (0.161; difference -0.202). Local nonlinear alignment increases both seen mixing and relative unseen intrusion: MNN-style reaches a mean unseen intrusion of 0.148 against a 0.567 seen control (ratio 0.257), and Harmony (`harmonypy`) reaches 0.190 against a 0.597 seen control (ratio 0.318), with unseen-type cohesion dropping to 0.799. The strongest intrusion occurs when a transcriptionally related lineage remains in the reference: holding out `activated_stellate` in Smart-Seq2 (while `quiescent_stellate` remains in the reference) drives Harmony's unseen reference intrusion to 0.367 (62.5% of its 0.588 seen-type control) and lowers unseen cohesion to 0.632.

For OOD detection across these 8 scenarios, uncertainty scores on uncorrected HVGs — `1 - max P` from L2 logistic regression (mean AUROC 0.972, min 0.932, FPR@80%TPR 0.038) and `1 - max cosine` from the centroid classifier (0.958, FPR@80%TPR 0.049) — outperform every embedding-based detector. On the Harmony embedding, both kNN distance (mean AUROC 0.849, FPR@80%TPR 0.212) and L2 LogReg probability uncertainty (mean AUROC 0.787, FPR@80%TPR 0.356) degrade relative to unintegrated PCA kNN distance (0.931) and ComBat L2 LogReg (0.925).

## Limitations

- Single tissue (human pancreas) with mostly well-separated endocrine and exocrine lineages; continuous trajectories, subtle state shifts, or immune activation datasets may behave differently.
- HVGs were selected across all 9 batches prior to LOTO and unseen-ablation splits, introducing mild transductive feature-selection leakage into downstream classification and OOD evaluations.
- Only CPU-feasible classical, linear, MNN-style, and soft-clustering methods were evaluated; deep generative models (such as scVI, scANVI, or scPoli) and Bioconductor `batchelor::fastMNN` were not run. The MNN-style method is a standalone Python cosine-PCA implementation rather than `batchelor::fastMNN`.
- Integration metrics are scIB-inspired approximations (unweighted 90-NN LISI, fixed-k k-means NMI/ARI, and 8,000-cell stratified cell-type ASW) rather than outputs from the `scib` / `scib-metrics` reference packages.
- LOTO embedding classifiers use transductive integration across reference and query (standard for joint atlas building), whereas dedicated query-to-reference projection workflows (such as Symphony or scArches) freeze the reference embedding.
- The 6 LOTO platform folds provide limited statistical power for paired hypothesis testing, and the 8 unseen-ablation scenarios are non-independent draws from the same atlas.
- Cell-type annotations are taken from the curated scIB release; any upstream labelling disagreement across the six original studies is inherited.

## Reproduction

Pinned package versions used for the recorded results are listed in `requirements.txt` (including `harmonypy==2.1.0`, `scanpy==1.11.5`, `anndata==0.12.19`, `scikit-learn==1.9.1`, `umap-learn==0.6.1`).

~~~bash
python -m pip install -r requirements.txt
bash run_all.sh
python -m pytest -q tests
~~~

`run_all.sh` downloads and checksums the Figshare dataset into gitignored `data/raw/`, runs QC, the 5-method integration benchmark, the 6-platform LOTO label-transfer benchmark, and the 8 unseen cell-type ablations, and regenerates all three figures. The unit tests and README consistency checks (`tests/`) run offline in a few seconds with only `numpy`, `scipy`, `pandas`, `scikit-learn`, `harmonypy`, and `pytest`.

## Repository layout

~~~
scripts/01_download_data.py             download and checksum the Figshare h5ad
scripts/02_dataset_qc.py                batch/cell-type summaries and HVG selection
scripts/03_integration_benchmark.py     5 embeddings, scIB-inspired metrics, and UMAPs
scripts/04_label_transfer.py            6-platform LOTO label transfer (12 classifiers + paired tests)
scripts/05_unseen_celltype_ablation.py  8 unseen cell-type ablations (matched control + 12 OOD detectors)
src/integration_bench/                  data loader, methods, metrics, figure generator
results/                                recorded CSV and JSON result tables
figures/                                300 dpi PNG and SVG figures
tests/                                  offline unit tests and README number verification
~~~

## References

- Luecken MD, Buttner M, Chaichoompu K, et al. (2022) Benchmarking atlas-level data integration in single-cell genomics. *Nature Methods* 19:41-50. doi:10.1038/s41592-021-01336-8
- Korsunsky I, Millard N, Fan J, et al. (2019) Fast, sensitive and accurate integration of single-cell data with Harmony. *Nature Methods* 16:1289-1296.
- Haghverdi L, Lun ATL, Morgan MD, Marioni JC (2018) Batch effects in single-cell RNA-sequencing data are corrected by matching mutual nearest neighbors. *Nature Biotechnology* 36:421-427.
- Johnson WE, Li C, Rabinovic A (2007) Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* 8:118-127.
- Baron M, et al. (2016) *Cell Systems* 3:346-360 (GSE84133); Muraro MJ, et al. (2016) *Cell Systems* 3:385-394 (GSE85241); Segerstolpe A, et al. (2016) *Cell Metabolism* 24:593-607 (E-MTAB-5061); Xin Y, et al. (2016) *Cell Metabolism* 24:608-615 (GSE81608); Wang YJ, et al. (2016) *Diabetes* 65:3028-3037 (GSE83139); Grun D, et al. (2016) *Cell Stem Cell* 19:266-277 (GSE81076).

## License

MIT. See [LICENSE](LICENSE).

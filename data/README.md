# Data

The raw benchmark AnnData file (302 MB) is not committed to the repository. Run `python scripts/01_download_data.py` to download and verify it into `data/raw/`.

| File | Content | Source | Checksum (SHA-256) |
| --- | --- | --- | --- |
| `human_pancreas_norm_complexBatch.h5ad` | 16,382 human pancreas cells x 19,093 genes across 9 batches / 6 platforms and 14 harmonised cell types | https://ndownloader.figshare.com/files/24539828 (DOI: 10.6084/m9.figshare.12420968.v8) | `97e6dfd65553e4d10aa3ef5d904362970a75c677c31d70fabc9234191a09db8c` |

Primary datasets aggregated in this benchmark: GSE84133 (Baron et al., inDrop), GSE85241 (Muraro et al., CEL-Seq2), E-MTAB-5061 (Segerstolpe et al., Smart-Seq2), GSE83139 (Wang et al., Fluidigm C1), GSE81608 (Xin et al., SMARTer), and GSE81076 (Grun et al., CEL-Seq).

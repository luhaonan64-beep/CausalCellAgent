# Data

## Included derived benchmark tables

- `benchmark_all.csv` — 91 context-gene pairs across ex vivo, in vivo, and leukemia contexts.
- `benchmark_driver_vs_nondriver.csv` — original 63-pair ex vivo/in vivo benchmark.
- `benchmark_leukemia_clean.csv` — 37-row held-out leukemia benchmark (one alias removed; ambiguous genes retained).
- `gene_functions.json` — MyGene.info gene-function cache used by the LLM prompts.

Each benchmark row contains the context, gene, KO/NTC cell counts, target-state proportions, the covariate-adjusted log odds ratio with 95% CI, p-value, Benjamini-Hochberg FDR, cluster profiles, and the driver/non-driver/ambiguous label.

## Raw source data

The raw Perturb-seq data are from:

- GEO: **GSE213511**
- Associated Zenodo record: **10.5281/zenodo.17014352**
- Original study: Lara et al., *Nature Genetics*, 2023.

Raw expression H5 files and the local Qwen2.5-1.5B-Instruct weights are not redistributed in this repository. The expression-marker scripts expect the following files in this directory:

- `GSE213511_DM_Test2_NM_6d_1.h5`
- `GSE213511_LSK_OP0_NM_7d_1.h5`
- `GSE213511_inVivo_OP1_lin-_28d_2.h5`
- `GSE213511_CellAnnotation_exvivo.tsv.gz`
- `GSE213511_CellAnnotation_invivo.tsv.gz`
- `GSE213511_CellAnnotation_leukemia.tsv.gz`

## Label definition

For each context and gene, a logistic model is fit:

```text
is_target ~ is_KO + covariates
```

Covariates are sample, timepoint, and cell-cycle phase; the in vivo model additionally includes the marker gate, and the leukemia model uses sample and phase. The KO coefficient is reported as logOR. BH-FDR is applied within each context:

- driver: FDR < 0.05
- non-driver: FDR >= 0.2
- ambiguous: FDR between 0.05 and 0.2 (excluded from main evaluation)

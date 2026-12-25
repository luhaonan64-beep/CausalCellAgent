# CausalCellAgent

**CausalCellAgent: A Modular LLM-Assisted Agent for Auditable Causal Evidence Reasoning in Cell-State Transitions**

Haonan Lu, Hao Li, Shijie Zhang  
School of Artificial Intelligence, Jilin University, Changchun, China

- Corresponding author: Haonan Lu (`luhn24@mails.jlu.edu.cn`)
- Other authors: Hao Li (`lh25@mails.jlu.edu.cn`), Shijie Zhang (`shijie24@mails.jlu.edu.cn`)
- Code: https://github.com/luhaonan64-beep/CausalCellAgent

This repository contains the benchmark, prompts, model code, result tables, figures, and paper source for the CausalCellAgent pilot study.

## What CausalCellAgent does

CausalCellAgent separates statistical causal evidence from LLM reasoning:

1. A planner defines an evidence requirement.
2. A tool executor retrieves perturbation statistics, cell-state profiles, and gene-function annotations.
3. A causal analyst fits a covariate-adjusted logistic regression and reports logOR, 95% CI, and FDR.
4. An evidence graph stores the gene-perturbation-cell-state relation.
5. A local LLM (Qwen2.5-1.5B-Instruct) predicts driver/non-driver from a leakage-controlled summary. The primary prompt contains raw p, logOR, 95% CI, target-cell proportions, and sample size, but no FDR, FDR-adjusted significance statement, or reference label.
6. A deterministic guardian checks the LLM label against the FDR rule.
7. A writer returns a structured evidence report.

The guardian's 100% score is **consistency enforcement by construction**, not independent discovery. The LLM-only and gene-function-only baselines predict every gene as a driver on this benchmark. The FDR-conditioned 95.6% result is retained only as a historical multi-field reference, not the primary result. Its original prompt uses gene, context, significance statement, raw FDR, and logOR and omits raw p, 95% CI, target proportions, and sample size; the difference from the primary agent is not an isolated significance ablation. The primary task is FDR-decision-blind statistical evidence adjudication, not causal discovery.

## Headline results

Benchmark: 91 context-gene pairs, 48 unique genes, 43 drivers, 48 non-drivers, from 76,881 cells across three mouse hematopoiesis Perturb-seq contexts (ex vivo, in vivo, and held-out leukemia).

| Method | Accuracy | Driver F1 | Balanced accuracy |
|---|---:|---:|---:|
| LLM-only | 0.473 | 0.642 | 0.500 |
| Gene-function | 0.473 | 0.642 | 0.500 |
| LLM + effect + CI | 0.582 | 0.694 | 0.604 |
| CausalCellAgent (FDR-decision-blind; raw p) | **0.912** | **0.915** | **0.917** |
| Agent, raw p, masked gene | 0.901 | 0.905 | 0.906 |
| Agent, raw p, shuffled evidence | 0.571 | 0.589 | 0.576 |
| FDR-conditioned oracle (historical multi-field reference) | 0.956 | 0.956 | 0.958 |
| FDR-rule reference | 1.000 | 1.000 | 1.000 |

The primary agent has 83/91 correct predictions, 43 true positives, 8 false positives, 40 true negatives, 0 false negatives, and 83.3% specificity. Per-context accuracy is 35/35 ex vivo, 22/28 in vivo, and 26/28 held-out leukemia. Its eight errors are all in vivo or leukemia false positives: Brd9, Carm1, Ehmt2, Kdm6a, Rbbp4, Rcor1 (in vivo) and Cebpa, Ehmt2 (leukemia). The guardian flags all eight conflicts; its final agreement is rule-defined by construction.

Seed stability of the primary condition: five greedy-decoding runs with seeds 0, 1, 2, 3, and 4 are identical (accuracy 91.2%, specificity 83.3%). Five stochastic-decoding runs (temperature 0.7, top-p 0.9, seeds 0, 1, 2, 3, and 4) give mean±SD accuracy 87.0±2.0% and specificity 76.3±3.8%. Gene-cluster bootstrap 95% CIs (10,000 resamples) are stable across RNG seeds 0, 1, 2, 3, and 4: accuracy 84.8-96.7%, F1 85.1-96.9%, balanced accuracy 85.6-96.9%, specificity 71.1-93.9%.

Expression-marker checks on representative expression samples give marker-only accuracies of 57-79% across the three contexts; this is below the primary agent ex vivo and in leukemia and tied with the top marker-only accuracy in vivo (78.6%). Marker status is not driver status: Ash2l is a strong marker but a non-driver, while Spi1 is a driver with a negative marker score.

## Repository layout

```text
src/                 model, benchmark, marker, and figure code
data/                released benchmark tables and gene-function cache
results/             model predictions, metrics, and marker result tables
figures/             manuscript figures
paper/revision2/     final six-page manuscript source and PDF (25 Dec 2026)
prompts/             agent prompt/role notes
requirements.txt     Python dependencies
CITATION.cff         citation metadata
LICENSE              MIT license
```

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The local LLM was run with PyTorch in **FP32** on a CUDA GPU. FP16 produced NaNs on the Qwen2.5-1.5B-Instruct model in our environment, so the code uses `torch_dtype=torch.float32`.

### 2. Get the local model

Download Qwen2.5-1.5B-Instruct into `models/Qwen2.5-1.5B-Instruct`:

```bash
python src/download_model.py
```

Alternatively, set `CAUSALCELLAGENT_MODEL` to a local model directory:

```bash
export CAUSALCELLAGENT_MODEL=/path/to/Qwen2.5-1.5B-Instruct
```

### 3. Run the agent on the released benchmark

The benchmark labels are in `data/benchmark_all.csv`. The released predictions are already in `results/llm_predictions_all.csv`.

```bash
python src/run_agent.py --bench benchmark_all.csv --out llm_predictions_all.csv
python src/compute_metrics.py
```

`run_agent.py` runs the legacy `llm_only`, `gene_function`, and `agent_causal` conditions. In this revision, `agent_causal` is the FDR-conditioned leakage-control oracle, not the primary condition.

The leakage-controlled analyses are reproducible from the repository root:

```bash
python src/run_leakage_experiments.py --conditions agent_no_fdr_p --out leakage_p_greedy.csv
python src/run_leakage_experiments.py --conditions agent_no_fdr_p --sample --temperature 0.7 --top-p 0.9 --seed 0 --out leakage_p_sample_seed0.csv
python src/bootstrap_and_seed_stability.py
```

The primary condition name is `agent_no_fdr_p`; the five greedy seeds were run with `--seed 0 ... 4` without `--sample`.

### 4. Rebuild benchmark or marker results (optional)

The raw GSE213511 annotation files are not redistributed here. Download them from GEO (GSE213511) and place the annotation files in `data/`:

- `GSE213511_CellAnnotation_exvivo.tsv.gz`
- `GSE213511_CellAnnotation_invivo.tsv.gz`
- `GSE213511_CellAnnotation_leukemia.tsv.gz`

Then:

```bash
python src/build_benchmark.py
python src/build_leukemia.py
```

The marker scripts use representative expression H5 files from GSE213511:

- `GSE213511_DM_Test2_NM_6d_1.h5`
- `GSE213511_LSK_OP0_NM_7d_1.h5`
- `GSE213511_inVivo_OP1_lin-_28d_2.h5`

Because of file size and source-data licensing, these H5 files are not included in the repository. Put them in `data/` and run:

```bash
python src/marker_analysis_leukemia.py
python src/marker_analysis_exvivo.py
python src/marker_analysis_invivo.py
```

The marker-only baselines and correlation results are reported in the paper.

### 5. Recreate the two main figures

```bash
python src/make_figures.py
```

## Data and code availability

- Original data: GSE213511 (GEO) and the associated Zenodo record.
- Derived benchmark tables, predictions, and metrics are included in this repository.
- The paper PDF and LaTeX source are in `paper/revision2/`. The paper links to this repository at https://github.com/luhaonan64-beep/CausalCellAgent.
- Raw expression H5 files and the local Qwen model weights are not included.

## Important interpretation notes

- The primary task is FDR-decision-blind statistical evidence adjudication, not causal discovery. The reference labels are deterministic FDR-rule decisions, not independent biological truth. The primary LLM receives raw p-values and effect statistics but no FDR, adjusted significance statement, or label.
- The former FDR-conditioned result (95.6%) is retained only as a historical multi-field reference, not as an isolated significance ablation. Its prompt uses gene, context, significance statement, raw FDR, and logOR, and omits raw p, 95% CI, target proportions, and sample size.
- The guardian's 100% is expected because it enforces the same FDR rule used to define the included labels. It is not an independent discovery method.
- The benchmark is a pilot; prospective validation in independent perturbation cohorts is future work.
- Causal claims are restricted to the assay and cell-state definitions used here; off-target effects, guide efficiency, and state annotation noise may affect the labels.

## License

MIT License. See [LICENSE](LICENSE).

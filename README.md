# CausalCellAgent

**CausalCellAgent: A Modular LLM-Assisted Agent with Causal Inference for Interpretable Driver-Gene Identification in Cell-State Transitions**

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
5. A local LLM (Qwen2.5-1.5B-Instruct) predicts driver/non-driver from an evidence summary that does **not** contain the ground-truth label.
6. A deterministic guardian checks the LLM label against the FDR rule.
7. A writer returns a structured evidence report.

The guardian's 100% score in the paper is **consistency enforcement by construction**, not independent discovery. The LLM-only and gene-function-only baselines predict every gene as a driver on this benchmark.

## Headline results

Benchmark: 91 context-gene pairs, 48 unique genes, 43 drivers, 48 non-drivers, from 76,881 cells across three mouse hematopoiesis Perturb-seq contexts (ex vivo, in vivo, and held-out leukemia).

| Method | Accuracy | Driver F1 | Balanced accuracy |
|---|---:|---:|---:|
| LLM-only | 0.473 | 0.642 | 0.500 |
| Gene-function | 0.473 | 0.642 | 0.500 |
| CausalCellAgent | **0.956** | **0.956** | **0.958** |
| FDR-rule reference | 1.000 | 1.000 | 1.000 |
| CausalCellAgent + Guardian | 1.000 | 1.000 | 1.000 |

Per-context agent accuracy: ex vivo 35/35, in vivo 24/28, held-out leukemia 28/28. The guardian flags 4/91 predictions; all four are in vivo non-drivers predicted as drivers (Gltscr1, Hdac3, Kdm6a, Rbbp4). The four rows in the table above, excluding the FDR-rule reference, form the ablation reported in the paper.

Expression-marker checks on representative expression samples give marker-only accuracies of 57-79% across the three contexts, below the agent in every context. Marker status is not driver status: Ash2l is a strong marker but a non-driver, while Spi1 is a driver with a negative marker score.

## Repository layout

```text
src/                 model, benchmark, marker, and figure code
data/                released benchmark tables and gene-function cache
results/             model predictions, metrics, and marker result tables
figures/             manuscript figures
paper/               manuscript PDF, LaTeX source, references, and figures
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

`run_agent.py` runs three conditions: `llm_only`, `gene_function`, and `agent_causal`. The prompt for `agent_causal` contains only the perturbation significance statement and logOR summary, not the ground-truth label.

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
- The paper PDF and LaTeX source are in `paper/`. The paper links to this repository at https://github.com/luhaonan64-beep/CausalCellAgent.
- Raw expression H5 files and the local Qwen model weights are not included.

## Important interpretation notes

- Labels are perturbation associations in this assay, not claims of organism-level causality.
- The guardian's 100% is expected because it enforces the same FDR rule used to define the included labels. It is not an independent discovery method.
- The benchmark is a pilot; prospective validation in independent perturbation cohorts is future work.
- Causal claims are restricted to the assay and cell-state definitions used here; off-target effects, guide efficiency, and state annotation noise may affect the labels.

## Citation

If you use this repository, please cite the accompanying paper:

```text
Haonan Lu, Hao Li, and Shijie Zhang.
"CausalCellAgent: A Modular LLM-Assisted Agent with Causal Inference for
Interpretable Driver-Gene Identification in Cell-State Transitions."
ETAI 2027.
```

## License

MIT License. See [LICENSE](LICENSE).

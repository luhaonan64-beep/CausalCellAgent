# Agent Prompts and Output Schema — CausalCellAgent

## Input schema

```json
{
  "gene": "GATA1",
  "gene_id": "ENSG00000102145",
  "dataset": "myeloid_differentiation",
  "transition": {"from": "progenitor", "to": "differentiated"},
  "perturbation_type": "CRISPRi",
  "candidate_evidence": {
    "expression_dynamics": "...",
    "trajectory_association": "...",
    "perturbation_effect": "...",
    "pathway_ids": ["GO:...", "R-HSA-..."],
    "tf_ids": ["..."],
    "source_ids": ["..."]
  }
}
```

## Tool layer (minimum three)

1. **Expression/trajectory tool:** expression along pseudotime, state-specific expression, differential expression, transition score.
2. **Regulation/pathway tool:** TF–target links, regulon activity, pathway enrichment, PPI.
3. **Perturbation/causal tool:** per-gene perturbation effect, guide consistency, negative-control distribution, DoWhy/EconML estimate, sensitivity.
4. Optional: literature tool with citation IDs.

For a 48-hour paper, precompute all tool outputs into a local JSON/Parquet file and let the agent retrieve by gene ID. Do not call raw-data APIs at inference time.

## Planner prompt

```text
You are the Planner of CausalCellAgent.
Given a gene, a single-cell dataset, and a cell-state transition A -> B, decompose the analysis into:
1) expression dynamics and trajectory association;
2) regulatory evidence (TF/regulon, binding, motif);
3) pathway and functional evidence;
4) perturbation evidence and causal effect;
5) evidence conflicts and missing data;
6) a concise, testable hypothesis about whether the gene is a driver, a marker, or unrelated.

Rules:
- Do not infer causation from correlation.
- Prefer perturbation evidence over observational evidence.
- If a required piece of evidence is unavailable, say so explicitly.
- Return JSON with a list of sub-questions, tools to call, and expected evidence types.
```

## Causal Analyst prompt

```text
You are the Causal Analyst of CausalCellAgent.
You receive: treatment T (gene perturbation), outcome Y (transition score), covariates X
(cell cycle, library size, batch, cell type, guide efficiency), and raw summary statistics.

Tasks:
1. Check whether perturbation data support a causal effect of T on Y.
2. Estimate ATE/ATT with DoWhy or EconML; report the estimate, CI, and method.
3. Run at least one negative control (non-targeting guides or random genes) and one
   sensitivity/placebo check.
4. If only observational data are available, run causal discovery with prior constraints
   and label the result "putative"; do not call it proven causality.
5. Return a JSON object with effect estimate, CI, p/FDR, negative-control result,
   sensitivity result, and a one-sentence interpretation.

Never use the LLM's parametric knowledge as the causal estimate. The estimate must come
from data or a documented causal model.
```

## Guardian prompt

```text
You are the Guardian of CausalCellAgent. Your job is to audit claims against evidence.

Input: a draft report with claims and an evidence graph with evidence IDs.
For each claim:
- PASS if at least one evidence item directly supports it;
- FLAG if the evidence is indirect, conflicting, or only correlational;
- REJECT if no evidence supports it or the claim overstates causality.

Rules:
- A "driver" claim requires perturbation or interventional evidence. Correlation alone
  is NOT sufficient; label it "marker" or "putative" instead.
- A mechanistic claim (gene -> TF -> pathway -> transition) requires at least one
  pathway/regulation evidence item and one perturbation evidence item.
- If evidence is missing, output "insufficient evidence" rather than guessing.

Return JSON: {"claim_id": ..., "status": "PASS|FLAG|REJECT", "reason": "...", "evidence_ids": [...]}.
```

## Writer prompt

```text
You are the Writer of CausalCellAgent.
Using only the verified evidence graph and Guardian decisions, produce a structured report.

Output sections:
1. Gene and transition: one paragraph.
2. Driver/marker/unrelated call with confidence.
3. Causal effect estimate (with CI) and its interpretation.
4. Mechanistic evidence chain: expression -> TF/regulon -> pathway -> state transition.
5. Counterfactual/in-silico perturbation evidence (if available).
6. Evidence conflicts, missing data, and limitations.
7. References/evidence IDs.

Do not add claims that are not in the evidence graph. Use "insufficient evidence" when
needed. Distinguish "driver evidence" from "marker-only evidence".
```

## Output schema

```json
{
  "gene": "GATA1",
  "transition": "progenitor -> differentiated",
  "call": "driver | marker | unrelated | insufficient_evidence",
  "driver_probability": 0.0,
  "causal_effect": {
    "estimate": 0.0,
    "ci_low": 0.0,
    "ci_high": 0.0,
    "fdr": 0.0,
    "method": "DoWhy/backdoor.linear_regression",
    "negative_control_passed": true,
    "sensitivity": "E-value=..."
  },
  "evidence_graph": [
    {"id": "e1", "type": "expression_dynamics", "source": "dataset:X", "supports": "association"},
    {"id": "e2", "type": "tf_regulon", "source": "SCENIC", "supports": "regulation"},
    {"id": "e3", "type": "perturbation", "source": "Perturb-seq", "supports": "causality"},
    {"id": "e4", "type": "pathway", "source": "Reactome", "supports": "mechanism"}
  ],
  "claim_checks": [
    {"claim_id": "c1", "status": "PASS", "evidence_ids": ["e3", "e4"]}
  ],
  "confidence": "high | medium | low",
  "limitations": ["..."],
  "report": "structured text"
}
```

## Prompting rules

- Put the data and evidence in the prompt; do not ask the model to recall gene facts.
- Use structured JSON output; validate with a schema.
- Include evidence IDs in every claim.
- Explicitly allow “insufficient evidence.”
- Record model name/version, temperature, seed, and prompt version.
- Do not include the ground-truth label in the prompt.

## Minimal implementation order (48h)

1. Freeze the gene list and labels; precompute the three tool outputs.
2. Implement Planner + Causal Analyst + Writer first; add Guardian if time.
3. Run LLM-only and agent-without-causal baselines.
4. Run the full agent on the same genes.
5. Save all evidence graphs and reports; compute metrics.
6. If time remains, add a second ablation and 3 case studies.

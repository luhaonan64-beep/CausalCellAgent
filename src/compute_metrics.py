"""Apply the deterministic guardian rule and compute the paper metrics.

Inputs (included in this repository):
  data/benchmark_all.csv
  results/llm_predictions_all.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
bench = pd.read_csv(ROOT / "data" / "benchmark_all.csv")
pred = pd.read_csv(ROOT / "results" / "llm_predictions_all.csv")

fdr = dict(zip(bench["pair_id"], bench["fdr"]))
pred["guardian_label"] = [
    "driver" if fdr.get(pair_id, 1.0) < 0.05 else "non_driver"
    for pair_id in pred["pair_id"]
]

rows = []
for condition, group in pred.groupby("condition"):
    rows.append({
        "condition": condition,
        "n": len(group),
        "accuracy": accuracy_score(group["true_label"], group["pred_label"]),
        "f1": f1_score(group["true_label"], group["pred_label"], pos_label="driver"),
        "balanced_accuracy": balanced_accuracy_score(group["true_label"], group["pred_label"]),
    })

# consistency-enforced labels for the causal-agent condition
agent = pred[pred["condition"] == "agent_causal"]
rows.append({
    "condition": "CausalCellAgent+Guardian",
    "n": len(agent),
    "accuracy": accuracy_score(agent["true_label"], agent["guardian_label"]),
    "f1": f1_score(agent["true_label"], agent["guardian_label"], pos_label="driver"),
    "balanced_accuracy": balanced_accuracy_score(agent["true_label"], agent["guardian_label"]),
})

metrics = pd.DataFrame(rows)
metrics.to_csv(ROOT / "results" / "metrics_recomputed.csv", index=False)
print(metrics.to_string(index=False))

by_context = []
for (context, condition), group in pred.groupby(["context", "condition"]):
    by_context.append({
        "context": context,
        "condition": condition,
        "n": len(group),
        "accuracy": accuracy_score(group["true_label"], group["pred_label"]),
        "f1": f1_score(group["true_label"], group["pred_label"], pos_label="driver"),
    })
pd.DataFrame(by_context).to_csv(ROOT / "results" / "metrics_by_context_recomputed.csv", index=False)

flags = agent[agent["pred_label"] != agent["guardian_label"]]
print("guardian flags:", len(flags), "of", len(agent))
print(flags[["context", "gene", "pred_label", "guardian_label"]].to_string(index=False))

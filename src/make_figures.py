"""Recreate the two main result figures from the released result tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

metrics = pd.read_csv(RESULTS / "metrics_all.csv")
order = ["llm_only", "gene_function", "agent_causal", "CausalCellAgent+Guardian"]
metrics = metrics.set_index("condition").loc[order].reset_index()
metrics["condition"] = metrics["condition"].replace({
    "llm_only": "LLM-only",
    "gene_function": "Gene-function",
    "agent_causal": "CausalCellAgent",
})
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = range(len(metrics))
width = 0.36
ax.bar([i - width / 2 for i in x], metrics["accuracy"], width, label="Accuracy", color="#4C78A8")
ax.bar([i + width / 2 for i in x], metrics["f1"], width, label="Driver F1", color="#F58518")
ax.set_xticks(list(x))
ax.set_xticklabels(metrics["condition"], rotation=15, ha="right", fontsize=8)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Driver identification on the 91 context-gene benchmark", fontsize=10)
for i, (acc, f1) in enumerate(zip(metrics["accuracy"], metrics["f1"])):
    ax.text(i - width / 2, acc + 0.02, f"{acc:.2f}", ha="center", va="bottom", fontsize=7)
    ax.text(i + width / 2, f1 + 0.02, f"{f1:.2f}", ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.savefig(FIGURES / "fig_results.png", dpi=300)
plt.close()

predictions = pd.read_csv(RESULTS / "llm_predictions_all.csv")
context = (
    predictions.groupby(["context", "condition"])
    .apply(lambda frame: (frame.true_label == frame.pred_label).mean(), include_groups=False)
    .unstack()
)
context = context[["llm_only", "gene_function", "agent_causal"]]
context.columns = ["LLM-only", "Gene-function", "CausalCellAgent"]
context = context.loc[["exvivo", "invivo", "leukemia"]]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
context.plot(kind="bar", ax=ax, color=["#B0B0B0", "#D9B26F", "#4C78A8"], width=0.75)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Accuracy")
ax.set_xlabel("Context")
ax.set_xticklabels(["Ex vivo", "In vivo", "Leukemia (held-out)"], rotation=0)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=6, padding=2)
plt.tight_layout()
plt.savefig(FIGURES / "fig_context_results.png", dpi=300, bbox_inches="tight")
plt.close()
print("saved figures")

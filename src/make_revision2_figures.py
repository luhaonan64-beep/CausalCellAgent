import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG = BASE / "figures"

llm = pd.read_csv(RES / "llm_predictions_all.csv")
abl = pd.read_csv(RES / "llm_ablations.csv")
main = pd.read_csv(RES / "leakage_p_greedy.csv")
main_abl = pd.read_csv(RES / "leakage_p_ablations.csv")


def stats(df):
    tp = ((df.true_label == "driver") & (df.pred_label == "driver")).sum()
    fp = ((df.true_label == "non_driver") & (df.pred_label == "driver")).sum()
    tn = ((df.true_label == "non_driver") & (df.pred_label == "non_driver")).sum()
    return (tp + tn) / len(df), tn / (tn + fp) if (tn + fp) else 0.0


conditions = [
    ("LLM-only / Gene-function", llm[llm.condition == "llm_only"]),
    ("LLM + effect + CI", abl[abl.condition == "effect_ci"]),
    ("Agent-shuffled (raw p)", main_abl[main_abl.condition == "agent_no_fdr_p_shuffled"]),
    ("Agent-masked (raw p)", main_abl[main_abl.condition == "agent_no_fdr_p_masked"]),
    ("CausalCellAgent (raw p)", main[main.condition == "agent_no_fdr_p"]),
    ("FDR-conditioned oracle", llm[llm.condition == "agent_causal"]),
]
rows = []
for label, df in conditions:
    acc, spec = stats(df)
    rows.append({"label": label, "accuracy": acc, "specificity": spec})
d = pd.DataFrame(rows).iloc[::-1]

fig, ax = plt.subplots(figsize=(3.6, 3.0))
y = range(len(d))
for yi in y:
    ax.plot([d["specificity"].iloc[yi], d["accuracy"].iloc[yi]], [yi - 0.08, yi + 0.08], color="#bbbbbb", lw=1.1, zorder=1)
ax.scatter(d["accuracy"], [yi + 0.08 for yi in y], color="#4C78A8", s=28, zorder=3, label="Accuracy")
ax.scatter(d["specificity"], [yi - 0.08 for yi in y], color="#59A14F", s=28, zorder=3, label="Specificity")
ax.set_yticks(list(y)); ax.set_yticklabels(d["label"], fontsize=7)
ax.set_xlim(-0.06, 1.06); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("Score", fontsize=8)
ax.tick_params(axis="x", labelsize=7)
ax.axvline(1.0, color="#777777", ls="--", lw=0.8)
ax.grid(axis="x", alpha=0.15)
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
plt.tight_layout()
plt.savefig(FIG / "fig_results_leakage.png", dpi=300, bbox_inches="tight")
plt.close()
print(d.to_string(index=False))

# per-context main vs all-driver baseline
main_rows = main[main.condition == "agent_no_fdr_p"].copy()
main_rows["correct"] = (main_rows.true_label == main_rows.pred_label).astype(float)
ctx = main_rows.groupby("context")["correct"].mean()
base_rows = llm[llm.condition == "llm_only"].copy()
base_rows["correct"] = (base_rows.true_label == base_rows.pred_label).astype(float)
base = base_rows.groupby("context")["correct"].mean()
ctx = pd.DataFrame({"LLM-only / Gene-function": base, "CausalCellAgent (raw p)": ctx})
ctx = ctx.loc[["exvivo", "invivo", "leukemia"]]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ctx.plot(kind="bar", ax=ax, color=["#B0B0B0", "#4C78A8"], width=0.6)
ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy"); ax.set_xlabel("Context")
ax.set_xticklabels(["Ex vivo", "In vivo", "Leukemia (held-out)"], rotation=0)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=6, padding=2)
plt.tight_layout()
plt.savefig(FIG / "fig_context_results_leakage.png", dpi=300, bbox_inches="tight")
plt.close()
print(ctx.to_string())

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"


def metrics(y, yp):
    tn = int(((y == "non_driver") & (yp == "non_driver")).sum())
    fp = int(((y == "non_driver") & (yp == "driver")).sum())
    return {
        "accuracy": accuracy_score(y, yp),
        "driver_f1": f1_score(y, yp, pos_label="driver"),
        "balanced_accuracy": balanced_accuracy_score(y, yp),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
    }


def bootstrap(pred, seed, n_boot=10000):
    rng = np.random.default_rng(seed)
    genes = pred["gene"].unique()
    by_gene = {g: pred[pred["gene"] == g] for g in genes}
    rows = []
    for _ in range(n_boot):
        chosen = rng.choice(genes, size=len(genes), replace=True)
        sample = pd.concat([by_gene[g] for g in chosen], ignore_index=True)
        rows.append(metrics(sample["true_label"], sample["pred_label"]))
    df = pd.DataFrame(rows)
    return {k: [float(df[k].quantile(0.025)), float(df[k].quantile(0.975))] for k in df.columns}


def seed_summary(files):
    rows = []
    for seed, path in files.items():
        d = pd.read_csv(path)
        d = d[d["condition"] == "agent_no_fdr_p"]
        m = metrics(d["true_label"], d["pred_label"])
        m["seed"] = seed
        rows.append(m)
    df = pd.DataFrame(rows)
    out = {
        "per_seed": df.to_dict(orient="records"),
        "mean": df[["accuracy", "driver_f1", "balanced_accuracy", "specificity"]].mean().to_dict(),
        "sd": df[["accuracy", "driver_f1", "balanced_accuracy", "specificity"]].std(ddof=1).to_dict(),
    }
    return out


def main():
    greedy = pd.read_csv(RESULTS / "leakage_p_greedy.csv")
    greedy = greedy[greedy["condition"] == "agent_no_fdr_p"]
    bootstrap_runs = {s: bootstrap(greedy, s) for s in range(5)}
    out = {
        "greedy_metrics": metrics(greedy["true_label"], greedy["pred_label"]),
        "bootstrap_ci_by_seed": bootstrap_runs,
        "bootstrap_ci_median": {
            k: np.median([bootstrap_runs[s][k] for s in range(5)], axis=0).tolist()
            for k in bootstrap_runs[0]
        },
    }
    sample_files = {s: RESULTS / f"leakage_p_sample_seed{s}.csv" for s in range(5)}
    if all(p.exists() for p in sample_files.values()):
        out["sampling_seed_stability"] = seed_summary(sample_files)
    greedy_files = {s: RESULTS / f"leakage_p_greedy_seed{s}.csv" for s in range(5)}
    if all(p.exists() for p in greedy_files.values()):
        out["greedy_seed_stability"] = seed_summary(greedy_files)
    (RESULTS / "seed_bootstrap_stability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Build the held-out leukemia context from GSE213511 leukemia annotations.

Place GSE213511_CellAnnotation_leukemia.tsv.gz in data/.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "GSE213511_CellAnnotation_leukemia.tsv.gz", sep="\t")
df["gene"] = df["Guide"].fillna("").str.split("_").str[0]
df = df[df["Mixscape"].isin(["KO", "NTC"])].copy()
df["is_target"] = (df["Clusters"] != "LSC").astype(int)
df["is_KO"] = (df["Mixscape"] == "KO").astype(int)
ntc = df[df["is_KO"] == 0]
print("cells", len(df), "NTC", len(ntc),
      "genes", df.loc[df["is_KO"] == 1, "gene"].nunique(), "target", df["is_target"].mean())

rows = []
for gene, g in df[df["is_KO"] == 1].groupby("gene"):
    if len(g) < 20:
        continue
    data = pd.concat([g, ntc], axis=0)
    try:
        model = smf.logit("is_target ~ is_KO + C(Sample) + C(Phase)", data=data).fit(disp=0, maxiter=100)
        coef = model.params.get("is_KO", np.nan)
        se = model.bse.get("is_KO", np.nan)
        p = model.pvalues.get("is_KO", np.nan)
        ci_low, ci_high = coef - 1.96 * se, coef + 1.96 * se
    except Exception:
        coef = se = p = ci_low = ci_high = np.nan
    rows.append({
        "context": "leukemia",
        "gene": gene,
        "n_ko": len(g),
        "n_ntc": len(ntc),
        "p_target_ko": g["is_target"].mean(),
        "p_target_ntc": ntc["is_target"].mean(),
        "crude_diff": g["is_target"].mean() - ntc["is_target"].mean(),
        "log_or": coef,
        "se": se,
        "p": p,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ko_profile": json.dumps(g["Clusters"].value_counts(normalize=True).to_dict()),
        "ntc_profile": json.dumps(ntc["Clusters"].value_counts(normalize=True).to_dict()),
    })

r = pd.DataFrame(rows)
r["fdr"] = multipletests(r["p"].fillna(1), method="fdr_bh")[1]
r["label"] = np.where(r["fdr"] < 0.05, "driver",
                      np.where(r["fdr"] >= 0.2, "non_driver", "ambiguous"))
r["pair_id"] = "leukemia:" + r["gene"]
r.to_csv(RESULTS / "benchmark_leukemia.csv", index=False)
print(r["label"].value_counts())

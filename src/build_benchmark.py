"""Build the ex vivo and in vivo driver/non-driver benchmark from GSE213511 annotations.

Place GSE213511_CellAnnotation_exvivo.tsv.gz and
GSE213511_CellAnnotation_invivo.tsv.gz in the data/ directory.
"""
import json
import os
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

configs = [
    {
        "name": "exvivo",
        "file": "GSE213511_CellAnnotation_exvivo.tsv.gz",
        "clusters": ["HSC", "GMP", "GMP (early)", "GMP (late)"],
        "target_prefix": "GMP",
        "covs": "C(Sample) + C(Timepoint) + C(Phase)",
    },
    {
        "name": "invivo",
        "file": "GSE213511_CellAnnotation_invivo.tsv.gz",
        "clusters": ["HSC", "GMP", "GMP (early)", "GMP (late)", "Gran.", "Gran. P", "Mono"],
        "target_prefix": ["GMP", "Gran.", "Mono"],
        "covs": "C(Sample) + C(Timepoint) + C(Phase) + C(Markers)",
    },
]

all_rows = []
for cfg in configs:
    df = pd.read_csv(DATA / cfg["file"], sep="\t")
    df["gene"] = df["Guide"].fillna("").str.split("_").str[0]
    mix = "Mixscape" if "Mixscape" in df.columns else "mixscape"
    df = df[df[mix].isin(["KO", "NTC"]) & df["Clusters"].isin(cfg["clusters"])].copy()
    if isinstance(cfg["target_prefix"], list):
        target = df["Clusters"].str.startswith(tuple(cfg["target_prefix"]))
    else:
        target = df["Clusters"].str.startswith(cfg["target_prefix"])
    df["is_target"] = target.astype(int)
    df["is_KO"] = (df[mix] == "KO").astype(int)
    ntc = df[df["is_KO"] == 0]
    print(cfg["name"], "cells", len(df), "NTC", len(ntc),
          "genes", df.loc[df["is_KO"] == 1, "gene"].nunique(), flush=True)

    rows = []
    for gene, g in df[df["is_KO"] == 1].groupby("gene"):
        if len(g) < 20:
            continue
        data = pd.concat([g, ntc], axis=0)
        try:
            model = smf.logit(f"is_target ~ is_KO + {cfg['covs']}", data=data).fit(disp=0, maxiter=100)
            coef = model.params.get("is_KO", np.nan)
            se = model.bse.get("is_KO", np.nan)
            p = model.pvalues.get("is_KO", np.nan)
            ci_low, ci_high = coef - 1.96 * se, coef + 1.96 * se
        except Exception:
            coef = se = p = ci_low = ci_high = np.nan
        rows.append({
            "context": cfg["name"],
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
    all_rows.append(r)
    print(r.sort_values("p")[["gene", "n_ko", "log_or", "p", "fdr", "label"]].head(10).to_string(index=False))

bench = pd.concat(all_rows, ignore_index=True)
bench["pair_id"] = bench["context"] + ":" + bench["gene"]
bench.to_csv(RESULTS / "benchmark_driver_vs_nondriver.csv", index=False)
print("saved", RESULTS / "benchmark_driver_vs_nondriver.csv", bench.shape)

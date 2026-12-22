import scanpy as sc, pandas as pd, numpy as np, os
BASE = __import__("pathlib").Path(__file__).resolve().parents[1]
h5 = os.path.join(BASE, "data", "GSE213511_LSK_OP0_NM_7d_1.h5")
print("reading", h5, os.path.getsize(h5), flush=True)
adata = sc.read_10x_h5(h5)
print("shape", adata.shape, flush=True)
ann = pd.read_csv(os.path.join(BASE, "data", "GSE213511_CellAnnotation_exvivo.tsv.gz"), sep="\t")
ann = ann[ann["Sample"] == "LSK_OP0_NM_7d_1"].copy()
print("annotation cells", len(ann), ann["Clusters"].value_counts().to_dict(), flush=True)
adata.obs["barcode"] = adata.obs_names.astype(str)
adata.obs["barcode_nosuffix"] = adata.obs["barcode"].str.replace(r"-\d+$", "", regex=True)
exact = len(set(adata.obs["barcode"]) & set(ann["Barcode"]))
nosuf = len(set(adata.obs["barcode_nosuffix"]) & set(ann["Barcode"]))
print("overlap exact", exact, "nosuffix", nosuf, flush=True)
key = "barcode" if exact >= nosuf else "barcode_nosuffix"
meta = ann.set_index("Barcode")[["Clusters", "Phase", "mixscape", "Guide"]]
adata.obs = adata.obs.join(meta, on=key)
print("matched", adata.obs["Clusters"].notna().sum(), flush=True)
adata = adata[adata.obs["Clusters"].notna()].copy()
# use HSC and GMP clusters only
adata = adata[adata.obs["Clusters"].isin(["HSC","GMP","GMP (early)","GMP (late)"])].copy()
adata.obs["is_gmp"] = adata.obs["Clusters"].str.startswith("GMP").astype(str)
print("cells for DE", adata.n_obs, adata.obs["is_gmp"].value_counts().to_dict(), flush=True)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.rank_genes_groups(adata, groupby="is_gmp", groups=["True"], reference="False", method="wilcoxon", pts=False)
res = sc.get.rank_genes_groups_df(adata, group="True").rename(columns={
    "names":"gene","scores":"marker_score","logfoldchanges":"marker_logfc",
    "pvals":"marker_p","pvals_adj":"marker_padj"})
res.to_csv(os.path.join(BASE,"results","exvivo_marker_genes.csv"), index=False)
print(res.head(15).to_string(index=False), flush=True)
bench = pd.read_csv(os.path.join(BASE,"results","benchmark_driver_vs_nondriver.csv"))
bench = bench[(bench.context=="exvivo") & (bench.label.isin(["driver","non_driver"]))].copy()
m = bench.merge(res, on="gene", how="left")
m.to_csv(os.path.join(BASE,"results","exvivo_benchmark_with_markers.csv"), index=False)
print("coverage", m["marker_score"].notna().mean(), "n", len(m), flush=True)
for k in [13, 20, 26, 27]:
    pred = m["marker_score"].abs().rank(ascending=False) <= k
    true = m["label"] == "driver"
    acc = (pred == true).mean()
    tp = (pred & true).sum(); fp = (pred & ~true).sum(); fn = (~pred & true).sum()
    f1 = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0
    print("marker top", k, "acc", round(acc,3), "f1", round(f1,3), "pred", int(pred.sum()), flush=True)

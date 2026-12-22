import scanpy as sc, pandas as pd, numpy as np, os, json
BASE = __import__("pathlib").Path(__file__).resolve().parents[1]
h5 = os.path.join(BASE, "data", "GSE213511_DM_Test2_NM_6d_1.h5")
print("reading", h5, os.path.getsize(h5))
adata = sc.read_10x_h5(h5)
print("shape", adata.shape)
print("var cols", list(adata.var.columns))
print("obs head", adata.obs_names[:5].tolist())
ann = pd.read_csv(os.path.join(BASE, "data", "GSE213511_CellAnnotation_leukemia.tsv.gz"), sep="\t")
ann = ann[ann["Sample"] == "DM_Test2_NM_6d_1"].copy()
print("annotation cells", len(ann), ann["Clusters"].value_counts().to_dict())
# match barcodes
adata.obs["barcode"] = adata.obs_names.astype(str)
print("overlap exact", len(set(adata.obs["barcode"]) & set(ann["Barcode"])))
# try stripping suffix
adata.obs["barcode_nosuffix"] = adata.obs["barcode"].str.replace(r"-\d+$", "", regex=True)
print("overlap nosuffix", len(set(adata.obs["barcode_nosuffix"]) & set(ann["Barcode"])))
if len(set(adata.obs["barcode"]) & set(ann["Barcode"])) >= len(set(adata.obs["barcode_nosuffix"]) & set(ann["Barcode"])):
    key, annkey = "barcode", "Barcode"
else:
    key, annkey = "barcode_nosuffix", "Barcode"
meta = ann.set_index(annkey)[["Clusters", "Phase", "Mixscape", "Guide"]]
adata.obs = adata.obs.join(meta, on=key)
print("matched", adata.obs["Clusters"].notna().sum(), "of", adata.n_obs)
print(adata.obs["Clusters"].value_counts().to_dict())
adata = adata[adata.obs["Clusters"].notna()].copy()
adata.obs["is_lsc"] = (adata.obs["Clusters"] == "LSC").astype(str)
# basic normalization
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.rank_genes_groups(adata, groupby="is_lsc", groups=["True"], reference="False", method="wilcoxon", pts=False)
res = sc.get.rank_genes_groups_df(adata, group="True").rename(columns={"names":"gene", "scores":"marker_score", "logfoldchanges":"marker_logfc", "pvals":"marker_p", "pvals_adj":"marker_padj"})
res.to_csv(os.path.join(BASE, "results", "leukemia_marker_genes.csv"), index=False)
print(res.head(20).to_string(index=False))
print("top markers by score")
top = res.reindex(res["marker_score"].abs().sort_values(ascending=False).index).head(25)
print(top[["gene","marker_score","marker_logfc","marker_padj"]].to_string(index=False))
# benchmark genes
bench = pd.read_csv(os.path.join(BASE, "results", "benchmark_leukemia_clean.csv"))
bench = bench[bench["label"].isin(["driver","non_driver"])].copy()
m = bench.merge(res, on="gene", how="left")
m.to_csv(os.path.join(BASE, "results", "leukemia_benchmark_with_markers.csv"), index=False)
print("benchmark marker coverage", m["marker_score"].notna().mean())
# marker-only top-k baseline among benchmark genes: top k by abs marker score predicted driver
for k in [13, 14, 20]:
    pred = m["marker_score"].abs().rank(ascending=False) <= k
    true = m["label"] == "driver"
    acc = (pred == true).mean()
    tp = (pred & true).sum(); fp = (pred & ~true).sum(); fn = (~pred & true).sum()
    f1 = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0
    print("marker top", k, "acc", round(acc,3), "f1", round(f1,3), "pred", int(pred.sum()))

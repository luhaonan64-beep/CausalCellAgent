"""Fetch gene-function annotations from MyGene.info.

Reads/updates data/gene_functions.json.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PATH = DATA / "gene_functions.json"


def main():
    old = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    genes = set(old)
    for filename in ["benchmark_driver_vs_nondriver.csv", "benchmark_leukemia.csv"]:
        path = DATA / filename
        if path.exists():
            genes |= set(pd.read_csv(path)["gene"].dropna().astype(str))
    genes = sorted(g for g in genes if g)
    print("total genes", len(genes), "new", len(genes) - len(old))

    for gene in genes:
        if gene in old:
            continue
        url = "https://mygene.info/v3/query?" + urllib.parse.urlencode({
            "q": f"symbol:{gene}",
            "species": "mouse",
            "size": 1,
            "fields": "symbol,name,summary,go,pathway",
        })
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = json.loads(response.read().decode())
            hits = data.get("hits", [])
            if hits:
                hit = hits[0]
                go = hit.get("go", {})
                terms = []
                if isinstance(go, dict):
                    for category in ["BP", "MF", "CC"]:
                        for term in go.get(category, []):
                            if isinstance(term, dict) and term.get("term"):
                                terms.append(term["term"])
                old[gene] = {
                    "symbol": hit.get("symbol", gene),
                    "name": hit.get("name", ""),
                    "summary": hit.get("summary", ""),
                    "go_terms": list(dict.fromkeys(terms))[:20],
                    "pathways": [],
                }
            else:
                old[gene] = {"symbol": gene, "name": "", "summary": "", "go_terms": [], "pathways": []}
        except Exception as exc:
            old[gene] = {"symbol": gene, "name": "", "summary": "", "go_terms": [], "pathways": [], "error": str(exc)}
        time.sleep(0.1)

    PATH.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", len(old))


if __name__ == "__main__":
    main()

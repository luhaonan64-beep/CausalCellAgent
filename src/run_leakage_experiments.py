"""Leakage-controlled LLM experiments for the CausalCellAgent revision.

The primary FDR-decision-blind condition receives raw p, logOR, 95% CI,
target-cell proportions, and sample size, but not FDR, the adjusted
significance statement, or the reference label. The optional raw-p-free
and FDR-conditioned conditions are leakage controls.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path(__file__).resolve().parents[1]
MODEL = BASE / "models" / "Qwen2.5-1.5B-Instruct"


def transition(context):
    return {
        "exvivo": "HSC-to-GMP transition",
        "invivo": "HSC-to-myeloid transition",
        "leukemia": "LSC-to-differentiated transition",
    }.get(context, "cell-state transition")


def evidence_text(row, include_profiles=True, include_counts=True):
    parts = [
        f"log odds ratio (logOR) = {row['log_or']:.3f}",
        f"95% CI [{row['ci_low']:.3f}, {row['ci_high']:.3f}]",
        f"target-cell proportion in KO = {row['p_target_ko']:.3f} and NTC = {row['p_target_ntc']:.3f}",
    ]
    if include_counts:
        parts.append(f"sample size: n_KO={int(row['n_ko'])}, n_NTC={int(row['n_ntc'])}")
    if include_profiles:
        parts.append(f"KO cluster profile = {row['ko_profile']}")
        parts.append(f"NTC cluster profile = {row['ntc_profile']}")
    return "; ".join(parts)


def prompt(row, condition, gene_functions, evidence_row=None):
    gene = row["gene"]
    evidence_row = evidence_row if evidence_row is not None else row
    ctx = row["context"]
    trans = transition(ctx)
    if condition in ("agent_no_fdr_stats", "agent_no_fdr_full"):
        g = gene_functions.get(gene, {})
        func = ""
        if condition == "agent_no_fdr_full":
            func = (
                f" Gene function: {g.get('name', '')}. {g.get('summary', '')} "
                f"GO terms: {'; '.join(g.get('go_terms', [])[:8])}."
            )
        return (
            f"Gene: {gene}. Context: {ctx} {trans}. "
            f"Perturbation evidence: {evidence_text(evidence_row)}.{func} "
            "Using only this evidence, is this gene a driver or non_driver of the transition? "
            "Answer one word: driver or non_driver."
        )
    if condition in ("agent_no_fdr_p", "agent_no_fdr_p_profiles",
                     "agent_no_fdr_p_masked", "agent_no_fdr_p_shuffled"):
        if condition == "agent_no_fdr_p_masked":
            gene = "[MASKED]"
        parts = [
            f"log odds ratio (logOR) = {evidence_row['log_or']:.3f}",
            f"95% CI [{evidence_row['ci_low']:.3f}, {evidence_row['ci_high']:.3f}]",
            f"raw p-value = {evidence_row['p']:.4g}",
            f"target-cell proportion in KO = {evidence_row['p_target_ko']:.3f} and NTC = {evidence_row['p_target_ntc']:.3f}",
            f"sample size: n_KO={int(evidence_row['n_ko'])}, n_NTC={int(evidence_row['n_ntc'])}",
        ]
        if condition == "agent_no_fdr_p_profiles":
            parts.append(f"KO cluster profile = {evidence_row['ko_profile']}")
            parts.append(f"NTC cluster profile = {evidence_row['ntc_profile']}")
        return (
            f"Gene: {gene}. Context: {ctx} {trans}. "
            f"Perturbation evidence: {'; '.join(parts)}. "
            "No FDR or significance statement is provided. Using only this evidence, "
            "is this gene a driver or non_driver of the transition? "
            "Answer one word: driver or non_driver."
        )
    if condition == "agent_causal":
        significant = row["fdr"] < 0.05
        effect = "significant" if significant else "not significant"
        return (
            f"Gene: {gene}. Context: {ctx} {trans}. "
            f"Perturbation evidence: the effect is {effect} "
            f"(FDR={row['fdr']:.4g}, logOR={row['log_or']:.3f}). "
            "Label: driver or non_driver? Answer one word."
        )
    if condition == "effect_ci":
        return (
            f"Gene: {gene}. Context: {ctx} {trans}. "
            f"Perturbation evidence: logOR={row['log_or']:.3f}, "
            f"95% CI=[{row['ci_low']:.3f}, {row['ci_high']:.3f}]. "
            "Is this gene a driver or non_driver? Answer one word: driver or non_driver."
        )
    raise ValueError(condition)


def parse_label(text):
    t = text.strip().lower()
    if "non_driver" in t or "non-driver" in t or "nondriver" in t:
        return "non_driver"
    if "driver" in t:
        return "driver"
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["agent_no_fdr_stats", "agent_no_fdr_full"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--out", default="leakage_predictions.csv")
    args = parser.parse_args()

    bench = pd.read_csv(BASE / "data" / "benchmark_all.csv")
    bench = bench[bench["label"].isin(["driver", "non_driver"])].reset_index(drop=True)
    if args.limit:
        bench = bench.head(args.limit)
    shuffled = bench.copy()
    for context in shuffled["context"].unique():
        idx = shuffled[shuffled["context"] == context].index
        source = idx.tolist()
        if len(source) > 1:
            for col in ["p", "log_or", "ci_low", "ci_high", "p_target_ko", "p_target_ntc", "n_ko", "n_ntc"]:
                shuffled.loc[idx, col] = bench.loc[source[1:] + source[:1], col].to_numpy()
    with open(BASE / "data" / "gene_functions.json", encoding="utf-8") as f:
        gene_functions = json.load(f)

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float32, device_map="cuda"
    )
    model.eval()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = []
    for idx, row in bench.iterrows():
        for condition in args.conditions:
            evidence_row = shuffled.loc[idx] if condition == "agent_no_fdr_p_shuffled" else None
            p = prompt(row, condition, gene_functions, evidence_row=evidence_row)
            text = tok.apply_chat_template(
                [{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False
            )
            inputs = tok(text, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=8,
                    do_sample=args.sample,
                    temperature=args.temperature if args.sample else None,
                    top_p=args.top_p if args.sample else None,
                    pad_token_id=tok.eos_token_id,
                )
            generated = tok.decode(
                output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            rows.append(
                {
                    "index": idx,
                    "context": row["context"],
                    "gene": row["gene"],
                    "true_label": row["label"],
                    "condition": condition,
                    "pred_label": parse_label(generated),
                    "raw": generated.strip()[:200],
                    "pair_id": row["pair_id"],
                    "seed": args.seed,
                    "sample": args.sample,
                }
            )
            print(idx, row["context"], row["gene"], condition, "->", rows[-1]["pred_label"], flush=True)

    out = BASE / "results" / args.out
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()

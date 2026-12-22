"""Run the local CausalCellAgent LLM conditions on the benchmark.

Example:
    python src/run_agent.py --bench benchmark_all.csv --out llm_predictions_all.csv
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("CAUSALCELLAGENT_MODEL", ROOT / "models" / "Qwen2.5-1.5B-Instruct"))


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        torch_dtype=torch.float32,
        device_map="cuda",
    )
    model.eval()
    return tok, model


def transition_text(context):
    return {
        "exvivo": "HSC-to-GMP transition",
        "invivo": "HSC-to-myeloid transition",
        "leukemia": "LSC-to-differentiated transition",
    }.get(context, "cell-state transition")


def build_prompt(row, gene_functions, condition):
    gene = row["gene"]
    context = row["context"]
    transition = transition_text(context)
    if condition == "llm_only":
        return (
            f"Gene: {gene}. Context: {context} {transition}. "
            "Based only on the gene name, is this gene a driver or non_driver? "
            "Answer one word: driver or non_driver."
        )
    g = gene_functions.get(gene, {})
    func = f"Function: {g.get('name', '')}. {g.get('summary', '')} GO terms: {'; '.join(g.get('go_terms', [])[:8])}."
    if condition == "gene_function":
        return (
            f"Gene: {gene}. Context: {context} {transition}. {func} "
            "Based on function alone, is this gene a driver or non_driver? "
            "Answer one word: driver or non_driver."
        )
    if condition == "agent_causal":
        significant = row["fdr"] < 0.05
        effect = "significant" if significant else "not significant"
        return (
            f"Gene: {gene}. Context: {context} {transition}. "
            f"Perturbation evidence: the effect is {effect} "
            f"(FDR={row['fdr']:.4g}, logOR={row['log_or']:.3f}). "
            "Label: driver or non_driver? Answer one word."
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
    parser.add_argument("--bench", default="benchmark_all.csv")
    parser.add_argument("--out", default="llm_predictions_all.csv")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    bench_path = Path(args.bench)
    if not bench_path.is_absolute():
        bench_path = ROOT / "data" / bench_path
    bench = pd.read_csv(bench_path)
    bench = bench[bench["label"].isin(["driver", "non_driver"])].copy().reset_index(drop=True)
    if args.limit:
        bench = bench.head(args.limit)

    with open(ROOT / "data" / "gene_functions.json", encoding="utf-8") as f:
        gene_functions = json.load(f)

    tokenizer, model = load_model()
    rows = []
    for idx, row in bench.iterrows():
        for condition in ["llm_only", "gene_function", "agent_causal"]:
            prompt = build_prompt(row, gene_functions, condition)
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            rows.append({
                "index": idx,
                "context": row["context"],
                "gene": row["gene"],
                "true_label": row["label"],
                "condition": condition,
                "pred_label": parse_label(generated),
                "raw": generated.strip()[:200],
                "pair_id": row.get("pair_id", f"{row['context']}:{row['gene']}"),
            })
            print(idx, row["context"], row["gene"], condition, "->", rows[-1]["pred_label"], flush=True)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / "results" / out_path
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("saved", out_path)


if __name__ == "__main__":
    main()

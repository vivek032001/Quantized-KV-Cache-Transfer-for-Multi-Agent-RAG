"""Judge Agreement Rate (JAR) between text baseline and cache conditions.

NOTE ON NAMING: this metric was reported as "JCR" in earlier tables, but it is
greedy-decoding *agreement with the text baseline*, not sampling consistency.
For the paper call this JAR and reserve JCR for run_jcr_sampling.py output.
For confidence intervals and McNemar tests use analyze_significance.py.
"""
import argparse
import json
import pandas as pd
from pathlib import Path

def calculate_jcr(text_file, compare_file):
    if not text_file.exists() or not compare_file.exists():
        return None
    
    with open(text_file) as f:
        text_data = {json.loads(l)['q']: json.loads(l)['decision'] for l in f if 'decision' in json.loads(l)}
    with open(compare_file) as f:
        comp_rows = [json.loads(l) for l in f if 'decision' in json.loads(l)]
    
    agreements = 0
    total = 0
    for r in comp_rows:
        if r['q'] in text_data:
            if r['decision'] == text_data[r['q']]:
                agreements += 1
            total += 1
    
    return agreements / total if total > 0 else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/rescue_runs",
                    help="Directory containing run_condition.py JSONL outputs")
    ap.add_argument("--out", default="results/tables/rescue_jcr_comparison.csv")
    args = ap.parse_args()
    base_dir = Path(args.runs_dir)
    results = []

    models = ["Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2-7B-Instruct"]
    datasets = ["hotpot_qa", "natural_questions"]
    ks = [10, 20, 50, 100]

    for dataset in datasets:
        for model in models:
            for k in ks:
                text_file = base_dir / f"text_{dataset}_{model}_k{k}_n500_seed42.jsonl"
                fp16_file = base_dir / f"fp16_{dataset}_{model}_k{k}_n500_seed42.jsonl"
                int4_file = base_dir / f"int4_{dataset}_{model}_k{k}_n500_seed42.jsonl"
                
                jcr_fp16 = calculate_jcr(text_file, fp16_file)
                jcr_int4 = calculate_jcr(text_file, int4_file)
                
                if jcr_fp16 is not None:
                    results.append({
                        "Model": model,
                        "Dataset": dataset,
                        "K": k,
                        "Condition": "FP16 (Biased)",
                        "JCR": jcr_fp16
                    })
                if jcr_int4 is not None:
                    results.append({
                        "Model": model,
                        "Dataset": dataset,
                        "K": k,
                        "Condition": "INT4 (Rescue)",
                        "JCR": jcr_int4
                    })

    df = pd.DataFrame(results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()

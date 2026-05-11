import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
from src.agents.evaluator import run_evaluator_text
from src.agents.generator import run_generator
from src.model_loader import set_model_id

def score_faithfulness(question, docs, answer):
    """
    Uses the Evaluator Agent's logic to score faithfulness.
    Returns 1 if 'YES' (faithful), 0 if 'NO' (hallucination).
    """
    # We use the 'run_evaluator_text' which checks if answer is supported by docs
    res = run_evaluator_text(question, docs, answer_to_eval=answer)
    return 1.0 if res["decision"] == "YES" else 0.0

def analyze():
    set_model_id("meta-llama/Meta-Llama-3-8B-Instruct")
    conditions = ["text_k100", "fp16_k100", "int4_k100"]
    n_eval = 30 # Scoring 30 samples per condition
    
    final_results = []

    for cond in conditions:
        file = Path(f"results/stress_test/{cond}_Meta-Llama-3-8B-Instruct.jsonl")
        if not file.exists(): continue
        
        print(f"Scoring Faithfulness for {cond}...")
        samples = []
        with open(file, "r") as f:
            for i, line in enumerate(f):
                if i >= n_eval: break
                samples.append(json.loads(line))
        
        scores = []
        for s in tqdm(samples):
            # If the model rejected it, it's 100% faithful (didn't hallucinate)
            if "i don't know" in s["pred"].lower() or s["decision"] == "NO":
                scores.append(1.0)
            else:
                score = score_faithfulness(s["q"], s["docs"], s["pred"])
                scores.append(score)
        
        avg_faith = sum(scores) / len(scores)
        final_results.append({
            "Condition": cond,
            "Faithfulness (0-1)": avg_faith,
            "Sample Size": n_eval
        })

    df = pd.DataFrame(final_results)
    print("\n=== Multi-Agent Faithfulness Report ===")
    print(df)
    df.to_csv("results/tables/faithfulness_report_final.csv", index=False)

if __name__ == "__main__":
    analyze()

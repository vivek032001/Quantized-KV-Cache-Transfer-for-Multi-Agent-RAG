import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def load_data(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def analyze_faithfulness():
    conditions = ["text_k100", "fp16_k100", "int4_k100"]
    summary = []

    for cond in conditions:
        file = Path(f"results/stress_test/{cond}_Meta-Llama-3-8B-Instruct.jsonl")
        if not file.exists():
            continue
        
        data = load_data(file)
        
        # Calculate Faithfulness based on the Agent's own Evaluation Decision
        # In our graph, 'decision' is the Evaluator's verdict.
        # rejection_rate = % of times the model (or evaluator) said NO
        # approve_rate = % of times the model said YES
        
        total = len(data)
        rejected = sum(1 for x in data if x.get("decision") == "NO" or "i don't know" in str(x.get("pred", "")).lower())
        approved = total - rejected
        
        # Of the approved ones, how many were actually 'Exact Matches' to the gold?
        correct_and_approved = sum(1 for x in data if x.get("em", 0) > 0 and x.get("decision") == "YES")
        
        summary.append({
            "Condition": cond,
            "Total Samples": total,
            "Rejection Rate": f"{(rejected/total)*100:.1f}%",
            "Approval Rate": f"{(approved/total)*100:.1f}%",
            "Grounded Accuracy": f"{(correct_and_approved/total)*100:.1f}%"
        })

    df = pd.DataFrame(summary)
    print("\n--- Multi-Agent Faithfulness & Groundedness Report ---")
    print(df)
    df.to_csv("results/tables/groundedness_report.csv", index=False)

if __name__ == "__main__":
    analyze_faithfulness()

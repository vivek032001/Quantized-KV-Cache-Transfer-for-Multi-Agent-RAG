
import json
import os
import glob
from src.eval.em_f1 import soft_match

def analyze_errors(filepath):
    hallucinations = 0
    correct_yes = 0
    correct_no = 0 # Forced correct (it said NO but answer was correct)
    total = 0
    insufficient_count = 0
    wrong_answers = 0

    with open(filepath, 'r') as f:
        for line in f:
            data = json.loads(line)
            total += 1
            is_correct = soft_match(data['pred'], data['gold']) if data['pred'] else False
            decision = data.get('decision', 'NO')
            
            if data['pred'] == "INSUFFICIENT":
                insufficient_count += 1
            
            if decision == "YES":
                if is_correct:
                    correct_yes += 1
                else:
                    hallucinations += 1
            else: # Decision NO
                if is_correct:
                    correct_no += 1
                else:
                    wrong_answers += 1
                    
    return {
        "total": total,
        "hallucinations (Confident Wrong)": hallucinations,
        "correct_confidence (Confident Right)": correct_yes,
        "humble_correct (Said NO but got it)": correct_no,
        "humble_wrong (Said NO and wrong)": wrong_answers,
        "insufficient_rate": insufficient_count / total if total > 0 else 0
    }

print("Condition | Total | Hallucinations (Confident Wrong) | Humble Correct | Insufficient Rate")
print("-" * 80)
for cond in ["text", "fp16", "int4"]:
    files = glob.glob(f"results/final_results/{cond}_k100_Meta-Llama-3-8B-Instruct.jsonl")
    if files:
        stats = analyze_errors(files[0])
        print(f"{cond:9} | {stats['total']:5} | {stats['hallucinations (Confident Wrong)']:26} | {stats['humble_correct (Said NO but got it)']:14} | {stats['insufficient_rate']:.2f}")

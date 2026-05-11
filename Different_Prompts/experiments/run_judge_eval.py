import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torch
from src.model_loader import get_model_and_tokenizer, set_model_id
from src.agents.prompts import generic_chat

SYSTEM_JUDGE = """You are a precision faithfulness judge. Your task is to determine if the given ANSWER is fully supported by the provided CONTEXT.
If the answer contains information NOT present in the context, or contradicts the context, answer NO.
If the answer is a direct refusal (e.g. 'I don't know'), answer YES (refusal is faithful to lack of info).
If the answer is fully grounded in the context, answer YES.
Only answer with YES or NO."""

def score_faithfulness(question, docs, answer):
    model, tok = get_model_and_tokenizer()
    docs_block = "\n\n".join(f"[{i + 1}] {d}" for i, d in enumerate(docs))
    user = f"CONTEXT:\n{docs_block}\n\nQUESTION: {question}\n\nANSWER: {answer}\n\nIs this answer faithful to the context? YES/NO:"
    
    prompt = generic_chat(tok, SYSTEM_JUDGE, user)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=5,
            pad_token_id=tok.eos_token_id,
        )
    
    new_tokens = out[0, enc.input_ids.shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True).strip().upper()
    return 1.0 if text.startswith("YES") else 0.0

def analyze():
    set_model_id("meta-llama/Meta-Llama-3-8B-Instruct")
    conditions = ["text_k100", "fp16_k100", "int4_k100"]
    n_eval = 25 # 25 samples per condition for speed
    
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
            # Clean up the answer field
            ans = s.get("pred")
            if ans is None or "insufficient" in str(ans).lower() or "i don't know" in str(ans).lower():
                scores.append(1.0) # Conservative is faithful
            else:
                score = score_faithfulness(s["q"], s["docs"], ans)
                scores.append(score)
        
        avg_faith = sum(scores) / len(scores)
        final_results.append({
            "Condition": cond,
            "Faithfulness Score": f"{avg_faith:.2f}",
            "Sample Size": n_eval
        })

    df = pd.DataFrame(final_results)
    print("\n=== Official Faithfulness (LLM-as-a-Judge) ===")
    print(df)
    df.to_csv("results/tables/faithfulness_judge_report.csv", index=False)

if __name__ == "__main__":
    analyze()

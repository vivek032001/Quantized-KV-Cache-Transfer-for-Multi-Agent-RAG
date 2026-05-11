import json
import pandas as pd
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

import os
os.environ["HF_HOME"] = "/scratch/aql6062/.cache/huggingface"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/scratch/aql6062/.cache/sentence_transformers"

def run_official_ragas():
    # ABSOLUTE PATH to the local model found via search
    model_path = "/scratch/aql6062/NLP/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
    
    print(f"Loading judge from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        local_files_only=True
    )
    
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=100,
        do_sample=False
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_community.embeddings import HuggingFaceEmbeddings
    
    llm = LangchainLLMWrapper(langchain_llm=HuggingFacePipeline(pipeline=pipe))
    emb = LangchainEmbeddingsWrapper(embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))

    # In newer RAGAS, we pass the llm and embeddings to the metrics
    faithfulness.llm = llm
    answer_relevancy.llm = llm
    answer_relevancy.embeddings = emb

    conditions = ["text_k100", "fp16_k100", "int4_k100"]
    all_ragas_results = []

    # Use a small subset (10 samples) for the first run to ensure it works
    # We can increase this once we confirm success
    n_samples = 10 

    for cond in conditions:
        file = Path(f"results/stress_test/{cond}_Meta-Llama-3-8B-Instruct.jsonl")
        if not file.exists(): continue
        
        print(f"Evaluating {cond} with RAGAS...")
        data = []
        with open(file, "r") as f:
            for i, line in enumerate(f):
                if i >= n_samples: break
                ex = json.loads(line)
                data.append({
                    "question": ex["q"],
                    "contexts": [ex["docs"][0]] if ex["docs"] else ["No context provided."],
                    "answer": ex["pred"] if ex["pred"] else "I don't know.",
                    "ground_truth": ex["gold"]
                })
        
        dataset = Dataset.from_list(data)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
        )
        
        # Aggregate results
        df_res = result.to_pandas()
        mean_scores = df_res.mean(numeric_only=True).to_dict()
        mean_scores["condition"] = cond
        all_ragas_results.append(mean_scores)

    final_df = pd.DataFrame(all_ragas_results)
    print("\n=== Official RAGAS Evaluation Results ===")
    print(final_df)
    final_df.to_csv("results/tables/ragas_official_report.csv", index=False)

if __name__ == "__main__":
    run_official_ragas()

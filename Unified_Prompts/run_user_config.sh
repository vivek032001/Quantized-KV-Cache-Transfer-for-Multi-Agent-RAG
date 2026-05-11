#!/bin/bash
# run_user_config.sh

# Load environment variables
if [ -f .env ]; then
    source .env
fi

# Activate environment
source /scratch/aql6062/miniconda3/etc/profile.d/conda.sh
conda activate rag_env

MODELS=(
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "Qwen/Qwen2-7B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
    "google/gemma-2-9b-it"
)

DATASETS=("hotpot_qa" "nq_open")
CONDITIONS=("text" "fp16" "int4")
KS=(10 20 50 100)

N=500

for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for k in "${KS[@]}"; do
            # Special check for NQ index
            if [ "$dataset" == "nq_open" ] && [ ! -d "data/faiss_index" ]; then
                echo "WARNING: Skipping nq_open for $model: data/faiss_index not found."
                continue
            fi

            for condition in "${CONDITIONS[@]}"; do
                echo "=========================================="
                echo "Running: Model=$model, Dataset=$dataset, Condition=$condition, k=$k, n=$N"
                echo "=========================================="
                # Run with timeout or similar if needed, but here we just run
                python -m experiments.run_condition \
                    --model "$model" \
                    --dataset "$dataset" \
                    --condition "$condition" \
                    --k "$k" \
                    --n $N \
                    --seed 42
            done
        done
    done
done

# Score results
mkdir -p results/tables
python -m experiments.score_runs --in results/runs --out results/tables/user_config_results.csv

echo "=========================================="
echo "All runs completed!"
echo "Summary table available at results/tables/user_config_results.csv"
echo "=========================================="

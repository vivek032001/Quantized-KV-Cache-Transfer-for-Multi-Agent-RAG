#!/bin/bash
set -e

# Models to test
MODELS=(
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "Qwen/Qwen2.5-1.5B-Instruct"
    "google/gemma-2-2b-it"
)

# Datasets to test
DATASETS=("hotpot_qa") # NQ requires a local FAISS index, 2Wiki has Hub errors

# Conditions
CONDITIONS=("text" "fp16" "int4")

N=100 # Scaling up to 100 per model/dataset/condition

echo "=========================================="
echo "Starting Scaling Experiments"
echo "Models: ${MODELS[@]}"
echo "Datasets: ${DATASETS[@]}"
echo "=========================================="

source .env
source /scratch/aql6062/miniconda3/etc/profile.d/conda.sh
conda activate rag

for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for condition in "${CONDITIONS[@]}"; do
            echo "------------------------------------------"
            echo "Running: Model=$model, Dataset=$dataset, Condition=$condition"
            echo "------------------------------------------"
            python -m experiments.run_condition \
                --model "$model" \
                --dataset "$dataset" \
                --condition "$condition" \
                --n $N \
                --seed 42
        done
    done
done

echo "=========================================="
echo "Scaling Experiments Finished!"
echo "Generating consolidated table..."
python -m experiments.score_runs --in results/runs --out results/tables/scaling_results.csv
echo "=========================================="

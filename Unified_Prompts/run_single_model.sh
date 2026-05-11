#!/bin/bash
# run_single_model.sh
# Usage: ./run_single_model.sh <model_name> <gpu_id>

MODEL=$1
GPU=$2

# Load environment
if [ -f .env ]; then
    source .env
fi
source /scratch/aql6062/miniconda3/etc/profile.d/conda.sh
conda activate rag_env

DATASETS=("hotpot_qa" "natural_questions") # Fixed name
CONDITIONS=("text" "fp16" "int4")
KS=(10 20 50 100)
N=500

for dataset in "${DATASETS[@]}"; do
    for k in "${KS[@]}"; do
        for condition in "${CONDITIONS[@]}"; do
            echo "=========================================="
            echo "START: Model=$MODEL, Dataset=$dataset, Condition=$condition, k=$k, GPU=$GPU"
            echo "=========================================="
            
            python -m experiments.run_condition \
                --model "$MODEL" \
                --dataset "$dataset" \
                --condition "$condition" \
                --k "$k" \
                --n "$N" \
                --gpu "$GPU" \
                --seed 42
            
            echo "DONE: Model=$MODEL, Dataset=$dataset, Condition=$condition, k=$k"
        done
    done
done

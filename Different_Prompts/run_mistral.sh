#!/bin/bash

MODELS=(
    "mistralai/Mistral-7B-Instruct-v0.3"
)

# Document counts (k) to test
KS=(10 50 100)

for MODEL in "${MODELS[@]}"; do
    echo "=========================================="
    echo "Starting Stress Test for $MODEL"
    echo "=========================================="
    
    # Run the stress test with 500 samples
    /scratch/aql6062/miniconda3/envs/rag/bin/python -m experiments.stress_test \
        --model "$MODEL" \
        --n 500 \
        --ks "${KS[@]}"
done

# Run final scoring
/scratch/aql6062/miniconda3/envs/rag/bin/python -m experiments.score_runs \
    --in results/stress_test \
    --out results/tables/stress_test_results.csv

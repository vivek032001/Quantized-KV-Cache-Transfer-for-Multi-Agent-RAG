#!/bin/bash
set -e

# Load environment variables
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

PYTHON_BIN="/scratch/aql6062/miniconda3/envs/rag/bin/python"

MODELS=(
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
)

for MODEL in "${MODELS[@]}"; do
    echo "=========================================="
    echo "Starting Stress Test for $MODEL"
    echo "=========================================="
    # Scaling to 500 samples per config with 5 max iterations
    $PYTHON_BIN -m experiments.stress_test --model "$MODEL" --n 500 --ks 10 50 100
done

echo "All Stress Tests Finished!"
$PYTHON_BIN -m experiments.score_runs --in results/stress_test --out results/tables/stress_test_results.csv

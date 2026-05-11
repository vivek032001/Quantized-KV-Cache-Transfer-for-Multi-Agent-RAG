#!/bin/bash
# run_parallel.sh in original repo

# Load and Export environment variables
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# Ensure worker script is executable
chmod +x run_single_model.sh

MODELS=(
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "Qwen/Qwen2-7B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
    "Qwen/Qwen2.5-7B-Instruct"
)

GPUS=(0 1 2 3)

echo "=========================================="
echo "Starting Parallel Multi-Agent RAG Runs (Original Repo)"
echo "=========================================="

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    gpu="${GPUS[$i]}"
    
    echo "[GPU $gpu] Launching $model..."
    # We use conda run to ensure environment
    nohup conda run --no-capture-output -n rag_env ./run_single_model.sh "$model" "$gpu" > "experiments_gpu${gpu}.log" 2>&1 &
    
    sleep 5
done

echo "=========================================="
echo "Original benchmark launched!"
echo "=========================================="

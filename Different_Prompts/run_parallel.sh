#!/bin/bash
# run_parallel.sh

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
echo "Starting Parallel Multi-Agent RAG Runs"
echo "=========================================="

for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    gpu="${GPUS[$i]}"
    
    echo "[GPU $gpu] Launching $model..."
    nohup ./run_single_model.sh "$model" "$gpu" > "experiments_gpu${gpu}.log" 2>&1 &
    
    # Optional: short sleep to prevent race conditions during initial downloads
    sleep 2
done

echo "=========================================="
echo "All 4 models launched on 4 GPUs!"
echo "Monitor logs: experiments_gpu{0,1,2,3}.log"
echo "=========================================="

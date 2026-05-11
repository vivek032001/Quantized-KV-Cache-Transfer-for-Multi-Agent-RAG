#!/bin/bash
# run_rescue_parallel.sh in QKVCache folder

# Load environment variables
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Ensure worker script is executable
chmod +x run_single_model.sh

# Conditions to run in parallel
CONDITIONS=("text" "fp16" "int4" "int4")
GPUS=(0 1 2 3)
MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
N=500
K=10 # Paper setup focus on 2 docs, but we use k=10 to match your sweep

echo "=========================================="
echo "Launching Parallel RESCUE Experiments"
echo "=========================================="

for i in "${!CONDITIONS[@]}"; do
    cond="${CONDITIONS[$i]}"
    gpu="${GPUS[$i]}"
    
    echo "[GPU $gpu] Launching Rescue Mode=$cond..."
    # We use a different log naming to distinguish from the standard run
    nohup conda run -n rag_env python -m experiments.run_condition \
        --model "$MODEL" \
        --condition "$cond" \
        --n $N \
        --gpu "$gpu" \
        --k $K \
        --dataset "hotpot_qa" \
        --out "results/rescue_runs" \
        > "rescue_gpu${gpu}_${cond}.log" 2>&1 &
    
    sleep 5 # Stagger loading to avoid CPU/Bus bottlenecks
done

echo "=========================================="
echo "All Rescue experiments launched!"
echo "Monitor logs: rescue_gpu*.log"
echo "=========================================="

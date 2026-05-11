#!/bin/bash
# continue_all.sh

# Load environment
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

MODELS=(
    "meta-llama/Meta-Llama-3-8B-Instruct"
    "Qwen/Qwen2-7B-Instruct"
    "mistralai/Mistral-7B-Instruct-v0.3"
    "Qwen/Qwen2.5-7B-Instruct"
)
GPUS=(0 1 2 3)
DATASETS=("hotpot_qa" "natural_questions")
CONDITIONS=("text" "fp16" "int4")
KS=(10 20 50 100)
N=500

# 1. Base Benchmark Continuation
echo "Checking Base Benchmark Progress..."
for i in "${!MODELS[@]}"; do
    model="${MODELS[$i]}"
    gpu="${GPUS[$i]}"
    
    (
        for ds in "${DATASETS[@]}"; do
            for cond in "${CONDITIONS[@]}"; do
                for k in "${KS[@]}"; do
                    # Match filename format in run_condition.py
                    # {condition}_{dataset}_{model_name_safe}_k{k}_n{n}_seed{seed}.jsonl
                    model_safe=$(echo $model | sed 's/\//-/g')
                    filename="results/runs/${cond}_${ds}_${model_safe}_k${k}_n${N}_seed42.jsonl"
                    
                    if [ -f "$filename" ] && [ $(wc -l < "$filename") -ge $N ]; then
                        # Already done
                        continue
                    fi
                    
                    echo "[GPU $gpu] Base | $model | $ds | $cond | k=$k"
                    conda run --no-capture-output -n rag_env python -m experiments.run_condition \
                        --model "$model" \
                        --dataset "$ds" \
                        --condition "$cond" \
                        --k "$k" \
                        --n "$N" \
                        --gpu "$gpu" \
                        --seed 42 >> "experiments_gpu${gpu}.log" 2>&1
                done
            done
        done
    ) &
done

# 2. Rescue Experiment Continuation (Running on GPU 3 which is the fastest)
echo "Launching Rescue Rerun (Llama 8B) on GPU 3..."
(
    cd /scratch2/aql6062/QKVCache
    # Clear failed results
    rm -rf results/rescue_runs/*.jsonl
    
    RESCUE_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
    RESCUE_CONDITIONS=("text" "fp16" "int4")
    RESCUE_KS=(10 20 50 100)
    RESCUE_GPU=3
    
    for cond in "${RESCUE_CONDITIONS[@]}"; do
        for k in "${RESCUE_KS[@]}"; do
            echo "[GPU $RESCUE_GPU] Rescue | $cond | k=$k"
            conda run --no-capture-output -n rag_env python -m experiments.run_condition \
                --model "$RESCUE_MODEL" \
                --condition "$cond" \
                --k "$k" \
                --n "$N" \
                --gpu "$RESCUE_GPU" \
                --dataset "hotpot_qa" \
                --out "results/rescue_runs" >> "rescue_gpu3.log" 2>&1
        done
    done
) &

echo "=========================================="
echo "Continuation started!"
echo "Check experiments_gpu{0,1,2}.log and QKVCache/rescue_gpu3.log"
echo "=========================================="

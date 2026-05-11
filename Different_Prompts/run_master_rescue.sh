#!/bin/bash
# run_master_rescue.sh in QKVCache repo

# Load and Export environment variables
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

RESCUE_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
CONDITIONS=("text" "fp16" "int4")
DOC_COUNTS=(10 20 50 100)
GPUS=(0 1 2 3) 
N=500

echo "=========================================="
echo "Launching Distributed Rescue for $RESCUE_MODEL"
echo "=========================================="

for i in "${!CONDITIONS[@]}"; do
    cond="${CONDITIONS[$i]}"
    gpu="${GPUS[$i]}"
    
    (
        for k in "${DOC_COUNTS[@]}"; do
            echo "[GPU $gpu] Rescue | $cond | K=$k"
            nohup conda run --no-capture-output -n rag_env python -m experiments.run_condition \
                --model "$RESCUE_MODEL" \
                --condition "$cond" \
                --n $N \
                --gpu "$gpu" \
                --k "$k" \
                --dataset "hotpot_qa" \
                --out "results/rescue_runs" \
                > "rescue_${gpu}_${cond}_k${k}.log" 2>&1 &
            
            sleep 10
        done
    ) &
done

echo "=========================================="
echo "Rescue variations distributed! (GPU 0: Text, GPU 1: FP16, GPU 2: INT4)"
echo "=========================================="

#!/bin/bash
# run_master_mechanism.sh
#
# Mechanism sweep: regenerates text/fp16/int4 (so they gain the new per-decision
# margin fields) and adds the matched-magnitude noise controls (gauss_matched,
# dropout_matched). Feeds experiments/analyze_mechanism.py (Q1 matched-noise,
# Q2 fragility).
#
# NOTE: K is a structural no-op in the cross-candidate evaluator (decisions are
# identical across K=10/20/50/100 — verified), so we run ONLY k=10. That cuts the
# sweep 4x vs run_master_rescue.sh. See docs/04_known_issues.md §2.
#
# Distribution: one (model,dataset,condition) job per cell, round-robined across
# GPUs into SEQUENTIAL per-GPU queues (one ~8B model loaded per GPU at a time to
# avoid OOM); the queues themselves run in parallel.

set -u

# Make conda available inside this (non-interactive) script so `conda run` works.
source /scratch/aql6062/miniconda3/etc/profile.d/conda.sh

# Load and export environment variables (HF_TOKEN, etc.)
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# Models/conditions/datasets default to the full matrix but can be overridden
# with space-separated env vars (e.g. to re-run a single model after a fix):
#   MECH_MODELS="Qwen/Qwen2-7B-Instruct" MECH_CONDITIONS="fp16 int4 gauss_matched dropout_matched" bash run_master_mechanism.sh
if [ -n "${MECH_MODELS:-}" ]; then read -ra MODELS <<< "$MECH_MODELS"; else
    MODELS=(
        "meta-llama/Meta-Llama-3-8B-Instruct"
        "mistralai/Mistral-7B-Instruct-v0.3"
        "Qwen/Qwen2-7B-Instruct"
    )
fi
if [ -n "${MECH_DATASETS:-}" ]; then read -ra DATASETS <<< "$MECH_DATASETS"; else
    DATASETS=("hotpot_qa" "natural_questions")
fi
# Core set. Add "int8" for the dose-response point (roadmap §3).
if [ -n "${MECH_CONDITIONS:-}" ]; then read -ra CONDITIONS <<< "$MECH_CONDITIONS"; else
    CONDITIONS=("text" "fp16" "int4" "gauss_matched" "dropout_matched")
fi
GPUS=(0 1 2 3)
N=500
K=10
OUT="results/rescue_runs"
CONDA_ENV="rag_env"

# Build the flat job list.
JOBS=()
for model in "${MODELS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        for cond in "${CONDITIONS[@]}"; do
            JOBS+=("${model}|${ds}|${cond}")
        done
    done
done

NUM_GPUS=${#GPUS[@]}
echo "=================================================================="
echo "Mechanism sweep: ${#JOBS[@]} jobs (n=$N, k=$K) across ${NUM_GPUS} GPUs"
echo "Conditions: ${CONDITIONS[*]}"
echo "=================================================================="

mkdir -p "$OUT"

# One subshell per GPU; each runs its assigned jobs SEQUENTIALLY.
for gi in "${!GPUS[@]}"; do
    gpu="${GPUS[$gi]}"
    (
        for j in "${!JOBS[@]}"; do
            if (( j % NUM_GPUS == gi )); then
                IFS='|' read -r model ds cond <<< "${JOBS[$j]}"
                short=$(basename "$model")
                log="mech_gpu${gpu}_${cond}_${short}_${ds}.log"
                echo "[GPU $gpu] $cond | $short | $ds -> $log"
                conda run --no-capture-output -n "$CONDA_ENV" python -m experiments.run_condition \
                    --model "$model" \
                    --condition "$cond" \
                    --dataset "$ds" \
                    --n "$N" \
                    --k "$K" \
                    --gpu "$gpu" \
                    --out "$OUT" \
                    > "$log" 2>&1
            fi
        done
        echo "[GPU $gpu] queue complete."
    ) &
done

wait

echo "=================================================================="
echo "All mechanism runs complete. Now analyze:"
echo "  conda run -n $CONDA_ENV python -m experiments.analyze_mechanism"
echo "  conda run -n $CONDA_ENV python -m experiments.analyze_rescue_corrected"
echo "=================================================================="

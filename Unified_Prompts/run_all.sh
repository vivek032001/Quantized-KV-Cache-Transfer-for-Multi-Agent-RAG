#!/bin/bash
set -e  # Exit immediately if any command fails

echo "======================================="
echo "Starting Multi-Agent RAG KV Experiments"
echo "======================================="

# Ensure environment variables (like HF_TOKEN and Cache directories) are loaded
if [ -f .env ]; then
    echo "[1/5] Sourcing .env file..."
    source .env
else
    echo "Warning: .env file not found. Make sure HF_TOKEN is exported!"
fi

# Ensure conda environment is active
# Note: Users might run this from inside the conda env already, 
# but this is a safeguard to ensure the correct path is used.
source /scratch/aql6062/miniconda3/etc/profile.d/conda.sh
conda activate rag

echo "[2/5] Running Main Experiments (n=500)"
for condition in text fp16 int4; do
    echo "  -> Running condition: ${condition}"
    python -m experiments.run_condition \
        --condition ${condition} \
        --dataset hotpot_qa \
        --n 500 \
        --seed 42
done

echo "[3/5] Running Blocksize Ablation"
# This will run NF4 with blocksizes 64 and 128
python -m experiments.ablate_blocksize

echo "[4/5] Running Document Count (k) Ablation"
# This will run with different retriever 'k' values {1, 3, 5, 8}
python -m experiments.ablate_doc_count

echo "[5/5] Scoring all runs and generating tables"
# Ensure the output directory exists
mkdir -p results/tables

python -m experiments.score_runs \
    --in results/runs \
    --out results/tables/main.csv

echo "======================================="
echo "All experiments finished successfully!"
echo "Results compiled in results/tables/main.csv"
echo "======================================="

# Unified Prompts: Experimental Variation

This directory contains the codebase for an **Experimental Variation** we tested: a Homogeneous Architecture. In this setup, the Multi-Agent RAG pipeline uses the same (or highly unified) foundational prompt structures for both the Retriever and the Evaluator, rather than the distinct adversarial prompts used in our base proof-of-concept.

## Objective
The primary goal of this variation is to see if unifying the prompts improves the overall system's raw performance when transferring KV-cache. We measure:
- **Accuracy**: Exact Match (EM) and F1 scores across different datasets (HotpotQA, Natural Questions) in an end-to-end setting.
- **Efficiency**: Token throughput, generation latency, and peak VRAM usage.
- **Scaling**: How accuracy and latency scale as the retrieval parameter $K$ increases from 10 to 100 ("Lost in the Middle" phenomenon).

## Code Structure
- **`src/agents/`**: Contains the core logic for the Retriever, Evaluator, and Generator agents.
- **`src/kv_cache/`**: Contains the logic for extracting, splicing, and quantizing (NF4/INT4) the transformer hidden states via `bitsandbytes`.
- **`src/orchestration/graph.py`**: A `langgraph` state machine that manages the flow of context and cache between the agents.
- **`experiments/run_condition.py`**: The main entry point to run a benchmark sweep over a specific model, dataset, $K$ value, and cache condition (`text`, `fp16`, `int4`).

## Experimental Conditions
1. **`text`**: The standard baseline. The Evaluator re-prefills all retrieved documents from scratch.
2. **`fp16`**: Full-precision cache transfer. The Retriever's cache is passed directly to the Evaluator.
3. **`int4`**: Quantized cache transfer. The KV-cache is quantized to 4-bit and dequantized before being used by the Evaluator, simulating a low-bandwidth transfer.

## How to Run the Code
- **Launch a Benchmark Sweep**: Run `bash run_parallel.sh` or `bash continue_all.sh` to automatically loop through models, datasets, and K-values across all available GPUs.
- **Run a Specific Condition**: Execute `python -m experiments.run_condition --condition <text|fp16|int4> --model <model_name> --dataset <hotpot_qa|natural_questions> -k <10|20|50|100>`
- **Generate Final Tables**: Run `python -m experiments.score_runs` to process the JSONL outputs into aggregated CSV files.

## Where to View Outputs and Latest Tables
- **Raw Outputs**: As the code runs, it generates line-by-line JSON objects stored in the `results/runs/` directory (e.g., `fp16_hotpot_qa_Meta-Llama-3-8B-Instruct_k10_n500_seed42.jsonl`). Each line contains the Exact Match, F1, latency, and VRAM for a single question.
- **The Latest Table**: The definitive, final aggregated results for this variation are located in **`results/tables/final_base_scores.csv`**. This table contains the final end-to-end RAG baseline metrics.

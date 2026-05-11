# Different Prompts: Base Proof of Concept

This directory contains the foundational **Base Paper Method** for our project. It serves as the primary proof of concept that transferring KV-cache between agents works effectively, while also isolating and proving the existence of "Retriever-Induced Attention Blindness."

## Objective
The primary goal here is to establish the baseline viability of KV-cache transfer and to prove that an Evaluator agent's decisions can be hijacked by the pre-computed attention states inherited from the Retriever. We test whether injecting stochastic noise via **INT4 Quantization** acts as a "Rescue Mechanism" to break this bias.

## Methodology: The Adversarial Probe
This is a heterogeneous setup where the Evaluator is given a highly skeptical `SYSTEM_CRITICAL_JUDGE` prompt, different from the Retriever.

We utilize a **Cross-Candidate Interaction** strategy during evaluation:
1. **Candidate A (Distractor)**: Provided to the Judge as a transferred **KV-Cache slice**.
2. **Candidate B (Gold Answer)**: Appended to the Judge's context as **Raw Text**.

We measure **Judge Consistency Rate (JCR)**: *Does the judge make the same decision when both passages are pure text, compared to when the distractor is a cached memory?*

## Key Metrics
- **JCR (Judge Consistency Rate)**: The percentage of time the cached mode agrees with the `text` baseline.
- **Approve Rate**: Measures the inherent skepticism of the model (e.g., Qwen 2 is highly skeptical, Llama 3 is highly trusting).

## Code Structure Highlights
- **`src/orchestration/graph.py`**: Implements the mixed-mode cache splicing (`run_evaluator_cross`).
- **`experiments/run_condition.py`**: Executes the cross-candidate probes.
- **`experiments/calc_jcr.py`**: A dedicated script to pair pure-text runs with `fp16`/`int4` runs and compute the JCR consistency drop/recovery.

## How to Run the Code
- **Launch a Rescue Sweep**: Run `bash run_master_rescue.sh` to run the parallel distributed execution of the rescue methodology across all GPUs.
- **Calculate Judge Consistency**: After runs finish, execute `python experiments/calc_jcr.py` to pair pure-text runs with `fp16`/`int4` runs and compute the consistency drops.

## Where to View Outputs and Latest Tables
- **Raw Outputs**: JSONL files for each model/condition are generated in `results/rescue_runs/`.
- **The Latest Tables**: The fully aggregated matrices containing JCR, EM, Latency, and Approve Rates across K=10 to K=100 are located at:
  - **`results/tables/final_consolidated_master_K100_v3.csv`** (Complete Master Matrix)
  - **`results/tables/NQ_FULL_CONSOLIDATED.csv`** (Natural Questions specific subset)

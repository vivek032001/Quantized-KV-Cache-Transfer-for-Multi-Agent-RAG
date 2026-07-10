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

## Experimental Conditions
- **`text`**: Baseline — the judge re-prefills both candidates as raw text.
- **`fp16`**: The cached candidate's KV slice is transferred verbatim (biased).
- **`int4`**: The slice goes through an NF4 quantize→dequantize round-trip before splicing (the rescue).
- **`noise`**: Control — additive Gaussian noise whose per-tensor std is matched to the NF4 round-trip error. Distinguishes "any calibrated noise rescues" from "quantization structure matters".

## Key Metrics (naming matters — do not conflate)
- **JAR (Judge Agreement Rate)**: How often a cached mode agrees with the `text` baseline under greedy decoding (`calc_jcr.py`, `analyze_significance.py`). Earlier tables called this "JCR".
- **JCR (Judge Consistency Rate)**: Per-question modal-decision stability across repeated samples at temperature > 0 (`run_jcr_sampling.py`).
- **Bias energy**: Continuous influence measure — Bernoulli KL between the judge's P(YES) under text vs cached conditions, from the `decision_probs` field every run now logs (`analyze_bias_energy.py`).
- **Approve Rate**: Measures the inherent skepticism of the model (e.g., Qwen 2 is highly skeptical, Llama 3 is highly trusting).

## Mechanism Ablations
- **Swap control** (`--cache-candidate b`): cache the runner-up instead of the top doc. If the bias follows the cached candidate, decisions must shift the opposite way.
- **K/V targeting** (`--rescue-target {kv,k,v}`): perturb only keys (where attention goes) or only values (what is read out).
- **Layer-selective rescue** (`--rescue-layers "0-7"`): rescue only a layer band to localize the bias.
- **Attention-mass probe** (`experiments/probe_attention.py`): per-layer attention mass from the decision token onto cached-doc vs text-doc spans. Requires a fresh process (loads the model with eager attention).

## Code Structure Highlights
- **`src/orchestration/graph.py`**: Implements the mixed-mode cache splicing (`run_evaluator_cross`).
- **`src/kv_cache/quantizer.py`**: NF4 round-trip, selective (K/V, per-layer) rescue, matched-Gaussian noise control.
- **`experiments/run_condition.py`**: Executes the cross-candidate probes (all conditions and ablation flags).
- **`experiments/calc_jcr.py`**: Pairs pure-text runs with cached runs and computes JAR.
- **`experiments/analyze_significance.py`**: Exact McNemar tests on decision flips + bootstrap CIs — use this for any claim of a difference between conditions.
- **`experiments/analyze_bias_energy.py`**: Continuous KL-based influence analysis (needs runs produced by this branch; older JSONLs lack `decision_probs`).

## How to Run the Code
- **Launch a Rescue Sweep**: Run `bash run_master_rescue.sh` to run the parallel distributed execution of the rescue methodology across all GPUs.
- **Run one condition/ablation**: `python -m experiments.run_condition --condition noise --cache-candidate b --rescue-target k --rescue-layers 0-7 --n 500`
- **Calculate Judge Agreement (JAR)**: `python -m experiments.calc_jcr --runs-dir results/rescue_runs`
- **Sampling JCR**: `python -m experiments.run_jcr_sampling --condition fp16 --source <run.jsonl> --temperature 0.7`
- **Significance tests**: `python -m experiments.analyze_significance --text <text.jsonl> --conditions <fp16.jsonl> <int4.jsonl> <noise.jsonl>`
- **Attention probe**: `python -m experiments.probe_attention --source <run.jsonl> --condition fp16 --n 100`

**Note on `--k`**: in cross-candidate mode the judge only ever sees candidates A and B, so `k` affects the rerank pool and generator context but NOT the judge input. Do not report a k-sweep of judge metrics from this pipeline.

**Note on weights**: `configs/base.yaml` now defaults to bf16 weights (`load_in_4bit: false`). 4-bit weights confound the cache-precision manipulation; only enable on small GPUs and report it.

## Where to View Outputs and Latest Tables
- **Raw Outputs**: JSONL files for each model/condition are generated in `results/rescue_runs/`.
- **The Latest Tables**: The fully aggregated matrices containing JCR, EM, Latency, and Approve Rates across K=10 to K=100 are located at:
  - **`results/tables/final_consolidated_master_K100_v3.csv`** (Complete Master Matrix)
  - **`results/tables/NQ_FULL_CONSOLIDATED.csv`** (Natural Questions specific subset)

# Quantized KV-Cache Transfer for Multi-Agent RAG

This repository hosts a collaborative research project investigating **Attention Blindness** in Multi-Agent Retrieval-Augmented Generation (RAG) systems. Specifically, we explore how transferring the hidden KV-cache states from a Retriever to an Evaluator (Judge) agent can induce a "memory infection," biasing the judge's decisions. 

To mitigate this, we propose and evaluate **INT4 KV-cache transfer as a stochastic noise regularizer (Rescue Mechanism)**, which helps the judge recover consistency without requiring expensive re-prefilling of context.

## Repository Structure

Because this project was split among three collaborators testing different aspects of the hypothesis, the codebase is divided into three distinct environments:

1. **`Different_Prompts/`** (Base Proof of Concept)
   - **Methodology**: The foundational "Base Paper Method" that acts as the primary proof of concept. The Evaluator uses a highly skeptical, adversarial `SYSTEM_CRITICAL_JUDGE` prompt, distinct from the Retriever's prompt.
   - **Focus**: Establishing that KV-cache transfer works successfully in a multi-agent setting. It proves the Attention Blindness phenomenon using Cross-Candidate Interaction (splicing the distractor's KV-cache while providing the gold answer as raw text) and measures **Judge Consistency Rate (JCR)** to quantify the INT4 rescue effect.

2. **`Unified_Prompts/`** (Experimental Variation)
   - **Methodology**: An experimental variation we tested where both the Retriever and the Evaluator use the *same foundational prompt* (Homogeneous Architecture). 
   - **Focus**: Testing if unifying the prompt context optimizes end-to-end RAG system accuracy (Exact Match / F1) and operational efficiency (Latency/VRAM scaling), while evaluating the "Lost in the Middle" effect as retrieval depth ($K$) increases.

3. **`Different_Prompts_Ragas_Faithfulness/`**
   - **Methodology**: Identical adversarial prompt setup as `Different_Prompts` (the base method), but specifically hooked into the **Ragas Evaluation Framework**.
   - **Focus**: Measuring advanced LLM-as-a-judge metrics, specifically **Faithfulness** and **Answer Relevance**, to see how cache transfer and quantization noise affect hallucination and factual grounding.

## Datasets Used

This project evaluates the RAG system using two standard benchmarks to measure different vectors of attention bias:
- **[HotpotQA](https://huggingface.co/datasets/hotpot_qa)**: A dataset with multi-hop questions requiring reasoning over multiple Wikipedia articles. Used to test the model's ability to retain focus across complex distractor contexts.
- **[Natural Questions (NQ)](https://huggingface.co/datasets/google-research-datasets/natural_questions)**: Open-domain questions from Google Search logs. Used to measure the severity of Attention Blindness when the system encounters highly variable, real-world queries.

## Publication Branch (`paper-improvements`)

Ongoing work toward publication lives on the `paper-improvements` branch and extends `Different_Prompts/` with:

- **Correctness fixes**: NF4 consistency in the rescue path, RoPE re-rotation sign fix (+ ground-truth test), bf16 weights by default (removes the weight-quantization confound).
- **New controls**: a matched-Gaussian `noise` condition (is the rescue quantization-specific or just calibrated noise?) and a swap control (`--cache-candidate b`) that tests whether the bias follows the cached candidate.
- **Mechanism ablations**: K-only/V-only rescue (`--rescue-target`), layer-selective rescue (`--rescue-layers`), and an attention-mass probe (`experiments/probe_attention.py`).
- **Statistics**: exact McNemar + bootstrap CIs (`analyze_significance.py`) and a continuous KL-based "bias energy" measure (`analyze_bias_energy.py`).
- **Metric naming**: text-vs-cache agreement is now **JAR**; **JCR** is reserved for temperature>0 sampling consistency (`run_jcr_sampling.py`).

See **`PAPER_PLAN.md`** for the full experiment matrix, known issues with earlier tables, and the publication roadmap.

## Quick Start
Each folder acts as its own self-contained experimental environment with its own set of execution scripts (e.g., `run_parallel.sh`, `run_master_rescue.sh`). 

Please navigate to the specific directory and read its local `README.md` for detailed instructions on the codebase structure, how to launch the data sweeps, and where to find the aggregated results.

# Different Prompts with Ragas: Faithfulness Evaluation

This directory mirrors the adversarial, heterogeneous prompt architecture found in the base `Different_Prompts` proof of concept, but it is specifically dedicated to evaluating the outputs using the **Ragas (Retrieval Augmented Generation Assessment)** framework.

## Objective
While JCR (Judge Consistency Rate) tells us if the model's internal logic was hijacked, Ragas tells us how that hijacked logic affects the final generated output. 

We aim to measure if **FP16 KV-Cache Transfer** increases hallucinations and reduces factual grounding, and whether **INT4 Stochastic Rescue** can mitigate these specific failure modes.

## Methodology
The pipeline runs the Cross-Candidate Interaction setup (distractor cache + gold text) with the adversarial `SYSTEM_CRITICAL_JUDGE` prompt. However, instead of stopping at the binary YES/NO decision, it pipes the final generator outputs into the Ragas evaluator.

### Key Ragas Metrics Analyzed:
1. **Faithfulness**: Does the generated answer stay grounded in the provided context, or does the cached distractor cause the model to hallucinate facts outside the provided text?
2. **Answer Relevance**: How directly does the generated answer address the original query, and does the cache noise degrade the semantic relevance of the output?

## Setup
The standard requirements apply, but you must ensure you have set an OpenAI API key for the Ragas LLM-as-a-judge backend:
```bash
export OPENAI_API_KEY=sk-xxx
```

## Code Structure Highlights
- **`src/eval/ragas_runner.py`**: The core evaluation module integrating the Ragas library to compute Faithfulness and Answer Relevance metrics.
- **`experiments/run_condition.py`**: The entry point for the sweeps.
- **`experiments/score_runs.py`**: Extended to utilize the Ragas framework, piping the generated answers through `evaluate_faithfulness_relevance`.

## How to Run the Code
- **Launch a Faithfulness Sweep**: Run `python -m experiments.run_condition --condition <text|fp16|int4>` to run the baseline generations.
- **Run Ragas Evaluation**: Run `python -m experiments.score_runs` (which invokes `ragas_runner.py`) to process the generations through the LLM-as-a-judge Faithfulness pipeline.

## Where to View Outputs and Latest Tables
- **Raw Outputs**: Initial generation JSONL files are stored in `results/runs/`. Ragas-specific evaluation logs (like `ragas_diag.log`) and raw Ragas JSON objects are stored in `results/ragas_runs/` (or the base `results/` folder depending on the execution script).
- **The Latest Tables**: Once the Ragas evaluation is completed, the aggregated Faithfulness and Answer Relevance CSV reports will be saved to **`results/tables/`**.

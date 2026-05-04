# Mitigating Inherited Attention Bias in Multi-Agent RAG via Quantized KV Cache Transfer

A 4-agent RAG system (Query Rewriter → Retriever → Evaluator → Generator) that compares three inter-agent communication protocols:

1. **text** — Re-prefill on every hop (slow baseline, accurate).
2. **fp16** — Pass full-precision KV cache between Retriever and Evaluator (fast, but causes Inherited Attention Bias).
3. **int4** — Pass NF4-quantized KV cache; quantization noise scrubs Retriever's attention outliers (fast AND accurate; this is the contribution).

## Setup

Requires CUDA. Tested on RTX 3090/4090/A5000 (24GB).

```bash
# 1) PyTorch with CUDA 12.1
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

# 2) Everything else
pip install -r requirements.txt

# 3) Hugging Face token (Llama-3 is gated)
export HF_TOKEN=hf_xxx
huggingface-cli login

# 4) (Optional) OpenAI key for RAGAS judge
export OPENAI_API_KEY=sk-xxx
```

## Quick start

```bash
# Sanity: NF4 round-trip + canary splice test
pytest tests/ -v

# Smoke run: 5 examples in each condition
for c in text fp16 int4; do
  python -m experiments.run_condition --condition $c --n 5
done

# Score
python -m experiments.score_runs --in results/runs --out results/tables/main.csv
```

## Project layout

```
configs/         # base + per-condition YAML
src/
  model_loader.py
  kv_cache/      # extractor, quantizer (NF4), injector
  retrieval/     # FAISS + BGE-small
  agents/        # rewriter, retriever, evaluator, generator + prompts
  orchestration/ # LangGraph state + StateGraph
  eval/          # EM/F1, RAGAS, JCR, latency/VRAM probes
  utils/
experiments/     # run_condition.py is the entry point
tests/           # injector position canary lives here — run first
results/{runs,tables,figures}/
```

## Headline experiments

```bash
# n=500 HotpotQA, all conditions
for c in text fp16 int4; do
  python -m experiments.run_condition --condition $c --dataset hotpot_qa --n 500 --seed 42
done

# Ablations (week 5)
python -m experiments.ablate_blocksize     # NF4 blocksize {32, 64, 128}
python -m experiments.ablate_doc_count     # k = {1, 3, 5, 8}
```

## See also

- Plan: `/Users/vivekg/.claude/plans/so-i-want-to-lucky-hejlsberg.md`
- Critical canary test: `tests/test_injector_positions.py` — must pass before any other result is meaningful.

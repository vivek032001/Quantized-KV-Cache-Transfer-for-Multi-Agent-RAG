# 2. Methodology and Setup

## 2.1 The agent pipeline

Orchestrated as a LangGraph state machine (`src/orchestration/graph.py`):

```
rewrite  →  retrieve  →  evaluate  →  ┬─ YES ──────────────→ generate → END
                            ▲          └─ NO & iters<max ──→ rewrite (repair loop)
                            └──────────────────────────────────┘
```

- **Rewriter** (`run_rewriter`): rewrites the question into a standalone dense-retrieval query.
- **Retriever** (`run_retriever`): retrieves/reranks passages; in `fp16`/`int4` it
  *also* prefills Candidate A and extracts its KV-cache slice.
- **Evaluator** (`run_evaluator_text` / `run_evaluator_cross`): emits the YES/NO
  relevance decision. This is where bias is measured.
- **Generator** (`run_generator`): produces the final answer **from the passage text**
  (see §2.6 — the gate decision does not feed the generator, which is why EM/F1 is
  insensitive).

`MAX_ITERS = 2` repair loops; routing in `route_after_eval`.

## 2.2 KV-cache mechanics (the core engineering)

Files: `src/kv_cache/{extractor,quantizer,injector}.py`.

1. **Extract** (`extract_span`): slice the `[start, end)` token range out of every
   layer of the retriever's `DynamicCache`, producing a `KVSlice` with per-layer
   tensors shaped `(batch, n_kv_heads, span_len, head_dim)`.
2. **Quantize (int4 only)** (`apply_quantization_rescue` / `quantize_slice`): block-wise
   NF4 quantize each layer's K and V via bitsandbytes (`blocksize=64`, the QLoRA
   default), then dequantize back to bf16. The round-trip error is the "noise."
3. **Re-rotate** (`rerotate_slice`): the slice was prefilled at one absolute position
   but is reused at the evaluator's (different) prefix length. Llama-3 bakes absolute
   position into the cache via RoPE, so the slice's keys are re-rotated by
   `shift = new_offset - old_offset`. **This is the single most bug-prone step**
   (per the source comment, "70% of bugs live here").
4. **Splice** (`build_spliced_cache`): concatenate the (re-rotated, possibly
   quantized) doc slice onto the right of the evaluator's freshly-prefilled prefix
   cache, per layer.
5. **Position IDs** (`make_position_ids`): the spliced cache spans
   `[0, prefix_len + doc_len)`, so the EVAL_TAIL tokens must start at
   `prefix_len + doc_len`.

> **Note on two quantize paths.** `quantizer.py` contains both a `KVSlice`-based
> `quantize_slice`/`dequantize_slice` (with byte accounting) and a simpler tuple-based
> `apply_quantization_rescue` that the evaluator actually calls. They are functionally
> equivalent NF4 round-trips. See [04_known_issues.md](04_known_issues.md) §4.

## 2.3 Models

Three 7–8B instruction-tuned chat models, all loaded NF4 (`load_in_4bit`) for VRAM:

- `meta-llama/Meta-Llama-3-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `Qwen/Qwen2-7B-Instruct`

(Earlier runs in `results/runs/` also include `Qwen2.5-7B-Instruct` and `gemma-2-9b-it`,
but these are not in the final consolidated tables.)

All agents share one model instance (singleton loader in `src/model_loader.py`) —
KV-caches are tied to a specific `(W_K, W_V)`, so cross-model transfer is impossible.

## 2.4 Datasets

- **HotpotQA** (`distractor` config): multi-hop questions; the 10 distractor
  paragraphs become the candidate pool. Easier for the judge — distractors are
  topically related to the gold.
- **Natural Questions** (`nq_open`): open-domain real-world queries. Harder, noisier;
  this is where bias turns out to be largest.

n = 500 examples per cell, seed 42.

## 2.5 Conditions and decoding

- Conditions: `text`, `fp16`, `int4` (see [01](01_overview_and_hypothesis.md) §1.2).
- Evaluator decoding: **greedy, temperature 0.0** in the production runs
  (`run_condition.py`). Decision parsed as YES if the generation starts with "YES".
- A separate temperature-0.7, 5-rep JCR path exists in `src/eval/jcr.py` (modal
  consistency), distinct from the file-vs-file JCR in `calc_jcr.py` actually used for
  the tables.

> **Caveat on "stochastic":** at temperature 0 the decode is deterministic. The `int4`
> condition's perturbation comes entirely from **deterministic dequantization error**
> in the cache, not from sampling. Calling it a "stochastic noise regularizer" is
> imprecise at temp 0 — it is a fixed, input-dependent perturbation. Running the
> rescue at temp > 0 (roadmap §2) would make the "stochastic" framing literal.

## 2.6 Why EM/F1 is insensitive

The generator answers from **retrieved passage text**, regardless of the judge's
YES/NO. So cache bias changes the *gate decision* but not the *final answer text* —
EM/F1 are nearly flat (±0.01) across all three conditions. The judge **decision** is
the real dependent variable here; EM/F1 should be treated as a sanity check, not the
outcome. Roadmap §7 proposes routing the gate into the answer so accuracy becomes
responsive.

## 2.7 Key config (`Different_Prompts/configs/base.yaml`)

```yaml
model:      { name: Meta-Llama-3-8B-Instruct, dtype: bfloat16, load_in_4bit: true, attn_implementation: sdpa }
retrieval:  { embed_model: BAAI/bge-small-en-v1.5, top_k: 5 }
eval:       { max_new_tokens: 64, temperature: 0.0, jcr_temperature: 0.7, jcr_n_reps: 5 }
generation: { max_new_tokens: 128, temperature: 0.0 }
orchestration: { max_iters: 2 }
seed: 42
```

## 2.8 How to reproduce

```bash
cd Different_Prompts

# 1. Run one condition (writes results/runs/<...>.jsonl)
python -m experiments.run_condition --condition int4 --model meta-llama/Meta-Llama-3-8B-Instruct \
    --dataset natural_questions -k 10 --n 500 --seed 42

# 2. Full distributed sweep across GPUs
bash run_master_rescue.sh

# 3. Score raw runs → tables
python -m experiments.score_runs --in results/rescue_runs --out results/tables/main.csv

# 4. Corrected, significance-tested rescue analysis (no GPU needed)
python -m experiments.analyze_rescue_corrected
```

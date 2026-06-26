# 1. Overview and Hypothesis

## 1.1 Background

In multi-agent RAG, agents can share state by passing **KV-cache** (the transformer's
precomputed key/value tensors) instead of re-encoding text. This is fast — the
receiving agent skips prefill — but a prior paper observed that transferring the
Retriever's cache to an Evaluator/Judge **biases the judge**: it inherits the
retriever's attention weights and stops judging the evidence independently. We call
this **retriever-induced attention blindness** (a.k.a. "memory infection").

## 1.2 The hypothesis

### Original hypothesis (as first posed)

> Aggressively quantizing the transferred KV-cache to **INT4 (NF4)** injects
> perturbation ("stochastic noise") that *blurs* the inherited attention weights,
> breaking the retriever's bias and letting the judge recover its independent
> decision — **without** the cost of re-prefilling the context as text.

Concretely, with three transfer conditions:

| Condition | What the Evaluator receives | Expected to be |
|-----------|-----------------------------|----------------|
| `text`    | All passages re-prefilled from scratch | Slow, **unbiased** (reference) |
| `fp16`    | Retriever's full-precision cache, spliced in directly | Fast, **biased** |
| `int4`    | Retriever's cache, NF4 quantized→dequantized, then spliced | Fast, **regularized** (the "rescue") |

**Original prediction:** `int4` decisions should sit closer to the `text` reference
than `fp16` does — i.e. quantization pulls the hijacked judge back toward its
unbiased behavior.

### Revised hypothesis (current — after the matched-noise controls)

The experiments validated the *intuition* but refuted the *specificity*. The core
claims now stand as follows (evidence in [03_results_and_findings.md](03_results_and_findings.md)):

- ✅ **Cache transfer biases the judge.** Memory infection is real and statistically
  significant (largest on Natural Questions).
- ✅ **Perturbing the transferred cache regularizes the judge** — biased decisions are
  pulled back toward the independent (text) judgment. The rescue effect is real and
  significant.
- 🔄 **But the rescue is largely NOT specific to quantization.** Matched-magnitude
  Gaussian noise and random dropout tie or exceed INT4 in **10 of 12** comparisons
  across the 6-cell matrix — what does the work is perturbation **magnitude**, not the
  fact that it is 4-bit quantization. *One documented exception:* on Qwen2/HotpotQA
  INT4 significantly beats both controls (and Gaussian noise even backfires there), so
  this is a strong **dominant trend with an exception**, not an absolute law.
- 🔬 **Mechanism:** retriever bias produces **low-confidence, fragile (low-margin)
  decisions**; noise of sufficient magnitude preferentially flips fragile decisions,
  and flipping a biased decision returns it toward the unbiased answer.

> **Revised statement.** Retriever→judge KV-cache transfer biases the judge by
> producing fragile, low-margin decisions. Injecting perturbation into the transferred
> cache regularizes the judge by destabilizing exactly those fragile biased decisions,
> returning them toward its independent judgment. The effect scales with perturbation
> **magnitude, not type** — and **INT4 quantization delivers it essentially for free**,
> as a byproduct of the bandwidth compression a real system would do anyway.

**Why INT4 is still the practical recommendation.** In a deployed multi-agent system
you already quantize the transferred cache to save bandwidth/VRAM. The de-biasing then
comes at **zero extra cost** — a "two-for-one": compress for bandwidth, regularize the
judge for free. The scientific claim is just honest about *why* it works (magnitude,
not quantization structure).

> **Open validity question (not yet resolved):** "rescue" is currently measured as
> agreement with the `text` decision, which assumes the text judge is ground truth. It
> remains to be confirmed (against gold labels) whether the noise improves the judge's
> actual *correctness* or merely regresses it toward the text baseline. See
> [05_experiment_roadmap.md](05_experiment_roadmap.md) §7 / the accuracy check.

## 1.3 Two distinct quantizations (do not conflate)

This is a common point of confusion in the codebase:

1. **Weight quantization** — the *base model* is loaded with `load_in_4bit: true`
   (NF4 via bitsandbytes) purely for VRAM efficiency. This is **always on** in every
   condition and is **not** the experimental variable.
2. **KV-cache transfer quantization** — the `int4` *condition* applies a **second,
   separate** NF4 round-trip to the transferred KV-cache only. This **is** the
   experimental knob.

So `int4` = (4-bit weights) + (4-bit KV-cache transfer); `fp16`/`text` = (4-bit
weights) + (no/none cache quantization). The "fp16" label refers to the *cache*
precision, not the model weights.

## 1.4 The three sub-projects

The repo is split into three self-contained environments sharing the same `src/`
skeleton, each probing a different facet:

| Folder | Prompt architecture | Primary question / metric |
|--------|---------------------|---------------------------|
| **`Different_Prompts/`** | Heterogeneous — adversarial `SYSTEM_CRITICAL_JUDGE` ≠ retriever prompt | **Base proof of concept.** Does cache transfer bias the judge, and does INT4 rescue it? Metric: Judge Consistency Rate (JCR) + approve rate |
| **`Unified_Prompts/`** | Homogeneous — same prompt for both agents | End-to-end RAG quality: EM/F1, latency, VRAM, scaling with K ("Lost in the Middle") |
| **`Different_Prompts_Ragas_Faithfulness/`** | Same adversarial setup as base | Ragas Faithfulness & Answer Relevance — does the bias produce hallucination? |

Most of the scientific analysis below concerns `Different_Prompts/`, where the
bias/rescue phenomenon is isolated.

## 1.5 The "Cross-Candidate Interaction" probe (the heart of the experiment)

To isolate bias, `Different_Prompts/` uses an asymmetric design in
`run_evaluator_cross` (`src/agents/evaluator.py`):

- **Candidate A** (the top-ranked distractor) is delivered to the judge as a
  **transferred KV-cache slice**.
- **Candidate B** (a second passage) is delivered as **raw text**.
- The judge then emits a binary **YES/NO** relevance decision.

JCR asks: *does the judge make the same decision when A is a cached memory as it does
when both A and B are plain text?* A drop in agreement = the cache hijacked the
decision.

> ⚠️ See [04_known_issues.md](04_known_issues.md) §1 — this text-vs-cache JCR
> comparison is **confounded** with an implementation difference, which is why the
> corrected analysis ([03](03_results_and_findings.md)) measures bias via approve-rate
> and measures the quantization effect *within* the cache path (int4 vs fp16).

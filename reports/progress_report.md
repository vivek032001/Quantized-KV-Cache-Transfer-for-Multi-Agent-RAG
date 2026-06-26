# Quantized KV-Cache Transfer for Multi-Agent RAG — Progress Report

**Project:** Retriever-induced attention blindness in multi-agent RAG, and whether
INT4 KV-cache quantization rescues the judge.
**Status:** Mechanism experiments complete (6-cell matrix); hypothesis reframed by the evidence.
**Date:** June 2026

> This report is a self-contained summary for discussion. Full detail, derivations, and
> reproduction instructions live in [`docs/`](../docs/README.md). Figures are in
> [`reports/figures/`](figures/).

---

## 1. Executive summary

We set out to test a published claim — that transferring a Retriever agent's KV-cache
to an Evaluator/Judge agent **biases the judge** ("attention blindness" / memory
infection) — and our own idea that **aggressively quantizing that cache to INT4 would
break the bias** (a cheap "rescue" that avoids re-prefilling text).

After a 6-cell study (3 models × 2 datasets, n=500 each), with matched-magnitude noise
controls and per-decision confidence logging, the findings are:

1. **Memory infection is real and significant** (5 of 6 cells, McNemar *p* < 0.05),
   largest on Natural Questions.
2. **The "rescue" is real and statistically robust** — perturbing the transferred cache
   moves the judge's hijacked decisions back toward its independent (text) judgment
   (net-repair +0.09 to +0.41, all *p* < 0.05).
3. **But the rescue is NOT specific to quantization.** Gaussian noise and random dropout
   *of the same magnitude* tie or beat INT4 in **10 of 12** comparisons. What matters is
   the perturbation **magnitude, not the fact that it is quantization** — with one
   documented exception (Qwen2/HotpotQA).
4. **Mechanism (universal, 6/6 cells):** retriever bias produces **fragile, low-confidence
   decisions**; noise preferentially flips fragile decisions; flipping a biased decision
   returns it toward the unbiased answer.

**Reframed thesis:** *Perturbation magnitude regularizes a hijacked judge by destabilizing
its fragile biased decisions. INT4 is valuable not because quantization is uniquely
de-biasing, but because it delivers this regularization **for free**, as a byproduct of
the bandwidth compression a real multi-agent system would already do.*

---

## 2. Background and motivation

In multi-agent RAG, agents can share state by passing **KV-cache** (precomputed key/value
tensors) instead of re-encoding text — fast, because the receiver skips prefill. A prior
paper observed that this transfer **biases** a downstream judge: it inherits the
retriever's attention state and stops evaluating evidence independently.

Our hypothesis: injecting noise into the transferred cache via **INT4 (NF4) quantization**
would "blur" the inherited attention and break the bias, at near-zero cost.

To isolate the effect we use a **Cross-Candidate Interaction** probe: the top distractor
(Candidate A) is delivered to the judge as a **cached slice**, while a second passage
(Candidate B) is delivered as **raw text**. We then ask whether the judge's YES/NO
relevance decision changes relative to an all-text baseline.

---

## 3. Experimental setup

| Item | Value |
|------|-------|
| Models | Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2-7B-Instruct (all NF4 weights) |
| Datasets | HotpotQA (distractor), Natural Questions (`nq_open`) |
| Examples | n = 500 per cell, seed 42, greedy decoding |
| Transfer conditions | `text` (re-prefill, unbiased reference), `fp16` (cache as-is, biased), `int4` (NF4 cache round-trip) |
| Noise controls | `gauss_matched`, `dropout_matched` — perturb the fp16 cache to the **same MSE** as INT4 |
| Metrics | **bias** = approve(fp16) − approve(text); **net_repair** = (fraction of biased decisions flipped back to text) − (fraction of clean decisions broken); **margin** = P(YES) − P(NO) at the decision token |

Statistics: McNemar's test on paired decisions; 95% CIs by percentile bootstrap (5000
resamples). Note: the retrieval depth K is a **structural no-op** in this probe (the judge
only ever sees Candidate A/B), verified empirically — so all runs use K=10.

---

## 4. Results

### 4.1 Memory infection is real and significant

Cache transfer significantly shifts the judge's approval rate away from the unbiased text
baseline in 5 of 6 cells (all but Mistral/HotpotQA). The effect is **largest on Natural
Questions** and is **model-specific in direction** — it makes Llama/Qwen *more* approving
and Mistral *less* approving.

![Bias per cell](figures/fig1_bias.png)

| Model | Dataset | bias (fp16−text) [95% CI] | McNemar |
|-------|---------|---------------------------|---------|
| Llama-3 | HotpotQA | +0.136 [+0.096, +0.178] | *** |
| Llama-3 | NQ | **+0.384** [+0.338, +0.430] | *** |
| Mistral | HotpotQA | +0.004 [−0.026, +0.034] | ns |
| Mistral | NQ | **−0.294** [−0.344, −0.242] | *** |
| Qwen2 | HotpotQA | +0.050 [+0.006, +0.096] | * |
| Qwen2 | NQ | −0.038 [−0.064, −0.012] | ** |

### 4.2 The rescue is real — but governed by magnitude, not quantization

Perturbing the cache produces a statistically significant **net_repair** in every cell.
The decisive test is whether INT4 outperforms *matched-magnitude* Gaussian/dropout noise.
It largely does **not**: across the 12 comparisons, **7 are indistinguishable, 3 favor the
controls, and 2 favor INT4** (both Qwen2/HotpotQA, where Gaussian noise even goes negative).

![net_repair by noise type](figures/fig2_netrepair_by_noise.png)

| Model | Dataset | int4 | gauss | dropout | int4 − gauss [95% CI] |
|-------|---------|-----:|------:|--------:|------------------------|
| Llama-3 | HQ | +0.086 | +0.064 | +0.034 | +0.022 [−0.040, +0.087] (tie) |
| Llama-3 | NQ | +0.096 | +0.222 | +0.409 | −0.126 [−0.205, −0.048] (noise wins) |
| Mistral | HQ | +0.145 | +0.165 | +0.305 | −0.020 [−0.138, +0.098] (tie) |
| Mistral | NQ | +0.111 | +0.052 | +0.134 | +0.059 [−0.019, +0.139] (tie) |
| Qwen2 | HQ | +0.242 | −0.112 | +0.071 | **+0.354 [+0.191, +0.517] (INT4 wins)** |
| Qwen2 | NQ | +0.410 | +0.256 | +0.249 | +0.154 [−0.046, +0.352] (tie) |

So "magnitude not type" is a **strong dominant trend with one exception** (Qwen2/HotpotQA),
not an absolute law.

### 4.3 Mechanism: noise destabilizes fragile, low-confidence decisions

The mechanism holds in **all 6 cells**: biased ("infected") decisions have systematically
**lower confidence margin** than clean ones, and the noise's flip-rate rises monotonically
as the margin shrinks.

![Fragility mechanism](figures/fig3_fragility.png)

This is *why* the rescue works without "knowing" about bias: the cache barely tips a
fragile decision, so the same fragility makes it easy for noise to tip it back — and on a
binary decision, tipping a biased one necessarily lands on the unbiased answer.

---

## 5. Interpretation

| Claim | Verdict |
|-------|---------|
| Cache transfer biases the judge | ✅ Confirmed (5/6 significant, large on NQ) |
| Perturbing the cache regularizes the judge | ✅ Confirmed (net_repair significant, 6/6) |
| INT4 *specifically* de-biases vs. equal-magnitude noise | 🔄 Mostly no (10/12 tie/lose); one exception |
| Mechanism = noise flipping fragile low-margin decisions | ✅ Confirmed (6/6) |

The original instinct ("add noise to break the bias") was correct; the assumption that
quantization is *special* was not. INT4 remains the right engineering choice because it is
free — you quantize for bandwidth anyway and get de-biasing as a side effect.

---

## 6. Limitations and open questions

1. **Correctness vs. agreement.** "net_repair" measures movement toward the *text* decision,
   which we treat as the unbiased reference — but text may not be ground truth. We have not
   yet checked, against gold labels, whether the noise improves the judge's *actual
   correctness* or merely regresses it toward the text baseline. **This is the most important
   validity check before publishing.**
2. **One magnitude point.** The controls are matched only to INT4's MSE. We have not traced
   the full **dose-response curve** (net_repair vs. perturbation magnitude), which would
   confirm the magnitude law and test whether the Qwen2/HotpotQA exception sits off a common
   curve.
3. **Single seed; greedy decoding.** One seed per cell; the "stochastic" framing is only
   literal at temperature > 0.
4. **EM/F1 insensitive.** The generator answers from passage text regardless of the gate, so
   end-task accuracy is flat across conditions — the judge *decision* is the real DV.

---

## 7. Future directions (prioritized)

1. **Accuracy validity check (highest priority).** Re-score the judge's YES/NO against gold
   relevance labels (HotpotQA supporting facts; NQ answers) and test whether net_repair
   correlates with a true accuracy gain. Mostly doable on existing data.
2. **σ dose-response sweep.** Vary Gaussian σ (e.g. 0.25×–4× the INT4 MSE) and plot
   net_repair / corrupt-rate vs. measured MSE; overlay INT4/dropout. If all noise types
   collapse onto one curve, the magnitude law is nailed; if Qwen2/HotpotQA sits off it,
   quantization structure carries real signal there. *(Infra staged: needs a `--noise-scale`
   knob.)*
3. **Temperature > 0 + multiple seeds** for variance and the literal "stochastic regularizer"
   framing; establish a text-vs-text self-consistency floor.
4. **Attention attribution** (mechanistic capstone): measure whether INT4 reduces the judge's
   attention mass on the cached distractor — direct evidence for "blurring inherited weights."
5. **End-to-end coupling:** route the judge's decision into the generator (re-retrieve /
   abstain) so bias and rescue surface in EM/F1.

---

## 8. Engineering notes

- **Qwen2 GQA fix.** Qwen2's cache-transfer path crashed (`rerotate_slice` called the model's
  RoPE `forward`, whose signature differs across architectures — Qwen2's legacy path misread
  the position shift as a sequence length and corrupted the batch dimension). Fixed by building
  the shift rotation directly from the stable `inv_freq` buffer; this also corrected a latent
  `abs(shift)` sign bug. After the fix all Qwen2 cells run cleanly.
- **Two quantizations (clarification).** The base model is *always* NF4-weighted for VRAM; the
  `int4` *condition* is a separate, second quantization applied only to the transferred cache —
  that second one is the experimental variable.

---

## 9. Where everything lives

| Artifact | Path |
|----------|------|
| Full documentation | [`docs/`](../docs/README.md) |
| Corrected results + significance | `Different_Prompts/results/tables/rescue_corrected.csv` |
| Mechanism analysis | `Different_Prompts/experiments/analyze_mechanism.py` |
| Bias/net_repair analysis | `Different_Prompts/experiments/analyze_rescue_corrected.py` |
| Sweep launcher | `Different_Prompts/run_master_mechanism.sh` |
| Figure generation | `Different_Prompts/experiments/plot_report_figures.py` |
| Raw runs (gitignored) | `Different_Prompts/results/rescue_runs/*.jsonl` |

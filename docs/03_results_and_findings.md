# 3. Results and Findings

All numbers below are for `Different_Prompts/`, n = 500/cell, seed 42, greedy
decoding. The corrected table is produced by
`experiments/analyze_rescue_corrected.py` →
`results/tables/rescue_corrected.csv`.

---

## 3.1 The original (flawed) headline table

`results/tables/rescue_jcr_comparison.csv` reported JCR (agreement of the cached
condition's decision with the text baseline) across K = 10/20/50/100:

- INT4 helped in 3 of 6 model×dataset cells, hurt in 3 — looked like a coin flip.
- JCR was **identical across all K values**.

Two problems make this table misleading; both are documented in
[04_known_issues.md](04_known_issues.md):
1. **K is a structural no-op** — the cross-candidate eval only ever uses `docs[0]`
   (cache) and `docs[1]` (text), so K never reaches the evaluator. Decisions are
   identical 500/500 across K. The "K sweep" is one measurement duplicated 4×.
2. **The JCR metric is confounded** — it compares the `text` code path
   (`model.generate`, full prefill) against the `fp16`/`int4` path (spliced cache +
   RoPE re-rotation + manual decode). Those paths can disagree even with zero bias.

So the corrected analysis (a) collapses K, (b) measures bias via **approve-rate**
(aggregate, less path-sensitive), and (c) measures the quantization effect **within
the cache path** (int4 vs fp16), avoiding the text-vs-cache confound entirely.

---

## 3.2 Corrected results with significance

Approve-rate = P(judge says YES). `bias = approve_fp16 − approve_text` measures
memory infection. McNemar tests paired decisions; 95% CIs are percentile bootstrap
(5000 resamples).

| Model | Dataset | approve text→fp16→int4 | bias (fp16−text) [95% CI] | sig |
|-------|---------|------------------------|---------------------------|-----|
| Llama-3 | HotpotQA | 0.614 → 0.750 → 0.778 | **+0.136** [+0.094, +0.176] | *** |
| Llama-3 | NQ | 0.134 → 0.518 → 0.466 | **+0.384** [+0.338, +0.432] | *** |
| Mistral | HotpotQA | 0.882 → 0.886 → 0.886 | +0.004 [−0.024, +0.032] | ns |
| Mistral | NQ | 0.744 → 0.446 → 0.474 | **−0.298** [−0.350, −0.248] | *** |
| Qwen2 | HotpotQA | 0.628 → 0.676 → 0.798 | +0.048 [+0.002, +0.092] | * |
| Qwen2 | NQ | 0.094 → 0.056 → 0.164 | −0.038 [−0.066, −0.012] | ** |

**Finding 1 — Memory infection is real and significant.** Cache transfer shifts the
judge's approve-rate significantly in **5 of 6 cells** (all but Mistral/HotpotQA). The
effect is **largest on Natural Questions** (Llama +0.384, Mistral −0.298 — both huge).
Direction is model-specific: cache transfer makes Llama/Qwen *more* approving and
Mistral *less* approving. This confirms the base paper's attention-blindness claim.

---

## 3.3 The "rescue": directed de-biasing vs. fragile-decision noise

To test whether INT4 *rescues* bias, we partition the matched questions:

- **infected** = fp16 decision ≠ text decision (the cache flipped these).
- **clean** = fp16 decision == text decision.
- **repair_rate** = fraction of infected questions where int4 lands back on the text
  answer.
- **corrupt_rate** = fraction of clean questions where int4 breaks the text answer.
- **net_repair** = repair − corrupt.

| Model | Dataset | n_infected | repair | corrupt | **net_repair** [95% CI] | quantΔ (McNemar) |
|-------|---------|-----------:|-------:|--------:|-------------------------|------------------|
| Llama-3 | HotpotQA | 120 | 0.142 | 0.055 | **+0.086** [+0.021, +0.154] | * |
| Llama-3 | NQ | 214 | 0.271 | 0.175 | **+0.096** [+0.023, +0.169] | * |
| Mistral | HotpotQA | 56 | 0.161 | 0.016 | **+0.145** [+0.052, +0.250] | ns |
| Mistral | NQ | 217 | 0.226 | 0.110 | **+0.116** [+0.050, +0.184] | ns |
| Qwen2 | HotpotQA | 134 | 0.410 | 0.169 | **+0.241** [+0.150, +0.335] | *** |
| Qwen2 | NQ | 45 | 0.533 | 0.123 | **+0.410** [+0.262, +0.557] | *** |

**Finding 2 — The rescue effect is statistically robust: net_repair > 0 with a 95% CI
excluding zero in ALL 6 cells.** INT4 reliably flips biased decisions back toward the
text answer more than it corrupts clean ones.

**Finding 3 — but the mechanism is most likely undirected noise, not targeted
de-biasing.** Two pieces of evidence:

1. **A binary-decision identity.** Because decisions are binary, *any* int4 flip on an
   infected question necessarily lands on the text answer. So `repair_rate ≡ int4's
   flip-rate on the infected subset`, and `corrupt_rate ≡ flip-rate on the clean
   subset`. Therefore:
   ```
   net_repair = flip-rate(infected decisions) − flip-rate(clean decisions)
   ```
   Net_repair > 0 just means **biased decisions are more flip-prone under
   quantization noise than clean ones.** Biased decisions are plausibly the
   low-confidence / low-logit-margin ones (the distractor barely tipped them), and
   noise preferentially knocks low-margin decisions over.

2. **Repair happens even with no net bias.** Mistral/HotpotQA has *no significant
   bias* (+0.004 ns) yet a *significant* net_repair (+0.145). If the rescue were
   targeted bias-correction, there would be nothing to correct here. Instead, the 56
   discordant decisions are simply fragile and flip. This points squarely at the
   "noise destabilizes fragile decisions" mechanism (H2) over "quantization recognizes
   and undoes bias" (H1).

The `quantΔ` McNemar column shows int4 only *directionally* shifts decisions vs fp16
for Llama and Qwen; for Mistral the int4 perturbation is symmetric (ns) — i.e. pure
undirected noise — yet still produces significant net_repair.

---

## 3.4 The verdict on the hypothesis

| Claim | Supported? |
|-------|-----------|
| Cache transfer biases the judge (attention blindness) | **Yes** — significant in 5/6 cells, large on NQ |
| INT4 transfer moves decisions back toward the unbiased text baseline | **Yes** — net_repair significant in all 6 cells |
| INT4 *specifically* de-biases (vs. any noise of equal magnitude) | **Mostly no** — see §3.6: matched noise ties or beats INT4 in 10/12 comparisons, with one exception (Qwen2/Hotpot) |

See §3.6 for the resolving experiment and the final framing.

---

## 3.6 Matched-magnitude noise controls + fragility (the resolving experiment)

Run by `experiments/analyze_mechanism.py` over a fresh 6-cell sweep that added
`gauss_matched` / `dropout_matched` conditions (Gaussian noise and random dropout
calibrated to the **same per-tensor MSE** as the INT4 round-trip) and logged the
per-decision **margin** = P(YES) − P(NO). All conditions decode greedily; n=500/cell.

### Q1 — Is the rescue specific to quantization? (net_repair by condition)

| Model | Dataset | int4 | gauss_matched | dropout_matched | int4 − gauss [95% CI] | int4 − dropout [95% CI] |
|-------|---------|-----:|--------------:|----------------:|------------------------|--------------------------|
| Llama-3 | Hotpot | +0.086 | +0.064 | +0.034 | +0.022 [−0.040, +0.087] | +0.052 [−0.044, +0.144] |
| Llama-3 | NQ | +0.096 | +0.222 | +0.409 | **−0.126 [−0.205, −0.048]** | **−0.313 [−0.405, −0.219]** |
| Mistral | Hotpot | +0.145 | +0.165 | +0.305 | −0.020 [−0.138, +0.098] | **−0.160 [−0.300, −0.021]** |
| Mistral | NQ | +0.111 | +0.052 | +0.134 | +0.059 [−0.019, +0.139] | −0.023 [−0.110, +0.062] |
| Qwen2 | Hotpot | +0.242 | −0.112 | +0.071 | **+0.354 [+0.191, +0.517]** | **+0.171 [+0.047, +0.300]** |
| Qwen2 | NQ | +0.410 | +0.256 | +0.249 | +0.154 [−0.046, +0.352] | +0.161 [−0.048, +0.369] |

Tally of the 12 comparisons: **7 indistinguishable, 3 controls-beat-int4, 2
int4-beats-controls** (both Qwen2/Hotpot, where Gaussian noise even went *negative*).

**Reading:** In 10 of 12 comparisons INT4 is **not** better than plain noise of equal
magnitude — the rescue is dominated by perturbation *magnitude*, not quantization
*structure* (H2). The lone exception is **Qwen2/Hotpot**, where INT4 significantly
beats both controls; on that one regime, quantization structure appears to carry extra
signal. So "magnitude not type" is a strong **dominant trend with a documented
exception**, not an absolute law.

### Q2 — The fragility mechanism (universal, 6/6 cells)

| Model | Dataset | \|margin\| infected | \|margin\| clean | int4 flip-rate low/mid/high \|margin\| |
|-------|---------|--------------------:|-----------------:|----------------------------------------|
| Llama-3 | Hotpot | 0.269 | 0.458 | 0.175 / 0.042 / 0.012 |
| Llama-3 | NQ | 0.201 | 0.230 | 0.325 / 0.223 / 0.101 |
| Mistral | Hotpot | 0.700 | 0.818 | 0.066 / 0.024 / 0.006 |
| Mistral | NQ | 0.572 | 0.675 | 0.301 / 0.102 / 0.077 |
| Qwen2 | Hotpot | 0.636 | 0.768 | 0.343 / 0.193 / 0.173 |
| Qwen2 | NQ | 0.297 | 0.389 | 0.193 / 0.187 / 0.101 |

In **every** cell, biased decisions are lower-margin (more fragile) than clean ones,
and the noise's flip-rate falls monotonically as |margin| grows. The mechanism — bias
→ fragile low-margin decisions → noise preferentially flips fragile decisions →
flipping a biased decision returns it toward the unbiased answer — holds without
exception.

### Final framing for a write-up

> Retriever→judge KV-cache transfer biases the judge by producing fragile, low-margin
> decisions (Q2, 6/6 cells). Injecting perturbation into the transferred cache
> regularizes the judge by destabilizing those fragile biased decisions (net_repair
> +0.09 to +0.41, all p < 0.05). The effect is governed primarily by perturbation
> **magnitude, not type** — matched-magnitude Gaussian/dropout noise reproduces or
> exceeds INT4 in 10 of 12 comparisons — with one regime (Qwen2/Hotpot) where INT4
> outperforms generic noise. INT4 is therefore the practical choice not because
> quantization is uniquely de-biasing, but because it delivers the regularization for
> **free**, as a byproduct of bandwidth compression.

Open question still outstanding: whether net_repair reflects a gain in the judge's
*true correctness* (vs. gold labels) or merely regression toward the text baseline —
and the **σ dose-response sweep** to confirm the magnitude law and test whether
Qwen2/Hotpot sits off the common MSE curve. See
[05_experiment_roadmap.md](05_experiment_roadmap.md).

---

## 3.5 End-to-end accuracy (sanity check)

EM/F1 are essentially flat across text/fp16/int4 (within ±0.01) for every cell,
because the generator answers from passage text regardless of the gate decision
(see [02](02_methodology_and_setup.md) §2.6). Examples (k10, EM):

- Llama/NQ: 0.070 / 0.070 / 0.064 · Mistral/NQ: 0.130 / 0.120 / 0.128 · Qwen/NQ: 0.072 / 0.070 / 0.074
- Llama/Hotpot: 0.370 / 0.368 / 0.372 · Mistral/Hotpot: 0.562 / 0.554 / 0.554 · Qwen/Hotpot: 0.594 / 0.584 / 0.584

Treat EM/F1 as a no-regression check, not the outcome metric.

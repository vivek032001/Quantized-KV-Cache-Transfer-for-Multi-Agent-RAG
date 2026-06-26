# 5. Experiment Roadmap

Prioritized next steps to (a) nail down the rescue *mechanism* and (b) harden the
claims for a write-up. Split by whether they need the GPU.

The central open question (from [03](03_results_and_findings.md) §3.3): **is the
rescue directed de-biasing specific to quantization, or generic noise destabilizing
fragile low-margin decisions?** Experiments §1 and §4 resolve it.

---

## Can run now — no GPU (pure analysis on existing JSONL)

### ✅ DONE — Significance testing
McNemar + bootstrap CIs added to `analyze_rescue_corrected.py`. Result: bias
significant in 5/6 cells; net_repair CI excludes zero in all 6. See
[03](03_results_and_findings.md).

### A. Qualitative read of flipped decisions
Pull the infected→repaired cases and inspect the judge's `raw` reasoning text
(logged per row) before vs. after quantization. Cheap signal on whether flips look
principled or random. No GPU.

### B. Regenerate stale tables + fix `calc_jcr.py` path
Re-score `results/rescue_runs/` and overwrite `rescue_final_scores.csv` /
`final_paper_results.csv` so published numbers match the good data
([04](04_known_issues.md) §7–8).

---

## Queue for when the GPU frees up (prioritized)

### 1. ⭐ Matched-magnitude noise control — THE decisive experiment — ✅ STAGED
**Code is written and syntax-checked; just needs the GPU to run.** Added
matched-magnitude perturbation modes to `src/kv_cache/quantizer.py`
(`apply_cache_perturbation`):
- `gauss_matched`: additive Gaussian noise with per-tensor variance == INT4
  round-trip MSE.
- `dropout_matched`: random zeroing with fraction p chosen so induced MSE == INT4 MSE.
- `int8`: milder quantization dose-point.

These are wired through the evaluator (`_perturb_slice`), graph (`CACHE_MODES`), and
`run_condition.py` (`--condition` choices).

**Launch when GPU is free** (per model × dataset):
```bash
python -m experiments.run_condition --condition gauss_matched   --model <m> --dataset <ds> -k 10 --n 500
python -m experiments.run_condition --condition dropout_matched --model <m> --dataset <ds> -k 10 --n 500
```
Then `python -m experiments.analyze_mechanism` (Q1).

**Interpretation:**
- If matched Gaussian **reproduces** net_repair (CI of `int4 − gauss_matched` includes
  0) → rescue is **generic noise** (H2); "INT4" is just a convenient noise source.
- If INT4 **significantly beats** matched Gaussian (CI > 0) → quantization *structure*
  matters (H1) — a stronger, more novel claim.

### 2. ⭐ Logit-margin logging + continuous DV — ✅ STAGED
**Code is written and syntax-checked.** `run_evaluator_cross`, `run_evaluator`, and
`run_evaluator_text` now compute `P(YES)`, `P(NO)`, and `margin = P(YES) − P(NO)` at
the decision token (`_decision_margin` in `src/agents/evaluator.py`); these propagate
through the graph and are logged per row by `run_condition.py`. Re-running any sweep
now produces margins automatically. `analyze_mechanism.py` (Q2) then tests:
- do infected (cache-flipped) decisions have smaller `|margin|` than clean ones?
- does the int4 flip-rate rise across `|margin|` terciles (low → high)?

This also upgrades the DV from binary YES/NO to a **continuous** probability — far more
statistically powerful, and it removes the binary identity that currently blocks
H1-vs-H2 separation.

> Re-run the 6 baseline cells (`text`/`fp16`/`int4`) too so the existing runs gain
> margin fields; the old JSONL lacks them.

### 3. Quantization dose-response
Sweep INT8 → INT4 → INT3 → INT2 and NF4 blocksize {32, 64, 128} (the
`ablate_blocksize.py` stub and the quantizer TODO already anticipate this). Plot
net_repair / approve-shift vs. perturbation magnitude.
- Monotonic in noise magnitude ⇒ supports generic-noise (H2).
- Peaked / non-monotonic ⇒ something structural.

### 4. Cache-position / symmetry controls
Current design always puts the distractor (A) in cache and gold (B) in text. Add:
- **Swap**: gold in cache, distractor in text.
- **Both-cache** and **both-text** cells.
- Randomized candidate order (controls primacy bias).
Proves the effect isn't "the cache slot is privileged" or a position artifact.

### 5. Run the rescue at temperature > 0
Makes the "stochastic regularizer" framing literal and lets quantization noise
interact with sampling noise. Also establish the **self-consistency floor**: text-vs-
text at temp > 0 tells you how much disagreement is just sampling, giving JCR a
reference point ([04](04_known_issues.md) §4).

### 6. Multi-seed runs
Repeat cells over ≥3 seeds to get seed-to-seed variance, not just within-run bootstrap
CIs ([04](04_known_issues.md) §6).

### 7. Make EM/F1 responsive (end-to-end story)
Route the judge's NO into re-retrieve/abstain (or feed the cache to the generator) so
the gate decision actually propagates to the answer. Then bias/rescue would show up in
EM/F1, turning a binary curiosity into an end-to-end RAG result
([04](04_known_issues.md) §5).

### 8. Attention attribution (mechanistic)
Measure how much of the judge's attention mass lands on the cached A-tokens vs. the
text B-tokens, fp16 vs. int4. If int4 reduces attention concentration on the cached
distractor, that is **direct** evidence for the README's "blurring the inherited
weights" claim — the strongest possible mechanistic support.

---

## Suggested sequence

1. (now) A + B — qualitative read, regenerate tables.
2. (first GPU) §1 matched-noise control + §2 margin logging together — they share a
   re-run and jointly resolve H1 vs H2.
3. §3 dose-response and §4 position controls — robustness.
4. §5–7 — rigor and end-to-end story for the paper.
5. §8 attention attribution — mechanistic capstone if §1/§2 point to H1.

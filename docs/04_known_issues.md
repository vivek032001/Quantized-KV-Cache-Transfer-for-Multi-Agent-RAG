# 4. Known Issues, Confounds, and Caveats

Found during a code+data audit. Split into **methodological** (affect what the results
mean) and **code-hygiene** (affect reproducibility).

## Methodological

### 1. The text-vs-cache JCR metric is confounded
The original JCR (in `calc_jcr.py`) compares the `text` decisions
(`run_evaluator_text` → `model.generate`, full prefill) against the `fp16`/`int4`
decisions (`run_evaluator_cross` → spliced cache + RoPE re-rotation + manual decode
loop). These two code paths can produce different decisions on the same question
**even with zero attention bias**, purely from numerical/implementation differences.
So "fp16 disagrees with text" conflates genuine bias with code-path drift.

**Mitigation (already applied in `analyze_rescue_corrected.py`):** measure bias via
aggregate **approve-rate** (less sensitive to per-question path noise) and measure the
quantization effect **within the cache path** (int4 vs fp16, identical code path).
Use text only to *label* which decisions were biased, not to size the effect.

### 2. K is a structural no-op in `Different_Prompts/`
The cross-candidate evaluator only ever consumes `docs[0]` (Candidate A, cached) and
`docs[1]` (Candidate B, text). Re-ranking top-1/top-2 does not change as K grows, so
**K never reaches the evaluator**. Verified empirically: decisions are identical
500/500 across K = 10/20/50/100. The K axis in `rescue_jcr_comparison.csv` is one
measurement duplicated 4× — **not** independent evidence and **not** a valid "Lost in
the Middle" sweep. (That question genuinely lives in `Unified_Prompts/`, where K feeds
the generator end-to-end.)

### 3. Binary decisions throw away statistical power and obscure mechanism
YES/NO collapses the judge's confidence. Because of the binary identity
(`repair ≡ flip-rate on infected`; see [03](03_results_and_findings.md) §3.3), we
cannot distinguish "directed de-biasing" from "noise destabilizing fragile decisions"
from decisions alone. **Fix:** log the decision-token logit margin / P(YES) as a
continuous DV (roadmap §4).

### 4. "Stochastic noise regularizer" is imprecise at temperature 0
Production runs decode greedily (temp 0), so the int4 perturbation is **deterministic
dequantization error**, not stochastic sampling noise. The framing is fine
conceptually but should either be relabeled or the experiment re-run at temp > 0
(roadmap §2).

### 5. EM/F1 is an insensitive outcome
The generator ignores the gate decision and answers from passage text, so end-task
accuracy barely moves across conditions. The judge **decision** is the real DV. See
[02](02_methodology_and_setup.md) §2.6; fix in roadmap §7.

### 6. One seed per cell
Every cell is a single seed (42). No across-seed variance is reported. The bootstrap
CIs capture sampling variability *within* a run but not seed-to-seed variability of
the model/pipeline. Multi-seed runs would strengthen claims (roadmap §6).

## Code hygiene

### 7. Stale summary tables
`rescue_final_scores.csv` and `final_paper_results.csv` show `n=0` for several
`fp16`/`int4` rows. **This is stale, not failed runs** — the underlying
`results/rescue_runs/*.jsonl` files are complete (500 valid rows, 0 errors, all
predictions present). The CSVs were generated before the `rescue_*rerun` jobs fixed
those files and were never regenerated. **Action:** re-run `score_runs.py` against
`results/rescue_runs/` and overwrite the published tables.

### 8. Hardcoded absolute path in `calc_jcr.py`
`experiments/calc_jcr.py:25` hardcodes `/scratch2/aql6062/QKVCache/results/rescue_runs`,
which does not match this repo's layout (`Different_Prompts/results/rescue_runs`). The
script will silently produce empty output if run as-is. **Action:** make the base dir
a CLI arg / relative path. (`analyze_rescue_corrected.py` uses the correct relative
path.)

### 9. `quantized_bytes()` missing return — ✅ FIXED
`src/kv_cache/quantizer.py` `quantized_bytes()` computed `total` but never returned it
(returned `None`). `return total` has been added.

### 10. Two parallel quantize paths
`quantize_slice`/`dequantize_slice` (KVSlice-based, with byte accounting) vs
`apply_quantization_rescue` (tuple-based, what the evaluator actually calls). Both are
NF4 round-trips and functionally equivalent, but the duplication invites drift.
**Action:** consolidate, or document that `apply_quantization_rescue` is the canonical
path.

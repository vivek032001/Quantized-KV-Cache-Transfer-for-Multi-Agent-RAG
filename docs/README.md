# Project Documentation

Detailed documentation for **Quantized KV-Cache Transfer for Multi-Agent RAG**.

This project investigates **retriever-induced "attention blindness"** in multi-agent
RAG: when a Retriever agent hands its precomputed KV-cache directly to an
Evaluator/Judge agent, the judge inherits the retriever's attention state and its
decisions can be biased ("memory infection"). We test whether **aggressively
quantizing the transferred cache to INT4 (NF4)** acts as a *rescue mechanism* that
breaks this bias without paying the cost of re-prefilling context as plain text.

## Index

| Doc | Contents |
|-----|----------|
| [01_overview_and_hypothesis.md](01_overview_and_hypothesis.md) | The problem, the hypothesis, the three sub-projects |
| [02_methodology_and_setup.md](02_methodology_and_setup.md) | Pipeline, cache mechanics, conditions, models, data, configs |
| [03_results_and_findings.md](03_results_and_findings.md) | Original results, corrected analysis, significance testing, the verdict |
| [04_known_issues.md](04_known_issues.md) | Bugs, confounds, and methodological caveats found during audit |
| [05_experiment_roadmap.md](05_experiment_roadmap.md) | Prioritized next experiments to nail down the mechanism |

## TL;DR of the current state

- **Memory infection is real and significant** (5 of 6 model×dataset cells, McNemar
  p < 0.05), largest on Natural Questions.
- **A "rescue" effect exists and is statistically robust** (net-repair 95% CIs
  exclude zero in all 6 cells).
- **The rescue is NOT specific to INT4.** Matched-magnitude Gaussian noise and random
  dropout reproduce — and on high-bias cells exceed — the INT4 effect. What matters is
  perturbation **magnitude, not type**. (Decisive control now run for 4 of 6 cells;
  Qwen2 re-running after a GQA-splice fix.)
- **Mechanism:** retriever bias produces fragile, low-margin decisions; noise
  preferentially flips fragile decisions, returning biased ones toward the unbiased
  answer.
- **Reframed thesis:** perturbation magnitude regularizes a hijacked judge, and INT4
  delivers it *for free* as a byproduct of bandwidth compression. See
  [01_overview_and_hypothesis.md](01_overview_and_hypothesis.md) §1.2.
- **Open:** whether the noise improves the judge's actual *correctness* vs. just its
  agreement with the text baseline.
- The headline `rescue_jcr_comparison.csv` table is **misleading**: it duplicates a
  structurally-invariant K axis and uses a confounded text-vs-cache JCR metric. See
  [04_known_issues.md](04_known_issues.md).

The corrected, significance-tested numbers live in
`Different_Prompts/results/tables/rescue_corrected.csv`, produced by
`Different_Prompts/experiments/analyze_rescue_corrected.py`.

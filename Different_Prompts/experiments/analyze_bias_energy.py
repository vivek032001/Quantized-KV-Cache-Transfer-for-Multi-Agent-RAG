"""Continuous "bias energy" analysis from decision-token distributions.

Binary YES/NO flips waste most of the signal: a judge whose P(YES) moves from
0.51 to 0.99 flips nothing but was massively influenced. This script uses the
`decision_probs` field (P(YES), P(NO) at the decision token, logged by
run_condition.py on this branch) to measure, per question:

    - dKL   = KL( Bern(q_text) || Bern(q_cond) ), q = P(YES)/(P(YES)+P(NO))
    - dPyes = q_cond - q_text            (signed: direction of the pull)

and reports means with bootstrap CIs, plus the point-biserial correlation
between dKL and actually flipping — validating that the continuous measure
predicts the discrete behavior (reviewers will ask).

Needs runs produced by the current branch (older JSONLs lack decision_probs).

Usage:
    python -m experiments.analyze_bias_energy \
        --text results/rescue_runs/text_..._seed42.jsonl \
        --conditions results/rescue_runs/fp16_..._seed42.jsonl \
                     results/rescue_runs/int4_..._seed42.jsonl \
        --out results/tables/bias_energy.csv
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from experiments.analyze_significance import bootstrap_ci

EPS = 1e-6


def load_rows(path: Path) -> dict:
    """Map question -> (q_yes, decision) for rows with usable decision_probs."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            dp = r.get("decision_probs")
            if r.get("error") is not None or not dp:
                continue
            p_yes, p_no = dp.get("p_yes", 0.0), dp.get("p_no", 0.0)
            denom = p_yes + p_no
            if denom <= 0:
                continue
            q = min(max(p_yes / denom, EPS), 1 - EPS)
            out[r["q"]] = (q, r.get("decision"))
    return out


def bern_kl(p: float, q: float) -> float:
    """KL( Bern(p) || Bern(q) ), inputs already clamped to (0, 1)."""
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def point_biserial(cont: list, binary: list) -> float:
    """Correlation between a continuous variable and a 0/1 indicator."""
    n = len(cont)
    if n < 3:
        return float("nan")
    n1 = sum(binary)
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    mean_all = sum(cont) / n
    var = sum((x - mean_all) ** 2 for x in cont) / n
    if var <= 0:
        return float("nan")
    mean1 = sum(x for x, b in zip(cont, binary) if b) / n1
    mean0 = sum(x for x, b in zip(cont, binary) if not b) / n0
    return (mean1 - mean0) * math.sqrt(n1 * n0 / (n * n)) / math.sqrt(var)


def analyze(text_rows: dict, cond_rows: dict, label: str) -> dict:
    common = sorted(set(text_rows) & set(cond_rows))
    if not common:
        return {"condition": label, "n_paired": 0}

    kls, dps, flips = [], [], []
    for q in common:
        qt, dec_t = text_rows[q]
        qc, dec_c = cond_rows[q]
        kls.append(bern_kl(qt, qc))
        dps.append(qc - qt)
        flips.append(1.0 if dec_t != dec_c else 0.0)

    kl_lo, kl_hi = bootstrap_ci(kls)
    dp_lo, dp_hi = bootstrap_ci(dps)

    return {
        "condition": label,
        "n_paired": len(common),
        "mean_kl": sum(kls) / len(kls),
        "kl_ci95": f"[{kl_lo:.4f}, {kl_hi:.4f}]",
        "mean_dP_yes": sum(dps) / len(dps),
        "dP_yes_ci95": f"[{dp_lo:.4f}, {dp_hi:.4f}]",
        "flip_rate": sum(flips) / len(flips),
        "kl_flip_pointbiserial": point_biserial(kls, flips),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="text-baseline JSONL (needs decision_probs)")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables/bias_energy.csv")
    args = ap.parse_args()

    text_rows = load_rows(Path(args.text))
    if not text_rows:
        raise RuntimeError(
            f"{args.text} has no decision_probs — rerun with the current branch's "
            "run_condition.py (older outputs don't carry the distribution)."
        )
    print(f"text baseline: {len(text_rows)} rows with decision distributions")

    rows = []
    for path in args.conditions:
        p = Path(path)
        cond_rows = load_rows(p)
        rows.append(analyze(text_rows, cond_rows, p.stem))

    df = pd.DataFrame(rows)
    print("\n=== Bias energy (decision-distribution shift vs text baseline) ===")
    print(df.to_string(index=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")
    print("\nReading guide: mean_dP_yes > 0 with CI excluding 0 = the cache "
          "systematically pulls the judge toward YES (directional bias); "
          "mean_kl(int4) < mean_kl(fp16) with non-overlapping CIs = the rescue "
          "reduces influence; kl_flip_pointbiserial > 0 = the continuous "
          "measure predicts discrete flips.")


if __name__ == "__main__":
    main()

"""Paired significance tests for judge-decision experiments.

For each (text baseline, cache condition) pair of run JSONLs, matched by
question, this reports:

  - agreement rate (what the old tables call "JCR") with a 95% bootstrap CI
  - McNemar exact test on decision flips text->condition (are the flips
    directional, i.e. does the cached candidate systematically pull the
    judge toward YES/NO, or just symmetric noise?)
  - approve-rate delta with a paired bootstrap CI

Also compares two cache conditions head-to-head (e.g. fp16 vs int4) on
per-question agreement-with-text indicators: this is the actual statistical
claim behind "INT4 rescues consistency" and it must survive a paired test,
not just a 0.03 gap between two rates.

Usage:
    python -m experiments.analyze_significance \
        --text results/rescue_runs/text_hotpot_qa_Meta-Llama-3-8B-Instruct_k10_n500_seed42.jsonl \
        --conditions results/rescue_runs/fp16_..._k10_n500_seed42.jsonl \
                     results/rescue_runs/int4_..._k10_n500_seed42.jsonl \
        --out results/tables/significance.csv
"""
import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd


def load_decisions(path: Path) -> dict:
    """Map question -> decision, keeping only clean YES/NO rows."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error") is None and r.get("decision") in {"YES", "NO"}:
                out[r["q"]] = r["decision"]
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value.

    b = flips text:YES -> cond:NO, c = flips text:NO -> cond:YES.
    Under H0 (flips are direction-symmetric) b ~ Binomial(b+c, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_ci(values: list, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean of `values`."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi


def paired_diff_ci(a: list, b: list, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap CI for mean(a) - mean(b) with paired resampling."""
    assert len(a) == len(b)
    diffs = [x - y for x, y in zip(a, b)]
    return bootstrap_ci(diffs, n_boot=n_boot, alpha=alpha, seed=seed)


def compare_to_text(text_dec: dict, cond_dec: dict, label: str) -> dict:
    common = sorted(set(text_dec) & set(cond_dec))
    if not common:
        return {"condition": label, "n_paired": 0}

    agree = [1.0 if text_dec[q] == cond_dec[q] else 0.0 for q in common]
    yes_to_no = sum(1 for q in common if text_dec[q] == "YES" and cond_dec[q] == "NO")
    no_to_yes = sum(1 for q in common if text_dec[q] == "NO" and cond_dec[q] == "YES")
    approve_text = [1.0 if text_dec[q] == "YES" else 0.0 for q in common]
    approve_cond = [1.0 if cond_dec[q] == "YES" else 0.0 for q in common]

    agree_lo, agree_hi = bootstrap_ci(agree)
    d_lo, d_hi = paired_diff_ci(approve_cond, approve_text)

    return {
        "condition": label,
        "n_paired": len(common),
        "agreement_with_text": sum(agree) / len(agree),
        "agreement_ci95": f"[{agree_lo:.3f}, {agree_hi:.3f}]",
        "flips_yes_to_no": yes_to_no,
        "flips_no_to_yes": no_to_yes,
        "mcnemar_p": mcnemar_exact(yes_to_no, no_to_yes),
        "approve_rate_delta": (sum(approve_cond) - sum(approve_text)) / len(common),
        "approve_delta_ci95": f"[{d_lo:.3f}, {d_hi:.3f}]",
    }


def compare_conditions(text_dec: dict, dec_x: dict, dec_y: dict,
                       label_x: str, label_y: str) -> dict:
    """Head-to-head: does condition Y agree with text more often than X, per question?"""
    common = sorted(set(text_dec) & set(dec_x) & set(dec_y))
    if not common:
        return {"comparison": f"{label_y} vs {label_x}", "n_paired": 0}

    agree_x = [1.0 if text_dec[q] == dec_x[q] else 0.0 for q in common]
    agree_y = [1.0 if text_dec[q] == dec_y[q] else 0.0 for q in common]
    # McNemar on discordant questions: Y-agrees-X-doesn't vs X-agrees-Y-doesn't
    y_only = sum(1 for ax, ay in zip(agree_x, agree_y) if ay == 1.0 and ax == 0.0)
    x_only = sum(1 for ax, ay in zip(agree_x, agree_y) if ax == 1.0 and ay == 0.0)
    d_lo, d_hi = paired_diff_ci(agree_y, agree_x)

    return {
        "comparison": f"{label_y} vs {label_x} (agreement with text)",
        "n_paired": len(common),
        f"agreement_{label_x}": sum(agree_x) / len(common),
        f"agreement_{label_y}": sum(agree_y) / len(common),
        "delta": (sum(agree_y) - sum(agree_x)) / len(common),
        "delta_ci95": f"[{d_lo:.3f}, {d_hi:.3f}]",
        "discordant_y_only": y_only,
        "discordant_x_only": x_only,
        "mcnemar_p": mcnemar_exact(x_only, y_only),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="text-baseline run JSONL")
    ap.add_argument("--conditions", nargs="+", required=True,
                    help="cache-condition run JSONLs (fp16/int4/noise/swaps)")
    ap.add_argument("--out", default="results/tables/significance.csv")
    args = ap.parse_args()

    text_dec = load_decisions(Path(args.text))
    print(f"text baseline: {len(text_dec)} clean decisions from {args.text}")

    cond_decs = {}
    rows = []
    for path in args.conditions:
        p = Path(path)
        label = p.stem.split("_")[0] + ("_swapB" if "_swapB_" in p.name or "swapB" in p.stem.split("_")[:2] else "")
        # fall back to full stem if labels collide
        if label in cond_decs:
            label = p.stem
        cond_decs[label] = load_decisions(p)
        rows.append(compare_to_text(text_dec, cond_decs[label], label))

    labels = list(cond_decs)
    head_rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            head_rows.append(compare_conditions(
                text_dec, cond_decs[labels[i]], cond_decs[labels[j]],
                labels[i], labels[j],
            ))

    df = pd.DataFrame(rows)
    print("\n=== Condition vs text baseline ===")
    print(df.to_string(index=False))

    if head_rows:
        df_head = pd.DataFrame(head_rows)
        print("\n=== Head-to-head (paired agreement with text) ===")
        print(df_head.to_string(index=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    if head_rows:
        head_path = out_path.with_name(out_path.stem + "_head_to_head.csv")
        df_head.to_csv(head_path, index=False)
        print(f"\nWrote {out_path} and {head_path}")
    else:
        print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

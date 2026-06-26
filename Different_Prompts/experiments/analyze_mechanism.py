"""Mechanism analysis: directed de-biasing (H1) vs fragile-decision noise (H2).

Consumes the runs produced after staging the two experiments:
  - matched-magnitude noise controls: conditions 'gauss_matched', 'dropout_matched'
    (and optionally 'int8') alongside 'int4'.
  - per-decision logit margin: the 'margin' / 'p_yes' / 'p_no' fields now logged
    by run_condition.py.

Two questions:
  Q1 (decisive H1 vs H2): does INT4 produce MORE net-repair than matched-magnitude
     Gaussian noise? If matched Gaussian reproduces int4, the rescue is generic noise
     (H2). If int4 significantly beats matched Gaussian, quantization structure
     matters (H1).
  Q2 (fragility mechanism): are 'infected' (cache-flipped) decisions systematically
     lower-margin than clean ones, and does the int4 flip-rate rise as |margin| -> 0?

Safe to run before the new data exists — it reports which conditions/fields are
present and skips the rest. Pure stdlib (no pandas/scipy/torch).
"""
import json
import math
import random
from pathlib import Path

RUNS = Path("results/rescue_runs")
MODELS = ["Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2-7B-Instruct"]
DATASETS = ["hotpot_qa", "natural_questions"]
PERTURB_CONDS = ["int4", "gauss_matched", "dropout_matched", "int8"]
K = 10
N_BOOT = 5000
random.seed(42)


def load_rows(cond: str, ds: str, model: str) -> dict:
    """{question: row} for valid rows; {} if file absent."""
    f = RUNS / f"{cond}_{ds}_{model}_k{K}_n500_seed42.jsonl"
    if not f.exists():
        return {}
    out = {}
    for line in open(f):
        r = json.loads(line)
        if r.get("error") is None and r.get("decision") is not None:
            out[r["q"]] = r
    return out


def net_repair(text, fp16, cond, keys):
    """repair(infected) - corrupt(clean) for a perturbation condition `cond`."""
    infected = [q for q in keys if fp16[q]["decision"] != text[q]["decision"]]
    clean = [q for q in keys if fp16[q]["decision"] == text[q]["decision"]]
    if not infected or not clean:
        return float("nan")
    repair = sum(1 for q in infected if cond[q]["decision"] == text[q]["decision"]) / len(infected)
    corrupt = sum(1 for q in clean if cond[q]["decision"] != text[q]["decision"]) / len(clean)
    return repair - corrupt


def boot_diff(text, fp16, cA, cB, keys, n_boot=N_BOOT):
    """Bootstrap 95% CI for net_repair(cA) - net_repair(cB), paired over questions."""
    keys = list(keys)
    n = len(keys)
    vals = []
    for _ in range(n_boot):
        samp = [keys[random.randrange(n)] for _ in range(n)]

        def nr(cond):
            inf = [q for q in samp if fp16[q]["decision"] != text[q]["decision"]]
            cln = [q for q in samp if fp16[q]["decision"] == text[q]["decision"]]
            if not inf or not cln:
                return None
            rep = sum(1 for q in inf if cond[q]["decision"] == text[q]["decision"]) / len(inf)
            cor = sum(1 for q in cln if cond[q]["decision"] != text[q]["decision"]) / len(cln)
            return rep - cor

        a, b = nr(cA), nr(cB)
        if a is not None and b is not None:
            vals.append(a - b)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def have_margins(rows: dict) -> bool:
    return any(r.get("margin") is not None for r in rows.values())


def q1_matched_noise():
    print("\n" + "=" * 78)
    print("Q1. INT4 vs matched-magnitude noise  (net_repair; H1 if int4 > controls)")
    print("=" * 78)
    any_control = False
    for model in MODELS:
        for ds in DATASETS:
            text = load_rows("text", ds, model)
            fp16 = load_rows("fp16", ds, model)
            if not (text and fp16):
                continue
            conds = {c: load_rows(c, ds, model) for c in PERTURB_CONDS}
            conds = {c: r for c, r in conds.items() if r}
            if "int4" not in conds:
                continue
            keys = set(text) & set(fp16)
            for c in conds:
                keys &= set(conds[c])
            nrs = {c: net_repair(text, fp16, conds[c], keys) for c in conds}
            line = f"{model[:16]:16s} {ds:17s} " + "  ".join(
                f"{c}={nrs[c]:+.3f}" for c in conds)
            print(line)
            for c in conds:
                if c == "int4":
                    continue
                any_control = True
                lo, hi = boot_diff(text, fp16, conds["int4"], conds[c], keys)
                verdict = ("int4 > control (H1-leaning)" if lo > 0
                           else "control > int4" if hi < 0
                           else "indistinguishable (H2-leaning)")
                print(f"    int4 - {c}: {nrs['int4'] - nrs[c]:+.3f} "
                      f"[{lo:+.3f}, {hi:+.3f}]  -> {verdict}")
    if not any_control:
        print("  (no matched-noise conditions found yet — run gauss_matched / "
              "dropout_matched, then re-run this script.)")


def q2_fragility():
    print("\n" + "=" * 78)
    print("Q2. Decision fragility  (infected decisions should be lower-|margin|)")
    print("=" * 78)
    found = False
    for model in MODELS:
        for ds in DATASETS:
            text = load_rows("text", ds, model)
            fp16 = load_rows("fp16", ds, model)
            i4 = load_rows("int4", ds, model)
            if not (text and fp16):
                continue
            if not have_margins(fp16):
                continue
            found = True
            keys = set(text) & set(fp16)
            infected = [q for q in keys if fp16[q]["decision"] != text[q]["decision"]]
            clean = [q for q in keys if fp16[q]["decision"] == text[q]["decision"]]

            def mean_absmargin(qs):
                ms = [abs(fp16[q]["margin"]) for q in qs if fp16[q].get("margin") is not None]
                return sum(ms) / len(ms) if ms else float("nan")

            mi, mc = mean_absmargin(infected), mean_absmargin(clean)
            msg = (f"{model[:16]:16s} {ds:17s} "
                   f"|margin| infected={mi:.3f} (n={len(infected)})  "
                   f"clean={mc:.3f} (n={len(clean)})")
            # int4 flip-rate by fp16 margin tercile (low/mid/high |margin|)
            if i4 and have_margins(i4):
                shared = [q for q in keys if q in i4 and fp16[q].get("margin") is not None]
                shared.sort(key=lambda q: abs(fp16[q]["margin"]))
                t = len(shared) // 3
                bins = {"low|m|": shared[:t], "mid|m|": shared[t:2 * t], "hi|m|": shared[2 * t:]}
                flips = {}
                for name, qs in bins.items():
                    if qs:
                        flips[name] = sum(1 for q in qs if i4[q]["decision"] != fp16[q]["decision"]) / len(qs)
                msg += "  | int4 flip-rate by |margin|: " + " ".join(
                    f"{k}={v:.3f}" for k, v in flips.items())
            print(msg)
    if not found:
        print("  (no margin fields found yet — re-run the sweep with the updated "
              "evaluator, then re-run this script.)")


def main():
    q1_matched_noise()
    q2_fragility()
    print()


if __name__ == "__main__":
    main()

"""Corrected rescue analysis.

Fixes two problems with the original rescue_jcr_comparison.csv:
  1. K is a structural no-op in the cross-candidate eval (decisions are
     identical across K=10/20/50/100), so we collapse it and report k10 only.
  2. Adds an approve-rate bias column and a SAME-PATH int4-vs-fp16 agreement
     to decouple the genuine quantization effect from the text-vs-cache
     code-path difference that contaminates the text-referenced JCR.

Metrics per (model, dataset):
  approve_{text,fp16,int4}  : P(decision == YES)
  bias_fp16                 : approve_fp16 - approve_text   (memory-infection size)
  jcr_fp16 / jcr_int4       : per-question agreement vs the text baseline
  rescue_vs_text            : jcr_int4 - jcr_fp16  (does int4 move back toward text?)
  samepath_int4_vs_fp16     : per-question agreement between int4 and fp16
                              (1 - flip_rate); pure quantization perturbation,
                              no text-vs-cache code-path confound
"""
import json
import math
import random
from pathlib import Path

RUNS = Path("results/rescue_runs")
MODELS = ["Meta-Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2-7B-Instruct"]
DATASETS = ["hotpot_qa", "natural_questions"]
K = 10  # K is a no-op here; k10 stands in for all K
random.seed(42)
N_BOOT = 5000


def chi2_sf_1df(x: float) -> float:
    """Survival function of chi-square with 1 dof = erfc(sqrt(x/2))."""
    return math.erfc(math.sqrt(x / 2.0))


def mcnemar(pairs: list[tuple[str, str]]) -> dict:
    """Exact-ish McNemar on paired binary decisions.

    pairs: list of (a_dec, b_dec). Tests whether b systematically flips
    one way relative to a. b = (a==NO, b==YES), c = (a==YES, b==NO).
    Uses continuity-corrected chi-square (binomial exact for small n).
    """
    b = sum(1 for a, x in pairs if a != x and x == "YES")
    c = sum(1 for a, x in pairs if a != x and x == "NO")
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    if n < 25:
        # exact binomial two-sided
        k = min(b, c)
        cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p = min(1.0, 2 * cdf)
    else:
        chi2 = (abs(b - c) - 1) ** 2 / n
        p = chi2_sf_1df(chi2)
    return {"b": b, "c": c, "p": p}


def bootstrap_ci(triples: list[tuple], stat_fn, n_boot: int = N_BOOT) -> tuple:
    """Percentile bootstrap 95% CI for a statistic over per-question triples."""
    vals = []
    n = len(triples)
    for _ in range(n_boot):
        sample = [triples[random.randrange(n)] for _ in range(n)]
        v = stat_fn(sample)
        if v is not None and not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return lo, hi


def _net_repair(sample: list[tuple]):
    """net_repair on a sample of (text, fp16, int4) triples."""
    infected = [(t, f, i) for t, f, i in sample if f != t]
    clean = [(t, f, i) for t, f, i in sample if f == t]
    if not infected or not clean:
        return float("nan")
    repair = sum(1 for t, f, i in infected if i == t) / len(infected)
    corrupt = sum(1 for t, f, i in clean if i != t) / len(clean)
    return repair - corrupt


def _bias(sample: list[tuple]):
    """approve_fp16 - approve_text on a sample."""
    a_t = sum(1 for t, f, i in sample if t == "YES") / len(sample)
    a_f = sum(1 for t, f, i in sample if f == "YES") / len(sample)
    return a_f - a_t


def load_decisions(cond: str, ds: str, model: str) -> dict:
    """Return {question: decision} for valid rows."""
    f = RUNS / f"{cond}_{ds}_{model}_k{K}_n500_seed42.jsonl"
    if not f.exists():
        return {}
    out = {}
    for line in open(f):
        r = json.loads(line)
        if r.get("error") is None and r.get("decision") is not None:
            out[r["q"]] = r["decision"]
    return out


def approve(d: dict) -> float:
    return sum(1 for v in d.values() if v == "YES") / len(d) if d else float("nan")


def agreement(a: dict, b: dict) -> tuple[float, int]:
    """Fraction of shared questions where decisions match; also n_shared."""
    keys = a.keys() & b.keys()
    if not keys:
        return float("nan"), 0
    same = sum(1 for q in keys if a[q] == b[q])
    return same / len(keys), len(keys)


def main() -> None:
    rows = []
    for model in MODELS:
        for ds in DATASETS:
            t = load_decisions("text", ds, model)
            f16 = load_decisions("fp16", ds, model)
            i4 = load_decisions("int4", ds, model)
            if not (t and f16 and i4):
                print(f"skip {model}/{ds}: missing condition(s) "
                      f"(text={len(t)}, fp16={len(f16)}, int4={len(i4)})")
                continue

            jcr_fp16, n1 = agreement(f16, t)
            jcr_int4, _ = agreement(i4, t)
            samepath, _ = agreement(i4, f16)
            a_t, a_f, a_i = approve(t), approve(f16), approve(i4)

            # Directed-rescue test (H1) vs undirected-noise test (H2).
            # On questions where fp16 was "infected" (disagrees with text),
            # how often does int4 repair it back to text? Compare against the
            # collateral-damage rate on "clean" questions (fp16 == text).
            keys = t.keys() & f16.keys() & i4.keys()
            infected = [q for q in keys if f16[q] != t[q]]
            clean = [q for q in keys if f16[q] == t[q]]
            repair = (sum(1 for q in infected if i4[q] == t[q]) / len(infected)
                      if infected else float("nan"))
            corrupt = (sum(1 for q in clean if i4[q] != t[q]) / len(clean)
                       if clean else float("nan"))

            # Significance. Build matched per-question triples.
            triples = [(t[q], f16[q], i4[q]) for q in keys]
            mc_bias = mcnemar([(t[q], f16[q]) for q in keys])      # text vs fp16
            mc_quant = mcnemar([(f16[q], i4[q]) for q in keys])    # fp16 vs int4
            bias_lo, bias_hi = bootstrap_ci(triples, _bias)
            nr_lo, nr_hi = bootstrap_ci(triples, _net_repair)

            rows.append({
                "model": model, "dataset": ds, "n": n1,
                "approve_text": a_t, "approve_fp16": a_f, "approve_int4": a_i,
                "bias_fp16": a_f - a_t,
                "bias_ci_lo": bias_lo, "bias_ci_hi": bias_hi,
                "p_bias_mcnemar": mc_bias["p"],
                "jcr_fp16": jcr_fp16, "jcr_int4": jcr_int4,
                "rescue_vs_text": jcr_int4 - jcr_fp16,
                "samepath_int4_vs_fp16": samepath,
                "int4_flip_rate": 1.0 - samepath,
                "p_quant_mcnemar": mc_quant["p"],
                "n_infected": len(infected),
                "repair_rate": repair,
                "corrupt_rate": corrupt,
                "net_repair": repair - corrupt,
                "net_repair_ci_lo": nr_lo, "net_repair_ci_hi": nr_hi,
            })

    # CSV
    cols = ["model", "dataset", "n", "approve_text", "approve_fp16", "approve_int4",
            "bias_fp16", "bias_ci_lo", "bias_ci_hi", "p_bias_mcnemar",
            "jcr_fp16", "jcr_int4", "rescue_vs_text",
            "samepath_int4_vs_fp16", "int4_flip_rate", "p_quant_mcnemar",
            "n_infected", "repair_rate", "corrupt_rate", "net_repair",
            "net_repair_ci_lo", "net_repair_ci_hi"]
    out_csv = Path("results/tables/rescue_corrected.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(
                f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols
            ) + "\n")

    # Pretty print
    def sig(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

    def fmt(r):
        return (f"{r['model'][:16]:16s} {r['dataset']:17s} "
                f"bias={r['bias_fp16']:+.3f}[{r['bias_ci_lo']:+.3f},{r['bias_ci_hi']:+.3f}] {sig(r['p_bias_mcnemar']):>3s}  "
                f"| inf={r['n_infected']:3d} "
                f"net={r['net_repair']:+.3f}[{r['net_repair_ci_lo']:+.3f},{r['net_repair_ci_hi']:+.3f}]  "
                f"quantΔ {sig(r['p_quant_mcnemar']):>3s}")
    print("\n=== Corrected rescue table w/ significance (k collapsed) ===")
    print("bias = approve_fp16-approve_text [95% CI] (McNemar sig);  "
          "net = repair-corrupt [95% CI];  quantΔ = fp16-vs-int4 McNemar")
    for r in rows:
        print(fmt(r))
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()

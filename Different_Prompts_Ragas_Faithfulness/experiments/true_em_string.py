import argparse
import json
from pathlib import Path
from statistics import mean

from src.eval.em_f1 import _normalize, exact_match


def smart_match(pred: str, gold: str) -> bool:
    """The headline matcher: combines yes/no handling with substring match."""
    if not pred or not gold:
        return False
    p = _normalize(pred)
    g = _normalize(gold)
    if not g:
        return False

    # 1) direct normalized match
    if p == g:
        return True

    # 2) yes/no answers — check first token of pred
    if g in {"yes", "no"}:
        first = p.split()[0] if p.split() else ""
        return first == g

    # 3) multi-word golds — substring containment
    return g in p


def token_recall(pred: str, gold: str, threshold: float = 0.8) -> bool:
    """Returns True if at least `threshold` fraction of gold's tokens appear in pred."""
    if not pred or not gold:
        return False
    pred_tokens = set(_normalize(pred).split())
    gold_tokens = set(_normalize(gold).split())
    if not gold_tokens:
        return False
    overlap = len(gold_tokens & pred_tokens)
    return (overlap / len(gold_tokens)) >= threshold


def substring_match(pred: str, gold: str) -> bool:
    p = _normalize(pred)
    g = _normalize(gold)
    if not g:
        return False
    return g in p


def score_file(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("error") is None
            and r.get("pred") is not None
            and r.get("gold") is not None]

    if not rows:
        return {"file": path.name, "n": 0}

    insuf = sum(1 for r in rows if "INSUFFICIENT" in (r["pred"] or "").upper())

    em_strict = mean(exact_match(r["pred"], r["gold"]) for r in rows)
    em_substring = mean(1.0 if substring_match(r["pred"], r["gold"]) else 0.0 for r in rows)
    em_smart = mean(1.0 if smart_match(r["pred"], r["gold"]) else 0.0 for r in rows)
    em_recall = mean(1.0 if token_recall(r["pred"], r["gold"], 0.8) else 0.0 for r in rows)

    return {
        "file": path.name,
        "condition": rows[0].get("condition"),
        "dataset": rows[0].get("dataset"),
        "n": len(rows),
        "insufficient_pct": 100 * insuf / len(rows),
        "em_strict_pct": 100 * em_strict,
        "em_substring_pct": 100 * em_substring,
        "em_smart_pct": 100 * em_smart,
        "em_token_recall_pct": 100 * em_recall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="results/runs",
                    help="Directory to scan (default: results/runs)")
    ap.add_argument("--files", nargs="+", default=None,
                    help="Specific files (overrides --in)")
    ap.add_argument("--out", default="results/tables/true_em_string.csv",
                    help="Output CSV path")
    args = ap.parse_args()

    if args.files:
        paths = [Path(f) for f in args.files]
    else:
        in_dir = Path(args.in_dir)
        paths = sorted(p for p in in_dir.glob("*.jsonl") if not p.name.startswith("jcr_"))

    if not paths:
        print(f"No JSONL files found.")
        return

    rows = [score_file(p) for p in paths]

    # Print formatted table
    print(f"\nString-based EM check across {len(rows)} file(s):\n")
    header = (f"{'file':<48} {'cond':<6} {'n':>5} {'INSUF':>7} "
              f"{'EM strict':>11} {'substr':>9} {'smart':>9} {'recall':>9}")
    print(header)
    print("-" * len(header))
    for r in rows:
        if r.get("n", 0) == 0:
            print(f"{r['file']:<48}  -- empty --")
            continue
        print(f"{r['file']:<48} "
              f"{r.get('condition', ''):<6} "
              f"{r['n']:>5} "
              f"{r['insufficient_pct']:>6.1f}% "
              f"{r['em_strict_pct']:>9.2f}% "
              f"{r['em_substring_pct']:>7.2f}% "
              f"{r['em_smart_pct']:>7.2f}% "
              f"{r['em_token_recall_pct']:>7.2f}%")

    # Write CSV
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["file", "condition", "dataset", "n", "insufficient_pct",
            "em_strict_pct", "em_substring_pct", "em_smart_pct", "em_token_recall_pct"]
    with out_path.open("w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            line = []
            for c in cols:
                v = r.get(c, "")
                if isinstance(v, float):
                    line.append(f"{v:.4f}")
                else:
                    line.append(str(v))
            f.write(",".join(line) + "\n")
    print(f"\nWrote {out_path}")
    print()
    print("LEGEND:")
    print("  EM strict   — canonical exact match after SQuAD normalization (your old EM)")
    print("  substr      — does normalized gold appear as substring in normalized pred?")
    print("  smart       — substring + special handling for yes/no answers (RECOMMENDED)")
    print("  recall      — does pred contain ≥80% of gold's content tokens?")


if __name__ == "__main__":
    main()
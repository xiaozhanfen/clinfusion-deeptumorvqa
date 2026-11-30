#!/usr/bin/env python
"""Compare two rollout prediction jsonl files by qid.

Used for
  (a) sanity check: re-running the same questions should reproduce predictions,
  (b) runbook step 3: seed0 vs seed1/seed2 determinism verification.

Reports, on the intersection of qids: common / only-A / only-B counts,
how many generations differ byte-for-byte, how many differ in the extracted
MC letter, and each side's accuracy on that same intersection (fair slice
comparison). Uses the official deeptumorvqa metrics, same as score_predictions.py.

Example:
  python scripts/compare_preds.py results/zeroshot/seed0_pred1000.jsonl \
      results/zeroshot/seed1_limit1000/rollout/generation_output.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deeptumorvqa.data.loader import load_qa
from deeptumorvqa.eval.metrics import extract_letter

PROJ = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJ / "cache" / "data" / "DeepTumorVQA_2.0"


def pred_text(rec: dict) -> str:
    raw = (rec.get("model_generation") or rec.get("raw_output")
           or rec.get("pred_answer") or "")
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    return raw


def load(path: Path, limit: int | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            if limit is not None and i >= limit:
                break
            rec = json.loads(line)
            out[rec["qid"]] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="prediction jsonl (e.g. seed0)")
    ap.add_argument("b", help="prediction jsonl (e.g. seed1)")
    ap.add_argument("--limit-a", type=int, default=None, help="only read first N of A")
    ap.add_argument("--limit-b", type=int, default=None, help="only read first N of B")
    ap.add_argument("--show", type=int, default=5, help="how many letter-differing examples to print")
    args = ap.parse_args()

    bm_index = {q["qid"]: q for q in load_qa("benchmark", Path(DEFAULT_DATA_DIR))}
    a = load(Path(args.a), args.limit_a)
    b = load(Path(args.b), args.limit_b)
    common = sorted(set(a) & set(b))

    print(f"A = {args.a}" + (f"  (first {args.limit_a})" if args.limit_a else ""))
    print(f"B = {args.b}" + (f"  (first {args.limit_b})" if args.limit_b else ""))
    print(f"common qids: {len(common)}   only-A: {len(set(a) - set(b))}   only-B: {len(set(b) - set(a))}")
    if not common:
        return 1

    text_diff = letter_diff = 0
    acc_a = acc_b = 0
    examples: list[tuple[str, str, str, str]] = []
    for qid in common:
        ta, tb = pred_text(a[qid]), pred_text(b[qid])
        la, lb = extract_letter(ta), extract_letter(tb)
        if ta != tb:
            text_diff += 1
        if la != lb:
            letter_diff += 1
            if len(examples) < args.show:
                examples.append((qid, ta, tb, bm_index[qid]["correct_option"]))
        gold = bm_index[qid]["correct_option"]
        acc_a += la == gold
        acc_b += lb == gold

    n = len(common)
    print(f"generation text differs: {text_diff}/{n} ({text_diff / n:.4%})")
    print(f"extracted letter differs: {letter_diff}/{n} ({letter_diff / n:.4%})")
    print(f"accuracy on intersection: A {acc_a / n:.2%}   B {acc_b / n:.2%}   (n={n})")
    for qid, ta, tb, gold in examples:
        print(f"\n[{qid}] gold={gold}\n  A: {ta[:300]!r}\n  B: {tb[:300]!r}")
    return 0 if letter_diff == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

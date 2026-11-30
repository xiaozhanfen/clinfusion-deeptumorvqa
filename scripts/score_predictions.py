#!/usr/bin/env python
"""Score ClinFusion predictions with the *official* DeepTumorVQA MC metrics.

Input: a jsonl where each line has `qid` and a raw model output under
`model_generation` (ClinFusion rollout.py) or `raw_output`/`pred_answer`.

Usage:
  python scripts/score_predictions.py results/zeroshot/seed0/generation_output.jsonl \
      --out results/zeroshot/seed0/accuracy.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from deeptumorvqa.data.loader import load_qa
from deeptumorvqa.eval.metrics import aggregate, extract_letter

PROJ = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJ / "cache" / "data" / "DeepTumorVQA_2.0"
REPO_DATA_DIR = PROJ / "data"
SUPER_TYPES = ["recognition", "measurement", "visual reasoning", "medical reasoning"]


def resolve_data_dir(p: str) -> Path:
    """Find the benchmark QA file under the supplied data root or local data directory."""
    for root in (Path(p), REPO_DATA_DIR):
        if (root / "benchmark" / "test_qa.json").exists():
            if str(root) != str(p):
                print(f"[note] Looking for the benchmark QA in {root / 'benchmark' / 'test_qa.json'}")
            return root
    raise SystemExit(
        f"Could not find benchmark/test_qa.json in {p} or {REPO_DATA_DIR}. "
        "Obtain the official DeepTumorVQA v2 data and pass its root with --data-dir.")


def load_predictions(path: Path, bm_index: dict) -> tuple[list[dict], list[dict]]:
    preds, broken = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r.get("qid")
            raw = r.get("model_generation") or r.get("raw_output") or r.get("pred_answer") or ""
            preds.append({"qid": qid, "pred_answer": raw})
            if qid in bm_index and extract_letter(raw) == "":
                broken.append({"qid": qid, "raw": raw[:200]})
    return preds, broken


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", help="jsonl with qid + model_generation")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out", default=None, help="markdown report path")
    args = ap.parse_args()

    data_dir = resolve_data_dir(args.data_dir)
    questions = load_qa("benchmark", data_dir)
    bm_index = {q["qid"]: q for q in questions}

    preds, broken = load_predictions(Path(args.preds), bm_index)
    metrics = aggregate(preds, bm_index, fmt="mc")

    n_missing = len(bm_index) - len({p["qid"] for p in preds})
    lines = [
        f"# MC accuracy — {args.preds}",
        "",
        f"- questions scored: {metrics['overall']['n_total']} / {len(bm_index)} (missing {n_missing})",
        f"- letter-parse failures: {len(broken)}",
        f"- **overall: {metrics['overall']['accuracy'] * 100:.2f}%**",
        "",
        "| super type | acc | n |",
        "|---|---|---|",
    ]
    for st in SUPER_TYPES:
        m = metrics["by_super_type"].get(st)
        if m:
            lines.append(f"| {st} | {m['accuracy'] * 100:.2f}% | {m['n_total']} |")
    for st, m in metrics["by_super_type"].items():
        if st not in SUPER_TYPES:
            lines.append(f"| {st} | {m['accuracy'] * 100:.2f}% | {m['n_total']} |")

    lines += ["", "## by subtype", "", "| subtype | acc | n |", "|---|---|---|"]
    by_type: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    q_by_subtype = {}
    for q in questions:
        q_by_subtype.setdefault(q["question_subtype"], q["question_type"])
    for st, m in metrics["by_subtype"].items():
        by_type[q_by_subtype.get(st, "?")].append((st, m))
    for st_type in SUPER_TYPES + [k for k in by_type if k not in SUPER_TYPES]:
        for st, m in sorted(by_type.get(st_type, []), key=lambda x: x[1]["accuracy"]):
            lines.append(f"| {st_type} / {st} | {m['accuracy'] * 100:.2f}% | {m['n_total']} |")

    if broken:
        lines += ["", "## parse failures (first 20)", ""]
        for b in broken[:20]:
            lines.append(f"- {b['qid']}: {b['raw']!r}")

    text = "\n".join(lines) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

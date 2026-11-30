#!/usr/bin/env python
"""DeepTumorVQA benchmark -> ClinFusion inference jsonl.

One line per benchmark question, in the format consumed by
`eval/InferenceEngine/rollout.py`:

    {"qid": ..., "image_id": ..., "messages": {"prompt": <str>, "nifti": [<abs .nii.gz>]}}

The prompt text is produced by the *official* DeepTumorVQA prompt builder
(`deeptumorvqa.data.prompt.build_prompt`, input_mode="3d_volume", fmt="mc");
nothing is hand-written here.

Usage (from the project root, with the ClinFusion env):
  python scripts/dtvqa_to_clinfusion.py --out data/dtvqa_bench_10k.jsonl
  python scripts/dtvqa_to_clinfusion.py --limit 200 --out data/dtvqa_bench_pilot200.jsonl
  python scripts/dtvqa_to_clinfusion.py --shard 0 --num-shards 8 --out data/shard0.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deeptumorvqa.data.prompt import SYSTEM_PROMPT_VQA, build_prompt

PROJ = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJ / "cache" / "data" / "DeepTumorVQA_2.0"
INPUT_MODE = "3d_volume"
FMT = "mc"


def load_questions(data_dir: Path, split: str) -> list[dict]:
    if split != "benchmark":
        raise SystemExit("only the benchmark split has 3D CT volumes hosted online")
    with open(data_dir / "benchmark" / "test_qa.json") as f:
        return json.load(f)["questions"]


def nifti_path(data_dir: Path, split: str, image_id: str) -> Path:
    """Mirror of deeptumorvqa.data.loader.asset_path for input_mode='3d_volume'."""
    return (data_dir / split / "ct" / image_id / "ct.nii.gz").resolve()


def build_records(questions: list[dict], data_dir: Path, with_system_prompt: bool) -> list[dict]:
    records = []
    for q in questions:
        prompt = build_prompt(q, INPUT_MODE, FMT)
        if with_system_prompt:
            # ClinFusion's adapter builds a single user turn; the official protocol
            # puts SYSTEM_PROMPT_VQA in a system turn, so fold it into the user text.
            prompt = f"{SYSTEM_PROMPT_VQA}\n\n{prompt}"
        records.append({
            "qid": q["qid"],
            "image_id": q["image_id"],
            "question_type": q.get("question_type"),
            "question_subtype": q.get("question_subtype"),
            "correct_option": q.get("correct_option"),
            "messages": {
                "prompt": prompt,
                "nifti": [str(nifti_path(data_dir, "benchmark", q["image_id"]))],
            },
        })
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--split", default="benchmark")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--no-system-prompt", action="store_true",
                    help="omit SYSTEM_PROMPT_VQA (default: fold it into the user turn)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    questions = load_questions(data_dir, args.split)
    if args.limit:
        questions = questions[:args.limit]
    if args.num_shards > 1:
        questions = questions[args.shard::args.num_shards]

    records = build_records(questions, data_dir, not args.no_system_prompt)

    missing = sorted({r["image_id"] for r in records
                      if not Path(r["messages"]["nifti"][0]).exists()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"wrote {len(records)} records -> {out}")
    print(f"unique image_ids: {len({r['image_id'] for r in records})}")
    print(f"missing nifti files: {len(missing)}")
    if missing:
        print("  e.g. " + ", ".join(missing[:5]))
    if records:
        print("--- first prompt ---")
        print(records[0]["messages"]["prompt"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

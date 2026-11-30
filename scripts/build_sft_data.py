#!/usr/bin/env python
"""Build the LoRA-SFT training set for ClinFusion on DeepTumorVQA.

Input is `train/train_qa.csv` **only** — `val_qa_pool.csv` and the benchmark are
explicitly checked against and must never leak into training.

Steps:
  1. stratified sample ~30k rows over the 42 question subtypes (proportional,
     floor of 1 per subtype; deterministic seed);
  2. hard contamination checks (source file, split column, benchmark qids,
     val_qa_pool qids/image ids);
  3. write data/sft_30k.jsonl in ClinFusion's input format + the unique BDMAP id
     list used to download the 3D volumes.

Usage:
  python scripts/build_sft_data.py --n 30000
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
DATA_DIR = PROJ / "cache" / "data" / "DeepTumorVQA_2.0"
INPUT_MODE = "3d_volume"
FMT = "mc"

# train_qa.csv column -> benchmark-record key expected by build_prompt()
COL_MAP = {
    "multiple-choice question": "mc_question",
    "correct option": "correct_option",
    "question type": "question_type",
    "question subtype": "question_subtype",
    "sex": "sex",
    "age": "age",
    "scanner": "scanner",
    "contrast": "contrast",
    "spacing": "spacing",
    "shape": "shape",
}


def load_train(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def stratified_sample(rows: list[dict], n: int, seed: int, key: str) -> list[dict]:
    """Proportional-to-size allocation with a floor of one per stratum."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)

    total = len(rows)
    quota = {g: max(1, round(n * len(rows_g) / total)) for g, rows_g in groups.items()}
    # trim / top up to exactly n while respecting group sizes
    def adjust(delta: int):
        for g in sorted(groups, key=lambda g: len(groups[g]), reverse=delta > 0):
            if delta == 0:
                return
            head = len(groups[g]) - quota[g] if delta > 0 else quota[g] - 1
            step = min(abs(delta), head)
            quota[g] += step * (1 if delta > 0 else -1)
            delta -= step * (1 if delta > 0 else -1)

    adjust(n - sum(quota.values()))

    rng = random.Random(seed)
    out = []
    for g, rows_g in groups.items():
        idx = sorted(rng.sample(range(len(rows_g)), quota[g]))
        out.extend(rows_g[i] for i in idx)
    rng.shuffle(out)
    return out


def as_prompt_record(row: dict) -> dict:
    from deeptumorvqa.data.prompt import build_prompt

    q = {v: row.get(k, "") for k, v in COL_MAP.items()}
    q["mc_question"] = row["multiple-choice question"]
    prompt = build_prompt(q, INPUT_MODE, FMT)
    return q, prompt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(PROJ / "data" / "sft_30k.jsonl"))
    ap.add_argument("--cases-out", default=str(PROJ / "data" / "sft_cases.txt"),
                    help="list of CT cases actually used by the sample")
    ap.add_argument("--case-ids-file", default=None,
                    help="restrict the question pool to these BDMAP cases "
                         "(e.g. data/abdomenatlas_cases.txt produced by download_assets.py abdomen)")
    ap.add_argument("--ct-root", default=str(PROJ / "cache" / "data" / "AbdomenAtlas3.0Mini" / "image_only"),
                    help="directory holding <BDMAP_id>/ct.nii.gz (train CTs come from AbdomenAtlas)")
    ap.add_argument("--keep-benchmark-cases", action="store_true",
                    help="do NOT drop cases whose CT is also used by the benchmark (default: drop)")
    ap.add_argument("--no-system-prompt", action="store_true")
    ap.add_argument("--stats-only", action="store_true",
                    help="report the sampling statistics (unique CT cases / disk need) and exit")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_csv = data_dir / "train" / "train_qa.csv"
    rows = load_train(train_csv)
    print(f"[load] {len(rows)} rows from {train_csv}")

    bad_split = [r for r in rows if r.get("split") != "train"]
    if bad_split:
        raise SystemExit(f"contamination: {len(bad_split)} rows have split != 'train'")

    bench = json.load(open(data_dir / "benchmark" / "test_qa.json"))["questions"]
    bench_qids = {q["qid"] for q in bench}
    bench_imgs = {q["image_id"] for q in bench}

    if not args.keep_benchmark_cases:
        n_before = len(rows)
        rows = [r for r in rows if r["Image ID"] not in bench_imgs]
        print(f"[pool] dropped rows on benchmark CT cases: {n_before - len(rows)}")

    if args.case_ids_file:
        pool = {ln.strip() for ln in Path(args.case_ids_file).read_text().splitlines() if ln.strip()}
        n_before = len(rows)
        rows = [r for r in rows if r["Image ID"] in pool]
        print(f"[pool] restricted to {args.case_ids_file} ({len(pool)} cases): "
              f"kept {len(rows)}/{n_before} rows, {len({r['Image ID'] for r in rows})} cases")

    sample = stratified_sample(rows, args.n, args.seed, "question subtype")
    print(f"[sample] {len(sample)} rows over {len({r['question subtype'] for r in sample})} subtypes")

    if args.stats_only:
        per_case = Counter(r["Image ID"] for r in sample)
        print(f"[stats] unique CT cases: {len(per_case)}")
        print(f"[stats] questions/case: min={min(per_case.values())} "
              f"max={max(per_case.values())} mean={len(sample) / len(per_case):.1f}")
        print(f"[stats] pool cases: {len({r['Image ID'] for r in rows})}")
        return 0

    # ---- contamination guards -------------------------------------------------
    val_csv = data_dir / "train" / "val_qa_pool.csv"
    val_qids = val_imgs = set()
    if val_csv.exists():
        val = load_train(val_csv)
        val_qids = {r["Question ID"] for r in val}
        val_imgs = {r["Image ID"] for r in val}
        print(f"[guard] val_qa_pool.csv: {len(val)} rows loaded")
    else:
        print(f"[guard] WARNING: {val_csv} missing — val-pool overlap NOT checked")

    hits = {
        "benchmark qid": sum(1 for r in sample if r["Question ID"] in bench_qids),
        "benchmark image": sum(1 for r in sample if r["Image ID"] in bench_imgs),
        "benchmark cases": len({r["Image ID"] for r in sample if r["Image ID"] in bench_imgs}),
        "val qid": sum(1 for r in sample if r["Question ID"] in val_qids),
        "val image": sum(1 for r in sample if r["Image ID"] in val_imgs),
    }
    print(f"[guard] overlaps: {hits}")
    if hits["benchmark qid"] or hits["val qid"]:
        raise SystemExit("contamination: sampled Question IDs overlap benchmark/val")
    if hits["benchmark cases"] and not args.keep_benchmark_cases:
        raise SystemExit("contamination: sampled cases are also used by the benchmark")

    # ---- build records --------------------------------------------------------
    from deeptumorvqa.data.prompt import SYSTEM_PROMPT_VQA

    records = []
    q_counts = Counter()
    for r in sample:
        _, prompt = as_prompt_record(r)
        if not args.no_system_prompt:
            prompt = f"{SYSTEM_PROMPT_VQA}\n\n{prompt}"
        q_counts[r["question subtype"]] += 1
        records.append({
            "qid": f"train_{r['Question ID']}",
            "image_id": r["Image ID"],
            "question_type": r["question type"],
            "question_subtype": r["question subtype"],
            "answer_letter": r["correct option"].strip().upper(),
            "messages": {
                "prompt": prompt,
                "nifti": [str((Path(args.ct_root) / r["Image ID"] / "ct.nii.gz").resolve())],
            },
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[write] {len(records)} records -> {out}")

    cases = sorted({r["image_id"] for r in records})
    Path(args.cases_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.cases_out).write_text("\n".join(cases) + "\n")
    print(f"[write] {len(cases)} unique CT cases -> {args.cases_out}")

    per_case = Counter(r["image_id"] for r in records)
    print(f"[stats] questions per case: min={min(per_case.values())} "
          f"max={max(per_case.values())} mean={len(records) / len(per_case):.1f}")
    print(f"[stats] subtype coverage: {len(q_counts)}; min per subtype={min(q_counts.values())}")
    print("--- example record ---")
    print(json.dumps(records[0], indent=1)[:900])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

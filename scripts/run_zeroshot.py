#!/usr/bin/env python
"""Run one ClinFusion zero-shot MC shard on the DeepTumorVQA benchmark.

Pipeline: build/lookup the inference jsonl -> write a rollout config -> run
`eval/tools/launch_inference.sh` (Ray + vLLM-free HF generate, greedy) -> score
with the official DeepTumorVQA MC metrics.

Requires 3D benchmark volumes under cache/data/DeepTumorVQA_2.0/benchmark/ct/.

Examples:
  # 200-question pilot (smoke test of the whole chain)
  CUDA_VISIBLE_DEVICES=1 python scripts/run_zeroshot.py --seed 0 --limit 200

  # full benchmark, shard 0 of 8 (resume-friendly)
  CUDA_VISIBLE_DEVICES=1 python scripts/run_zeroshot.py --seed 0 --num-shards 8 --shard 0
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
REPO = PROJ / "ClinFusion"
sys.path.insert(0, str(PROJ / "scripts"))

from dtvqa_to_clinfusion import DEFAULT_DATA_DIR, build_records, load_questions  # noqa: E402

YAML_TEMPLATE = """\
path_config:
  python_executable: "{python}"
  input_data_path: "{jsonl}"
  final_output_path: "{outdir}"

cluster_config:
  total_gpus: {total_gpus}
  gpus_per_worker: 1

model_config:
  model_type: "custom"
  model_path: "cache/models/{ckpt}"
  model_definition_path: "{model_definition}"

generation_config:
  batch_size: {batch_size}
  max_new_tokens: {max_new_tokens}
  temperature: 0.0
  top_p: 1.0
  seed: {seed}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, help="generation_config.seed (worker seed = seed + worker_id)")
    ap.add_argument("--run-name", default="zeroshot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--ckpt", default="ClinFusion-8B")
    ap.add_argument("--model-definition",
                    default=str(PROJ / "scripts" / "custom_adapter" / "medevalkit_adapter_cached.py"),
                    help="adapter used by rollout.py; default is our subclass that fixes "
                         "upstream's per-volume 3D cache key (see that file's docstring)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="deeptumorvqa evaluate.py default is 256")
    ap.add_argument("--total-gpus", type=int, default=1)
    ap.add_argument("--no-system-prompt", action="store_true")
    ap.add_argument("--master-port", default=None, help="Ray head port (default: 6400+seed)")
    ap.add_argument("--gpus", default=None,
                    help="value for CUDA_VISIBLE_DEVICES (set here instead of on the command line so "
                         "the GPU mask is set before launching the workers)")
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--all-shards", action="store_true",
                    help="run --shard 0..num-shards-1 sequentially (one background command for the "
                         "whole 10K), skipping shards that already have predictions, then merge "
                         "and score them into <run-root>/pred.jsonl + accuracy.md")
    args = ap.parse_args()

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    if args.limit:
        tag = f"seed{args.seed}_limit{args.limit}"
    else:
        tag = f"seed{args.seed}"
    run_root = PROJ / "results" / args.run_name
    run_dir = run_root / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # everything (including the Ray/rollout children) also goes to run.log, so the
    # run is self-documenting and survives losing the terminal buffer
    log_fd = open(run_dir / "run.log", "a", buffering=1)
    os.dup2(log_fd.fileno(), 1)
    os.dup2(log_fd.fileno(), 2)
    print(f"\n===== run start {time.strftime('%F %T')} =====", flush=True)

    shards = range(args.num_shards) if args.all_shards else [args.shard]
    done, failed = [], []
    for shard in shards:
        try:
            got = run_shard(args, shard)
        except subprocess.CalledProcessError as e:
            # keep going: a later shard may be fine, and the failed one stays resumable
            failed.append(shard)
            print(f"[error] shard {shard} failed with exit code {e.returncode}; "
                  f"continuing with the next shard (re-run to resume this one)", flush=True)
            continue
        if got is not None:
            done.append(got)

    if failed:
        print(f"[summary] failed shards: {failed}", flush=True)
    if args.skip_score:
        return 1 if failed else 0
    if args.all_shards and len(done) > 1:
        return score_merged(run_dir, done, args) or (1 if failed else 0)
    return score_one(done[-1], args) if done else 1


def run_shard(args, shard: int):
    """Build the shard input + config and run inference. Returns the pred jsonl path, or
    None if this shard was already complete (that is the resume mechanism at shard level)."""
    suffix = f"_shard{shard}of{args.num_shards}" if args.num_shards > 1 else ""
    run_dir = PROJ / "results" / args.run_name / (f"seed{args.seed}" + (f"_limit{args.limit}" if args.limit else "") + suffix)
    run_dir.mkdir(parents=True, exist_ok=True)
    preds = run_dir / "rollout" / "generation_output.jsonl"
    if preds.exists():
        print(f"[skip] shard {shard}: {preds} already exists "
              f"({sum(1 for _ in open(preds))} records)", flush=True)
        return preds

    # 1. inference input (jsonl)
    jsonl = run_dir / "input.jsonl"
    if not jsonl.exists():
        qs = load_questions(Path(args.data_dir), "benchmark")
        if args.limit:
            qs = qs[:args.limit]
        if args.num_shards > 1:
            qs = qs[shard::args.num_shards]
        records = build_records(qs, Path(args.data_dir), not args.no_system_prompt)
        with open(jsonl, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"[data] shard {shard}: wrote {len(records)} records -> {jsonl}", flush=True)
    else:
        print(f"[data] shard {shard}: reusing {jsonl}", flush=True)

    # 2. rollout config (paths relative to the ClinFusion repo root are required)
    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(YAML_TEMPLATE.format(
        python=str(PROJ / "env" / "bin" / "python"),
        jsonl=str(jsonl),
        outdir=str(run_dir / "rollout"),
        total_gpus=args.total_gpus,
        ckpt=args.ckpt,
        model_definition=args.model_definition,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    ))

    # 3. run inference
    env = os.environ.copy()
    env.setdefault("MASTER_PORT", args.master_port or str(6400 + args.seed))
    env.setdefault("HF_HOME", str(PROJ / "cache" / "hf"))
    # supplies the missing `vortex_io` storage backend so the 3D volume cache works
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJ / "scripts" / "vendor"), env.get("PYTHONPATH", "")])
    if not (REPO / "cache").exists():
        print(f"[warn] {REPO/'cache'} missing -> create the symlink: "
              f"ln -s ../cache {REPO/'cache'}", file=sys.stderr)
    cmd = ["bash", str(REPO / "eval" / "tools" / "launch_inference.sh"), str(cfg_path)]
    print(f"[run] shard {shard} CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')} "
          f"MASTER_PORT={env['MASTER_PORT']}", flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    return preds


def score_one(preds, args) -> int:
    subprocess.run(
        [str(PROJ / "env" / "bin" / "python"), str(PROJ / "scripts" / "score_predictions.py"),
         str(preds), "--data-dir", args.data_dir, "--out", str(Path(preds).parents[1] / "accuracy.md")],
        check=True,
    )
    return 0


def score_merged(run_dir, preds_list, args) -> int:
    """Concatenate the shard predictions into run_dir/pred.jsonl and score the whole 10K."""
    merged = run_dir / "pred.jsonl"
    n = 0
    with open(merged, "w") as out:
        for p in preds_list:
            with open(p) as f:
                for line in f:
                    if line.strip():
                        out.write(line)
                        n += 1
    print(f"[merge] {len(preds_list)} shards -> {merged} ({n} records)", flush=True)
    subprocess.run(
        [str(PROJ / "env" / "bin" / "python"), str(PROJ / "scripts" / "score_predictions.py"),
         str(merged), "--data-dir", args.data_dir, "--out", str(run_dir / "accuracy.md")],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

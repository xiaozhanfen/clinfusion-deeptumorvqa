#!/usr/bin/env python
"""Pre-compute ClinFusion's 3D volume cache for a whole split.

Why: `MedEvalKitAdapter._cache_and_load_nii_gz` runs MONAI
(LoadImaged -> Orientationd RAS -> Spacingd 1mm -> ScaleIntensityRanged ->
Resized 32x256x256) on every request, i.e. ~27 s per CT volume; the benchmark has
991 volumes but 10,000 questions, so the same volume is preprocessed ~10x per seed.
The adapter *already* has a cache for this - it is just dead because the private
`vortex_io` package is missing (see scripts/vendor/vortex_io).

This script fills that cache ahead of time (in parallel), producing exactly the same
tensors the adapter would compute, so inference only pays the ~0.01 s load.

Usage:
  python scripts/precompute_volume_cache.py --split benchmark --workers 16
  python scripts/precompute_volume_cache.py --split train --workers 16
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJ / "cache" / "data" / "AbdomenAtlas3.0Mini" / "image_only"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("ATTENTION_BACKEND", "TORCH_SDPA")

sys.path.insert(0, str(PROJ / "scripts" / "vendor"))
sys.path.insert(0, str(PROJ / "ClinFusion"))

TARGET_SIZE = (32, 256, 256)  # merlin_volume_depth, merlin_image_size, merlin_image_size

_PREPROCESS = None


def _init_worker():
    global _PREPROCESS
    from custom_model.medevalkit_adapter_qwen3_vl import _ct_preprocessing_flexible
    _PREPROCESS = _ct_preprocessing_flexible


def _work(args: tuple[str, str]) -> tuple[str, float, bool]:
    nii, cache_path = args
    cp = Path(cache_path)
    if cp.exists():
        return nii, 0.0, True
    from vortex_io.storage import Blosc2NDArrStorage

    cp.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    volume = _PREPROCESS(nii, target_size=TARGET_SIZE)
    Blosc2NDArrStorage().save(volume.contiguous().numpy(), cp)
    return nii, time.time() - t, False


def default_cache_root(ckpt: str = "ClinFusion-8B") -> Path:
    """The directory the adapter actually reads, i.e. the one `multi_enc_utils.py:73`
    builds: <CT_volume_cache>/depth_{D}_size_{S}_channel_{C} (its "My cache path" branch).
    Deriving it from preprocessor_config.json keeps us in sync with upstream."""
    cfg = json.load(open(PROJ / "cache" / "models" / ckpt / "preprocessor_config.json"))
    suffix = (f"depth_{cfg['merlin_volume_depth']}_size_{cfg['merlin_image_size']}"
              f"_channel_{cfg['merlin_num_channels']}")
    return PROJ / "cache" / "3d_volume" / suffix


def collect_tasks(split: str, data_dir: Path, cache_dir: Path,
                  case_ids_file: str | None = None,
                  scan_dir: bool = False) -> list[tuple[str, str]]:
    """Cache path must mirror the adapter's per-case layout: <cache_dir>/<case>/ct.b2nd."""
    tasks = []
    if split == "benchmark":
        with open(data_dir / "benchmark" / "test_qa.json") as f:
            ids = sorted({q["image_id"] for q in json.load(f)["questions"]})
        for iid in ids:
            nii = data_dir / "benchmark" / "ct" / iid / "ct.nii.gz"
            tasks.append((str(nii), str(cache_dir / iid / "ct.b2nd")))
    else:
        if scan_dir:
            ids = sorted(_disk_train_cases())
        else:
            ids_file = Path(case_ids_file) if case_ids_file else PROJ / "data" / "sft_cases.txt"
            with open(ids_file) as f:
                ids = [ln.strip() for ln in f if ln.strip()]
        for iid in ids:
            nii = TRAIN_DIR / iid / "ct.nii.gz"
            tasks.append((str(nii), str(cache_dir / iid / "ct.b2nd")))
    return tasks


def _disk_train_cases() -> set[str]:
    """Cases whose CT has landed in the AbdomenAtlas download tree."""
    if not TRAIN_DIR.is_dir():
        return set()
    return {d.name for d in TRAIN_DIR.iterdir() if d.is_dir()}


def _download_running() -> bool:
    return subprocess.run(["pgrep", "-f", "download_assets.py"],
                          capture_output=True).returncode == 0


def run_pass(tasks: list[tuple[str, str]], cache_dir: Path, workers: int) -> int:
    missing = [t[0] for t in tasks if not Path(t[0]).exists()]
    print(f"[precompute] {len(tasks)} volumes ({len(missing)} missing on disk), "
          f"cache dir={cache_dir}, workers={workers}", flush=True)
    if missing:
        print(f"[precompute] ERROR missing e.g. {missing[:3]}")
        return 1

    t0 = time.time()
    done = skipped = 0
    total_s = 0.0
    with mp.Pool(workers, initializer=_init_worker) as pool:
        for i, (nii, dt, cached) in enumerate(pool.imap_unordered(_work, tasks, chunksize=1), 1):
            done += 1
            skipped += cached
            total_s += dt
            if i % 25 == 0 or i == len(tasks):
                el = time.time() - t0
                eta = el / i * (len(tasks) - i)
                print(f"[precompute] {i}/{len(tasks)} elapsed={el/60:.1f}min eta={eta/60:.1f}min "
                      f"already_cached={skipped}", flush=True)

    n_cached = len(list(cache_dir.glob("*/*.b2nd")))
    print(f"[precompute] done in {(time.time()-t0)/60:.1f} min; "
          f"newly computed={done - skipped}, cache files now={n_cached}, "
          f"mean compute {total_s / max(done - skipped, 1):.1f}s", flush=True)
    return 0


def watch(cache_dir: Path, data_dir: Path, interval: int, workers: int) -> int:
    """Cache volumes as they land while the CT download is still running.

    Download throughput is ~480 train cases/h and this pool does ~1500/h, so caching in the
    background keeps the whole precompute off the critical path. Only cases seen in two
    consecutive scans are read - a directory shows up before its ct.nii.gz is fully
    extracted, and caching a half-written volume would poison training silently.
    """
    prev: set[str] = set()
    while True:
        cur = _disk_train_cases()
        ready = sorted(cur & prev)
        tasks = [(str(TRAIN_DIR / c / "ct.nii.gz"), str(cache_dir / c / "ct.b2nd"))
                 for c in ready if not (cache_dir / c / "ct.b2nd").exists()]
        if tasks:
            print(f"[watch] {len(tasks)} new volumes "
                  f"({len(cur)} cases on disk, {len(prev)} seen last round)", flush=True)
            run_pass(tasks, cache_dir, workers)
        elif not _download_running():
            print(f"[watch] {len(cur)} cases on disk, nothing left to cache and the download "
                  f"has finished; stopping", flush=True)
            return 0
        else:
            print(f"[watch] nothing new ({len(cur)} cases on disk, download still running)",
                  flush=True)
        prev = cur
        time.sleep(interval)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["benchmark", "train"], default="benchmark")
    ap.add_argument("--data-dir", default=str(PROJ / "cache" / "data" / "DeepTumorVQA_2.0"))
    ap.add_argument("--cache-dir", default=None,
                    help="default: <PROJ>/cache/3d_volume/depth_{D}_size_{S}_channel_{C}, "
                         "i.e. the directory the adapter actually reads")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--case-ids-file", default=None,
                    help="for --split train: one case id per line; default data/sft_cases.txt. "
                         "Point this at a list of cases already on disk to precompute "
                         "incrementally while the CT download is still running.")
    ap.add_argument("--watch", type=int, default=0, metavar="SEC",
                    help="--split train only: keep caching volumes as they land, re-scanning "
                         "every SEC seconds, and stop once the CT download has finished. Fills "
                         "the cache in the background so the precompute costs no wall-clock "
                         "time after the download.")
    ap.add_argument("--detach", action="store_true",
                    help="re-exec in a new session with output going to notes/logs/ so a "
                         "multi-hour watch cannot be killed by terminal/session cleanup "
                         "(only the detached child needs the host exec entry)")
    args = ap.parse_args()

    if args.detach and not os.environ.get("DTVQA_DETACHED"):
        log_path = PROJ / "notes" / "logs" / "precompute_watch.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "DTVQA_DETACHED": "1"}
        with open(log_path, "ab") as log:
            proc = subprocess.Popen([sys.executable, *sys.argv], env=env, stdout=log,
                                    stderr=log, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        print(f"[detach] pid {proc.pid}; log -> {log_path}")
        return 0

    cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache_root()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.watch:
        print(f"[watch] caching volumes as they land every {args.watch}s, workers={args.workers}, "
              f"cache dir={cache_dir}", flush=True)
        return watch(cache_dir, Path(args.data_dir), args.watch, args.workers)
    tasks = collect_tasks(args.split, Path(args.data_dir), cache_dir, args.case_ids_file)
    print(f"[precompute] split={args.split}", flush=True)
    return run_pass(tasks, cache_dir, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""LoRA SFT for ClinFusion-8B on the DeepTumorVQA train split.

Design notes:
  * the model/processor are built through ClinFusion's own adapter
    (`custom_model/medevalkit_adapter_qwen3_vl.MedEvalKitAdapter`), so the 3D
    input path is *identical* to inference (MONAI preprocessing + slice sampling
    + multi-encoder processor);
  * every non-LoRA parameter is frozen, i.e. Qwen ViT, DINOv2, ConvNeXt and the
    pe_3d 3D encoder stay untouched;
  * LoRA: r=64, alpha=128, dropout=0.05 on q/k/v/o/gate/up/down of the LLM;
  * loss is computed on the answer tokens only (prompt span set to -100);
  * must be run with cwd=PROJ (the adapter resolves `cache/models/...` relative
    to cwd).

`--gpus` takes one index (single process) or several (`--gpus 1,2` -> one DDP rank
per device, spawned by this same command). Effective batch is
per_device_batch x grad_accum x n_gpus, so `--gpus 1,2 --per-device-batch 8
--grad-accum 1` reproduces the single-GPU `batch 8 x accum 2` (effective 16).

Example (smoke test):
  python scripts/sft_lora.py --gpus 1 --max-steps 20 --out results/sft/smoke
  python scripts/sft_lora.py --gpus 1,2 --max-steps 20 --out results/sft/smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from functools import partial
from pathlib import Path


def _preset_cuda_visible_devices() -> None:
    """CUDA_VISIBLE_DEVICES must be set *before* torch touches the CUDA driver, but the
    GPU mask can also be provided through the `--gpus` flag. Apply it at import time."""
    argv = sys.argv
    if "--gpus" in argv:
        idx = argv.index("--gpus")
        if idx + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[idx + 1]
            # consume it here: argparse never declares --gpus, so leaving it in argv
            # makes the whole invocation fail with "unrecognized arguments"
            del argv[idx:idx + 2]


_preset_cuda_visible_devices()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torch.utils.data.distributed import DistributedSampler  # noqa: E402


def _launch_ddp(world: int) -> int:
    """Re-exec this script once per rank, all under one `python` invocation.

    The host entry point only accepts `python *` commands, so we cannot use torchrun;
    spawning our own children keeps the single-command contract and lets every rank
    inherit the CUDA_VISIBLE_DEVICES set by `--gpus`.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    script = str(Path(__file__).resolve())
    procs = []
    for r in range(world):
        procs.append(subprocess.Popen([sys.executable, script, *sys.argv[1:]],
                                      env={**env, "RANK": str(r), "LOCAL_RANK": str(r)}))
    print(f"[ddp] {world} ranks, master 127.0.0.1:{port}, pids={[p.pid for p in procs]}",
          flush=True)
    return max(p.wait() for p in procs)

PROJ = Path(__file__).resolve().parents[1]
REPO = PROJ / "ClinFusion"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PROJ / "scripts" / "vendor"))  # supplies the missing vortex_io backend

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# model / processor
# ---------------------------------------------------------------------------

def build_model(ckpt: str):
    # our subclass of ClinFusion's adapter: same model/preprocessing, but the 3D
    # volume cache is keyed per case (upstream keys on the file name only)
    sys.path.insert(0, str(PROJ / "scripts" / "custom_adapter"))
    from medevalkit_adapter_cached import MedEvalKitAdapter

    adapter = MedEvalKitAdapter(
        model_path=ckpt,
        model_config={"model_definition_path": "custom_model/medevalkit_adapter_qwen3_vl.py"},
        generation_config={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 8},
    )
    return adapter


# ---------------------------------------------------------------------------
# dataset: 3D volume -> prompt -> labels (answer tokens only)
# ---------------------------------------------------------------------------

class DtvqaSftDataset(Dataset):
    def __init__(self, jsonl: Path, adapter, limit: int | None = None):
        self.records = []
        with open(jsonl) as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        if limit:
            self.records = self.records[:limit]
        self.adapter = adapter
        self.processor = adapter.processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        prompt = rec["messages"]["prompt"]
        nifti = rec["messages"]["nifti"][0]
        letter = rec["answer_letter"]

        # the adapter turns an unreadable volume into a zero placeholder and carries on, so
        # a missing CT would silently train on a blank scan; fail loudly instead
        if not os.path.exists(nifti):
            raise FileNotFoundError(
                f"{nifti} is missing - is the AbdomenAtlas download complete?")

        # identical preprocessing to inference
        volume, processed_inputs = self.adapter._pre_sample_slices_from_volume([nifti], self.processor)
        pil_images = [self.adapter._read_pil_image(x) for x in processed_inputs]
        pil_images = [im for im in pil_images if im is not None]

        content = [{"type": "image"}] * len(pil_images) + [{"type": "text", "text": prompt}]
        prompt_text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        full_text = self.processor.apply_chat_template(
            [{"role": "user", "content": content},
             {"role": "assistant", "content": letter}], tokenize=False)

        kw = dict(images=[pil_images], padding=False, return_tensors="pt",
                  images_kwargs={"volume": [volume]})
        full = self.processor(text=[full_text], **kw)
        prompt_len = self.processor(text=[prompt_text], **kw)["input_ids"].shape[1]

        labels = full["input_ids"].clone()
        labels[:, :prompt_len] = -100
        item = dict(full)
        item["labels"] = labels
        return item


def _pad_text(vals: list, pad_value: int) -> torch.Tensor:
    """Right-pad a list of per-sample (1, L_i) tensors to (B, L_max).

    `__getitem__` uses padding=False so every sample keeps its own length; the text
    tensors are the only ones that need aligning in the batch.
    """
    length = max(v.shape[-1] for v in vals)
    out = torch.full((len(vals), length), pad_value, dtype=vals[0].dtype)
    for i, v in enumerate(vals):
        out[i, : v.shape[-1]] = v[0]
    return out


def collate(batch: list[dict], pad_token_id: int) -> dict:
    """Batch the per-sample processor outputs.

    Image-side tensors are independent per sample (each sample carries its own 32 slices
    and its own 3D volume), so they just concatenate along the leading dim - which is
    exactly what ClinFusion's ImageMultiProcessor produces for a batched call. Only
    input_ids / attention_mask / labels have to be padded, because they are variable
    length and `padding=False` was used downstream.
    """
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if k in ("input_ids", "attention_mask", "labels"):
            pad = {"input_ids": pad_token_id, "attention_mask": 0, "labels": -100}[k]
            out[k] = _pad_text(vals, pad)
        else:
            out[k] = torch.cat(vals, dim=0) if vals[0].dim() > 0 else torch.stack(vals)
    if "attention_mask" not in out:  # never attend to the padding we just added
        out["attention_mask"] = (out["input_ids"] != pad_token_id).long()
    return out


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

def apply_lora(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
    )
    peft_model = get_peft_model(model, cfg)

    # belt and braces: only LoRA weights may require grad (vision towers stay frozen)
    n_vis_trainable = 0
    for name, p in peft_model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
        if p.requires_grad and any(t in name for t in ("visual", "vision", "dinov2", "convnext", "pe_3d")):
            n_vis_trainable += 1
    assert n_vis_trainable == 0, f"{n_vis_trainable} vision params are still trainable"

    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in peft_model.parameters())
    print(f"[lora] trainable tensors: {len(trainable)}  params: {n_train/1e6:.2f}M / {n_total/1e9:.3f}B")
    return peft_model


def _unwrap(model):
    return model.module if isinstance(model, DDP) else model


def train(args, world: int) -> int:
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    if world > 1:
        torch.cuda.set_device(rank)  # pick the NIC/GPU before nccl binds one
        dist.init_process_group("nccl", rank=rank, world_size=world)

    torch.manual_seed(args.seed + rank)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # long run -> keep a self-documenting log that survives losing the terminal buffer
    # (the loss curve itself goes to train_log.jsonl)
    log_fd = open(out_dir / ("train.log" if is_main else f"train_rank{rank}.log"),
                  "a", buffering=1)
    os.dup2(log_fd.fileno(), 1)
    os.dup2(log_fd.fileno(), 2)
    print(f"\n===== sft start {time.strftime('%F %T')} rank={rank}/{world} =====", flush=True)

    device = torch.device("cuda", rank)
    adapter = build_model(args.ckpt)
    model = adapter.llm
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.train()
    if world > 1:
        model = DDP(model, device_ids=[rank], output_device=rank,
                    find_unused_parameters=False, gradient_as_bucket_view=True)

    ds = DtvqaSftDataset(Path(args.data), adapter, limit=args.limit)
    pad_token_id = adapter.processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = adapter.processor.tokenizer.eos_token_id
    sampler = (DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True,
                                  drop_last=True) if world > 1 else None)
    dl = DataLoader(ds, batch_size=args.per_device_batch, sampler=sampler,
                    shuffle=sampler is None, num_workers=args.num_workers,
                    collate_fn=partial(collate, pad_token_id=pad_token_id),
                    pin_memory=True, drop_last=True)
    print(f"[data] {len(ds)} samples, {len(dl)} micro-batches/epoch/rank "
          f"(per-device batch {args.per_device_batch} x accum {args.grad_accum} "
          f"x {world} gpu => effective batch "
          f"{args.per_device_batch * args.grad_accum * world})", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    total_steps = max(1, len(dl) // args.grad_accum * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * 0.5 * (1 + math.cos(math.pi * prog))

    log_path = out_dir / "train_log.jsonl"
    log_f = open(log_path, "a") if is_main else None
    step = 0
    t0 = time.time()
    running = 0.0
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)  # a different shard split every epoch
        for i, batch in enumerate(dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running += out.loss.item()

            if (i + 1) % args.grad_accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    # `running` accumulates one value per *micro-batch*, so the number of
                    # values since the last log is log_every * grad_accum - dividing by
                    # log_every alone would report grad_accum x the true mean CE.
                    loss_sum = torch.tensor(running, device=device)
                    if world > 1:
                        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)  # -> mean over ranks
                    rec = {"step": step, "epoch": epoch,
                           "loss": loss_sum.item() / (args.log_every * args.grad_accum * world),
                           "lr": lr_at(step), "elapsed_s": round(time.time() - t0, 1),
                           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                    if is_main:
                        print(json.dumps(rec), flush=True)
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
                    running = 0.0
                if args.save_every and step % args.save_every == 0 and is_main:
                    ck = out_dir / f"checkpoint-{step}"
                    _unwrap(model).save_pretrained(ck)
                    print(f"[ckpt] saved {ck}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break

    if is_main:
        _unwrap(model).save_pretrained(out_dir / "final")
        adapter.processor.save_pretrained(out_dir / "final_processor")
        log_f.close()
    print(f"[done] rank={rank} steps={step} adapter -> {out_dir/'final'} "
          f"peak_gpu={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJ / "data" / "sft_30k.jsonl"))
    ap.add_argument("--ckpt", default="cache/models/ClinFusion-8B")
    ap.add_argument("--out", default=str(PROJ / "results" / "sft" / "lora"))
    ap.add_argument("--per-device-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable gradient checkpointing: skips the backward recompute "
                         "(faster) but activation memory then scales with the batch size")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = full run (smoke test knob)")
    ap.add_argument("--limit", type=int, default=None, help="cap dataset size (smoke test knob)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--detach", action="store_true",
                    help="re-exec in a new session so a 13h run cannot be killed by "
                         "terminal/session cleanup (only the detached process needs the "
                         "host exec entry)")
    args = ap.parse_args()

    if args.detach and not os.environ.get("DTVQA_DETACHED"):
        log_path = PROJ / "notes" / "logs" / "sft_full.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log:
            proc = subprocess.Popen([sys.executable, *sys.argv],
                                    env={**os.environ, "DTVQA_DETACHED": "1"},
                                    stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        print(f"[detach] pid {proc.pid}; log -> {log_path}")
        return 0

    # `--gpus 1,2` -> two DDP ranks; each child re-enters here with RANK/LOCAL_RANK set
    world = int(os.environ.get("DTVQA_WORLD", "0"))
    if not world:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        world = max(1, len([g for g in visible.split(",") if g.strip()]))
    if world > 1 and "RANK" not in os.environ:
        os.environ["DTVQA_WORLD"] = str(world)
        return _launch_ddp(world)
    return train(args, world)


if __name__ == "__main__":
    raise SystemExit(main())

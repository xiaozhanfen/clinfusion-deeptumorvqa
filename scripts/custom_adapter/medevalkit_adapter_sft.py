"""Inference adapter for the LoRA-tuned ClinFusion model (runbook step 6).

ClinFusion's adapter hardcodes the base LLM it loads:

    original_qwen3_vl_path = {"32b" in model_path: ...}[...]   # only the "32b" check uses model_path

so there is no config knob that points it at a fine-tuned checkpoint, and overwriting the
shared base weights in `cache/models/Qwen3-VL-8B-Instruct` is not an option. This shim
therefore subclasses the cache-fixed adapter and wraps the LLM with the trained LoRA
adapter after `super().__init__()` has built it (PEFT applies the low-rank update inside
each forward, which is the standard PEFT inference path - no merge step needed).

Point `run_zeroshot.py --model-definition <this file>` at it to evaluate
`results/sft/lora/final`. Override the adapter directory with `SFT_LORA_DIR` if you want
to evaluate an earlier checkpoint (e.g. `results/sft/lora/checkpoint-1000`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from medevalkit_adapter_cached import MedEvalKitAdapter as _CachedAdapter  # noqa: E402

PROJ = Path(__file__).resolve().parents[2]
DEFAULT_LORA_DIR = PROJ / "results" / "sft" / "lora" / "final"


class MedEvalKitAdapter(_CachedAdapter):
    def __init__(self, model_path, model_config, generation_config):
        super().__init__(model_path, model_config, generation_config)

        from peft import PeftModel

        lora_dir = Path(os.environ.get("SFT_LORA_DIR") or DEFAULT_LORA_DIR)
        if not (lora_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"[sft-adapter] no LoRA adapter at {lora_dir}")

        print(f"[sft-adapter] wrapping LLM with LoRA adapter from {lora_dir}", flush=True)
        # greedy decoding was already pinned on the base model's generation_config by
        # _CachedAdapter.__init__; PeftModel forwards it, so the protocol is unchanged.
        self.llm = PeftModel.from_pretrained(self.llm, str(lora_dir))
        self.llm.eval()
        print("[sft-adapter] LoRA adapter loaded", flush=True)

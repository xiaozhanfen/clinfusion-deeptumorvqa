"""Adapter shim: keeps ClinFusion's model/preprocessing untouched but fixes two bugs that
made its 3D inference path wrong and slow.

(1) Decoding is not greedy (silently samples).
(2) The per-volume 3D cache key collides across cases, and inference bypasses it entirely.

--- (1) decoding ---------------------------------------------------------------

Upstream `generate()` only *adds* `do_sample=True` when `temperature > 0` and never pins
`do_sample=False`. Because our config sets `temperature: 0.0`, `do_sample` is absent from
the call, so HF falls back to the checkpoint's `generation_config.json`
(Qwen3-VL-8B-Instruct: `do_sample=true, temperature=0.7, top_k=20, top_p=0.8`). The run
therefore *sampled*: re-running one question gave a different answer ~40% of the time,
and `temperature: 0.0` in the runbook was never honoured. Fixed in `__init__` by pinning
the loaded model to greedy.

--- (2) 3D volume cache --------------------------------------------------------

Upstream bug (`custom_model/medevalkit_adapter_qwen3_vl.py::_cache_and_load_nii_gz`):

    b2nd_cache_path = Path(cache_path) / (Path(nii_path).name.replace(".nii.gz", "") + ".b2nd")

The cache key uses only the *file name*. This dataset (like AbdomenAtlas/DeepTumorVQA)
names every volume `ct.nii.gz`, so every case maps to the same `ct.b2nd`:
  * with `vortex_io` present  -> from the 2nd question on, every volume silently
    resolves to the first cached case -> wrong answers, no error;
  * without `vortex_io`       -> no caching at all -> ~27 s of MONAI per question.

Fix (here, not in ClinFusion): give every case its own cache directory
(`<cache_root>/<case dir name>/ct.b2nd`), i.e. exactly the layout the upstream key
already assumes *within* a per-case directory. Cache hits then return the byte-identical
tensor the adapter would have computed for that case.

`rollout.py` hardcodes the class name `MedEvalKitAdapter`, so this subclass keeps it.

Second gap, found on the 2026-09-17 GPU run: `rollout.py::RolloutDataset` turns the nifti
*paths* from the jsonl into `nib.Nifti1Image` objects **before** the adapter sees them, so
inference takes `_process_nifti_object` (MONAI array branch) and never reaches
`_cache_and_load_nii_gz` at all - i.e. even a perfect path cache is bypassed. We therefore
override `_process_nifti_object` too: recover the source path from the nibabel object's
`file_map` (only present while the volume is un-resized, which is exactly the case where
the path-based tensor is valid) and serve/refresh the same per-case cache. The array and
dictionary branches were verified bit-identical (max |diff| = 0 on the benchmark volumes),
so this changes speed only, not numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2] / "ClinFusion"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from custom_model.medevalkit_adapter_qwen3_vl import (  # noqa: E402
    MedEvalKitAdapter as _BaseAdapter,
)

CACHE_FILE_NAME = "ct.b2nd"  # upstream's own name for the volume-level cache entry


def source_path_of(nifti_object):
    """Path a nib.Nifti1Image was loaded from, or None if it no longer carries one
    (e.g. it went through nifti_resize, which builds a fresh object)."""
    for holder in (getattr(nifti_object, "file_map", None) or {}).values():
        filename = getattr(holder, "filename", None)
        if filename:
            return str(filename)
    return None


class MedEvalKitAdapter(_BaseAdapter):
    def __init__(self, model_path, model_config, generation_config):
        super().__init__(model_path, model_config, generation_config)

        # Upstream `generate()` only *adds* `do_sample=True` when temperature > 0 and never
        # pins `do_sample=False`. With our config (temperature 0.0) `do_sample` is therefore
        # absent and HF falls back to the *checkpoint's* generation_config.json -
        # Qwen3-VL-8B-Instruct ships `do_sample=true, temperature=0.7, top_k=20, top_p=0.8` -
        # so the run silently *sampled* instead of decoding greedily: not reproducible
        # (two runs of the same question disagreed ~40% of the time) and not the protocol
        # we asked for. Pin the decoder to greedy here rather than editing ClinFusion.
        if self.temperature <= 0:
            gc = self.llm.generation_config
            was = (gc.do_sample, gc.temperature, gc.top_p, gc.top_k)
            gc.do_sample = False
            gc.temperature = 1.0
            gc.top_p = 1.0
            gc.top_k = None
            print(f"[MedEvalKitAdapter] temperature={self.temperature} -> forced greedy; "
                  f"checkpoint default was (do_sample, temperature, top_p, top_k)={was}",
                  flush=True)

    @staticmethod
    def _case_cache_path(processor, nii_path: str) -> Path:
        # <cache_root>/<BDMAP_xxxx>/ + upstream's own "ct.b2nd" name = unique per case
        return Path(processor.image_processor.CT_volume_cache) / Path(nii_path).parent.name / CACHE_FILE_NAME

    @staticmethod
    def _as_plain(volume):
        """Drop MONAI's `MetaTensor` subclass from a freshly computed volume.

        Found 2026-09-19 on the first 428K training attempt: a MetaTensor survives every
        downstream torch op, so the LLM's `hidden_states` ends up being one, and
        Qwen3-VL's `_deepstack_process` does

            hidden_states[visual_pos_masks, :] = local_this

        which autograd rejects with "Output 0 of SliceBackward0 is a view and is being
        modified inplace". The 30K run never hit it because a *cache hit* returns a plain
        tensor (`_load_from_cache` -> `torch.from_numpy`), and every volume it needed was
        pre-computed; any cache miss crashes training. The payload is identical, so this
        only removes the subclass - and it makes training use exactly the tensor flavour
        inference already used for all the reported numbers.
        """
        return volume.as_tensor() if hasattr(volume, "as_tensor") else volume

    def _cache_and_load_nii_gz(self, nii_path, processor):
        image_processor = processor.image_processor
        original = image_processor.CT_volume_cache
        image_processor.CT_volume_cache = str(
            Path(original) / Path(nii_path).parent.name)
        try:
            return self._as_plain(super()._cache_and_load_nii_gz(nii_path, processor))
        finally:
            image_processor.CT_volume_cache = original

    def _process_nifti_object(self, nifti_object, processor):
        nii_path = source_path_of(nifti_object)
        if nii_path is None:
            # resized/altered object: no cache key available, keep upstream behaviour
            return self._as_plain(super()._process_nifti_object(nifti_object, processor))

        cache_file = self._case_cache_path(processor, nii_path)
        if cache_file.exists():
            volume = self._load_from_cache(cache_file)
            if volume is not None:
                print(f"Read volume from cached local: {cache_file}")
                return volume

        volume = super()._process_nifti_object(nifti_object, processor)
        try:
            from vortex_io.storage import Blosc2NDArrStorage

            cache_file.parent.mkdir(parents=True, exist_ok=True)
            Blosc2NDArrStorage().save(volume.contiguous().numpy(), cache_file)
            print(f"Saved processed volume to cache: {cache_file}")
        except Exception as e:  # cache is an optimisation; never break inference
            print(f"Warning: saving volume to cache failed: {e}")
        return self._as_plain(volume)

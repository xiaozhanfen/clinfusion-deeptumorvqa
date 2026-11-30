"""Minimal local stand-in for the private `vortex_io` package ClinFusion expects.

`custom_model/medevalkit_adapter_qwen3_vl.py` does

    try:
        from vortex_io.storage import Blosc2NDArrStorage
    except ImportError:
        <dummy no-op storage>          # -> the 3D volume cache silently does nothing

`vortex_io` is not on PyPI (verified 2026-09-17: 404), so the whole volume cache is
dead by default and every question re-runs the ~27 s MONAI preprocessing of the same
CT volume. This package supplies the same three-method interface backed by numpy so
the cache the adapter already implements starts working.

Nothing in ClinFusion is modified; this directory only needs to be on PYTHONPATH.
"""

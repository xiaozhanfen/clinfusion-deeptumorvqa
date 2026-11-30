"""numpy-backed implementation of the storage interface ClinFusion calls.

Interface used by the adapter (`MedEvalKitAdapter._cache_and_load_nii_gz` /
`_load_from_cache`):

    storage_io = Blosc2NDArrStorage()
    arr = storage_io.asarray_from_txyz(one_volume.contiguous().numpy())  # (1,32,256,256)
    storage_io.save(arr, b2nd_cache_path)        # path ends with ".b2nd"
    arr = storage_io.load(str(cache_file))       # -> np.ndarray
"""
from __future__ import annotations

import os

import numpy as np


class Blosc2NDArrStorage:
    """Drop-in replacement for the private storage helper.

    The adapter writes to a path that does *not* end in ``.npy``; ``np.save`` appends
    the suffix when handed a path but not when handed a file object, so we always pass
    a file object to keep the cache filename exactly as the adapter expects.
    """

    def asarray_from_txyz(self, arr):
        return np.ascontiguousarray(arr)

    def save(self, arr, path):
        path = str(path)
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, self.asarray_from_txyz(arr))
        os.replace(tmp, path)

    def load(self, path):
        with open(str(path), "rb") as f:
            return np.load(f)

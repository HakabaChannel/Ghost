"""Pytest session configuration for Project Ghost.

Controls BLAS/OpenMP/PyTorch thread pools, glibc arena fragmentation, and post-slow
memory reclamation so parallel runs stay well within WSL RAM limits (e.g. 7.6 GiB
VM on a 12-thread host where ``-n auto`` would otherwise spawn 12 PyTorch workers).
"""

from __future__ import annotations

import gc
import os
import sys

# Apply env caps at import time (before test modules import numpy/torch/matplotlib)
# and propagate them to CLI subprocess E2E tests spawned inside workers.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

if "PYTEST_XDIST_WORKER" in os.environ:
    for _var in _THREAD_ENV_VARS:
        os.environ.setdefault(_var, "1")
else:
    for _var in _THREAD_ENV_VARS:
        os.environ.setdefault(_var, "2")


def pytest_configure(config) -> None:  # type: ignore[no-untyped-def]
    target_threads = 1 if "PYTEST_XDIST_WORKER" in os.environ else 2
    try:
        import torch

        torch.set_num_threads(target_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch raises RuntimeError if interop work has already started.
            pass
    except Exception:
        pass


def pytest_runtest_teardown(item, nextitem) -> None:  # type: ignore[no-untyped-def]
    # Close any lingering matplotlib figures without forcing matplotlib import.
    plt_mod = sys.modules.get("matplotlib.pyplot")
    if plt_mod is not None:
        try:
            plt_mod.close("all")
        except Exception:
            pass
    # Reclaim large PyTorch/NumPy buffers promptly after slow E2E tests or module boundaries.
    if item.get_closest_marker("slow") is not None or (
        nextitem is None or nextitem.fspath != item.fspath
    ):
        gc.collect()

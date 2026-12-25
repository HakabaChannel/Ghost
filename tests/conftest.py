"""Pytest session configuration for Project Ghost.

When running in parallel under pytest-xdist, limit per-worker BLAS/OpenMP/PyTorch
thread pools to 1 thread to prevent CPU oversubscription across worker processes.
"""

from __future__ import annotations

import os


def pytest_configure(config) -> None:  # type: ignore[no-untyped-def]
    if "PYTEST_XDIST_WORKER" in os.environ:
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ.setdefault(var, "1")
        try:
            import torch

            torch.set_num_threads(1)
        except Exception:
            pass

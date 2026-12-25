"""Shared device resolution, bf16 precision guardrails, and deterministic seeding."""

from __future__ import annotations

import random
import re
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

_CUDA_INDEX_RE = re.compile(r"^cuda:([0-9]+)$")
_ALLOWED_DEVICE_TYPES = frozenset({"cpu", "cuda", "mps"})
_ALWAYS_FP32_PHASES = frozenset(
    {"loss", "geometry", "svd", "procrustes", "ood", "spectral"}
)
_ALLOWED_PHASES = frozenset({"train", "eval"}) | _ALWAYS_FP32_PHASES


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {type(value).__name__}: {value!r}).")
    return value


def _validate_seed(value: Any, name: str = "seed") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    ival = int(value)
    if ival < 0 or ival > (2**32 - 1):
        raise ValueError(f"{name} must be in [0, 2**32 - 1] (got {ival}).")
    return ival


def _validate_device_spec(device: Any) -> str:
    if not isinstance(device, str):
        raise ValueError(f"device must be a string (got {type(device).__name__}).")
    if device in ("auto", "cpu", "cuda", "mps"):
        return device
    match = _CUDA_INDEX_RE.fullmatch(device)
    if match is not None and device.isascii():
        return device
    raise ValueError(
        f"Invalid device specifier {device!r}. "
        "Allowed values: 'auto', 'cpu', 'cuda', 'cuda:<nonneg_int>', 'mps'."
    )


def _validate_device_type(device_type: Any) -> str:
    if not isinstance(device_type, str) or device_type not in _ALLOWED_DEVICE_TYPES:
        raise ValueError(
            f"Invalid device_type {device_type!r}. "
            f"Expected one of {sorted(_ALLOWED_DEVICE_TYPES)}."
        )
    return device_type


def _mps_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    try:
        return bool(mps_backend.is_available())
    except (RuntimeError, AttributeError):
        return False


@dataclass(frozen=True)
class RuntimePrecisionConfig:
    """Frozen configuration for runtime device selection and bf16 precision policy."""

    device: str = "auto"
    use_bf16: bool = False
    require_bf16_support: bool = False
    bf16_eval_fp32: bool = True
    deterministic: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", _validate_device_spec(self.device))
        object.__setattr__(self, "use_bf16", _validate_bool(self.use_bf16, "use_bf16"))
        object.__setattr__(
            self,
            "require_bf16_support",
            _validate_bool(self.require_bf16_support, "require_bf16_support"),
        )
        object.__setattr__(
            self,
            "bf16_eval_fp32",
            _validate_bool(self.bf16_eval_fp32, "bf16_eval_fp32"),
        )
        object.__setattr__(
            self,
            "deterministic",
            _validate_bool(self.deterministic, "deterministic"),
        )
        object.__setattr__(self, "seed", _validate_seed(self.seed, "seed"))


@dataclass(frozen=True)
class ResolvedRuntime:
    """Frozen resolved runtime target and mixed-precision guardrail policy."""

    device: torch.device
    device_type: str
    amp_enabled: bool
    amp_dtype: torch.dtype | None
    bf16_supported: bool
    bf16_eval_fp32: bool
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the resolved runtime."""
        return {
            "device": str(self.device),
            "device_type": self.device_type,
            "amp_enabled": bool(self.amp_enabled),
            "amp_dtype": str(self.amp_dtype) if self.amp_dtype is not None else None,
            "bf16_supported": bool(self.bf16_supported),
            "bf16_eval_fp32": bool(self.bf16_eval_fp32),
            "fallback_reason": self.fallback_reason,
        }


def is_bf16_supported(device_type: str) -> bool:
    """Safely probe whether ``bfloat16`` autocast operations are supported on ``device_type``."""
    dtype_dev = _validate_device_type(device_type)
    if dtype_dev == "cuda":
        if not torch.cuda.is_available():
            return False
        try:
            return bool(torch.cuda.is_bf16_supported())
        except (RuntimeError, AttributeError):
            return False

    if dtype_dev == "cpu":
        try:
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                a = torch.ones((2, 2), dtype=torch.float32, device="cpu")
                b = torch.ones((2, 2), dtype=torch.float32, device="cpu")
                out = a @ b
                if out.dtype != torch.bfloat16:
                    return False
                return bool(torch.all(torch.isfinite(out.float())).item())
        except (RuntimeError, TypeError, NotImplementedError, ValueError):
            return False

    # dtype_dev == "mps"
    if not _mps_available():
        return False
    try:
        with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16, enabled=True):
            a = torch.ones((2, 2), dtype=torch.float32, device="mps")
            b = torch.ones((2, 2), dtype=torch.float32, device="mps")
            out = a @ b
            if out.dtype != torch.bfloat16:
                return False
            return bool(torch.all(torch.isfinite(out.float())).item())
    except (RuntimeError, TypeError, NotImplementedError, ValueError):
        return False


def resolve_runtime(config: RuntimePrecisionConfig | None = None) -> ResolvedRuntime:
    """Resolve target ``torch.device`` and bf16 autocast configuration safely."""
    cfg = RuntimePrecisionConfig() if config is None else config
    if not isinstance(cfg, RuntimePrecisionConfig):
        raise ValueError(
            f"config must be a RuntimePrecisionConfig or None (got {type(cfg).__name__})."
        )

    spec = cfg.device
    if spec == "auto":
        if torch.cuda.is_available():
            target_device = torch.device("cuda")
            device_type = "cuda"
        elif _mps_available():
            target_device = torch.device("mps")
            device_type = "mps"
        else:
            target_device = torch.device("cpu")
            device_type = "cpu"
    elif spec == "cpu":
        target_device = torch.device("cpu")
        device_type = "cpu"
    elif spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda', but CUDA is not available.")
        target_device = torch.device("cuda")
        device_type = "cuda"
    elif spec == "mps":
        if not _mps_available():
            raise RuntimeError("Requested device 'mps', but MPS is not available.")
        target_device = torch.device("mps")
        device_type = "mps"
    else:
        match = _CUDA_INDEX_RE.fullmatch(spec)
        if match is None:
            raise ValueError(f"Unsupported device specifier: {spec!r}.")
        idx = int(match.group(1))
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {spec!r}, but CUDA is not available.")
        count = int(torch.cuda.device_count())
        if idx < 0 or idx >= count:
            raise ValueError(
                f"CUDA device index {idx} out of range (available count: {count})."
            )
        target_device = torch.device(f"cuda:{idx}")
        device_type = "cuda"

    bf16_supported = is_bf16_supported(device_type)
    amp_enabled = False
    amp_dtype: torch.dtype | None = None
    fallback_reason: str | None = None

    if cfg.use_bf16:
        if bf16_supported:
            amp_enabled = True
            amp_dtype = torch.bfloat16
        elif cfg.require_bf16_support:
            raise RuntimeError(
                f"bf16 precision was required, but device_type={device_type!r} does not support bf16."
            )
        else:
            fallback_reason = (
                f"bf16 is not supported on device_type={device_type!r}; falling back to fp32."
            )

    return ResolvedRuntime(
        device=target_device,
        device_type=device_type,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        bf16_supported=bf16_supported,
        bf16_eval_fp32=cfg.bf16_eval_fp32,
        fallback_reason=fallback_reason,
    )


def autocast_context(
    runtime: ResolvedRuntime,
    *,
    phase: str = "train",
) -> AbstractContextManager[None]:
    """Return an autocast context enforcing fp32 for loss/geometry/spectral/OOD phases."""
    if not isinstance(runtime, ResolvedRuntime):
        raise ValueError(
            f"runtime must be a ResolvedRuntime (got {type(runtime).__name__})."
        )
    if not isinstance(phase, str) or phase not in _ALLOWED_PHASES:
        raise ValueError(
            f"Invalid phase {phase!r}. Expected one of {sorted(_ALLOWED_PHASES)}."
        )

    # Always force fp32 for sensitive numerical phases regardless of bf16_eval_fp32.
    if phase in _ALWAYS_FP32_PHASES:
        return torch.amp.autocast(device_type=runtime.device_type, enabled=False)

    if phase == "eval" and runtime.bf16_eval_fp32:
        return torch.amp.autocast(device_type=runtime.device_type, enabled=False)

    if runtime.amp_enabled and runtime.amp_dtype is not None:
        return torch.amp.autocast(
            device_type=runtime.device_type,
            dtype=runtime.amp_dtype,
            enabled=True,
        )

    return torch.amp.autocast(device_type=runtime.device_type, enabled=False)


def fp32_guard_context(device_type: str = "cpu") -> AbstractContextManager[None]:
    """Return a context manager that disables autocast and guarantees fp32 execution."""
    dtype_dev = _validate_device_type(device_type)
    return torch.amp.autocast(device_type=dtype_dev, enabled=False)


def to_fp32_cpu_numpy(
    tensor: torch.Tensor,
    *,
    name: str = "tensor",
    check_finite: bool = True,
) -> np.ndarray:
    """Safely convert a torch Tensor to a contiguous float32 CPU NumPy array."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(
            f"{name} must be a torch.Tensor (got {type(tensor).__name__})."
        )
    if not isinstance(check_finite, bool):
        raise ValueError(f"check_finite must be a bool (got {check_finite!r}).")
    if tensor.is_complex():
        raise ValueError(f"{name} must be real-valued (got complex dtype {tensor.dtype}).")

    fp32_cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if check_finite and not bool(torch.all(torch.isfinite(fp32_cpu)).item()):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")
    return fp32_cpu.numpy().copy()


def seed_runtime(
    seed: int,
    *,
    deterministic: bool = False,
) -> tuple[torch.Generator, np.random.Generator]:
    """Seed global RNGs and return local ``(torch.Generator, np.random.Generator)``."""
    seed_val = _validate_seed(seed, "seed")
    det_flag = _validate_bool(deterministic, "deterministic")

    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_val)

    if det_flag:
        torch.use_deterministic_algorithms(True, warn_only=True)
        cudnn = getattr(torch.backends, "cudnn", None)
        if cudnn is not None:
            cudnn.deterministic = True
            cudnn.benchmark = False

    torch_gen = torch.Generator(device="cpu").manual_seed(seed_val)
    np_rng = np.random.default_rng(seed_val)
    return torch_gen, np_rng

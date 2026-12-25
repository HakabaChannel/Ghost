"""Single-file atomic safetensors checkpoint save/load/inspect utilities."""

from __future__ import annotations

import json
import math
import os
import random
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

CHECKPOINT_SCHEMA_VERSION = "ghost.runtime.checkpoint.v1"

_REQUIRED_METADATA_KEYS = frozenset(
    {
        "schema_version",
        "step",
        "epoch",
        "model_dtypes_json",
        "model_keys_json",
        "optimizer_meta_json",
        "scheduler_json",
        "rng_meta_json",
        "extra_metadata_json",
    }
)

_TUPLE_TAG = "__ghost_tuple__"

_STR_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.int8": torch.int8,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.uint8": torch.uint8,
    "torch.bool": torch.bool,
}


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in checkpoints.")


def _encode_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Cannot JSON-encode non-finite float value: {value!r}.")
        return fval
    if isinstance(value, tuple):
        return {_TUPLE_TAG: [_encode_json_value(item) for item in value]}
    if isinstance(value, list):
        return [_encode_json_value(item) for item in value]
    if isinstance(value, Mapping):
        encoded: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"JSON object keys must be strings (got {type(k).__name__}: {k!r})."
                )
            encoded[k] = _encode_json_value(v)
        return encoded
    raise ValueError(f"Unsupported value type for strict JSON metadata: {type(value).__name__}.")


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_json_value(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1 and _TUPLE_TAG in value and isinstance(value[_TUPLE_TAG], list):
            return tuple(_decode_json_value(item) for item in value[_TUPLE_TAG])
        return {k: _decode_json_value(v) for k, v in value.items()}
    return value


def _dumps_strict(value: Any) -> str:
    encoded = _encode_json_value(value)
    return json.dumps(encoded, sort_keys=True, allow_nan=False)


def _loads_strict(raw_json: Any, label: str) -> Any:
    if not isinstance(raw_json, str):
        raise ValueError(f"Metadata field {label!r} must be a JSON string.")
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Corrupted JSON in metadata field {label!r}: {exc}") from exc
    return _decode_json_value(parsed)


def _parse_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer (got {value!r}).")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be >= 0 (got {ival}).")
    return ival


def _parse_nonneg_int_str(raw_val: Any, name: str) -> int:
    if not isinstance(raw_val, str) or not raw_val.isascii() or not raw_val.isdigit():
        raise ValueError(f"{name} must be a non-negative integer string (got {raw_val!r}).")
    return int(raw_val)


def _prepare_tensor_for_save(tensor: torch.Tensor, key: str) -> tuple[torch.Tensor, str]:
    """Detach, clone to contiguous CPU storage, upcast low-precision floats to fp32, and check finiteness."""
    orig_dtype_str = str(tensor.dtype)
    if orig_dtype_str not in _STR_TO_TORCH_DTYPE:
        raise ValueError(f"Unsupported tensor dtype {orig_dtype_str!r} for key {key!r}.")

    detached = tensor.detach().cpu().contiguous().clone()
    if detached.is_floating_point():
        if detached.dtype != torch.float64:
            detached = detached.to(dtype=torch.float32)
        if not bool(torch.all(torch.isfinite(detached)).item()):
            raise ValueError(f"Cannot save non-finite floating-point tensor {key!r}.")
    return detached, orig_dtype_str


def _validate_header_metadata(raw_meta: Any) -> dict[str, Any]:
    if not isinstance(raw_meta, Mapping):
        raise ValueError("Missing safetensors metadata header.")
    actual_keys = set(raw_meta.keys())
    missing = sorted(_REQUIRED_METADATA_KEYS - actual_keys)
    if missing:
        raise ValueError(f"Checkpoint metadata missing required keys: {missing}.")
    schema = raw_meta.get("schema_version")
    if schema != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported checkpoint schema_version: expected {CHECKPOINT_SCHEMA_VERSION!r}, "
            f"got {schema!r}."
        )
    step = _parse_nonneg_int_str(raw_meta["step"], "step")
    epoch = _parse_nonneg_int_str(raw_meta["epoch"], "epoch")
    model_dtypes = _loads_strict(raw_meta["model_dtypes_json"], "model_dtypes_json")
    model_keys = _loads_strict(raw_meta["model_keys_json"], "model_keys_json")
    optimizer_meta = _loads_strict(raw_meta["optimizer_meta_json"], "optimizer_meta_json")
    scheduler_state = _loads_strict(raw_meta["scheduler_json"], "scheduler_json")
    rng_meta = _loads_strict(raw_meta["rng_meta_json"], "rng_meta_json")
    extra_metadata = _loads_strict(raw_meta["extra_metadata_json"], "extra_metadata_json")

    if not isinstance(model_dtypes, dict) or not isinstance(model_keys, list):
        raise ValueError("Invalid model_dtypes_json or model_keys_json structure.")
    if optimizer_meta is not None and not isinstance(optimizer_meta, dict):
        raise ValueError("Invalid optimizer_meta_json structure.")
    if scheduler_state is not None and not isinstance(scheduler_state, dict):
        raise ValueError("Invalid scheduler_json structure.")
    if not isinstance(rng_meta, dict):
        raise ValueError("Invalid rng_meta_json structure.")
    if not isinstance(extra_metadata, dict):
        raise ValueError("Invalid extra_metadata_json structure.")

    return {
        "schema_version": schema,
        "step": step,
        "epoch": epoch,
        "model_dtypes": model_dtypes,
        "model_keys": model_keys,
        "optimizer_meta": optimizer_meta,
        "scheduler_state": scheduler_state,
        "rng_meta": rng_meta,
        "extra_metadata": extra_metadata,
    }


def save_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    step: int,
    epoch: int = 0,
    torch_generator: torch.Generator | None = None,
    np_rng: np.random.Generator | None = None,
    capture_global_rng: bool = True,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save model, optimizer, scheduler, RNG, and metadata to one ``.safetensors`` file."""
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be a torch.nn.Module (got {type(model).__name__}).")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer or None (got {type(optimizer).__name__})."
        )
    if not isinstance(capture_global_rng, bool):
        raise ValueError(f"capture_global_rng must be a bool (got {capture_global_rng!r}).")
    step_val = _parse_nonneg_int(step, "step")
    epoch_val = _parse_nonneg_int(epoch, "epoch")
    if extra_metadata is not None and not isinstance(extra_metadata, Mapping):
        raise ValueError("extra_metadata must be a mapping or None.")

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}

    # 1. Model state (clone every tensor so tied/shared weights never crash safetensors).
    model_sd = model.state_dict()
    model_keys: list[str] = list(model_sd.keys())
    model_dtypes: dict[str, str] = {}
    for key, val in model_sd.items():
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"Non-tensor entry in model.state_dict(): {key!r}.")
        prepared, orig_dtype = _prepare_tensor_for_save(val, f"model::{key}")
        tensors[f"model::{key}"] = prepared
        model_dtypes[key] = orig_dtype

    # 2. Optimizer state (preserve CPU vs param device placement for 0-D AdamW step tensors).
    optimizer_meta: dict[str, Any] | None = None
    if optimizer is not None:
        opt_sd = optimizer.state_dict()
        saved_pg = opt_sd.get("param_groups", [])
        param_dev_by_id = _resolve_param_devices(optimizer, saved_pg)
        state_tensor_specs: dict[str, dict[str, dict[str, str]]] = {}
        state_scalars: dict[str, dict[str, Any]] = {}
        for param_id, entry in opt_sd.get("state", {}).items():
            pid_str = str(param_id)
            p_dev = param_dev_by_id.get(pid_str)
            t_specs: dict[str, dict[str, str]] = {}
            s_vals: dict[str, Any] = {}
            for state_key, state_val in entry.items():
                if isinstance(state_val, torch.Tensor):
                    t_key = f"opt::{pid_str}::{state_key}"
                    is_off_param_cpu = (
                        state_val.device.type == "cpu"
                        and (
                            (p_dev is not None and p_dev.type != "cpu")
                            or (state_key == "step" and state_val.ndim == 0)
                        )
                    )
                    dev_kind = "cpu" if is_off_param_cpu else "param"
                    prepared, orig_dtype = _prepare_tensor_for_save(state_val, t_key)
                    tensors[t_key] = prepared
                    t_specs[state_key] = {
                        "tensor_key": t_key,
                        "dtype": orig_dtype,
                        "device_kind": dev_kind,
                    }
                else:
                    s_vals[state_key] = state_val
            state_tensor_specs[pid_str] = t_specs
            state_scalars[pid_str] = s_vals

        optimizer_meta = {
            "class_name": type(optimizer).__name__,
            "param_groups": saved_pg,
            "state_tensor_specs": state_tensor_specs,
            "state_scalars": state_scalars,
        }

    # 3. Scheduler state.
    scheduler_state: dict[str, Any] | None = None
    if scheduler is not None:
        raw_sched_sd = scheduler.state_dict()
        if not isinstance(raw_sched_sd, Mapping):
            raise ValueError("scheduler.state_dict() must return a mapping.")
        scheduler_state = dict(raw_sched_sd)

    # 4. RNG states (local + optional global).
    rng_meta: dict[str, Any] = {
        "has_torch_gen": False,
        "has_np_rng": False,
        "has_global_rng": capture_global_rng,
        "n_cuda_devices": 0,
    }
    if torch_generator is not None:
        if not isinstance(torch_generator, torch.Generator):
            raise ValueError("torch_generator must be a torch.Generator or None.")
        tensors["rng::torch_gen"] = torch_generator.get_state().detach().cpu().contiguous().clone()
        rng_meta["has_torch_gen"] = True

    if np_rng is not None:
        if not isinstance(np_rng, np.random.Generator):
            raise ValueError("np_rng must be a numpy.random.Generator or None.")
        rng_meta["np_rng_state"] = np_rng.bit_generator.state
        rng_meta["has_np_rng"] = True

    if capture_global_rng:
        tensors["rng::torch_cpu"] = torch.get_rng_state().detach().cpu().contiguous().clone()
        rng_meta["python_random_state"] = random.getstate()

        np_legacy = np.random.get_state()
        legacy_algo, legacy_keys, legacy_pos, legacy_has_gauss, legacy_cached = np_legacy
        keys_bytes = np.asarray(legacy_keys, dtype=np.uint32).view(np.uint8).copy()
        tensors["rng::np_legacy_keys"] = torch.from_numpy(keys_bytes).contiguous().clone()
        rng_meta["np_legacy_meta"] = {
            "algo": str(legacy_algo),
            "pos": int(legacy_pos),
            "has_gauss": int(legacy_has_gauss),
            "cached_gaussian": float(legacy_cached),
        }

        if torch.cuda.is_available():
            cuda_states = torch.cuda.get_rng_state_all()
            rng_meta["n_cuda_devices"] = len(cuda_states)
            for dev_idx, st in enumerate(cuda_states):
                tensors[f"rng::torch_cuda::{dev_idx}"] = st.detach().cpu().contiguous().clone()

    sf_metadata: dict[str, str] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "step": str(step_val),
        "epoch": str(epoch_val),
        "model_dtypes_json": _dumps_strict(model_dtypes),
        "model_keys_json": _dumps_strict(model_keys),
        "optimizer_meta_json": _dumps_strict(optimizer_meta),
        "scheduler_json": _dumps_strict(scheduler_state),
        "rng_meta_json": _dumps_strict(rng_meta),
        "extra_metadata_json": _dumps_strict(dict(extra_metadata) if extra_metadata is not None else {}),
    }

    tmp_path = target_path.parent / f"{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        safetensors_save_file(tensors, str(tmp_path), metadata=sf_metadata)
        fd = os.open(str(tmp_path), os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(target_path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return target_path


def inspect_training_checkpoint(path: str | Path) -> dict[str, Any]:
    """Validate and return checkpoint metadata without materializing tensor payloads."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {in_path}")

    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            parsed = _validate_header_metadata(handle.metadata())
            tensor_keys = sorted(handle.keys())
    except ValueError:
        raise
    except (SafetensorError, OSError, RuntimeError) as exc:
        raise ValueError(f"Failed to inspect checkpoint {in_path}: {exc}") from exc

    return {
        "schema_version": parsed["schema_version"],
        "step": parsed["step"],
        "epoch": parsed["epoch"],
        "model_keys": parsed["model_keys"],
        "model_dtypes": parsed["model_dtypes"],
        "has_optimizer": parsed["optimizer_meta"] is not None,
        "has_scheduler": parsed["scheduler_state"] is not None,
        "rng_meta": {
            "has_torch_gen": bool(parsed["rng_meta"].get("has_torch_gen", False)),
            "has_np_rng": bool(parsed["rng_meta"].get("has_np_rng", False)),
            "has_global_rng": bool(parsed["rng_meta"].get("has_global_rng", False)),
            "n_cuda_devices": int(parsed["rng_meta"].get("n_cuda_devices", 0)),
        },
        "extra_metadata": parsed["extra_metadata"],
        "n_tensors": len(tensor_keys),
        "tensor_keys": tensor_keys,
    }


def _resolve_param_devices(
    optimizer: torch.optim.Optimizer,
    saved_param_groups: list[dict[str, Any]],
) -> dict[str, torch.device]:
    if len(saved_param_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"Optimizer param_groups count mismatch: checkpoint has {len(saved_param_groups)}, "
            f"optimizer has {len(optimizer.param_groups)}."
        )
    device_by_id: dict[str, torch.device] = {}
    for saved_group, live_group in zip(saved_param_groups, optimizer.param_groups):
        saved_ids = saved_group.get("params", [])
        live_params = live_group.get("params", [])
        if len(saved_ids) != len(live_params):
            raise ValueError(
                f"Optimizer param count mismatch in group: checkpoint has {len(saved_ids)}, "
                f"optimizer has {len(live_params)}."
            )
        for pid, param in zip(saved_ids, live_params):
            device_by_id[str(pid)] = param.device
    return device_by_id


def load_training_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
    torch_generator: torch.Generator | None = None,
    np_rng: np.random.Generator | None = None,
    restore_global_rng: bool = True,
    strict_model: bool = True,
) -> dict[str, Any]:
    """Load and validate a single-file atomic ``.safetensors`` training checkpoint."""
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be a torch.nn.Module (got {type(model).__name__}).")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer or None (got {type(optimizer).__name__})."
        )
    if not isinstance(restore_global_rng, bool):
        raise ValueError(f"restore_global_rng must be a bool (got {restore_global_rng!r}).")
    if not isinstance(strict_model, bool):
        raise ValueError(f"strict_model must be a bool (got {strict_model!r}).")

    target_device = torch.device(map_location)
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {in_path}")

    skipped_cuda_rng = False
    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            parsed = _validate_header_metadata(handle.metadata())
            available_keys = set(handle.keys())

            # 1. Model state restoration.
            model_keys: list[str] = parsed["model_keys"]
            model_dtypes: dict[str, str] = parsed["model_dtypes"]
            live_sd = model.state_dict()
            if strict_model:
                saved_set = set(model_keys)
                live_set = set(live_sd.keys())
                missing = sorted(live_set - saved_set)
                extra = sorted(saved_set - live_set)
                if missing or extra:
                    raise ValueError(
                        f"Model state_dict key mismatch: missing={missing}, extra={extra}."
                    )

            restored_model_sd: dict[str, torch.Tensor] = {}
            for key in model_keys:
                t_key = f"model::{key}"
                if t_key not in available_keys:
                    raise ValueError(f"Checkpoint missing model tensor {t_key!r}.")
                tensor = handle.get_tensor(t_key)
                if tensor.is_floating_point() and not bool(torch.all(torch.isfinite(tensor)).item()):
                    raise ValueError(f"Checkpoint tensor {t_key!r} contains non-finite values.")
                if key in live_sd:
                    ref_t = live_sd[key]
                    if tensor.is_floating_point() and ref_t.is_floating_point():
                        tensor = tensor.to(dtype=ref_t.dtype)
                    else:
                        orig_dtype_str = model_dtypes.get(key)
                        if orig_dtype_str in _STR_TO_TORCH_DTYPE:
                            tensor = tensor.to(dtype=_STR_TO_TORCH_DTYPE[orig_dtype_str])
                    restored_model_sd[key] = tensor.to(device=ref_t.device).contiguous().clone()
                elif not strict_model:
                    continue

            model.load_state_dict(restored_model_sd, strict=strict_model)

            # 2. Optimizer state restoration.
            if optimizer is not None:
                opt_meta = parsed["optimizer_meta"]
                if opt_meta is None:
                    raise ValueError("Optimizer was provided for load, but checkpoint has no optimizer state.")
                saved_param_groups = opt_meta.get("param_groups", [])
                param_device_by_id = _resolve_param_devices(optimizer, saved_param_groups)
                state_tensor_specs = opt_meta.get("state_tensor_specs", {})
                state_scalars = opt_meta.get("state_scalars", {})

                restored_state: dict[int, dict[str, Any]] = {}
                all_pids = set(state_tensor_specs.keys()) | set(state_scalars.keys())
                for pid_str in all_pids:
                    pid_int = int(pid_str)
                    entry: dict[str, Any] = {}
                    for s_key, s_val in state_scalars.get(pid_str, {}).items():
                        entry[s_key] = s_val
                    for s_key, spec in state_tensor_specs.get(pid_str, {}).items():
                        t_key = spec["tensor_key"]
                        if t_key not in available_keys:
                            raise ValueError(f"Checkpoint missing optimizer tensor {t_key!r}.")
                        tensor = handle.get_tensor(t_key)
                        orig_dtype_str = spec.get("dtype")
                        if orig_dtype_str not in _STR_TO_TORCH_DTYPE:
                            raise ValueError(
                                f"Unsupported optimizer tensor dtype {orig_dtype_str!r} for {t_key!r}."
                            )
                        target_dtype = _STR_TO_TORCH_DTYPE[orig_dtype_str]
                        if tensor.is_floating_point() and not bool(
                            torch.all(torch.isfinite(tensor)).item()
                        ):
                            raise ValueError(
                                f"Checkpoint optimizer tensor {t_key!r} contains non-finite values."
                            )
                        tensor = tensor.to(dtype=target_dtype)
                        dev_kind = spec.get("device_kind", "param")
                        if dev_kind == "cpu":
                            entry[s_key] = tensor.to(device="cpu").contiguous().clone()
                        else:
                            p_dev = param_device_by_id.get(pid_str, target_device)
                            entry[s_key] = tensor.to(device=p_dev).contiguous().clone()
                    restored_state[pid_int] = entry

                optimizer.load_state_dict(
                    {"state": restored_state, "param_groups": saved_param_groups}
                )

            # 3. Scheduler state restoration.
            if scheduler is not None:
                sched_state = parsed["scheduler_state"]
                if sched_state is None:
                    raise ValueError(
                        "Scheduler was provided for load, but checkpoint has no scheduler state."
                    )
                scheduler.load_state_dict(sched_state)

            # 4. RNG restoration (local + optional global).
            rng_meta = parsed["rng_meta"]
            if torch_generator is not None and rng_meta.get("has_torch_gen"):
                if "rng::torch_gen" not in available_keys:
                    raise ValueError("Checkpoint missing 'rng::torch_gen' tensor.")
                gen_state = handle.get_tensor("rng::torch_gen").to(device="cpu", dtype=torch.uint8)
                torch_generator.set_state(gen_state.contiguous().clone())

            if np_rng is not None and rng_meta.get("has_np_rng"):
                if "np_rng_state" not in rng_meta:
                    raise ValueError("Checkpoint missing 'np_rng_state' metadata.")
                np_rng.bit_generator.state = rng_meta["np_rng_state"]

            cuda_rng_keys = sorted(
                k for k in available_keys if k.startswith("rng::torch_cuda::")
            )
            if cuda_rng_keys:
                if restore_global_rng and torch.cuda.is_available():
                    live_cuda_count = int(torch.cuda.device_count())
                    for c_key in cuda_rng_keys:
                        idx = int(c_key.rsplit("::", 1)[-1])
                        if idx < live_cuda_count:
                            c_state = handle.get_tensor(c_key).to(device="cpu", dtype=torch.uint8)
                            torch.cuda.set_rng_state(c_state.contiguous().clone(), device=idx)
                        else:
                            skipped_cuda_rng = True
                else:
                    skipped_cuda_rng = True

            if restore_global_rng and rng_meta.get("has_global_rng"):
                if "rng::torch_cpu" in available_keys:
                    cpu_state = handle.get_tensor("rng::torch_cpu").to(
                        device="cpu", dtype=torch.uint8
                    )
                    torch.set_rng_state(cpu_state.contiguous().clone())
                if "python_random_state" in rng_meta:
                    random.setstate(rng_meta["python_random_state"])
                if "rng::np_legacy_keys" in available_keys and "np_legacy_meta" in rng_meta:
                    keys_u8 = (
                        handle.get_tensor("rng::np_legacy_keys")
                        .to(device="cpu", dtype=torch.uint8)
                        .contiguous()
                        .numpy()
                    )
                    keys_u32 = keys_u8.view(np.uint32).copy()
                    lm = rng_meta["np_legacy_meta"]
                    np.random.set_state(
                        (
                            str(lm["algo"]),
                            keys_u32,
                            int(lm["pos"]),
                            int(lm["has_gauss"]),
                            float(lm["cached_gaussian"]),
                        )
                    )
    except ValueError:
        raise
    except (SafetensorError, OSError, RuntimeError, KeyError, TypeError) as exc:
        raise ValueError(f"Failed to load training checkpoint {in_path}: {exc}") from exc

    return {
        "schema_version": parsed["schema_version"],
        "step": parsed["step"],
        "epoch": parsed["epoch"],
        "extra_metadata": parsed["extra_metadata"],
        "skipped_cuda_rng": skipped_cuda_rng,
    }

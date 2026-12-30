"""Atomic ``safetensors`` + JSON metadata bundle I/O and config signatures for ``ghost.probe``.

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, ``safetensors``, and ``ghost.core`` are imported here.
ZERO ``pickle`` imports and ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save_file as safetensors_save_file

from ghost.core.types import EmbeddingBundle

EXP17_SCENARIO_VERSION: str = "exp17_scenarios_v2"
EXP17_BUNDLE_SCHEMA_VERSION: str = "exp17_bundle_v2"
EXP17_PREPROCESS_VERSION: str = "exp17_preprocess_v2"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden.")


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def _validate_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value} (got {fval}).")
    return fval


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes with ``flush``, ``fsync``, and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Serialize ``payload`` with ``allow_nan=False`` and write atomically."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping.")
    target = Path(path)
    raw = json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write_bytes(target, raw.encode("utf-8"))
    return target


def load_json_strict(path: str | Path) -> dict[str, Any]:
    """Load JSON strictly rejecting ``NaN`` / ``Infinity`` constants."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"JSON file not found: {target}")
    raw = target.read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object in {target}, got {type(parsed).__name__}.")
    return parsed


def compute_exp17_config_signature(
    *,
    model_ids: Sequence[str],
    depth_pcts: Sequence[float],
    n_scenarios: int,
    n_anchors: int,
    seed: int = 0,
    knn_k: int = 15,
    min_agreement: float = 0.60,
    n_permutations: int = 200,
    preprocess_method: str = "mean_center",
    apply_layer0_mask: bool = True,
    stalk_dim: int = 16,
    n_action_nulls: int = 25,
    center_per_action: bool = True,
    scenario_version: str = EXP17_SCENARIO_VERSION,
    bundle_schema_version: str = EXP17_BUNDLE_SCHEMA_VERSION,
    preprocess_version: str = EXP17_PREPROCESS_VERSION,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 configuration signature for exp17 / ``ghost-probe``."""
    if isinstance(model_ids, (str, bytes)) or not isinstance(model_ids, Sequence) or len(model_ids) == 0:
        raise ValueError("model_ids must be a non-empty sequence of strings.")
    clean_models = [_validate_non_empty_str(m, f"model_ids[{i}]") for i, m in enumerate(model_ids)]

    if isinstance(depth_pcts, (str, bytes)) or not isinstance(depth_pcts, Sequence) or len(depth_pcts) == 0:
        raise ValueError("depth_pcts must be a non-empty sequence of finite floats.")
    clean_depths = [
        round(_validate_finite_float(d, f"depth_pcts[{i}]", min_value=0.0, max_value=100.0), 6)
        for i, d in enumerate(depth_pcts)
    ]

    if not isinstance(apply_layer0_mask, bool):
        raise ValueError("apply_layer0_mask must be a bool.")
    if not isinstance(center_per_action, bool):
        raise ValueError("center_per_action must be a bool.")

    payload: dict[str, Any] = {
        "scenario_version": _validate_non_empty_str(scenario_version, "scenario_version"),
        "bundle_schema_version": _validate_non_empty_str(
            bundle_schema_version, "bundle_schema_version"
        ),
        "preprocess_version": _validate_non_empty_str(preprocess_version, "preprocess_version"),
        "model_ids": clean_models,
        "depth_pcts": clean_depths,
        "n_scenarios": _validate_int(n_scenarios, "n_scenarios", min_value=1),
        "n_anchors": _validate_int(n_anchors, "n_anchors", min_value=2),
        "seed": _validate_int(seed, "seed"),
        "knn_k": _validate_int(knn_k, "knn_k", min_value=1),
        "min_agreement": round(
            _validate_finite_float(min_agreement, "min_agreement", min_value=0.0, max_value=1.0),
            6,
        ),
        "n_permutations": _validate_int(n_permutations, "n_permutations", min_value=1),
        "preprocess_method": _validate_non_empty_str(preprocess_method, "preprocess_method"),
        "apply_layer0_mask": apply_layer0_mask,
        "stalk_dim": _validate_int(stalk_dim, "stalk_dim", min_value=2),
        "n_action_nulls": _validate_int(n_action_nulls, "n_action_nulls", min_value=1),
        "center_per_action": center_per_action,
    }
    if extra is not None:
        if not isinstance(extra, Mapping):
            raise ValueError("extra must be a mapping or None.")
        payload["extra"] = dict(extra)

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _default_meta_path(safetensors_path: Path) -> Path:
    return safetensors_path.with_suffix(".meta.json")


def save_activation_bundle(
    safetensors_path: str | Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    metadata_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Atomically save activation tensors (``.safetensors``) + strict JSON metadata."""
    if not isinstance(tensors, Mapping) or len(tensors) == 0:
        raise ValueError("tensors must be a non-empty mapping of name -> numpy.ndarray.")
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping.")

    clean_tensors: dict[str, np.ndarray] = {}
    for raw_key, raw_arr in tensors.items():
        key = _validate_non_empty_str(raw_key, "tensors key")
        if not isinstance(raw_arr, np.ndarray):
            raise ValueError(f"tensors[{key!r}] must be a numpy.ndarray.")
        if np.issubdtype(raw_arr.dtype, np.bool_) or not (
            np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.floating)
        ):
            raise ValueError(
                f"tensors[{key!r}] must have real numeric dtype (got {raw_arr.dtype})."
            )
        if np.issubdtype(raw_arr.dtype, np.floating) and not bool(np.all(np.isfinite(raw_arr))):
            raise ValueError(f"tensors[{key!r}] contains NaN or Inf values.")
        clean_tensors[key] = np.ascontiguousarray(raw_arr)

    meta_payload = dict(metadata)
    meta_payload["bundle_schema_version"] = EXP17_BUNDLE_SCHEMA_VERSION
    meta_payload["tensor_keys"] = sorted(clean_tensors.keys())
    # Validate JSON serializability before touching disk.
    json.dumps(meta_payload, sort_keys=True, allow_nan=False)

    st_path = Path(safetensors_path)
    st_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = _default_meta_path(st_path) if metadata_path is None else Path(metadata_path)

    st_header: dict[str, str] = {
        "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
        "scenario_version": EXP17_SCENARIO_VERSION,
        "preprocess_version": EXP17_PREPROCESS_VERSION,
    }
    if "config_signature" in meta_payload and isinstance(meta_payload["config_signature"], str):
        st_header["config_signature"] = meta_payload["config_signature"]

    tmp_st = st_path.parent / f".{st_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        safetensors_save_file(clean_tensors, str(tmp_st), metadata=st_header)
        with open(tmp_st, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_st, st_path)
    except Exception:
        if tmp_st.exists():
            try:
                tmp_st.unlink()
            except OSError:
                pass
        raise

    save_json_atomic(meta_path, meta_payload)
    return st_path, meta_path


def load_activation_bundle(
    safetensors_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
    expected_config_signature: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and validate an activation ``.safetensors`` + JSON metadata bundle."""
    st_path = Path(safetensors_path)
    if not st_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {st_path}")
    meta_path = _default_meta_path(st_path) if metadata_path is None else Path(metadata_path)
    metadata = load_json_strict(meta_path)

    schema_ver = metadata.get("bundle_schema_version")
    if schema_ver != EXP17_BUNDLE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle_schema_version {schema_ver!r}; expected {EXP17_BUNDLE_SCHEMA_VERSION!r}."
        )
    if expected_config_signature is not None:
        actual_sig = metadata.get("config_signature")
        if actual_sig != expected_config_signature:
            raise ValueError(
                f"Config signature mismatch: expected {expected_config_signature!r}, got {actual_sig!r}."
            )

    loaded = safetensors_load_file(str(st_path))
    tensors: dict[str, np.ndarray] = {}
    for key, arr in loaded.items():
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Loaded tensor {key!r} contains non-finite values.")
        tensors[str(key)] = np.array(arr, copy=True)

    expected_keys = metadata.get("tensor_keys")
    if isinstance(expected_keys, list) and sorted(tensors.keys()) != sorted(expected_keys):
        raise ValueError(
            "Loaded safetensors keys do not match metadata['tensor_keys']."
        )
    return tensors, metadata


def pack_embedding_bundles_to_tensors(
    bundles: Mapping[str, Mapping[float, EmbeddingBundle]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pack ``body_id -> depth_pct -> EmbeddingBundle`` into flat tensors + index map."""
    if not isinstance(bundles, Mapping) or len(bundles) == 0:
        raise ValueError("bundles must be a non-empty mapping.")
    tensors: dict[str, np.ndarray] = {}
    index_map: dict[str, dict[str, dict[str, Any]]] = {}
    anchor_ref: np.ndarray | None = None

    for body_id, depth_map in sorted(bundles.items()):
        bid = _validate_non_empty_str(body_id, "body_id")
        if not isinstance(depth_map, Mapping) or len(depth_map) == 0:
            raise ValueError(f"bundles[{bid!r}] must be a non-empty mapping of depth_pct -> EmbeddingBundle.")
        index_map[bid] = {}
        for depth_raw, bundle in sorted(depth_map.items(), key=lambda kv: float(kv[0])):
            if not isinstance(bundle, EmbeddingBundle):
                raise ValueError(
                    f"bundles[{bid!r}][{depth_raw!r}] must be an EmbeddingBundle instance."
                )
            if bundle.body_id != bid:
                raise ValueError(
                    f"EmbeddingBundle.body_id ({bundle.body_id!r}) does not match key {bid!r}."
                )
            d_val = _validate_finite_float(depth_raw, "depth_pct", min_value=0.0, max_value=100.0)
            if anchor_ref is None:
                anchor_ref = np.array(bundle.anchor_ids, copy=True)
            elif not np.array_equal(anchor_ref, bundle.anchor_ids):
                raise ValueError("All packed EmbeddingBundles must share identical anchor_ids.")
            d_key = f"{d_val:.6f}"
            t_key = f"emb__{bid}__d{d_key}"
            tensors[t_key] = np.ascontiguousarray(bundle.embeddings)
            index_map[bid][d_key] = {
                "tensor_key": t_key,
                "depth_pct": d_val,
                "layer_name": bundle.layer_name,
            }

    if anchor_ref is None:
        raise ValueError("No EmbeddingBundles found to pack.")
    tensors["anchor_ids"] = np.ascontiguousarray(anchor_ref)
    meta = {
        "index_map": index_map,
        "body_ids": sorted(index_map.keys()),
    }
    return tensors, meta


def unpack_tensors_to_embedding_bundles(
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, dict[float, EmbeddingBundle]]:
    """Unpack flat tensors + metadata back into ``body_id -> depth_pct -> EmbeddingBundle``."""
    if "anchor_ids" not in tensors:
        raise ValueError("Missing 'anchor_ids' tensor in bundle.")
    index_map = metadata.get("index_map")
    if not isinstance(index_map, Mapping) or len(index_map) == 0:
        raise ValueError("Missing or empty 'index_map' in bundle metadata.")

    anchor_ids = tensors["anchor_ids"]
    out: dict[str, dict[float, EmbeddingBundle]] = {}
    for body_id, depth_entries in index_map.items():
        if not isinstance(depth_entries, Mapping):
            raise ValueError(f"Invalid index_map entry for body_id={body_id!r}.")
        out[str(body_id)] = {}
        for _, info in depth_entries.items():
            t_key = str(info["tensor_key"])
            if t_key not in tensors:
                raise ValueError(f"Missing tensor {t_key!r} referenced by metadata.")
            d_val = float(info["depth_pct"])
            out[str(body_id)][d_val] = EmbeddingBundle(
                body_id=str(body_id),
                layer_name=str(info["layer_name"]),
                anchor_ids=anchor_ids,
                embeddings=tensors[t_key],
            )
    return out

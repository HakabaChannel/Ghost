"""Schemas, strict validators, non-leaking metadata boundary, and budget/checksum helpers for ``ghost.atlas``.

Invariants
----------
- Allowed imports: Python stdlib, ``numpy``, ``pyarrow``.
- ZERO imports of ``pickle``, ``torch``, or ``ghost.viz``.
- ZERO bare ``assert`` statements (all checks raise explicit ``ValueError``,
  ``TypeError``, or ``FileNotFoundError``).
- Strict finite numeric serialization (``allow_nan=False`` and constant rejection on parse).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ATLAS_SCHEMA_VERSION: str = "ghost_atlas_v1"
MAX_ATLAS_PACKAGE_BYTES: int = 500_000_000

CANONICAL_LORA_PARAM_COUNT: int = 50_176
CANONICAL_LORA_N_GROUPS: int = 13

WORLD_FAMILIES: tuple[str, ...] = (
    "pendulum",
    "lorenz",
    "modular",
    "maze",
    "dyck",
    "group",
)
WORLD_SPLITS: tuple[str, ...] = (
    "corpus",
    "holdout",
    "ladder",
    "contrast",
    "train",
    "probe_train",
    "eval",
    "ghost_pool",
)
GRAPH_KINDS: tuple[str, ...] = (
    "consensus",
    "ground_truth",
    "rewired_deg",
    "rewired_er",
    "lora_latent",
)
TRACK3_SPLITS: tuple[str, ...] = (
    "corpus_train",
    "heldout_eval",
)
FAULT_CLOSURE_CASE_KINDS: tuple[str, ...] = (
    "corpus_5w_to_6w",
    "holdout_closure",
    "broken_noise_deg",
    "broken_noise_er",
    "structural_control",
)

TEXT_METADATA_LEAK_FIELDS: frozenset[str] = frozenset(
    {
        "description_1line",
        "world_family",
        "notes",
        "summary_text",
        "caption",
        "prompt_text",
        "human_description",
    }
)

WORLDS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("world_id", pa.string(), nullable=False),
        pa.field("world_family", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("anchor_id", pa.int64(), nullable=False),
        pa.field("step", pa.int64(), nullable=False),
        pa.field("state_t", pa.int64(), nullable=False),
        pa.field("action", pa.int64(), nullable=False),
        pa.field("state_next", pa.int64(), nullable=False),
        pa.field("task_input_json", pa.string(), nullable=False),
        pa.field("task_target_json", pa.string(), nullable=False),
        pa.field("description_1line", pa.string(), nullable=False),
    ]
)

GHOST_GRAPHS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("graph_id", pa.string(), nullable=False),
        pa.field("world_id", pa.string(), nullable=False),
        pa.field("world_family", pa.string(), nullable=False),
        pa.field("graph_kind", pa.string(), nullable=False),
        pa.field("source_ids_json", pa.string(), nullable=False),
        pa.field("n_anchors", pa.int64(), nullable=False),
        pa.field("n_edges", pa.int64(), nullable=False),
        pa.field("anchor_ids_json", pa.string(), nullable=False),
        pa.field("adjacency_indices_json", pa.string(), nullable=False),
        pa.field("edge_weights_json", pa.string(), nullable=False),
        pa.field("null_baseline_mean", pa.float64(), nullable=False),
        pa.field("null_baseline_std", pa.float64(), nullable=False),
        pa.field("calibrated_alignment_score", pa.float64(), nullable=False),
        pa.field("condition_vector_90d_json", pa.string(), nullable=False),
    ]
)

BODY_REGISTRY_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("entry_id", pa.string(), nullable=False),
        pa.field("atlas_id", pa.string(), nullable=False),
        pa.field("world_id", pa.string(), nullable=False),
        pa.field("world_family", pa.string(), nullable=False),
        pa.field("body_id", pa.string(), nullable=False),
        pa.field("architecture", pa.string(), nullable=False),
        pa.field("input_modality", pa.string(), nullable=False),
        pa.field("body_spec_json", pa.string(), nullable=False),
        pa.field("weights_path", pa.string(), nullable=False),
        pa.field("metrics_json", pa.string(), nullable=False),
        pa.field("created_at", pa.string(), nullable=False),
        pa.field("metadata_json", pa.string(), nullable=False),
    ]
)

TRACK3_INVERSE_PAIRS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("pair_id", pa.string(), nullable=False),
        pa.field("graph_id", pa.string(), nullable=False),
        pa.field("world_id", pa.string(), nullable=False),
        pa.field("world_family", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("seed", pa.int64(), nullable=False),
        pa.field("param_dim", pa.int64(), nullable=False),
        pa.field("direct_metric", pa.float64(), nullable=False),
        pa.field("probe_metric", pa.float64(), nullable=False),
        pa.field("effective_rank", pa.float64(), nullable=False),
        pa.field("lora_l2_norm", pa.float64(), nullable=False),
    ]
)

FAULT_CLOSURE_CASES_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("case_id", pa.string(), nullable=False),
        pa.field("world_key", pa.string(), nullable=False),
        pa.field("world_id", pa.string(), nullable=False),
        pa.field("world_family", pa.string(), nullable=False),
        pa.field("case_kind", pa.string(), nullable=False),
        pa.field("detector_stage", pa.string(), nullable=False),
        pa.field("quadrant", pa.string(), nullable=False),
        pa.field("closest_cluster", pa.string(), nullable=False),
        pa.field("is_ood_atlas", pa.bool_(), nullable=False),
        pa.field("is_structured", pa.bool_(), nullable=False),
        pa.field("atlas_ood_ratio", pa.float64(), nullable=False),
        pa.field("local_block_ood_ratio", pa.float64(), nullable=False),
        pa.field("geodesic_block_ood_ratio", pa.float64(), nullable=False),
        pa.field("struct_z_score", pa.float64(), nullable=False),
        pa.field("existing_cluster_max_drift", pa.float64(), nullable=False),
    ]
)


def reject_json_constant(token: str) -> Any:
    """Reject non-finite JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def strict_json_dumps(
    payload: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = True,
) -> str:
    """Serialize ``payload`` with ``allow_nan=False``."""
    try:
        return json.dumps(payload, indent=indent, sort_keys=sort_keys, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Failed strict JSON serialization (allow_nan=False): {exc}") from exc


def strict_json_loads(raw: str, *, label: str = "json") -> Any:
    """Parse JSON while rejecting NaN/Infinity constants."""
    if not isinstance(raw, str):
        raise TypeError(f"{label} must be a JSON string (got {type(raw).__name__}).")
    try:
        return json.loads(raw, parse_constant=reject_json_constant)
    except ValueError as exc:
        raise ValueError(f"Invalid strict JSON in {label}: {exc}") from exc


def validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string (got {value!r}).")
    return value


def validate_single_line_str(value: Any, field_name: str) -> str:
    sval = validate_non_empty_str(value, field_name)
    if "\n" in sval or "\r" in sval:
        raise ValueError(f"{field_name} must be single-line (no CR/LF characters).")
    return sval


def validate_enum(value: Any, field_name: str, allowed: Sequence[str]) -> str:
    sval = validate_non_empty_str(value, field_name)
    if sval not in allowed:
        raise ValueError(f"{field_name} must be one of {tuple(allowed)} (got {sval!r}).")
    return sval


def validate_int_min(value: Any, field_name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {ival}).")
    return ival


def validate_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a bool (got {value!r}).")
    return bool(value)


def validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field_name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{field_name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {fval}).")
    return fval


def assert_no_text_metadata_leak(
    payload: Mapping[str, Any],
    *,
    context: str = "topology_pipeline",
) -> None:
    """Reject any mapping containing human-readable text/leak fields before topology/OOD calls."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"{context}: metadata payload must be a Mapping (got {type(payload).__name__}).")
    leaked = sorted(k for k in payload.keys() if k in TEXT_METADATA_LEAK_FIELDS)
    if leaked:
        raise ValueError(
            f"Non-leaking metadata boundary violation in {context}: forbidden text/label field(s) {leaked}."
        )


def strip_text_metadata_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``payload`` with all ``TEXT_METADATA_LEAK_FIELDS`` removed."""
    if not isinstance(payload, Mapping):
        raise TypeError(f"payload must be a Mapping (got {type(payload).__name__}).")
    return {k: v for k, v in payload.items() if k not in TEXT_METADATA_LEAK_FIELDS}


def validate_arrow_table_schema(
    table: pa.Table,
    expected_schema: pa.Schema,
    *,
    table_name: str,
) -> None:
    """Verify exact column names, types, non-null counts, and finite floats in a ``pa.Table``."""
    if not isinstance(table, pa.Table):
        raise TypeError(f"{table_name} must be a pyarrow.Table (got {type(table).__name__}).")
    if table.schema.names != expected_schema.names:
        raise ValueError(
            f"{table_name} column mismatch: expected {expected_schema.names}, got {table.schema.names}."
        )
    for field in expected_schema:
        col = table.column(field.name)
        if not col.type.equals(field.type):
            raise ValueError(
                f"{table_name}.{field.name} type mismatch: expected {field.type}, got {col.type}."
            )
        if col.null_count > 0:
            raise ValueError(
                f"{table_name}.{field.name} contains {col.null_count} null values (nulls forbidden)."
            )
        if pa.types.is_floating(field.type):
            arr = col.to_numpy(zero_copy_only=False)
            if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"{table_name}.{field.name} contains NaN or Inf values.")


def records_to_arrow_table(
    records: Sequence[Mapping[str, Any]],
    schema: pa.Schema,
    *,
    table_name: str,
    allow_empty: bool = False,
) -> pa.Table:
    """Build and validate a ``pyarrow.Table`` from a sequence of row dictionaries."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError(f"{table_name} records must be a sequence of row mappings.")
    if not allow_empty and len(records) == 0:
        raise ValueError(f"{table_name} must contain at least one row.")

    col_data: dict[str, list[Any]] = {name: [] for name in schema.names}
    expected_keys = set(schema.names)
    for row_idx, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError(f"{table_name}[{row_idx}] must be a mapping.")
        actual_keys = set(row.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"{table_name}[{row_idx}] key mismatch: missing={missing}, extra={extra}."
            )
        for name in schema.names:
            val = row[name]
            if val is None:
                raise ValueError(f"{table_name}[{row_idx}].{name} must not be None.")
            col_data[name].append(val)

    arrays = [
        pa.array(col_data[field.name], type=field.type)
        for field in schema
    ]
    table = pa.Table.from_arrays(arrays, schema=schema)
    validate_arrow_table_schema(table, schema, table_name=table_name)
    return table


def write_parquet_validated(
    table: pa.Table,
    path: str | Path,
    *,
    expected_schema: pa.Schema,
    table_name: str,
    compression: str = "zstd",
) -> Path:
    """Validate ``table`` against ``expected_schema`` and write Parquet to ``path``."""
    validate_arrow_table_schema(table, expected_schema, table_name=table_name)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(out_path), compression=compression)
    return out_path


def read_parquet_validated(
    path: str | Path,
    *,
    expected_schema: pa.Schema,
    table_name: str,
) -> pa.Table:
    """Read a Parquet file and validate exact column names, types, non-nulls, and finite floats."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"{table_name} Parquet file not found: {in_path}")
    table = pq.read_table(str(in_path))
    validate_arrow_table_schema(table, expected_schema, table_name=table_name)
    return table


def measure_directory_bytes(directory: str | Path) -> int:
    """Sum exact file byte sizes across all regular files inside ``directory``."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Package directory does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Package path is not a directory: {root}")
    total = 0
    for item in root.rglob("*"):
        if item.is_file():
            total += int(item.stat().st_size)
    return total


def validate_package_size_budget(
    directory: str | Path,
    *,
    max_bytes: int = MAX_ATLAS_PACKAGE_BYTES,
) -> int:
    """Enforce strictly ``total_bytes < max_bytes`` (500 MB decimal cap); raise ``ValueError`` on overflow."""
    cap = validate_int_min(max_bytes, "max_bytes", min_value=1)
    total = measure_directory_bytes(directory)
    if total >= cap:
        raise ValueError(
            f"Atlas package size {total:,} bytes exceeds or equals strict limit "
            f"{cap:,} bytes ({cap / 1_000_000.0:.1f} MB)."
        )
    return total


def compute_file_sha256(path: str | Path) -> str:
    """Return lowercase 64-char SHA-256 hex digest of a file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {in_path}")
    hasher = hashlib.sha256()
    with in_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def write_checksums_sha256(
    directory: str | Path,
    *,
    output_filename: str = "checksums.sha256",
) -> Path:
    """Compute SHA-256 checksums for all files in ``directory`` (excluding the checksum file itself)."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Atlas directory not found: {root}")
    out_name = validate_non_empty_str(output_filename, "output_filename")
    out_path = root / out_name
    lines: list[str] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        if rel == out_name:
            continue
        digest = compute_file_sha256(item)
        lines.append(f"{digest}  {rel}")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def verify_checksums_sha256(
    directory: str | Path,
    *,
    checksum_filename: str = "checksums.sha256",
) -> int:
    """Verify every SHA-256 entry in ``checksums.sha256`` matches the corresponding file."""
    root = Path(directory)
    chk_path = root / validate_non_empty_str(checksum_filename, "checksum_filename")
    if not chk_path.is_file():
        raise FileNotFoundError(f"Checksum manifest not found: {chk_path}")
    raw_lines = [
        ln.strip()
        for ln in chk_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(raw_lines) == 0:
        raise ValueError(f"Checksum manifest is empty: {chk_path}")

    verified = 0
    for idx, line in enumerate(raw_lines):
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line {idx + 1} in {chk_path}: {line!r}")
        expected_hex, rel_path = parts[0].strip(), parts[1].strip()
        if len(expected_hex) != 64:
            raise ValueError(f"Invalid SHA-256 hex digest on line {idx + 1}: {expected_hex!r}")
        target = root / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Checksum target file missing: {target}")
        actual_hex = compute_file_sha256(target)
        if actual_hex != expected_hex:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {expected_hex}, got {actual_hex}."
            )
        verified += 1
    return verified


__all__ = [
    "ATLAS_SCHEMA_VERSION",
    "BODY_REGISTRY_ARROW_SCHEMA",
    "CANONICAL_LORA_N_GROUPS",
    "CANONICAL_LORA_PARAM_COUNT",
    "FAULT_CLOSURE_CASES_ARROW_SCHEMA",
    "FAULT_CLOSURE_CASE_KINDS",
    "GHOST_GRAPHS_ARROW_SCHEMA",
    "GRAPH_KINDS",
    "MAX_ATLAS_PACKAGE_BYTES",
    "TEXT_METADATA_LEAK_FIELDS",
    "TRACK3_INVERSE_PAIRS_ARROW_SCHEMA",
    "TRACK3_SPLITS",
    "WORLDS_ARROW_SCHEMA",
    "WORLD_FAMILIES",
    "WORLD_SPLITS",
    "assert_no_text_metadata_leak",
    "compute_file_sha256",
    "measure_directory_bytes",
    "read_parquet_validated",
    "records_to_arrow_table",
    "reject_json_constant",
    "strict_json_dumps",
    "strict_json_loads",
    "strip_text_metadata_fields",
    "validate_arrow_table_schema",
    "validate_enum",
    "validate_finite_float",
    "validate_int_min",
    "validate_non_empty_str",
    "validate_package_size_budget",
    "validate_single_line_str",
    "validate_strict_bool",
    "verify_checksums_sha256",
    "write_checksums_sha256",
    "write_parquet_validated",
]

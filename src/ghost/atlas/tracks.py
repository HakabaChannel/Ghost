"""Track 1..4 exporters, strict validators, and round-trip loaders for ``ghost-atlas-v1``.

Invariants
----------
- Allowed imports: Python stdlib, ``numpy``, ``pyarrow``, ``safetensors``, ``torch``,
  ``ghost.core``, ``ghost.genesis``, ``ghost.worlds``, ``ghost.bodies``, ``ghost.eval``,
  ``ghost.runtime``, ``ghost.substrate``.
- ZERO imports of ``pickle``, ``torch.save``, ``torch.load``, or ``ghost.viz``.
- ZERO bare ``assert`` statements.
- Non-leaking boundary: ``TEXT_METADATA_LEAK_FIELDS`` are strictly rejected before
  calling ``GhostConditioner``, ``TwoAxisOODDetector``, or ``ghost.core``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
import torch

from ghost.core.types import BodyRegistryEntry, BodySpec, GhostGraph
from ghost.genesis.conditioning import GhostConditionConfig, extract_ghost_condition_vector
from ghost.genesis.lora_trunk import (
    FixedBasisLoRATrunk,
    load_lora_trunk_safetensors,
    save_lora_trunk_safetensors,
)
from ghost.genesis.ood_detector import TwoAxisOODDetector
from ghost.genesis.weight_diffusion import ConditionalWeightDiffusion
from ghost.atlas.schema import (
    ATLAS_SCHEMA_VERSION,
    BODY_REGISTRY_ARROW_SCHEMA,
    CANONICAL_LORA_PARAM_COUNT,
    FAULT_CLOSURE_CASES_ARROW_SCHEMA,
    FAULT_CLOSURE_CASE_KINDS,
    GHOST_GRAPHS_ARROW_SCHEMA,
    GRAPH_KINDS,
    TRACK3_INVERSE_PAIRS_ARROW_SCHEMA,
    TRACK3_SPLITS,
    WORLDS_ARROW_SCHEMA,
    WORLD_FAMILIES,
    WORLD_SPLITS,
    assert_no_text_metadata_leak,
    read_parquet_validated,
    records_to_arrow_table,
    strict_json_dumps,
    strict_json_loads,
    validate_enum,
    validate_finite_float,
    validate_int_min,
    validate_non_empty_str,
    validate_single_line_str,
    validate_strict_bool,
    write_parquet_validated,
)

_EXPECTED_COND_90D_DIM: int = 90
_ALLOWED_DETECTOR_STAGES: tuple[str, ...] = ("5w", "6w")
_ALLOWED_PROVENANCE_MODES: tuple[str, ...] = (
    "full_weights",
    "pilot_or_smoke_weights",
    "metadata_with_available_weights",
)
_REQUIRED_TRACK2_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "canonical_backbone_fingerprint_sha256",
        "lora_config",
        "shape_ratio_scale_table",
        "provenance_mode",
        "trunks",
        "models",
    }
)


# ---------------------------------------------------------------------------
# Non-Leaking Metadata Boundary Helpers
# ---------------------------------------------------------------------------


def compute_topology_condition_strict(
    graph: GhostGraph,
    *,
    condition_config: GhostConditionConfig | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Compute pure-topology condition vector while enforcing the non-leaking boundary.

    Any ``metadata`` containing ``TEXT_METADATA_LEAK_FIELDS`` (e.g. ``description_1line``,
    ``world_family``, ``notes``) raises ``ValueError`` before entering topology extraction.
    """
    if not isinstance(graph, GhostGraph):
        raise TypeError(f"graph must be a GhostGraph instance (got {type(graph).__name__}).")
    if metadata is not None:
        assert_no_text_metadata_leak(metadata, context="compute_topology_condition_strict")
    cfg = (
        GhostConditionConfig(include_geodesic_features=True)
        if condition_config is None
        else condition_config
    )
    vec = extract_ghost_condition_vector(graph, cfg)
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("Extracted condition vector contains non-finite values.")
    return vec


def score_two_axis_ood_strict(
    detector: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    metadata: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> Any:
    """Score a ``GhostGraph`` on ``TwoAxisOODDetector`` after rejecting leaked text fields."""
    if not isinstance(detector, TwoAxisOODDetector):
        raise TypeError(
            f"detector must be a TwoAxisOODDetector instance (got {type(detector).__name__})."
        )
    if not isinstance(graph, GhostGraph):
        raise TypeError(f"graph must be a GhostGraph instance (got {type(graph).__name__}).")
    if metadata is not None:
        assert_no_text_metadata_leak(metadata, context="score_two_axis_ood_strict")
    seed_val = validate_int_min(seed, "seed", min_value=0)
    return detector.score(graph, seed=seed_val)


# ---------------------------------------------------------------------------
# Track 1: Worlds, GhostGraphs & BodyRegistry
# ---------------------------------------------------------------------------


def validate_world_transition_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one Track 1 ``worlds.parquet`` transition record."""
    if not isinstance(record, Mapping):
        raise TypeError(f"World record must be a Mapping (got {type(record).__name__}).")
    expected_cols = set(WORLDS_ARROW_SCHEMA.names)
    actual_cols = set(record.keys())
    if actual_cols != expected_cols:
        missing = sorted(expected_cols - actual_cols)
        extra = sorted(actual_cols - expected_cols)
        raise ValueError(f"World record column mismatch: missing={missing}, extra={extra}.")

    world_id = validate_non_empty_str(record["world_id"], "world_id")
    world_family = validate_enum(record["world_family"], "world_family", WORLD_FAMILIES)
    split = validate_enum(record["split"], "split", WORLD_SPLITS)
    anchor_id = validate_int_min(record["anchor_id"], "anchor_id", min_value=0)
    step = validate_int_min(record["step"], "step", min_value=0)
    state_t = validate_int_min(record["state_t"], "state_t", min_value=-1)
    action = validate_int_min(record["action"], "action", min_value=-1)
    state_next = validate_int_min(record["state_next"], "state_next", min_value=-1)

    task_in_raw = validate_non_empty_str(record["task_input_json"], "task_input_json")
    task_tgt_raw = validate_non_empty_str(record["task_target_json"], "task_target_json")
    strict_json_loads(task_in_raw, label="task_input_json")
    strict_json_loads(task_tgt_raw, label="task_target_json")

    description_1line = validate_single_line_str(
        record["description_1line"], "description_1line"
    )

    return {
        "world_id": world_id,
        "world_family": world_family,
        "split": split,
        "anchor_id": anchor_id,
        "step": step,
        "state_t": state_t,
        "action": action,
        "state_next": state_next,
        "task_input_json": task_in_raw,
        "task_target_json": task_tgt_raw,
        "description_1line": description_1line,
    }


def export_worlds_parquet(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    compression: str = "zstd",
) -> Path:
    """Validate and export Track 1 unified transition records to ``worlds.parquet``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of transition record mappings.")
    if len(records) == 0:
        raise ValueError("worlds.parquet requires at least one transition record.")
    validated = [validate_world_transition_record(rec) for rec in records]
    table = records_to_arrow_table(validated, WORLDS_ARROW_SCHEMA, table_name="worlds")
    return write_parquet_validated(
        table,
        path,
        expected_schema=WORLDS_ARROW_SCHEMA,
        table_name="worlds",
        compression=compression,
    )


def load_worlds_parquet(path: str | Path) -> list[dict[str, Any]]:
    """Read and strictly validate ``worlds.parquet`` records."""
    table = read_parquet_validated(
        path,
        expected_schema=WORLDS_ARROW_SCHEMA,
        table_name="worlds",
    )
    rows = table.to_pylist()
    if len(rows) == 0:
        raise ValueError(f"worlds.parquet at {path} contains 0 rows.")
    return [validate_world_transition_record(row) for row in rows]


def ghost_graph_to_row(
    graph: GhostGraph,
    *,
    graph_id: str,
    world_family: str,
    graph_kind: str,
    condition_vector_90d: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Serialize a frozen ``GhostGraph`` into a validated ``ghost_graphs.parquet`` row dict."""
    if not isinstance(graph, GhostGraph):
        raise TypeError(f"graph must be a GhostGraph instance (got {type(graph).__name__}).")
    gid = validate_non_empty_str(graph_id, "graph_id")
    wfam = validate_enum(world_family, "world_family", WORLD_FAMILIES)
    gkind = validate_enum(graph_kind, "graph_kind", GRAPH_KINDS)

    if condition_vector_90d is None:
        cond_vec = compute_topology_condition_strict(
            graph,
            condition_config=GhostConditionConfig(include_geodesic_features=True),
        )
    else:
        cond_vec = np.asarray(condition_vector_90d, dtype=np.float64)
    if cond_vec.ndim != 1 or cond_vec.shape[0] != _EXPECTED_COND_90D_DIM:
        raise ValueError(
            f"condition_vector_90d must have shape ({_EXPECTED_COND_90D_DIM},), got {cond_vec.shape}."
        )
    if not bool(np.all(np.isfinite(cond_vec))):
        raise ValueError("condition_vector_90d must contain only finite values.")

    anchor_list = [
        x.item() if isinstance(x, np.generic) else x for x in graph.anchor_ids.tolist()
    ]
    adj_list = [[int(u), int(v)] for u, v in graph.adjacency_indices.tolist()]
    ew_list = [float(w) for w in graph.edge_weights.tolist()]
    cond_list = [float(v) for v in cond_vec.tolist()]

    return {
        "graph_id": gid,
        "world_id": str(graph.world_id),
        "world_family": wfam,
        "graph_kind": gkind,
        "source_ids_json": strict_json_dumps(list(graph.source_ids), sort_keys=False),
        "n_anchors": int(graph.n_anchors),
        "n_edges": int(graph.n_edges),
        "anchor_ids_json": strict_json_dumps(anchor_list, sort_keys=False),
        "adjacency_indices_json": strict_json_dumps(adj_list, sort_keys=False),
        "edge_weights_json": strict_json_dumps(ew_list, sort_keys=False),
        "null_baseline_mean": validate_finite_float(
            graph.null_baseline_mean, "null_baseline_mean"
        ),
        "null_baseline_std": validate_finite_float(
            graph.null_baseline_std, "null_baseline_std", min_value=0.0
        ),
        "calibrated_alignment_score": validate_finite_float(
            graph.calibrated_alignment_score, "calibrated_alignment_score"
        ),
        "condition_vector_90d_json": strict_json_dumps(cond_list, sort_keys=False),
    }


def row_to_ghost_graph(row: Mapping[str, Any]) -> GhostGraph:
    """Reconstruct and validate a frozen ``GhostGraph`` from a ``ghost_graphs.parquet`` row."""
    if not isinstance(row, Mapping):
        raise TypeError(f"row must be a Mapping (got {type(row).__name__}).")
    expected_cols = set(GHOST_GRAPHS_ARROW_SCHEMA.names)
    actual_cols = set(row.keys())
    if actual_cols != expected_cols:
        missing = sorted(expected_cols - actual_cols)
        extra = sorted(actual_cols - expected_cols)
        raise ValueError(f"ghost_graphs row column mismatch: missing={missing}, extra={extra}.")

    validate_non_empty_str(row["graph_id"], "graph_id")
    world_id = validate_non_empty_str(row["world_id"], "world_id")
    validate_enum(row["world_family"], "world_family", WORLD_FAMILIES)
    validate_enum(row["graph_kind"], "graph_kind", GRAPH_KINDS)
    n_anchors = validate_int_min(row["n_anchors"], "n_anchors", min_value=2)
    n_edges = validate_int_min(row["n_edges"], "n_edges", min_value=1)

    sources_raw = strict_json_loads(row["source_ids_json"], label="source_ids_json")
    if not isinstance(sources_raw, list) or len(sources_raw) == 0:
        raise ValueError("source_ids_json must decode to a non-empty list of strings.")
    source_ids = tuple(
        validate_non_empty_str(s, f"source_ids[{idx}]") for idx, s in enumerate(sources_raw)
    )

    anchors_raw = strict_json_loads(row["anchor_ids_json"], label="anchor_ids_json")
    if not isinstance(anchors_raw, list) or len(anchors_raw) != n_anchors:
        raise ValueError(
            f"anchor_ids_json length must equal n_anchors ({n_anchors})."
        )
    if all(isinstance(v, int) and not isinstance(v, bool) for v in anchors_raw):
        anchor_ids = np.asarray(anchors_raw, dtype=np.int64)
    elif all(isinstance(v, str) for v in anchors_raw):
        anchor_ids = np.asarray(anchors_raw, dtype=np.str_)
    else:
        raise ValueError("anchor_ids_json must decode to a list of ints or strings.")

    adj_raw = strict_json_loads(row["adjacency_indices_json"], label="adjacency_indices_json")
    if not isinstance(adj_raw, list) or len(adj_raw) != n_edges:
        raise ValueError(
            f"adjacency_indices_json length must equal n_edges ({n_edges})."
        )
    for idx, pair in enumerate(adj_raw):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in pair)
        ):
            raise ValueError(f"adjacency_indices[{idx}] must be a pair of ints (got {pair!r}).")
    adjacency_indices = np.asarray(adj_raw, dtype=np.int64)

    ew_raw = strict_json_loads(row["edge_weights_json"], label="edge_weights_json")
    if not isinstance(ew_raw, list) or len(ew_raw) != n_edges:
        raise ValueError(f"edge_weights_json length must equal n_edges ({n_edges}).")
    edge_weights = np.asarray(
        [validate_finite_float(w, f"edge_weights[{idx}]", strict_pos=True) for idx, w in enumerate(ew_raw)],
        dtype=np.float64,
    )

    cond_raw = strict_json_loads(row["condition_vector_90d_json"], label="condition_vector_90d_json")
    if not isinstance(cond_raw, list) or len(cond_raw) != _EXPECTED_COND_90D_DIM:
        raise ValueError(
            f"condition_vector_90d_json must decode to a {_EXPECTED_COND_90D_DIM}-element list."
        )
    for idx, val in enumerate(cond_raw):
        validate_finite_float(val, f"condition_vector_90d[{idx}]")

    null_mean = validate_finite_float(row["null_baseline_mean"], "null_baseline_mean")
    null_std = validate_finite_float(
        row["null_baseline_std"], "null_baseline_std", min_value=0.0
    )
    cal_score = validate_finite_float(
        row["calibrated_alignment_score"], "calibrated_alignment_score"
    )

    return GhostGraph(
        world_id=world_id,
        anchor_ids=anchor_ids,
        source_ids=source_ids,
        adjacency_indices=adjacency_indices,
        edge_weights=edge_weights,
        null_baseline_mean=null_mean,
        null_baseline_std=null_std,
        calibrated_alignment_score=cal_score,
    )


def export_ghost_graphs_parquet(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    compression: str = "zstd",
) -> Path:
    """Validate and export Track 1 ``ghost_graphs.parquet`` rows (verifying ``GhostGraph`` round-trip)."""
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of ghost_graphs row mappings.")
    if len(rows) == 0:
        raise ValueError("ghost_graphs.parquet requires at least one row.")

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        _ = row_to_ghost_graph(row)
        gid = str(row["graph_id"])
        if gid in seen_ids:
            raise ValueError(f"Duplicate graph_id in ghost_graphs[{idx}]: {gid!r}.")
        seen_ids.add(gid)

    table = records_to_arrow_table(rows, GHOST_GRAPHS_ARROW_SCHEMA, table_name="ghost_graphs")
    return write_parquet_validated(
        table,
        path,
        expected_schema=GHOST_GRAPHS_ARROW_SCHEMA,
        table_name="ghost_graphs",
        compression=compression,
    )


def load_ghost_graphs_parquet(
    path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, GhostGraph]]:
    """Read ``ghost_graphs.parquet`` and reconstruct every row into a frozen ``GhostGraph``."""
    table = read_parquet_validated(
        path,
        expected_schema=GHOST_GRAPHS_ARROW_SCHEMA,
        table_name="ghost_graphs",
    )
    rows = table.to_pylist()
    if len(rows) == 0:
        raise ValueError(f"ghost_graphs.parquet at {path} contains 0 rows.")

    graphs_by_id: dict[str, GhostGraph] = {}
    for row in rows:
        graph = row_to_ghost_graph(row)
        gid = str(row["graph_id"])
        if gid in graphs_by_id:
            raise ValueError(f"Duplicate graph_id {gid!r} in {path}.")
        graphs_by_id[gid] = graph
    return rows, graphs_by_id


def body_registry_entry_to_row(
    entry: BodyRegistryEntry,
    *,
    world_family: str,
) -> dict[str, Any]:
    """Serialize a ``BodyRegistryEntry`` into a ``body_registry.parquet`` row dict."""
    if not isinstance(entry, BodyRegistryEntry):
        raise TypeError(
            f"entry must be a BodyRegistryEntry instance (got {type(entry).__name__})."
        )
    wfam = validate_enum(world_family, "world_family", WORLD_FAMILIES)
    return {
        "entry_id": entry.entry_id,
        "atlas_id": entry.atlas_id,
        "world_id": entry.world_id,
        "world_family": wfam,
        "body_id": entry.body_spec.body_id,
        "architecture": entry.body_spec.architecture,
        "input_modality": entry.body_spec.input_modality,
        "body_spec_json": entry.body_spec.to_json(),
        "weights_path": entry.weights_path,
        "metrics_json": strict_json_dumps(dict(entry.metrics)),
        "created_at": entry.created_at,
        "metadata_json": strict_json_dumps(dict(entry.metadata)),
    }


def row_to_body_registry_entry(row: Mapping[str, Any]) -> BodyRegistryEntry:
    """Reconstruct and validate a ``BodyRegistryEntry`` from a ``body_registry.parquet`` row."""
    if not isinstance(row, Mapping):
        raise TypeError(f"row must be a Mapping (got {type(row).__name__}).")
    expected_cols = set(BODY_REGISTRY_ARROW_SCHEMA.names)
    actual_cols = set(row.keys())
    if actual_cols != expected_cols:
        missing = sorted(expected_cols - actual_cols)
        extra = sorted(actual_cols - expected_cols)
        raise ValueError(f"body_registry row column mismatch: missing={missing}, extra={extra}.")

    validate_enum(row["world_family"], "world_family", WORLD_FAMILIES)
    spec_dict = strict_json_loads(row["body_spec_json"], label="body_spec_json")
    body_spec = BodySpec.from_dict(spec_dict)
    if body_spec.body_id != row["body_id"]:
        raise ValueError(
            f"body_id mismatch: column={row['body_id']!r} != body_spec.body_id={body_spec.body_id!r}."
        )
    if body_spec.architecture != row["architecture"]:
        raise ValueError(
            f"architecture mismatch: column={row['architecture']!r} != body_spec.architecture={body_spec.architecture!r}."
        )
    if body_spec.input_modality != row["input_modality"]:
        raise ValueError(
            f"input_modality mismatch: column={row['input_modality']!r} != body_spec.input_modality={body_spec.input_modality!r}."
        )

    metrics = strict_json_loads(row["metrics_json"], label="metrics_json")
    metadata = strict_json_loads(row["metadata_json"], label="metadata_json")
    return BodyRegistryEntry.from_dict(
        {
            "entry_id": row["entry_id"],
            "body_spec": spec_dict,
            "atlas_id": row["atlas_id"],
            "world_id": row["world_id"],
            "weights_path": row["weights_path"],
            "metrics": metrics,
            "created_at": row["created_at"],
            "metadata": metadata,
        }
    )


def export_body_registry_parquet(
    entries: Sequence[BodyRegistryEntry | Mapping[str, Any]],
    path: str | Path,
    *,
    default_world_family: str | None = None,
    compression: str = "zstd",
) -> Path:
    """Validate and export Track 1 ``body_registry.parquet``."""
    if isinstance(entries, (str, bytes, Mapping)) or not isinstance(entries, Sequence):
        raise TypeError("entries must be a sequence of BodyRegistryEntry or row mappings.")
    if len(entries) == 0:
        raise ValueError("body_registry.parquet requires at least one entry.")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(entries):
        if isinstance(item, BodyRegistryEntry):
            if default_world_family is None:
                wfam_meta = item.metadata.get("world_family")
                if wfam_meta is None:
                    raise ValueError(
                        f"entries[{idx}] is a BodyRegistryEntry without metadata['world_family']; "
                        "pass default_world_family or export row dicts."
                    )
                wfam = validate_enum(wfam_meta, "world_family", WORLD_FAMILIES)
            else:
                wfam = validate_enum(default_world_family, "default_world_family", WORLD_FAMILIES)
            row = body_registry_entry_to_row(item, world_family=wfam)
        elif isinstance(item, Mapping):
            _ = row_to_body_registry_entry(item)
            row = {k: item[k] for k in BODY_REGISTRY_ARROW_SCHEMA.names}
        else:
            raise TypeError(f"entries[{idx}] must be BodyRegistryEntry or Mapping.")
        eid = str(row["entry_id"])
        if eid in seen_ids:
            raise ValueError(f"Duplicate entry_id in body_registry[{idx}]: {eid!r}.")
        seen_ids.add(eid)
        rows.append(row)

    table = records_to_arrow_table(rows, BODY_REGISTRY_ARROW_SCHEMA, table_name="body_registry")
    return write_parquet_validated(
        table,
        path,
        expected_schema=BODY_REGISTRY_ARROW_SCHEMA,
        table_name="body_registry",
        compression=compression,
    )


def load_body_registry_parquet(path: str | Path) -> list[BodyRegistryEntry]:
    """Read ``body_registry.parquet`` and reconstruct every row as ``BodyRegistryEntry``."""
    table = read_parquet_validated(
        path,
        expected_schema=BODY_REGISTRY_ARROW_SCHEMA,
        table_name="body_registry",
    )
    rows = table.to_pylist()
    if len(rows) == 0:
        raise ValueError(f"body_registry.parquet at {path} contains 0 rows.")
    seen_ids: set[str] = set()
    entries: list[BodyRegistryEntry] = []
    for row in rows:
        entry = row_to_body_registry_entry(row)
        if entry.entry_id in seen_ids:
            raise ValueError(f"Duplicate entry_id {entry.entry_id!r} in {path}.")
        seen_ids.add(entry.entry_id)
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Track 2: 6-World LoRA-WD & Reflow Safetensors Bundle
# ---------------------------------------------------------------------------


def _validate_track2_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(manifest, Mapping):
        raise TypeError(f"manifest must be a Mapping (got {type(manifest).__name__}).")
    missing = sorted(_REQUIRED_TRACK2_MANIFEST_KEYS - set(manifest.keys()))
    if missing:
        raise ValueError(f"track2_manifest missing required keys: {missing}.")

    validate_non_empty_str(manifest["schema_version"], "track2_manifest.schema_version")
    fp = validate_non_empty_str(
        manifest["canonical_backbone_fingerprint_sha256"],
        "track2_manifest.canonical_backbone_fingerprint_sha256",
    )
    if len(fp) != 64:
        raise ValueError(
            f"track2_manifest.canonical_backbone_fingerprint_sha256 must be 64 hex chars (got {len(fp)})."
        )
    validate_enum(
        manifest["provenance_mode"],
        "track2_manifest.provenance_mode",
        _ALLOWED_PROVENANCE_MODES,
    )
    if not isinstance(manifest["lora_config"], Mapping):
        raise ValueError("track2_manifest.lora_config must be a mapping.")
    if not isinstance(manifest["shape_ratio_scale_table"], Mapping):
        raise ValueError("track2_manifest.shape_ratio_scale_table must be a mapping.")
    if not isinstance(manifest["trunks"], Mapping):
        raise ValueError("track2_manifest.trunks must be a mapping.")
    if not isinstance(manifest["models"], Mapping):
        raise ValueError("track2_manifest.models must be a mapping.")

    serialized = strict_json_dumps(dict(manifest))
    return strict_json_loads(serialized, label="track2_manifest")


def export_track2_bundle(
    track2_dir: str | Path,
    *,
    manifest: Mapping[str, Any],
    trunks: Mapping[
        str, FixedBasisLoRATrunk | tuple[FixedBasisLoRATrunk, Mapping[str, Any] | None]
    ]
    | None = None,
    wd_models: Mapping[str, ConditionalWeightDiffusion] | None = None,
) -> Path:
    """Export Track 2 manifest, LoRA trunk ``.safetensors``, and WD ``.safetensors`` models."""
    out_dir = Path(track2_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trunks_dir = out_dir / "trunks"
    models_dir = out_dir / "models"
    trunks_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    clean_manifest = _validate_track2_manifest(manifest)
    expected_fp = clean_manifest["canonical_backbone_fingerprint_sha256"]

    if trunks is not None:
        if not isinstance(trunks, Mapping):
            raise TypeError("trunks must be a mapping from trunk stem/relpath to FixedBasisLoRATrunk.")
        for raw_key, item in trunks.items():
            key = validate_non_empty_str(raw_key, "trunks key")
            if isinstance(item, tuple):
                if len(item) != 2:
                    raise ValueError(f"trunks[{key!r}] tuple must be (trunk, metadata).")
                trunk_obj, trunk_meta = item
            else:
                trunk_obj, trunk_meta = item, None
            if not isinstance(trunk_obj, FixedBasisLoRATrunk):
                raise TypeError(f"trunks[{key!r}] must be a FixedBasisLoRATrunk.")
            actual_fp = trunk_obj.backbone_fingerprint_sha256()
            if actual_fp != expected_fp:
                raise ValueError(
                    f"Backbone fingerprint mismatch for trunk {key!r}: {actual_fp} != {expected_fp}."
                )
            filename = key if key.endswith(".safetensors") else f"{key}.safetensors"
            save_lora_trunk_safetensors(trunks_dir / filename, trunk_obj, metadata=trunk_meta)

    if wd_models is not None:
        if not isinstance(wd_models, Mapping):
            raise TypeError("wd_models must be a mapping from model name to ConditionalWeightDiffusion.")
        for raw_key, wd_obj in wd_models.items():
            key = validate_non_empty_str(raw_key, "wd_models key")
            if not isinstance(wd_obj, ConditionalWeightDiffusion):
                raise TypeError(f"wd_models[{key!r}] must be a ConditionalWeightDiffusion.")
            if not wd_obj.is_fitted:
                raise ValueError(f"wd_models[{key!r}] must be fitted before export.")
            filename = key if key.endswith(".safetensors") else f"{key}.safetensors"
            wd_obj.save(models_dir / filename)

    manifest_path = out_dir / "track2_manifest.json"
    manifest_path.write_text(
        strict_json_dumps(clean_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def validate_and_load_track2_bundle(
    track2_dir: str | Path,
    *,
    sample_probe_graph: GhostGraph | None = None,
) -> dict[str, Any]:
    """Validate Track 2 manifest and round-trip all bundled ``.safetensors`` trunks and WD models."""
    in_dir = Path(track2_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Track 2 directory not found: {in_dir}")
    manifest_path = in_dir / "track2_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"track2_manifest.json not found: {manifest_path}")

    raw_manifest = strict_json_loads(
        manifest_path.read_text(encoding="utf-8"),
        label="track2_manifest.json",
    )
    manifest = _validate_track2_manifest(raw_manifest)
    expected_fp = manifest["canonical_backbone_fingerprint_sha256"]

    trunks_dir = in_dir / "trunks"
    models_dir = in_dir / "models"
    loaded_trunks: dict[str, tuple[FixedBasisLoRATrunk, dict[str, Any]]] = {}
    if trunks_dir.is_dir():
        for sf_path in sorted(trunks_dir.glob("*.safetensors")):
            trunk, meta = load_lora_trunk_safetensors(sf_path)
            if trunk.backbone_fingerprint_sha256() != expected_fp:
                raise ValueError(
                    f"Trunk {sf_path.name} backbone fingerprint mismatch against track2_manifest.json."
                )
            loaded_trunks[sf_path.stem] = (trunk, meta)

    loaded_models: dict[str, ConditionalWeightDiffusion] = {}
    if models_dir.is_dir():
        for sf_path in sorted(models_dir.glob("*.safetensors")):
            wd = ConditionalWeightDiffusion.load(sf_path)
            if not wd.is_fitted:
                raise ValueError(f"Loaded WD model {sf_path.name} is not fitted.")
            if sample_probe_graph is not None:
                w_sample = wd.sample_weights(sample_probe_graph, seed=0, n_samples=1)
                if not bool(np.all(np.isfinite(w_sample))):
                    raise ValueError(f"Loaded WD model {sf_path.name} produced non-finite weights.")
            loaded_models[sf_path.stem] = wd

    # Verify any manifest-declared file paths exist and were loaded cleanly.
    for entry_key, entry_val in manifest["trunks"].items():
        if isinstance(entry_val, Mapping) and entry_val.get("bundled_file"):
            rel_path = in_dir / str(entry_val["bundled_file"])
            if not rel_path.is_file():
                raise FileNotFoundError(
                    f"Manifest trunk entry {entry_key!r} references missing file: {rel_path}"
                )
    for model_key, model_val in manifest["models"].items():
        if isinstance(model_val, Mapping) and model_val.get("bundled_file"):
            rel_path = in_dir / str(model_val["bundled_file"])
            if not rel_path.is_file():
                raise FileNotFoundError(
                    f"Manifest model entry {model_key!r} references missing file: {rel_path}"
                )

    return {
        "manifest": manifest,
        "trunks": loaded_trunks,
        "models": loaded_models,
    }


# ---------------------------------------------------------------------------
# Track 3: Inverse Decoding Pairs (LoRA weights <-> GhostGraph)
# ---------------------------------------------------------------------------


def _validate_track3_pair_row(
    row: Mapping[str, Any],
    *,
    expected_param_dim: int,
    known_graph_ids: Collection[str] | None,
) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise TypeError(f"Track 3 pair row must be a Mapping (got {type(row).__name__}).")
    expected_cols = set(TRACK3_INVERSE_PAIRS_ARROW_SCHEMA.names)
    actual_cols = set(row.keys())
    if actual_cols != expected_cols:
        missing = sorted(expected_cols - actual_cols)
        extra = sorted(actual_cols - expected_cols)
        raise ValueError(f"Track 3 pair column mismatch: missing={missing}, extra={extra}.")

    pair_id = validate_non_empty_str(row["pair_id"], "pair_id")
    graph_id = validate_non_empty_str(row["graph_id"], "graph_id")
    if known_graph_ids is not None and graph_id not in known_graph_ids:
        raise ValueError(
            f"Track 3 pair {pair_id!r} references unknown graph_id {graph_id!r}."
        )
    world_id = validate_non_empty_str(row["world_id"], "world_id")
    world_family = validate_enum(row["world_family"], "world_family", WORLD_FAMILIES)
    split = validate_enum(row["split"], "split", TRACK3_SPLITS)
    seed = validate_int_min(row["seed"], "seed", min_value=0)
    param_dim = validate_int_min(row["param_dim"], "param_dim", min_value=1)
    if param_dim != expected_param_dim:
        raise ValueError(
            f"Track 3 pair {pair_id!r} param_dim ({param_dim}) != expected ({expected_param_dim})."
        )
    direct_metric = validate_finite_float(row["direct_metric"], "direct_metric")
    probe_metric = validate_finite_float(row["probe_metric"], "probe_metric")
    effective_rank = validate_finite_float(row["effective_rank"], "effective_rank", min_value=0.0)
    lora_l2_norm = validate_finite_float(row["lora_l2_norm"], "lora_l2_norm", min_value=0.0)

    return {
        "pair_id": pair_id,
        "graph_id": graph_id,
        "world_id": world_id,
        "world_family": world_family,
        "split": split,
        "seed": seed,
        "param_dim": param_dim,
        "direct_metric": direct_metric,
        "probe_metric": probe_metric,
        "effective_rank": effective_rank,
        "lora_l2_norm": lora_l2_norm,
    }


def export_track3_inverse_pairs(
    pairs: Sequence[Mapping[str, Any]],
    weights_by_pair_id: Mapping[str, np.ndarray],
    *,
    parquet_path: str | Path,
    safetensors_path: str | Path,
    known_graph_ids: Collection[str] | None = None,
    expected_param_dim: int = CANONICAL_LORA_PARAM_COUNT,
    compression: str = "zstd",
) -> tuple[Path, Path]:
    """Export Track 3 inverse pairs (Parquet metadata + 1-to-1 keyed ``float32`` safetensors)."""
    exp_dim = validate_int_min(expected_param_dim, "expected_param_dim", min_value=1)
    if isinstance(pairs, (str, bytes, Mapping)) or not isinstance(pairs, Sequence):
        raise TypeError("pairs must be a sequence of Track 3 row mappings.")
    if len(pairs) == 0:
        raise ValueError("Track 3 requires at least one inverse pair.")
    if not isinstance(weights_by_pair_id, Mapping):
        raise TypeError("weights_by_pair_id must be a mapping from pair_id to 1D weight vector.")

    validated_rows: list[dict[str, Any]] = []
    seen_pair_ids: set[str] = set()
    for idx, raw_row in enumerate(pairs):
        row = _validate_track3_pair_row(
            raw_row,
            expected_param_dim=exp_dim,
            known_graph_ids=known_graph_ids,
        )
        pid = row["pair_id"]
        if pid in seen_pair_ids:
            raise ValueError(f"Duplicate pair_id in pairs[{idx}]: {pid!r}.")
        seen_pair_ids.add(pid)
        validated_rows.append(row)

    weight_keys = set(weights_by_pair_id.keys())
    if weight_keys != seen_pair_ids:
        missing = sorted(seen_pair_ids - weight_keys)
        extra = sorted(weight_keys - seen_pair_ids)
        raise ValueError(
            f"Track 3 weights_by_pair_id key mismatch vs pairs: missing={missing}, extra={extra}."
        )

    tensors: dict[str, torch.Tensor] = {}
    for pid in sorted(seen_pair_ids):
        arr = np.asarray(weights_by_pair_id[pid], dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != exp_dim:
            raise ValueError(
                f"Track 3 weight vector for {pid!r} must have shape ({exp_dim},), got {arr.shape}."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Track 3 weight vector for {pid!r} contains NaN or Inf.")
        tensors[pid] = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))

    table = records_to_arrow_table(
        validated_rows,
        TRACK3_INVERSE_PAIRS_ARROW_SCHEMA,
        table_name="track3_inverse_pairs",
    )
    pq_out = write_parquet_validated(
        table,
        parquet_path,
        expected_schema=TRACK3_INVERSE_PAIRS_ARROW_SCHEMA,
        table_name="track3_inverse_pairs",
        compression=compression,
    )

    sf_out = Path(safetensors_path)
    sf_out.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(
        tensors,
        str(sf_out),
        metadata={
            "format": "ghost_atlas_v1_track3_weights_safetensors_v1",
            "schema_version": ATLAS_SCHEMA_VERSION,
            "param_dim": str(exp_dim),
            "n_pairs": str(len(validated_rows)),
        },
    )
    return pq_out, sf_out


def load_and_validate_track3_inverse_pairs(
    parquet_path: str | Path,
    safetensors_path: str | Path,
    *,
    known_graph_ids: Collection[str] | None = None,
    expected_param_dim: int = CANONICAL_LORA_PARAM_COUNT,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load and validate Track 3 Parquet + safetensors with strict 1-to-1 ``pair_id`` alignment."""
    exp_dim = validate_int_min(expected_param_dim, "expected_param_dim", min_value=1)
    table = read_parquet_validated(
        parquet_path,
        expected_schema=TRACK3_INVERSE_PAIRS_ARROW_SCHEMA,
        table_name="track3_inverse_pairs",
    )
    raw_rows = table.to_pylist()
    if len(raw_rows) == 0:
        raise ValueError(f"track3_inverse_pairs.parquet at {parquet_path} contains 0 rows.")

    rows: list[dict[str, Any]] = []
    pair_ids: set[str] = set()
    for row in raw_rows:
        validated = _validate_track3_pair_row(
            row,
            expected_param_dim=exp_dim,
            known_graph_ids=known_graph_ids,
        )
        pid = validated["pair_id"]
        if pid in pair_ids:
            raise ValueError(f"Duplicate pair_id {pid!r} in {parquet_path}.")
        pair_ids.add(pid)
        rows.append(validated)

    sf_in = Path(safetensors_path)
    if not sf_in.is_file():
        raise FileNotFoundError(f"Track 3 weights safetensors not found: {sf_in}")

    weights: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(sf_in), framework="pt", device="cpu") as handle:
            actual_keys = set(handle.keys())
            if actual_keys != pair_ids:
                missing = sorted(pair_ids - actual_keys)
                extra = sorted(actual_keys - pair_ids)
                raise ValueError(
                    f"Track 3 safetensors key mismatch vs Parquet pair_id: "
                    f"missing={missing}, extra={extra}."
                )
            for pid in sorted(pair_ids):
                tensor = handle.get_tensor(pid)
                if tuple(int(d) for d in tensor.shape) != (exp_dim,):
                    raise ValueError(
                        f"Track 3 tensor {pid!r} shape mismatch: expected ({exp_dim},), got {tuple(tensor.shape)}."
                    )
                if tensor.dtype != torch.float32:
                    raise ValueError(
                        f"Track 3 tensor {pid!r} dtype mismatch: expected torch.float32, got {tensor.dtype}."
                    )
                if not bool(torch.all(torch.isfinite(tensor)).item()):
                    raise ValueError(f"Track 3 tensor {pid!r} contains NaN or Inf.")
                weights[pid] = tensor.detach().cpu().numpy().copy()
    except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Failed reading Track 3 safetensors {sf_in}: {exc}") from exc

    return rows, weights


# ---------------------------------------------------------------------------
# Track 4: 6W OOD Fault Closure, Broken Noise & Open Challenges
# ---------------------------------------------------------------------------


def _validate_fault_closure_row(row: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise TypeError(f"Fault closure row must be a Mapping (got {type(row).__name__}).")
    expected_cols = set(FAULT_CLOSURE_CASES_ARROW_SCHEMA.names)
    actual_cols = set(row.keys())
    if actual_cols != expected_cols:
        missing = sorted(expected_cols - actual_cols)
        extra = sorted(actual_cols - expected_cols)
        raise ValueError(f"Fault closure row column mismatch: missing={missing}, extra={extra}.")

    return {
        "case_id": validate_non_empty_str(row["case_id"], "case_id"),
        "world_key": validate_non_empty_str(row["world_key"], "world_key"),
        "world_id": validate_non_empty_str(row["world_id"], "world_id"),
        "world_family": validate_enum(row["world_family"], "world_family", WORLD_FAMILIES),
        "case_kind": validate_enum(row["case_kind"], "case_kind", FAULT_CLOSURE_CASE_KINDS),
        "detector_stage": validate_enum(
            row["detector_stage"], "detector_stage", _ALLOWED_DETECTOR_STAGES
        ),
        "quadrant": validate_non_empty_str(row["quadrant"], "quadrant"),
        "closest_cluster": validate_non_empty_str(row["closest_cluster"], "closest_cluster"),
        "is_ood_atlas": validate_strict_bool(row["is_ood_atlas"], "is_ood_atlas"),
        "is_structured": validate_strict_bool(row["is_structured"], "is_structured"),
        "atlas_ood_ratio": validate_finite_float(
            row["atlas_ood_ratio"], "atlas_ood_ratio", min_value=0.0
        ),
        "local_block_ood_ratio": validate_finite_float(
            row["local_block_ood_ratio"], "local_block_ood_ratio", min_value=0.0
        ),
        "geodesic_block_ood_ratio": validate_finite_float(
            row["geodesic_block_ood_ratio"], "geodesic_block_ood_ratio", min_value=0.0
        ),
        "struct_z_score": validate_finite_float(row["struct_z_score"], "struct_z_score"),
        "existing_cluster_max_drift": validate_finite_float(
            row["existing_cluster_max_drift"], "existing_cluster_max_drift", min_value=0.0
        ),
    }


def build_open_challenges_payload(
    exp15_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured Track 4 Open Challenges specification from ``exp15_summary`` (or schema defaults)."""
    s5_metrics: dict[str, Any] = {
        "world_key": "contrast_symmetric_s5_s42",
        "group_family": "symmetric_s5",
        "n_total_states": 120,
        "solvable": False,
        "source": "spec_baseline",
    }
    shallow_metrics: dict[str, Any] = {
        "worlds": ["contrast_s4_x_z7_s42", "contrast_symmetric_s5_s42"],
        "selector": "select_best_ghost_layers",
        "source": "spec_baseline",
    }

    if exp15_summary is not None:
        if not isinstance(exp15_summary, Mapping):
            raise TypeError("exp15_summary must be a Mapping or None.")
        sec1 = exp15_summary.get("section1_worlds_and_bodies", {})
        sec4 = exp15_summary.get("section4_track_g_mode1_and_commutator", {})
        if isinstance(sec1, Mapping) and "contrast_symmetric_s5_s42" in sec1:
            s5_rec = sec1["contrast_symmetric_s5_s42"]
            bodies = s5_rec.get("bodies", {})
            tg_s5 = sec4.get("families", {}).get("symmetric_s5", {})
            s5_metrics = {
                "world_key": "contrast_symmetric_s5_s42",
                "world_id": s5_rec.get("world_id", "group_symmetric_s5_s42_v1"),
                "group_family": "symmetric_s5",
                "n_total_states": int(s5_rec.get("n_total_states", 120)),
                "solvable": False,
                "body_eval_acc": {
                    b: float(bodies[b]["eval_acc"])
                    for b in ("transformer", "gru", "pair_cnn")
                    if b in bodies and "eval_acc" in bodies[b]
                },
                "track_g_mode1_matched": float(tg_s5["mode1_matched"])
                if "mode1_matched" in tg_s5
                else None,
                "track_g_commutator_norm": float(tg_s5["commutator_norm"])
                if "commutator_norm" in tg_s5
                else None,
                "source": "exp15_summary",
            }
        shallow_rows: dict[str, Any] = {}
        for wk in ("contrast_s4_x_z7_s42", "contrast_symmetric_s5_s42"):
            if isinstance(sec1, Mapping) and wk in sec1:
                wrec = sec1[wk]
                shallow_rows[wk] = {
                    "selected_layers": dict(wrec.get("selected_layers", {})),
                    "consensus_060_gt_cal": float(
                        wrec.get("consensus_060", {}).get("gt_cal", 0.0)
                    ),
                    "diagnostic_latent_only_060_gt_cal": float(
                        wrec.get("diagnostic_latent_only_060", {}).get("gt_cal", 0.0)
                    ),
                }
        if shallow_rows:
            shallow_metrics = {
                "worlds": shallow_rows,
                "selector": "select_best_ghost_layers",
                "source": "exp15_summary",
            }

    payload = {
        "schema_version": ATLAS_SCHEMA_VERSION,
        "s5_transformer_collapse": {
            "challenge_id": "nc1_s5_transformer_collapse",
            "title": "Non-Solvable S_5 Word-Problem Transformer Collapse",
            "hypothesis": "Barrington NC^1-complete group composition exceeds fixed-depth attention routing without recurrent or sheaf transport.",
            "baseline": s5_metrics,
        },
        "shallow_layer_trap": {
            "challenge_id": "shallow_layer_trap_unsupervised_selection",
            "title": "Shallow-Layer Trap in Unsupervised Ghost Layer Selection",
            "hypothesis": "Early sequence layers inflate inter-body agreement on surface patterns on higher-derived-length/non-solvable groups, degrading algebraic latent Ghost quality.",
            "baseline": shallow_metrics,
        },
    }
    strict_json_dumps(payload)
    return payload


def _validate_open_challenges_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("open_challenges must be a mapping.")
    for key in ("schema_version", "s5_transformer_collapse", "shallow_layer_trap"):
        if key not in payload:
            raise ValueError(f"open_challenges.json missing required key {key!r}.")
    validate_non_empty_str(payload["schema_version"], "open_challenges.schema_version")
    if not isinstance(payload["s5_transformer_collapse"], Mapping):
        raise ValueError("open_challenges.s5_transformer_collapse must be a mapping.")
    if not isinstance(payload["shallow_layer_trap"], Mapping):
        raise ValueError("open_challenges.shallow_layer_trap must be a mapping.")
    return strict_json_loads(strict_json_dumps(dict(payload)), label="open_challenges.json")


def export_track4_ood(
    track4_dir: str | Path,
    *,
    detector: TwoAxisOODDetector,
    fault_closure_cases: Sequence[Mapping[str, Any]],
    open_challenges: Mapping[str, Any],
    compression: str = "zstd",
) -> Path:
    """Export Track 4 6W OOD detector JSON, fault-closure cases Parquet, and Open Challenges JSON."""
    if not isinstance(detector, TwoAxisOODDetector):
        raise TypeError(f"detector must be a TwoAxisOODDetector (got {type(detector).__name__}).")
    if not detector.is_fitted:
        raise ValueError("detector must be fitted before Track 4 export.")
    if isinstance(fault_closure_cases, (str, bytes, Mapping)) or not isinstance(
        fault_closure_cases, Sequence
    ):
        raise TypeError("fault_closure_cases must be a sequence of row mappings.")
    if len(fault_closure_cases) == 0:
        raise ValueError("fault_closure_cases.parquet requires at least one row.")

    out_dir = Path(track4_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector_json_str = detector.to_json()
    _ = TwoAxisOODDetector.from_json(detector_json_str)
    (out_dir / "ood_detector_6world.json").write_text(detector_json_str + "\n", encoding="utf-8")

    validated_cases: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for idx, row in enumerate(fault_closure_cases):
        clean_row = _validate_fault_closure_row(row)
        cid = clean_row["case_id"]
        if cid in seen_case_ids:
            raise ValueError(f"Duplicate case_id in fault_closure_cases[{idx}]: {cid!r}.")
        seen_case_ids.add(cid)
        validated_cases.append(clean_row)

    table = records_to_arrow_table(
        validated_cases,
        FAULT_CLOSURE_CASES_ARROW_SCHEMA,
        table_name="fault_closure_cases",
    )
    write_parquet_validated(
        table,
        out_dir / "fault_closure_cases.parquet",
        expected_schema=FAULT_CLOSURE_CASES_ARROW_SCHEMA,
        table_name="fault_closure_cases",
        compression=compression,
    )

    clean_challenges = _validate_open_challenges_payload(open_challenges)
    (out_dir / "open_challenges.json").write_text(
        strict_json_dumps(clean_challenges, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def load_and_validate_track4_ood(track4_dir: str | Path) -> dict[str, Any]:
    """Load and validate Track 4 OOD detector, fault closure cases, and open challenges."""
    in_dir = Path(track4_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Track 4 directory not found: {in_dir}")

    det_path = in_dir / "ood_detector_6world.json"
    if not det_path.is_file():
        raise FileNotFoundError(f"ood_detector_6world.json not found: {det_path}")
    detector = TwoAxisOODDetector.from_json(det_path.read_text(encoding="utf-8"))
    if not detector.is_fitted:
        raise ValueError("Loaded Track 4 TwoAxisOODDetector is not fitted.")

    cases_table = read_parquet_validated(
        in_dir / "fault_closure_cases.parquet",
        expected_schema=FAULT_CLOSURE_CASES_ARROW_SCHEMA,
        table_name="fault_closure_cases",
    )
    raw_cases = cases_table.to_pylist()
    if len(raw_cases) == 0:
        raise ValueError("fault_closure_cases.parquet contains 0 rows.")
    cases = [_validate_fault_closure_row(row) for row in raw_cases]

    chal_path = in_dir / "open_challenges.json"
    if not chal_path.is_file():
        raise FileNotFoundError(f"open_challenges.json not found: {chal_path}")
    open_challenges = _validate_open_challenges_payload(
        strict_json_loads(chal_path.read_text(encoding="utf-8"), label="open_challenges.json")
    )

    return {
        "detector": detector,
        "fault_closure_cases": cases,
        "open_challenges": open_challenges,
    }


__all__ = [
    "body_registry_entry_to_row",
    "build_open_challenges_payload",
    "compute_topology_condition_strict",
    "export_body_registry_parquet",
    "export_ghost_graphs_parquet",
    "export_track2_bundle",
    "export_track3_inverse_pairs",
    "export_track4_ood",
    "export_worlds_parquet",
    "ghost_graph_to_row",
    "load_and_validate_track3_inverse_pairs",
    "load_and_validate_track4_ood",
    "load_body_registry_parquet",
    "load_ghost_graphs_parquet",
    "load_worlds_parquet",
    "row_to_body_registry_entry",
    "row_to_ghost_graph",
    "score_two_axis_ood_strict",
    "validate_and_load_track2_bundle",
    "validate_world_transition_record",
]

"""Frozen data contracts and runtime invariant validators for Project Ghost.

This module MUST remain strictly independent of ``ghost.worlds``, ``ghost.bodies``,
``ghost.eval``, ``ghost.viz``, ``ghost.genesis``, and third-party ML frameworks.
Only the Python standard library and ``numpy`` are permitted here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field_name} must be a finite real number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite (got {value!r}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {fval}).")
    return fval


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be a positive integer.")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{field_name} must be > 0 (got {ival}).")
    return ival


def _freeze_mapping(
    value: Mapping[str, Any] | None,
    field_name: str,
    *,
    require_json_serializable: bool = False,
) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping.")
    copied = dict(value)
    for key in copied:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings.")
    if require_json_serializable:
        try:
            json.dumps(copied, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name} must be JSON-serializable without NaN/Inf: {exc}"
            ) from exc
    return MappingProxyType(copied)


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    copied = np.array(arr, copy=True)
    copied.setflags(write=False)
    return copied


def _validate_anchor_ids(anchor_ids: Any, field_name: str = "anchor_ids") -> np.ndarray:
    if not isinstance(anchor_ids, np.ndarray):
        raise ValueError(f"{field_name} must be a numpy.ndarray.")
    if anchor_ids.ndim != 1:
        raise ValueError(f"{field_name} must be 1-dimensional (got ndim={anchor_ids.ndim}).")
    if anchor_ids.shape[0] == 0:
        raise ValueError(f"{field_name} must not be empty.")
    is_int = np.issubdtype(anchor_ids.dtype, np.integer)
    is_str = np.issubdtype(anchor_ids.dtype, np.str_) or np.issubdtype(
        anchor_ids.dtype, np.bytes_
    )
    if not (is_int or is_str):
        raise ValueError(
            f"{field_name} must have integer or string dtype (got {anchor_ids.dtype})."
        )
    if np.unique(anchor_ids).shape[0] != anchor_ids.shape[0]:
        raise ValueError(f"{field_name} must contain unique values without duplicates.")
    if anchor_ids.shape[0] > 1 and not bool(np.all(anchor_ids[:-1] < anchor_ids[1:])):
        raise ValueError(f"{field_name} must be strictly sorted in ascending order.")
    return _freeze_array(anchor_ids)


def _validate_numeric_array(
    arr: Any,
    field_name: str,
    *,
    require_integer: bool = False,
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{field_name} must be a numpy.ndarray.")
    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{field_name} must not have boolean dtype.")
    if require_integer:
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"{field_name} must have integer dtype (got {arr.dtype}).")
    else:
        if not (
            np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
        ):
            raise ValueError(
                f"{field_name} must have real numeric dtype (got {arr.dtype})."
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{field_name} must not contain NaN or Inf values.")
    return _freeze_array(arr)


def assert_anchor_alignment(*items: Any) -> np.ndarray:
    """Verify that two or more Ghost objects share identical ``anchor_ids``.

    Returns a read-only copy of the shared ``anchor_ids`` array if aligned,
    otherwise raises ``ValueError``.
    """
    if len(items) < 2:
        raise ValueError("assert_anchor_alignment requires at least two items.")
    reference: np.ndarray | None = None
    for idx, item in enumerate(items):
        if not hasattr(item, "anchor_ids"):
            raise ValueError(f"Item at index {idx} has no 'anchor_ids' attribute.")
        ids = _validate_anchor_ids(item.anchor_ids, f"items[{idx}].anchor_ids")
        if reference is None:
            reference = ids
        elif reference.shape != ids.shape or not np.array_equal(reference, ids):
            raise ValueError(
                f"Anchor ID mismatch between items[0] and items[{idx}]."
            )
    assert reference is not None
    return reference


def _anchor_dtype_kind(arr: np.ndarray) -> str:
    if np.issubdtype(arr.dtype, np.integer):
        return "int"
    if np.issubdtype(arr.dtype, np.str_):
        return "str"
    if np.issubdtype(arr.dtype, np.bytes_):
        return "bytes"
    raise ValueError(f"Unsupported anchor_ids dtype: {arr.dtype}.")


def assert_disjoint_anchor_sets(anchor_sets: Mapping[str, AnchorSet]) -> None:
    """Validate that all ``AnchorSet`` entries share one ``world_id`` and are pairwise disjoint.

    Uses explicit ``ValueError`` checks (never bare ``assert``) so checks remain
    active under ``python -O``.
    """
    if not isinstance(anchor_sets, Mapping) or len(anchor_sets) == 0:
        raise ValueError("anchor_sets must be a non-empty mapping from split name to AnchorSet.")

    expected_world_id: str | None = None
    expected_kind: str | None = None
    owner_by_id: dict[Any, str] = {}

    for raw_name, aset in anchor_sets.items():
        split_name = _validate_non_empty_str(raw_name, "anchor_sets key")
        if not isinstance(aset, AnchorSet):
            raise ValueError(
                f"anchor_sets[{split_name!r}] must be an AnchorSet instance "
                f"(got {type(aset).__name__})."
            )
        if expected_world_id is None:
            expected_world_id = aset.world_id
        elif aset.world_id != expected_world_id:
            raise ValueError(
                f"world_id mismatch across anchor_sets: expected {expected_world_id!r}, "
                f"got {aset.world_id!r} for split {split_name!r}."
            )

        kind = _anchor_dtype_kind(aset.anchor_ids)
        if expected_kind is None:
            expected_kind = kind
        elif kind != expected_kind:
            raise ValueError(
                f"anchor_ids dtype mismatch across anchor_sets: expected kind {expected_kind!r}, "
                f"got {kind!r} (dtype={aset.anchor_ids.dtype}) for split {split_name!r}."
            )

        for raw_id in aset.anchor_ids:
            key = raw_id.item()
            prev_owner = owner_by_id.get(key)
            if prev_owner is not None:
                raise ValueError(
                    f"Anchor ID overlap detected between splits {prev_owner!r} and "
                    f"{split_name!r}: anchor_id={key!r}."
                )
            owner_by_id[key] = split_name


@dataclass(frozen=True)
class AnchorSet:
    """Canonical set of anchor identifiers shared across views, bodies, and charts."""

    world_id: str
    anchor_ids: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "world_id", _validate_non_empty_str(self.world_id, "world_id")
        )
        object.__setattr__(
            self, "anchor_ids", _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        )
        object.__setattr__(
            self, "metadata", _freeze_mapping(self.metadata, "metadata")
        )

    @property
    def n_anchors(self) -> int:
        return int(self.anchor_ids.shape[0])


@dataclass(frozen=True)
class ObservationView:
    """Modality-specific observation tensor aligned to a canonical AnchorSet."""

    view_name: str
    modality: str
    anchor_ids: np.ndarray
    data: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "view_name", _validate_non_empty_str(self.view_name, "view_name")
        )
        object.__setattr__(
            self, "modality", _validate_non_empty_str(self.modality, "modality")
        )
        ids = _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        object.__setattr__(self, "anchor_ids", ids)

        data = _validate_numeric_array(self.data, "data")
        if data.ndim < 1:
            raise ValueError("data must have at least 1 dimension.")
        if data.shape[0] != ids.shape[0]:
            raise ValueError(
                f"data leading axis ({data.shape[0]}) must match len(anchor_ids) ({ids.shape[0]})."
            )
        object.__setattr__(self, "data", data)

    @property
    def n_anchors(self) -> int:
        return int(self.anchor_ids.shape[0])


@dataclass(frozen=True)
class EmbeddingBundle:
    """Layer-level 2D representation matrix extracted from a Body on an AnchorSet."""

    body_id: str
    layer_name: str
    anchor_ids: np.ndarray
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "body_id", _validate_non_empty_str(self.body_id, "body_id")
        )
        object.__setattr__(
            self, "layer_name", _validate_non_empty_str(self.layer_name, "layer_name")
        )
        ids = _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        object.__setattr__(self, "anchor_ids", ids)

        emb = _validate_numeric_array(self.embeddings, "embeddings")
        if emb.ndim != 2:
            raise ValueError(
                f"embeddings must be 2-dimensional (N, D), got shape {emb.shape}."
            )
        if emb.shape[0] != ids.shape[0]:
            raise ValueError(
                f"embeddings leading axis ({emb.shape[0]}) must match len(anchor_ids) ({ids.shape[0]})."
            )
        if emb.shape[1] < 1:
            raise ValueError("embeddings feature dimension D must be >= 1.")
        object.__setattr__(self, "embeddings", emb)

    @property
    def n_anchors(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])


@dataclass(frozen=True)
class LocalChart:
    """Directed k-nearest-neighbor local chart over an AnchorSet."""

    source_id: str
    layer_name: str
    anchor_ids: np.ndarray
    k: int
    neighbors: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_id", _validate_non_empty_str(self.source_id, "source_id")
        )
        object.__setattr__(
            self, "layer_name", _validate_non_empty_str(self.layer_name, "layer_name")
        )
        ids = _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        object.__setattr__(self, "anchor_ids", ids)

        n_anchors = int(ids.shape[0])
        k_val = _validate_positive_int(self.k, "k")
        if k_val >= n_anchors:
            raise ValueError(
                f"k ({k_val}) must be strictly less than len(anchor_ids) ({n_anchors})."
            )
        object.__setattr__(self, "k", k_val)

        neighbors = _validate_numeric_array(
            self.neighbors, "neighbors", require_integer=True
        )
        expected_shape = (n_anchors, k_val)
        if neighbors.shape != expected_shape:
            raise ValueError(
                f"neighbors shape must be {expected_shape}, got {neighbors.shape}."
            )
        if bool(np.any(neighbors < 0)) or bool(np.any(neighbors >= n_anchors)):
            raise ValueError(
                f"neighbors indices must be in [0, {n_anchors})."
            )
        row_indices = np.arange(n_anchors)[:, None]
        if bool(np.any(neighbors == row_indices)):
            raise ValueError("neighbors must not contain self-loops (neighbors[i, j] == i).")
        if k_val > 1:
            sorted_rows = np.sort(neighbors, axis=1)
            if bool(np.any(sorted_rows[:, :-1] == sorted_rows[:, 1:])):
                raise ValueError("neighbors must not contain duplicate indices within a row.")
        object.__setattr__(self, "neighbors", neighbors)

        weights = _validate_numeric_array(self.weights, "weights")
        if weights.shape != expected_shape:
            raise ValueError(
                f"weights shape must be {expected_shape}, got {weights.shape}."
            )
        if bool(np.any(weights < 0)):
            raise ValueError("weights must be non-negative (>= 0).")
        object.__setattr__(self, "weights", weights)

    @property
    def n_anchors(self) -> int:
        return int(self.anchor_ids.shape[0])


@dataclass(frozen=True)
class GhostGraph:
    """Null-calibrated consensus local-neighborhood graph across multiple sources."""

    world_id: str
    anchor_ids: np.ndarray
    source_ids: tuple[str, ...]
    adjacency_indices: np.ndarray
    edge_weights: np.ndarray
    null_baseline_mean: float
    null_baseline_std: float
    calibrated_alignment_score: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "world_id", _validate_non_empty_str(self.world_id, "world_id")
        )
        ids = _validate_anchor_ids(self.anchor_ids, "anchor_ids")
        object.__setattr__(self, "anchor_ids", ids)
        n_anchors = int(ids.shape[0])

        if not isinstance(self.source_ids, tuple) or len(self.source_ids) == 0:
            raise ValueError("source_ids must be a non-empty tuple of strings.")
        validated_sources = tuple(
            _validate_non_empty_str(src, f"source_ids[{idx}]")
            for idx, src in enumerate(self.source_ids)
        )
        if len(set(validated_sources)) != len(validated_sources):
            raise ValueError("source_ids must not contain duplicates.")
        object.__setattr__(self, "source_ids", validated_sources)

        adj = _validate_numeric_array(
            self.adjacency_indices, "adjacency_indices", require_integer=True
        )
        if adj.ndim != 2 or adj.shape[1] != 2:
            raise ValueError(
                f"adjacency_indices must have shape (E, 2), got {adj.shape}."
            )
        if adj.shape[0] < 1:
            raise ValueError("adjacency_indices must contain at least one edge (empty graph forbidden).")
        if bool(np.any(adj < 0)) or bool(np.any(adj >= n_anchors)):
            raise ValueError(
                f"adjacency_indices values must be in [0, {n_anchors})."
            )
        if bool(np.any(adj[:, 0] == adj[:, 1])):
            raise ValueError("adjacency_indices must not contain self-loops (u == v).")
        object.__setattr__(self, "adjacency_indices", adj)

        ew = _validate_numeric_array(self.edge_weights, "edge_weights")
        if ew.ndim != 1 or ew.shape[0] != adj.shape[0]:
            raise ValueError(
                f"edge_weights must have shape ({adj.shape[0]},), got {ew.shape}."
            )
        if bool(np.any(ew <= 0)):
            raise ValueError("edge_weights must be strictly positive (> 0).")
        object.__setattr__(self, "edge_weights", ew)

        object.__setattr__(
            self,
            "null_baseline_mean",
            _validate_finite_float(self.null_baseline_mean, "null_baseline_mean"),
        )
        object.__setattr__(
            self,
            "null_baseline_std",
            _validate_finite_float(
                self.null_baseline_std, "null_baseline_std", min_value=0.0
            ),
        )
        object.__setattr__(
            self,
            "calibrated_alignment_score",
            _validate_finite_float(
                self.calibrated_alignment_score, "calibrated_alignment_score"
            ),
        )

    @property
    def n_anchors(self) -> int:
        return int(self.anchor_ids.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.adjacency_indices.shape[0])


@dataclass(frozen=True)
class GhostAtlas:
    """Multi-world atlas bundling GhostGraphs across worlds and constellations."""

    atlas_id: str
    graphs: Mapping[str, GhostGraph]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "atlas_id", _validate_non_empty_str(self.atlas_id, "atlas_id")
        )
        if not isinstance(self.graphs, Mapping):
            raise ValueError("graphs must be a mapping from world_id to GhostGraph.")
        copied: dict[str, GhostGraph] = {}
        for world_key, graph in self.graphs.items():
            key = _validate_non_empty_str(world_key, "graphs key")
            if not isinstance(graph, GhostGraph):
                raise ValueError(f"graphs[{key!r}] must be a GhostGraph instance.")
            if graph.world_id != key:
                raise ValueError(
                    f"graphs key ({key!r}) must match graph.world_id ({graph.world_id!r})."
                )
            copied[key] = graph
        object.__setattr__(self, "graphs", MappingProxyType(copied))

    @property
    def world_ids(self) -> tuple[str, ...]:
        return tuple(self.graphs.keys())


@dataclass(frozen=True)
class BodySpec:
    """Frozen architectural specification of a Body for future Weight Diffusion."""

    body_id: str
    architecture: str
    input_modality: str
    input_shape: tuple[int, ...]
    layer_dims: Mapping[str, int]
    hyperparams: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "body_id", _validate_non_empty_str(self.body_id, "body_id")
        )
        object.__setattr__(
            self,
            "architecture",
            _validate_non_empty_str(self.architecture, "architecture"),
        )
        object.__setattr__(
            self,
            "input_modality",
            _validate_non_empty_str(self.input_modality, "input_modality"),
        )
        if not isinstance(self.input_shape, tuple) or len(self.input_shape) == 0:
            raise ValueError("input_shape must be a non-empty tuple of positive integers.")
        validated_shape = tuple(
            _validate_positive_int(dim, f"input_shape[{idx}]")
            for idx, dim in enumerate(self.input_shape)
        )
        object.__setattr__(self, "input_shape", validated_shape)

        if not isinstance(self.layer_dims, Mapping) or len(self.layer_dims) == 0:
            raise ValueError("layer_dims must be a non-empty mapping.")
        validated_layers: dict[str, int] = {}
        for layer_name, dim in self.layer_dims.items():
            name = _validate_non_empty_str(layer_name, "layer_dims key")
            validated_layers[name] = _validate_positive_int(
                dim, f"layer_dims[{name!r}]"
            )
        object.__setattr__(self, "layer_dims", MappingProxyType(validated_layers))

        object.__setattr__(
            self,
            "hyperparams",
            _freeze_mapping(
                self.hyperparams, "hyperparams", require_json_serializable=True
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "architecture": self.architecture,
            "input_modality": self.input_modality,
            "input_shape": list(self.input_shape),
            "layer_dims": dict(self.layer_dims),
            "hyperparams": dict(self.hyperparams),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BodySpec:
        if not isinstance(payload, Mapping):
            raise ValueError("BodySpec payload must be a mapping.")
        required = (
            "body_id",
            "architecture",
            "input_modality",
            "input_shape",
            "layer_dims",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required BodySpec field: {key!r}.")
        raw_shape = payload["input_shape"]
        if not isinstance(raw_shape, (list, tuple)):
            raise ValueError("input_shape must be a list or tuple of positive integers.")
        return cls(
            body_id=payload["body_id"],
            architecture=payload["architecture"],
            input_modality=payload["input_modality"],
            input_shape=tuple(raw_shape),
            layer_dims=payload["layer_dims"],
            hyperparams=payload.get("hyperparams", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> BodySpec:
        return cls.from_dict(json.loads(raw_json))


@dataclass(frozen=True)
class BodyRegistryEntry:
    """JSON-serializable registry record pairing a BodySpec, GhostAtlas, and trained weights."""

    entry_id: str
    body_spec: BodySpec
    atlas_id: str
    world_id: str
    weights_path: str
    metrics: Mapping[str, float]
    created_at: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "entry_id", _validate_non_empty_str(self.entry_id, "entry_id")
        )
        if not isinstance(self.body_spec, BodySpec):
            raise ValueError("body_spec must be a BodySpec instance.")
        object.__setattr__(
            self, "atlas_id", _validate_non_empty_str(self.atlas_id, "atlas_id")
        )
        object.__setattr__(
            self, "world_id", _validate_non_empty_str(self.world_id, "world_id")
        )
        object.__setattr__(
            self,
            "weights_path",
            _validate_non_empty_str(self.weights_path, "weights_path"),
        )
        if not isinstance(self.metrics, Mapping):
            raise ValueError("metrics must be a mapping from metric name to finite float.")
        validated_metrics: dict[str, float] = {}
        for metric_name, metric_val in self.metrics.items():
            name = _validate_non_empty_str(metric_name, "metrics key")
            validated_metrics[name] = _validate_finite_float(
                metric_val, f"metrics[{name!r}]"
            )
        object.__setattr__(self, "metrics", MappingProxyType(validated_metrics))
        object.__setattr__(
            self, "created_at", _validate_non_empty_str(self.created_at, "created_at")
        )
        object.__setattr__(
            self,
            "metadata",
            _freeze_mapping(
                self.metadata, "metadata", require_json_serializable=True
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "body_spec": self.body_spec.to_dict(),
            "atlas_id": self.atlas_id,
            "world_id": self.world_id,
            "weights_path": self.weights_path,
            "metrics": dict(self.metrics),
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BodyRegistryEntry:
        if not isinstance(payload, Mapping):
            raise ValueError("BodyRegistryEntry payload must be a mapping.")
        required = (
            "entry_id",
            "body_spec",
            "atlas_id",
            "world_id",
            "weights_path",
            "metrics",
            "created_at",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required BodyRegistryEntry field: {key!r}.")
        return cls(
            entry_id=payload["entry_id"],
            body_spec=BodySpec.from_dict(payload["body_spec"]),
            atlas_id=payload["atlas_id"],
            world_id=payload["world_id"],
            weights_path=payload["weights_path"],
            metrics=payload["metrics"],
            created_at=payload["created_at"],
            metadata=payload.get("metadata", {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> BodyRegistryEntry:
        return cls.from_dict(json.loads(raw_json))

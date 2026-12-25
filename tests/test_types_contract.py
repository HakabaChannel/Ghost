"""Contract and invariant verification tests for Project Ghost (M0)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from ghost.bodies.base import BaseBody
from ghost.core.types import (
    AnchorSet,
    BodyRegistryEntry,
    BodySpec,
    EmbeddingBundle,
    GhostAtlas,
    GhostGraph,
    LocalChart,
    ObservationView,
    assert_anchor_alignment,
)
from ghost.worlds.base import BaseWorld


# ---------------------------------------------------------------------------
# Fixtures / helpers for valid baseline objects
# ---------------------------------------------------------------------------


def _make_anchors(n: int = 4) -> np.ndarray:
    return np.arange(n, dtype=np.int64)


def _make_valid_local_chart(n: int = 4, k: int = 2) -> LocalChart:
    anchor_ids = _make_anchors(n)
    neighbors = np.array(
        [[(i + offset) % n for offset in range(1, k + 1)] for i in range(n)],
        dtype=np.int64,
    )
    weights = np.full((n, k), 0.5, dtype=np.float64)
    return LocalChart(
        source_id="body_mlp_01",
        layer_name="hidden_1",
        anchor_ids=anchor_ids,
        k=k,
        neighbors=neighbors,
        weights=weights,
    )


def _make_valid_ghost_graph(world_id: str = "world_alpha") -> GhostGraph:
    anchor_ids = _make_anchors(4)
    adj = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    edge_weights = np.array([0.8, 0.7, 0.9, 0.6], dtype=np.float64)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=anchor_ids,
        source_ids=("body_a", "body_b"),
        adjacency_indices=adj,
        edge_weights=edge_weights,
        null_baseline_mean=0.12,
        null_baseline_std=0.03,
        calibrated_alignment_score=4.25,
    )


def _make_valid_body_spec() -> BodySpec:
    return BodySpec(
        body_id="body_mlp_v1",
        architecture="mlp",
        input_modality="numeric",
        input_shape=(4,),
        layer_dims={"hidden_1": 64, "hidden_2": 32},
        hyperparams={"activation": "gelu", "lr": 1e-3, "layers": [64, 32]},
    )


def _make_valid_registry_entry() -> BodyRegistryEntry:
    return BodyRegistryEntry(
        entry_id="reg_0001",
        body_spec=_make_valid_body_spec(),
        atlas_id="atlas_phase1",
        world_id="world_alpha",
        weights_path="artifacts/weights/body_mlp_v1.npz",
        metrics={"val_loss": 0.0123, "calibrated_alignment": 4.25},
        created_at="2026-12-19T12:00:00Z",
        metadata={"seed": 42, "tags": ["baseline", "numeric"]},
    )


# ---------------------------------------------------------------------------
# 1. AnchorSet & anchor_ids contract tests (EC-1, EC-4)
# ---------------------------------------------------------------------------


def test_anchor_set_valid_and_immutable() -> None:
    raw = np.array([10, 20, 30], dtype=np.int64)
    meta = {"seed": 7}
    aset = AnchorSet(world_id="world_01", anchor_ids=raw, metadata=meta)

    assert aset.world_id == "world_01"
    assert aset.n_anchors == 3
    assert np.array_equal(aset.anchor_ids, np.array([10, 20, 30]))
    assert isinstance(aset.metadata, MappingProxyType)

    # Mutating caller inputs must not affect frozen AnchorSet
    raw[0] = 999
    meta["seed"] = 999
    assert aset.anchor_ids[0] == 10
    assert aset.metadata["seed"] == 7

    # Direct mutation of internal array or attributes must fail
    with pytest.raises(ValueError):
        aset.anchor_ids[0] = 123
    with pytest.raises(AttributeError):
        aset.world_id = "other"  # type: ignore[misc]


def test_anchor_set_accepts_sorted_string_ids() -> None:
    ids = np.array(["a01", "a02", "a03"])
    aset = AnchorSet(world_id="world_str", anchor_ids=ids)
    assert aset.n_anchors == 3


@pytest.mark.parametrize(
    "bad_ids",
    [
        np.array([[0, 1], [2, 3]], dtype=np.int64),  # non-1D
        np.array([], dtype=np.int64),  # empty
        np.array([0, 1, 1, 2], dtype=np.int64),  # duplicate
        np.array([0, 2, 1], dtype=np.int64),  # unsorted
        np.array([0.0, 1.0, 2.0], dtype=np.float64),  # float dtype
        np.array([False, True], dtype=np.bool_),  # bool dtype
    ],
)
def test_anchor_set_rejects_invalid_anchor_ids(bad_ids: np.ndarray) -> None:
    with pytest.raises(ValueError):
        AnchorSet(world_id="world_01", anchor_ids=bad_ids)


def test_assert_anchor_alignment_detects_mismatch() -> None:
    a1 = AnchorSet(world_id="w", anchor_ids=np.array([0, 1, 2], dtype=np.int64))
    v1 = ObservationView(
        view_name="num",
        modality="numeric",
        anchor_ids=np.array([0, 1, 2], dtype=np.int64),
        data=np.zeros((3, 2), dtype=np.float64),
    )
    aligned = assert_anchor_alignment(a1, v1)
    assert np.array_equal(aligned, np.array([0, 1, 2]))

    v_mismatch = ObservationView(
        view_name="num",
        modality="numeric",
        anchor_ids=np.array([0, 1, 3], dtype=np.int64),
        data=np.zeros((3, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="mismatch"):
        assert_anchor_alignment(a1, v_mismatch)


# ---------------------------------------------------------------------------
# 2. ObservationView & EmbeddingBundle contract tests (EC-2, EC-4)
# ---------------------------------------------------------------------------


def test_observation_view_valid_and_read_only() -> None:
    ids = _make_anchors(3)
    data = np.ones((3, 8, 8, 3), dtype=np.float32)
    view = ObservationView(
        view_name="rgb_frame",
        modality="image",
        anchor_ids=ids,
        data=data,
    )
    assert view.n_anchors == 3
    assert view.data.shape == (3, 8, 8, 3)
    with pytest.raises(ValueError):
        view.data[0, 0, 0, 0] = 5.0


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_observation_view_rejects_non_finite(bad_val: float) -> None:
    ids = _make_anchors(3)
    data = np.zeros((3, 2), dtype=np.float64)
    data[1, 0] = bad_val
    with pytest.raises(ValueError, match="NaN or Inf"):
        ObservationView(
            view_name="coords",
            modality="numeric",
            anchor_ids=ids,
            data=data,
        )


def test_observation_view_rejects_leading_axis_mismatch() -> None:
    ids = _make_anchors(3)
    data = np.zeros((4, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="leading axis"):
        ObservationView(
            view_name="coords",
            modality="numeric",
            anchor_ids=ids,
            data=data,
        )


def test_embedding_bundle_valid() -> None:
    ids = _make_anchors(5)
    emb = np.arange(15, dtype=np.float64).reshape(5, 3)
    bundle = EmbeddingBundle(
        body_id="body_1",
        layer_name="layer_2",
        anchor_ids=ids,
        embeddings=emb,
    )
    assert bundle.n_anchors == 5
    assert bundle.dim == 3


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_embedding_bundle_rejects_non_finite(bad_val: float) -> None:
    ids = _make_anchors(3)
    emb = np.ones((3, 4), dtype=np.float64)
    emb[2, 3] = bad_val
    with pytest.raises(ValueError, match="NaN or Inf"):
        EmbeddingBundle(
            body_id="body_1",
            layer_name="layer_1",
            anchor_ids=ids,
            embeddings=emb,
        )


def test_embedding_bundle_rejects_non_2d_and_axis_mismatch() -> None:
    ids = _make_anchors(3)
    with pytest.raises(ValueError, match="2-dimensional"):
        EmbeddingBundle(
            body_id="body_1",
            layer_name="layer_1",
            anchor_ids=ids,
            embeddings=np.ones((3, 2, 2), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="leading axis"):
        EmbeddingBundle(
            body_id="body_1",
            layer_name="layer_1",
            anchor_ids=ids,
            embeddings=np.ones((2, 4), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="dimension D"):
        EmbeddingBundle(
            body_id="body_1",
            layer_name="layer_1",
            anchor_ids=ids,
            embeddings=np.ones((3, 0), dtype=np.float64),
        )


# ---------------------------------------------------------------------------
# 3. LocalChart contract tests (EC-3)
# ---------------------------------------------------------------------------


def test_local_chart_valid() -> None:
    chart = _make_valid_local_chart(n=4, k=2)
    assert chart.n_anchors == 4
    assert chart.k == 2
    assert chart.neighbors.shape == (4, 2)
    assert chart.weights.shape == (4, 2)


@pytest.mark.parametrize("bad_k", [0, -1, 4, 5])
def test_local_chart_rejects_invalid_k(bad_k: int) -> None:
    ids = _make_anchors(4)
    k_cols = max(bad_k, 1)
    with pytest.raises(ValueError):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=bad_k,
            neighbors=np.ones((4, k_cols), dtype=np.int64),
            weights=np.ones((4, k_cols), dtype=np.float64),
        )


def test_local_chart_rejects_self_loop() -> None:
    ids = _make_anchors(4)
    neighbors = np.array([[0, 1], [0, 2], [1, 3], [0, 2]], dtype=np.int64)
    weights = np.ones((4, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="self-loops"):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=2,
            neighbors=neighbors,
            weights=weights,
        )


@pytest.mark.parametrize("bad_idx", [-1, 4, 99])
def test_local_chart_rejects_out_of_range_neighbor(bad_idx: int) -> None:
    ids = _make_anchors(4)
    neighbors = np.array([[1, 2], [0, 2], [1, bad_idx], [0, 1]], dtype=np.int64)
    weights = np.ones((4, 2), dtype=np.float64)
    with pytest.raises(ValueError, match=r"\[0, 4\)"):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=2,
            neighbors=neighbors,
            weights=weights,
        )


def test_local_chart_rejects_duplicate_neighbor_in_row() -> None:
    ids = _make_anchors(4)
    neighbors = np.array([[1, 1], [0, 2], [1, 3], [0, 2]], dtype=np.int64)
    weights = np.ones((4, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="duplicate"):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=2,
            neighbors=neighbors,
            weights=weights,
        )


def test_local_chart_rejects_negative_and_non_finite_weights() -> None:
    ids = _make_anchors(4)
    neighbors = np.array([[1, 2], [0, 2], [1, 3], [0, 2]], dtype=np.int64)

    neg_weights = np.array([[0.5, -0.1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="non-negative"):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=2,
            neighbors=neighbors,
            weights=neg_weights,
        )

    nan_weights = np.array([[0.5, np.nan], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="NaN or Inf"):
        LocalChart(
            source_id="src",
            layer_name="l1",
            anchor_ids=ids,
            k=2,
            neighbors=neighbors,
            weights=nan_weights,
        )


# ---------------------------------------------------------------------------
# 4. GhostGraph & GhostAtlas contract tests (EC-5)
# ---------------------------------------------------------------------------


def test_ghost_graph_and_atlas_valid() -> None:
    g1 = _make_valid_ghost_graph("world_alpha")
    g2 = _make_valid_ghost_graph("world_beta")
    atlas = GhostAtlas(atlas_id="atlas_01", graphs={"world_alpha": g1, "world_beta": g2})

    assert g1.n_anchors == 4
    assert g1.n_edges == 4
    assert atlas.world_ids == ("world_alpha", "world_beta")
    assert isinstance(atlas.graphs, MappingProxyType)


def test_ghost_graph_rejects_empty_edges() -> None:
    ids = _make_anchors(4)
    with pytest.raises(ValueError, match="empty graph"):
        GhostGraph(
            world_id="w",
            anchor_ids=ids,
            source_ids=("body_a",),
            adjacency_indices=np.empty((0, 2), dtype=np.int64),
            edge_weights=np.empty((0,), dtype=np.float64),
            null_baseline_mean=0.1,
            null_baseline_std=0.02,
            calibrated_alignment_score=2.0,
        )


def test_ghost_graph_rejects_self_loop_and_invalid_weights_and_stats() -> None:
    ids = _make_anchors(4)

    # Self-loop edge
    with pytest.raises(ValueError, match="self-loops"):
        GhostGraph(
            world_id="w",
            anchor_ids=ids,
            source_ids=("body_a",),
            adjacency_indices=np.array([[0, 0], [1, 2]], dtype=np.int64),
            edge_weights=np.array([0.5, 0.5], dtype=np.float64),
            null_baseline_mean=0.1,
            null_baseline_std=0.02,
            calibrated_alignment_score=2.0,
        )

    # Non-positive edge weight
    with pytest.raises(ValueError, match="strictly positive"):
        GhostGraph(
            world_id="w",
            anchor_ids=ids,
            source_ids=("body_a",),
            adjacency_indices=np.array([[0, 1], [1, 2]], dtype=np.int64),
            edge_weights=np.array([0.5, 0.0], dtype=np.float64),
            null_baseline_mean=0.1,
            null_baseline_std=0.02,
            calibrated_alignment_score=2.0,
        )

    # Negative null_baseline_std
    with pytest.raises(ValueError, match="null_baseline_std"):
        GhostGraph(
            world_id="w",
            anchor_ids=ids,
            source_ids=("body_a",),
            adjacency_indices=np.array([[0, 1]], dtype=np.int64),
            edge_weights=np.array([0.5], dtype=np.float64),
            null_baseline_mean=0.1,
            null_baseline_std=-0.01,
            calibrated_alignment_score=2.0,
        )

    # Non-finite calibrated_alignment_score
    with pytest.raises(ValueError, match="calibrated_alignment_score"):
        GhostGraph(
            world_id="w",
            anchor_ids=ids,
            source_ids=("body_a",),
            adjacency_indices=np.array([[0, 1]], dtype=np.int64),
            edge_weights=np.array([0.5], dtype=np.float64),
            null_baseline_mean=0.1,
            null_baseline_std=0.02,
            calibrated_alignment_score=float("nan"),
        )


def test_ghost_atlas_rejects_mismatched_world_key() -> None:
    g1 = _make_valid_ghost_graph("world_alpha")
    with pytest.raises(ValueError, match="must match graph.world_id"):
        GhostAtlas(atlas_id="atlas_01", graphs={"wrong_key": g1})


# ---------------------------------------------------------------------------
# 5. BodySpec & BodyRegistryEntry JSON round-trip tests
# ---------------------------------------------------------------------------


def test_body_registry_entry_json_round_trip() -> None:
    entry = _make_valid_registry_entry()
    serialized = entry.to_json()
    restored = BodyRegistryEntry.from_json(serialized)

    assert restored == entry
    assert restored.body_spec == entry.body_spec
    assert restored.to_json() == serialized


def test_body_registry_entry_rejects_non_finite_metric() -> None:
    with pytest.raises(ValueError, match="finite"):
        BodyRegistryEntry(
            entry_id="reg_bad",
            body_spec=_make_valid_body_spec(),
            atlas_id="atlas_1",
            world_id="world_1",
            weights_path="weights.npz",
            metrics={"loss": float("inf")},
            created_at="2026-12-19T12:00:00Z",
        )


# ---------------------------------------------------------------------------
# 6. Abstract protocol enforcement (R0-4)
# ---------------------------------------------------------------------------


def test_abstract_protocols_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseWorld()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        BaseBody()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# 7. Static AST dependency direction test (INV-1, R0-6)
# ---------------------------------------------------------------------------


def test_core_has_no_forbidden_imports() -> None:
    """Verify via AST that src/ghost/core/ never imports downstream or ML packages."""
    repo_root = Path(__file__).resolve().parents[1]
    core_dir = repo_root / "src" / "ghost" / "core"
    core_files = sorted(core_dir.rglob("*.py"))
    assert len(core_files) >= 2, "Expected core/__init__.py and core/types.py"

    forbidden_prefixes = (
        "ghost.worlds",
        "ghost.bodies",
        "ghost.eval",
        "ghost.viz",
        "ghost.genesis",
        "ghost.runtime",
        "torch",
        "tensorflow",
        "jax",
        "flax",
        "sklearn",
        "scipy",
        "matplotlib",
        "pandas",
    )

    violations: list[str] = []
    for py_file in core_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if any(
                        name == prefix or name.startswith(prefix + ".")
                        for prefix in forbidden_prefixes
                    ):
                        violations.append(f"{py_file.name}: import {name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0 and node.module:
                    # Relative import: only allow intra-core relative imports (level == 1)
                    if node.level > 1:
                        violations.append(
                            f"{py_file.name}: relative import level {node.level} ({node.module})"
                        )
                elif node.module:
                    mod = node.module
                    if any(
                        mod == prefix or mod.startswith(prefix + ".")
                        for prefix in forbidden_prefixes
                    ):
                        violations.append(f"{py_file.name}: from {mod} import ...")

    assert violations == [], f"Forbidden imports in ghost.core: {violations}"

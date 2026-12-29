"""Contract, AST isolation, 4-track Parquet/safetensors/JSON round-trip, and budget tests for ghost.atlas."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ghost.atlas import (
    ATLAS_SCHEMA_VERSION,
    CANONICAL_LORA_PARAM_COUNT,
    MAX_ATLAS_PACKAGE_BYTES,
    TEXT_METADATA_LEAK_FIELDS,
    WORLDS_ARROW_SCHEMA,
    assert_no_text_metadata_leak,
    body_registry_entry_to_row,
    build_open_challenges_payload,
    compute_topology_condition_strict,
    export_body_registry_parquet,
    export_ghost_graphs_parquet,
    export_track2_bundle,
    export_track3_inverse_pairs,
    export_track4_ood,
    export_worlds_parquet,
    ghost_graph_to_row,
    load_and_validate_track3_inverse_pairs,
    load_and_validate_track4_ood,
    load_body_registry_parquet,
    load_ghost_graphs_parquet,
    load_worlds_parquet,
    score_two_axis_ood_strict,
    strict_json_dumps,
    strict_json_loads,
    strip_text_metadata_fields,
    validate_and_load_track2_bundle,
    validate_package_size_budget,
    verify_checksums_sha256,
    write_checksums_sha256,
)
from ghost.core.types import BodyRegistryEntry, BodySpec, GhostGraph
from ghost.genesis import (
    CanonicalBackboneConfig,
    ConditionalWeightDiffusion,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    WeightDiffusionConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "src" / "ghost" / "core"
ATLAS_DIR = REPO_ROOT / "src" / "ghost" / "atlas"


def _make_sample_graph(world_id: str = "world_group_d30", seed: int = 0) -> GhostGraph:
    rng = np.random.default_rng(seed)
    n = 14
    edges = []
    weights = []
    for i in range(n):
        j = (i + 1) % n
        k = (i + 3) % n
        a1, b1 = min(i, j), max(i, j)
        a2, b2 = min(i, k), max(i, k)
        edges.append((a1, b1))
        edges.append((a2, b2))
    unique_edges = sorted(set(edges))
    for _ in unique_edges:
        weights.append(float(rng.uniform(0.3, 0.95)))
    return GhostGraph(
        world_id=world_id,
        anchor_ids=np.arange(n, dtype=np.int64),
        source_ids=("body_a", "body_b"),
        adjacency_indices=np.asarray(unique_edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.15,
        null_baseline_std=0.04,
        calibrated_alignment_score=3.8 + 0.1 * seed,
    )


def _make_sample_registry_entry(entry_id: str = "entry_001") -> BodyRegistryEntry:
    spec = BodySpec(
        body_id="lora_trunk_group_s0",
        architecture="fixed_basis_lora_transformer",
        input_modality="tokens",
        input_shape=(12,),
        layer_dims={"d_model": 64, "latent_dim": 32},
        hyperparams={"rank": 32, "alpha": 64.0},
    )
    return BodyRegistryEntry(
        entry_id=entry_id,
        body_spec=spec,
        atlas_id=ATLAS_SCHEMA_VERSION,
        world_id="world_group_d30",
        weights_path="track2_lora_wd/trunks/lora_trunk_group_s0.safetensors",
        metrics={"direct_acc": 0.91, "probe_acc": 0.93},
        created_at="2026-12-29T00:00:00Z",
        metadata={"world_family": "group", "seed": 0},
    )


# ---------------------------------------------------------------------------
# 1. Static AST Isolation & Bare Assert Verification
# ---------------------------------------------------------------------------


def test_core_and_atlas_ast_isolation_and_zero_bare_asserts() -> None:
    core_files = sorted(CORE_DIR.rglob("*.py"))
    assert len(core_files) == 6, f"Expected 6 frozen core files, found {[f.name for f in core_files]}"

    core_forbidden = (
        "ghost.worlds",
        "ghost.bodies",
        "ghost.eval",
        "ghost.viz",
        "ghost.genesis",
        "ghost.runtime",
        "ghost.substrate",
        "ghost.atlas",
        "pyarrow",
        "safetensors",
        "torch",
        "scipy",
        "pickle",
    )
    for py_file in core_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == p or alias.name.startswith(p + ".")
                        for p in core_forbidden
                    ), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == p or node.module.startswith(p + ".")
                    for p in core_forbidden
                ), f"Forbidden import {node.module} in {py_file}"

    atlas_files = sorted(ATLAS_DIR.rglob("*.py"))
    assert len(atlas_files) >= 3
    for py_file in atlas_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))

        bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(bare_asserts) == 0, f"Found bare assert in {py_file}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "pickle", f"Forbidden pickle import in {py_file}"
                    assert not (
                        alias.name == "ghost.viz" or alias.name.startswith("ghost.viz.")
                    ), f"Forbidden ghost.viz import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root != "pickle", f"Forbidden pickle import in {py_file}"
                assert not (
                    node.module == "ghost.viz" or node.module.startswith("ghost.viz.")
                ), f"Forbidden ghost.viz import in {py_file}"
            elif isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.{node.attr} in {py_file}")


# ---------------------------------------------------------------------------
# 2. Track 1..4 Round-Trip Contract Tests
# ---------------------------------------------------------------------------


def test_track1_worlds_ghost_graphs_and_body_registry_roundtrip(tmp_path: Path) -> None:
    worlds_rows = [
        {
            "world_id": "group_dihedral_n30_m3_s42_v1",
            "world_family": "group",
            "split": "train",
            "anchor_id": 0,
            "step": 0,
            "state_t": 0,
            "action": 1,
            "state_next": 29,
            "task_input_json": strict_json_dumps({"tokens": [2, 5]}),
            "task_target_json": strict_json_dumps({"group_element": 29}),
            "description_1line": "Dihedral group D_30 Cayley word transition.",
        },
        {
            "world_id": "pendulum_v1",
            "world_family": "pendulum",
            "split": "eval",
            "anchor_id": 12,
            "step": 0,
            "state_t": -1,
            "action": -1,
            "state_next": -1,
            "task_input_json": strict_json_dumps({"state": [0.1, -0.2, 0.9]}),
            "task_target_json": strict_json_dumps({"next_state": [0.15, -0.18, 0.88]}),
            "description_1line": "Damped pendulum phase-space step.",
        },
    ]
    w_pq = tmp_path / "worlds.parquet"
    export_worlds_parquet(worlds_rows, w_pq)
    loaded_worlds = load_worlds_parquet(w_pq)
    assert loaded_worlds == worlds_rows

    g1 = _make_sample_graph("world_a", seed=1)
    g2 = _make_sample_graph("world_b", seed=2)
    g_rows = [
        ghost_graph_to_row(g1, graph_id="g_a", world_family="group", graph_kind="consensus"),
        ghost_graph_to_row(g2, graph_id="g_b", world_family="pendulum", graph_kind="ground_truth"),
    ]
    gg_pq = tmp_path / "ghost_graphs.parquet"
    export_ghost_graphs_parquet(g_rows, gg_pq)
    loaded_g_rows, loaded_graphs = load_ghost_graphs_parquet(gg_pq)
    assert len(loaded_g_rows) == 2
    assert set(loaded_graphs.keys()) == {"g_a", "g_b"}
    for orig, restored in ((g1, loaded_graphs["g_a"]), (g2, loaded_graphs["g_b"])):
        assert restored.world_id == orig.world_id
        assert np.array_equal(restored.anchor_ids, orig.anchor_ids)
        assert restored.source_ids == orig.source_ids
        assert np.array_equal(restored.adjacency_indices, orig.adjacency_indices)
        assert np.allclose(restored.edge_weights, orig.edge_weights, atol=0.0, rtol=0.0)
        assert restored.null_baseline_mean == orig.null_baseline_mean
        assert restored.null_baseline_std == orig.null_baseline_std
        assert restored.calibrated_alignment_score == orig.calibrated_alignment_score

    e1 = _make_sample_registry_entry("entry_001")
    e2 = _make_sample_registry_entry("entry_002")
    br_pq = tmp_path / "body_registry.parquet"
    export_body_registry_parquet([e1, e2], br_pq)
    restored_entries = load_body_registry_parquet(br_pq)
    assert restored_entries == [e1, e2]


def test_track2_lora_trunk_and_wd_bundle_roundtrip(tmp_path: Path) -> None:
    lora_cfg = FixedBasisLoRAConfig(
        backbone_config=CanonicalBackboneConfig(
            d_model=64,
            nhead=4,
            dim_feedforward=192,
            n_blocks=3,
            latent_dim=32,
            n_loops=1,
            activation="gelu",
            base_init_scale=0.1,
        ),
        rank=32,
        alpha=64.0,
        backbone_seed=0,
        basis_seed=100,
    )
    trunk = FixedBasisLoRATrunk(lora_cfg)
    assert int(trunk.build_manifest().total_params) == CANONICAL_LORA_PARAM_COUNT
    rng = np.random.default_rng(7)
    w_base = rng.normal(0.0, 0.02, size=CANONICAL_LORA_PARAM_COUNT).astype(np.float32)
    trunk.unpack_weights(w_base)

    # Fit a tiny v3 norm_decoupled_group ConditionalWeightDiffusion on real graph objects
    graphs = [_make_sample_graph(f"w_{i}", seed=i + 10) for i in range(4)]
    w_mat = np.stack(
        [
            (w_base + 0.01 * i * rng.normal(size=CANONICAL_LORA_PARAM_COUNT)).astype(np.float32)
            for i in range(4)
        ],
        axis=0,
    )
    wd_cfg = WeightDiffusionConfig.u3_preset(
        latent_dim=4,
        hidden_dim=32,
        n_blocks=2,
        diffusion_steps=4,
        epochs=2,
        batch_size=2,
        max_latent_dim=4,
        seed=0,
    )
    wd = ConditionalWeightDiffusion(wd_cfg)
    wd.fit(w_mat, graphs, layer_groups=trunk.layer_group_slices())

    manifest = {
        "schema_version": ATLAS_SCHEMA_VERSION,
        "canonical_backbone_fingerprint_sha256": trunk.backbone_fingerprint_sha256(),
        "lora_config": lora_cfg.to_dict(),
        "shape_ratio_scale_table": {"group": {"output_dim": 60, "latent_dim": 32, "scale": 2.0}},
        "provenance_mode": "pilot_or_smoke_weights",
        "trunks": {
            "group_s0": {"bundled_file": "trunks/group_s0.safetensors", "world_family": "group"}
        },
        "models": {
            "wd_teacher_6world": {"bundled_file": "models/wd_teacher_6world.safetensors"}
        },
    }
    t2_dir = tmp_path / "track2_lora_wd"
    export_track2_bundle(
        t2_dir,
        manifest=manifest,
        trunks={"group_s0": (trunk, {"seed": 0})},
        wd_models={"wd_teacher_6world": wd},
    )

    loaded = validate_and_load_track2_bundle(t2_dir, sample_probe_graph=graphs[0])
    restored_trunk, restored_meta = loaded["trunks"]["group_s0"]
    assert restored_meta["seed"] == 0
    assert np.array_equal(restored_trunk.pack_weights(), trunk.pack_weights())

    restored_wd = loaded["models"]["wd_teacher_6world"]
    s_orig = wd.sample_weights(graphs[0], seed=123, n_samples=1)
    s_rest = restored_wd.sample_weights(graphs[0], seed=123, n_samples=1)
    assert float(np.max(np.abs(s_orig - s_rest))) == 0.0


def test_track3_inverse_pairs_roundtrip_and_key_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    w0 = rng.normal(0.0, 0.05, size=CANONICAL_LORA_PARAM_COUNT).astype(np.float32)
    w1 = rng.normal(0.0, 0.05, size=CANONICAL_LORA_PARAM_COUNT).astype(np.float32)
    pairs = [
        {
            "pair_id": "pair_001",
            "graph_id": "g_a",
            "world_id": "world_a",
            "world_family": "group",
            "split": "corpus_train",
            "seed": 0,
            "param_dim": CANONICAL_LORA_PARAM_COUNT,
            "direct_metric": 0.92,
            "probe_metric": 0.95,
            "effective_rank": 18.4,
            "lora_l2_norm": float(np.linalg.norm(w0)),
        },
        {
            "pair_id": "pair_002",
            "graph_id": "g_b",
            "world_id": "world_b",
            "world_family": "pendulum",
            "split": "heldout_eval",
            "seed": 100,
            "param_dim": CANONICAL_LORA_PARAM_COUNT,
            "direct_metric": 0.99,
            "probe_metric": 0.999,
            "effective_rank": 14.1,
            "lora_l2_norm": float(np.linalg.norm(w1)),
        },
    ]
    pq_path = tmp_path / "track3_inverse_pairs.parquet"
    sf_path = tmp_path / "track3_weights.safetensors"
    export_track3_inverse_pairs(
        pairs,
        {"pair_001": w0, "pair_002": w1},
        parquet_path=pq_path,
        safetensors_path=sf_path,
        known_graph_ids={"g_a", "g_b"},
    )
    loaded_rows, loaded_w = load_and_validate_track3_inverse_pairs(
        pq_path, sf_path, known_graph_ids={"g_a", "g_b"}
    )
    assert len(loaded_rows) == 2
    assert np.array_equal(loaded_w["pair_001"], w0)
    assert np.array_equal(loaded_w["pair_002"], w1)

    with pytest.raises(ValueError, match="unknown graph_id"):
        load_and_validate_track3_inverse_pairs(
            pq_path, sf_path, known_graph_ids={"g_a"}
        )

    with pytest.raises(ValueError, match="key mismatch"):
        export_track3_inverse_pairs(
            pairs,
            {"pair_001": w0},
            parquet_path=tmp_path / "bad.parquet",
            safetensors_path=tmp_path / "bad.safetensors",
        )


def test_track4_ood_detector_closure_and_open_challenges_roundtrip(tmp_path: Path) -> None:
    real_6w = REPO_ROOT / "artifacts" / "exp15_group_ood" / "ood_detector_6world.json"
    if real_6w.is_file():
        detector = TwoAxisOODDetector.from_json(real_6w.read_text(encoding="utf-8"))
    else:
        detector = TwoAxisOODDetector(TwoAxisOODConfig(n_null_rewires=5))
        atlas_graphs = []
        atlas_labels = []
        for idx, fam in enumerate(("pendulum", "lorenz", "modular", "maze", "dyck", "group")):
            for i in range(3):
                atlas_graphs.append(_make_sample_graph(f"{fam}_{i}", seed=i + 20 * idx))
                atlas_labels.append(fam)
        detector.fit(atlas_graphs, atlas_labels)

    cases = [
        {
            "case_id": "holdout_d82_6w",
            "world_key": "holdout_d82_j3_s342",
            "world_id": "group_dihedral_n82_m3_s342_v1",
            "world_family": "group",
            "case_kind": "holdout_closure",
            "detector_stage": "6w",
            "quadrant": "known_in_atlas",
            "closest_cluster": "group",
            "is_ood_atlas": False,
            "is_structured": True,
            "atlas_ood_ratio": 0.42,
            "local_block_ood_ratio": 0.40,
            "geodesic_block_ood_ratio": 0.42,
            "struct_z_score": 14.5,
            "existing_cluster_max_drift": 0.0,
        },
        {
            "case_id": "broken_noise_er_0",
            "world_key": "d80_j3_s42",
            "world_id": "group_dihedral_n80_m3_s42_v1",
            "world_family": "group",
            "case_kind": "broken_noise_er",
            "detector_stage": "6w",
            "quadrant": "broken_noise",
            "closest_cluster": "group",
            "is_ood_atlas": True,
            "is_structured": False,
            "atlas_ood_ratio": 4.2,
            "local_block_ood_ratio": 4.2,
            "geodesic_block_ood_ratio": 3.1,
            "struct_z_score": 0.3,
            "existing_cluster_max_drift": 0.0,
        },
    ]
    challenges = build_open_challenges_payload()
    t4_dir = tmp_path / "track4_ood"
    export_track4_ood(
        t4_dir,
        detector=detector,
        fault_closure_cases=cases,
        open_challenges=challenges,
    )
    loaded = load_and_validate_track4_ood(t4_dir)
    assert set(loaded["detector"].per_cluster_thresholds.keys()) == {
        "pendulum",
        "lorenz",
        "modular",
        "maze",
        "dyck",
        "group",
    }
    assert loaded["fault_closure_cases"] == cases
    assert "s5_transformer_collapse" in loaded["open_challenges"]
    assert "shallow_layer_trap" in loaded["open_challenges"]


# ---------------------------------------------------------------------------
# 3. Size Budget (< 500 MB), NaN/Inf Rejection, Non-Leaking Boundary & Checksums
# ---------------------------------------------------------------------------


def test_package_size_budget_and_checksums(tmp_path: Path) -> None:
    assert MAX_ATLAS_PACKAGE_BYTES == 500_000_000
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "data.bin").write_bytes(b"abc" * 100)

    total = validate_package_size_budget(pkg, max_bytes=MAX_ATLAS_PACKAGE_BYTES)
    assert total == 300

    # Overflow rejection
    with pytest.raises(ValueError, match="exceeds or equals"):
        validate_package_size_budget(pkg, max_bytes=300)
    with pytest.raises(ValueError, match="exceeds or equals"):
        validate_package_size_budget(pkg, max_bytes=200)

    # Checksums verify & detect tampering
    write_checksums_sha256(pkg)
    assert verify_checksums_sha256(pkg) == 1
    (pkg / "data.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checksums_sha256(pkg)


def test_nan_inf_rejection_in_json_and_parquet(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Failed strict JSON"):
        strict_json_dumps({"x": float("nan")})
    with pytest.raises(ValueError, match="Failed strict JSON"):
        strict_json_dumps({"x": float("inf")})
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        strict_json_loads('{"x": NaN}')

    # Parquet NaN float rejection in ghost_graphs.parquet
    g = _make_sample_graph("w_nan", seed=3)
    row = ghost_graph_to_row(g, graph_id="g_nan", world_family="group", graph_kind="consensus")
    row["calibrated_alignment_score"] = float("nan")
    with pytest.raises(ValueError, match=r"finite|NaN or Inf"):
        export_ghost_graphs_parquet([row], tmp_path / "nan_graphs.parquet")

    # Parquet null/schema rejection on worlds.parquet
    bad_table = pa.table(
        {
            "world_id": pa.array(["w"], type=pa.string()),
            "world_family": pa.array(["group"], type=pa.string()),
            "split": pa.array(["train"], type=pa.string()),
            "anchor_id": pa.array([0], type=pa.int64()),
            "step": pa.array([0], type=pa.int64()),
            "state_t": pa.array([0], type=pa.int64()),
            "action": pa.array([0], type=pa.int64()),
            "state_next": pa.array([0], type=pa.int64()),
            "task_input_json": pa.array(["{}"], type=pa.string()),
            "task_target_json": pa.array(["{}"], type=pa.string()),
            "description_1line": pa.array([None], type=pa.string()),
        }
    )
    bad_pq = tmp_path / "bad_worlds.parquet"
    pq.write_table(bad_table, str(bad_pq))
    with pytest.raises(ValueError, match="null"):
        load_worlds_parquet(bad_pq)


def test_non_leaking_metadata_boundary_isolation() -> None:
    graph = _make_sample_graph("w_iso", seed=5)
    for leak_field in sorted(TEXT_METADATA_LEAK_FIELDS):
        with pytest.raises(ValueError, match="Non-leaking metadata boundary"):
            assert_no_text_metadata_leak({leak_field: "leaky description"})
        with pytest.raises(ValueError, match="Non-leaking metadata boundary"):
            compute_topology_condition_strict(graph, metadata={leak_field: "group_dihedral"})

    detector = TwoAxisOODDetector(TwoAxisOODConfig(n_null_rewires=3))
    atlas_graphs = []
    atlas_labels = []
    for idx, fam in enumerate(("pendulum", "lorenz", "modular", "maze", "dyck", "group")):
        for i in range(3):
            atlas_graphs.append(_make_sample_graph(f"{fam}_{i}", seed=i + 10 * idx))
            atlas_labels.append(fam)
    detector.fit(atlas_graphs, atlas_labels)

    with pytest.raises(ValueError, match="Non-leaking metadata boundary"):
        score_two_axis_ood_strict(
            detector,
            graph,
            metadata={"description_1line": "Dihedral group D_30"},
        )

    cleaned = strip_text_metadata_fields(
        {
            "description_1line": "secret text",
            "world_family": "group",
            "seed": 42,
        }
    )
    assert cleaned == {"seed": 42}
    vec = compute_topology_condition_strict(graph, metadata=cleaned)
    assert vec.shape == (90,)
    assert np.all(np.isfinite(vec))
    res = score_two_axis_ood_strict(detector, graph, metadata=cleaned, seed=0)
    assert np.isfinite(res.atlas_ood_ratio)

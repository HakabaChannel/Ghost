"""Strict verification tests for M7A mini-genesis (R7A-1, R7A-2, R7A-3, R7A-4)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP_DIR = _REPO_ROOT / "experiments"
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from ghost.bodies import NumericMLPBody, VisionCNNBody, load_body_registry_entry
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.types import BodyRegistryEntry, EmbeddingBundle, GhostGraph, ObservationView
from ghost.genesis import (
    GenesisConfig,
    check_representation_health,
    evaluate_frozen_linear_probe,
    make_shuffled_null_ghost,
    sculpt_body_from_ghost,
)
from ghost.worlds.pendulum import PendulumWorld


def _make_synthetic_ghost(world: PendulumWorld, n: int = 80, seed: int = 9001) -> tuple[ObservationView, GhostGraph]:
    """Helper producing a valid aligned (ObservationView, GhostGraph) from PendulumWorld GT chart."""
    anchors = world.sample_uniform_anchors(n=n, seed=seed)
    view = world.render_views(anchors)["numeric"]
    gt_chart = world.ground_truth_chart(anchors, k=8)
    # Build two slightly distinct valid charts so extract_consensus_ghost produces a clean GhostGraph.
    gt_chart_b = world.ground_truth_chart(anchors, k=8)
    # Rename source_id on second chart to satisfy unique source_ids contract.
    from ghost.core.types import LocalChart

    chart_b = LocalChart(
        source_id="gt_copy",
        layer_name=gt_chart_b.layer_name,
        anchor_ids=gt_chart_b.anchor_ids,
        k=gt_chart_b.k,
        neighbors=gt_chart_b.neighbors,
        weights=gt_chart_b.weights,
    )
    cons = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[gt_chart, chart_b],
        min_agreement=0.67,
        mutual=False,
        n_permutations=10,
        seed=seed + 1,
    )
    assert cons.ghost is not None
    return view, cons.ghost


def test_sculpt_signature_is_strictly_labelless() -> None:
    """R7A-4(1): Static inspection confirming no targets/labels/y arguments exist."""
    sig = inspect.signature(sculpt_body_from_ghost)
    param_names = set(sig.parameters.keys())
    forbidden = {"targets", "target", "labels", "label", "y", "y_true", "ground_truth"}
    assert param_names.isdisjoint(forbidden), f"Forbidden label args found: {param_names & forbidden}"
    assert param_names == {"body", "train_view", "ghost_graph", "target_layer", "config"}


def test_arbitrary_intermediate_layer_updates_upstream_only_and_rejects_invalid_layer() -> None:
    """R7A-4(2): Sculpting at layer_2 updates layer_1/layer_2 only; latent/head stay bit-identical."""
    world = PendulumWorld()
    view, ghost = _make_synthetic_ghost(world, n=64, seed=9101)
    body = NumericMLPBody(body_id="test_mlp_l2", init_seed=42)

    before = {name: p.detach().clone() for name, p in body.model.named_parameters()}
    cfg = GenesisConfig(epochs=25, lr=3e-3, seed=123)

    # Invalid layer name must raise ValueError immediately.
    with pytest.raises(ValueError, match="Unknown target_layer"):
        sculpt_body_from_ghost(body, view, ghost, "nonexistent_layer", cfg)

    result = sculpt_body_from_ghost(body, view, ghost, "layer_2", cfg)
    after = {name: p.detach().clone() for name, p in body.model.named_parameters()}

    assert result.target_layer == "layer_2"
    # Upstream parameters (layer_1, layer_2) MUST have changed.
    for up_name in ("layer_1.weight", "layer_1.bias", "layer_2.weight", "layer_2.bias"):
        assert up_name in result.updated_param_names
        assert not torch.equal(before[up_name], after[up_name]), f"{up_name} did not update"

    # Downstream parameters (latent, head) MUST remain bit-for-bit unchanged.
    for down_name in ("latent.weight", "latent.bias", "head.weight", "head.bias"):
        assert down_name in result.frozen_param_names
        assert torch.equal(before[down_name], after[down_name]), f"{down_name} unexpectedly changed"


def test_invariant_violations_anchor_mismatch_and_nan_rejected() -> None:
    """R7A-4(3): Anchor ID mismatch and NaN injection must raise ValueError immediately."""
    world = PendulumWorld()
    view, ghost = _make_synthetic_ghost(world, n=48, seed=9201)
    body = NumericMLPBody(body_id="test_mlp_inv", init_seed=7)
    cfg = GenesisConfig(epochs=10, seed=0)

    # 1. Anchor ID mismatch -> ValueError
    shifted_view = ObservationView(
        view_name=view.view_name,
        modality=view.modality,
        anchor_ids=view.anchor_ids + 1000,
        data=view.data,
    )
    with pytest.raises(ValueError, match="Anchor ID mismatch"):
        sculpt_body_from_ghost(body, shifted_view, ghost, "layer_2", cfg)

    # 2. NaN in observation data -> ValueError (at ObservationView or probe/loss boundary)
    bad_data = np.array(view.data, copy=True)
    bad_data[0, 0] = np.nan
    with pytest.raises(ValueError):
        ObservationView(
            view_name=view.view_name,
            modality=view.modality,
            anchor_ids=view.anchor_ids,
            data=bad_data,
        )

    # 3. NaN in frozen linear probe -> ValueError
    emb = body.extract_embeddings(view, ["layer_2"])["layer_2"]
    bad_targets = np.zeros((emb.n_anchors, 3), dtype=np.float64)
    bad_targets[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_frozen_linear_probe(emb, bad_targets, emb, bad_targets)


def test_deterministic_reproducibility_same_seed() -> None:
    """R7A-4(4): Two runs with identical init_seed and config.seed match exactly."""
    world = PendulumWorld()
    view, ghost = _make_synthetic_ghost(world, n=64, seed=9301)
    cfg = GenesisConfig(epochs=30, lr=3e-3, seed=777)

    body_1 = NumericMLPBody(body_id="det_1", init_seed=55)
    body_2 = NumericMLPBody(body_id="det_2", init_seed=55)

    res_1 = sculpt_body_from_ghost(body_1, view, ghost, "layer_2", cfg)
    res_2 = sculpt_body_from_ghost(body_2, view, ghost, "layer_2", cfg)

    assert res_1.final_loss == pytest.approx(res_2.final_loss, abs=1e-12)
    for (n1, p1), (n2, p2) in zip(
        body_1.model.named_parameters(), body_2.model.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Parameter mismatch on {n1}"

    emb_1 = body_1.extract_embeddings(view, ["layer_2"])["layer_2"].embeddings
    emb_2 = body_2.extract_embeddings(view, ["layer_2"])["layer_2"].embeddings
    assert np.array_equal(emb_1, emb_2)


def test_representation_non_collapse_after_sculpting() -> None:
    """R7A-4(5): Sculpted representation must not collapse (is_collapsed=False, effective_rank > 2.0)."""
    world = PendulumWorld()
    view, ghost = _make_synthetic_ghost(world, n=80, seed=9401)
    body = NumericMLPBody(body_id="health_mlp", init_seed=19)
    cfg = GenesisConfig(epochs=60, lr=3e-3, seed=19)

    sculpt_body_from_ghost(body, view, ghost, "layer_2", cfg)
    emb = body.extract_embeddings(view, ["layer_2"])["layer_2"]
    health = check_representation_health(emb)

    assert health.is_collapsed is False
    assert health.effective_rank > 2.0
    assert health.median_dim_std > 1e-2

    # Sanity check: constant embedding must be flagged as collapsed.
    collapsed_bundle = EmbeddingBundle(
        body_id="collapsed",
        layer_name="layer_2",
        anchor_ids=view.anchor_ids,
        embeddings=np.ones((view.n_anchors, 16), dtype=np.float64),
    )
    collapsed_health = check_representation_health(collapsed_bundle)
    assert collapsed_health.is_collapsed is True
    assert collapsed_health.effective_rank == 0.0


def test_make_shuffled_null_ghost_preserves_structure_and_breaks_correspondence() -> None:
    """R7A-4(6): Shuffled null ghost preserves edge count, degree distribution, and weight multiset."""
    world = PendulumWorld()
    _, ghost = _make_synthetic_ghost(world, n=64, seed=9501)
    null_ghost = make_shuffled_null_ghost(ghost, seed=42)

    assert null_ghost.n_anchors == ghost.n_anchors
    assert null_ghost.n_edges == ghost.n_edges
    assert np.array_equal(np.sort(null_ghost.edge_weights), np.sort(ghost.edge_weights))

    # Degree distributions (sorted out-degree & in-degree) must be identical.
    orig_out = np.bincount(ghost.adjacency_indices[:, 0], minlength=ghost.n_anchors)
    null_out = np.bincount(null_ghost.adjacency_indices[:, 0], minlength=ghost.n_anchors)
    orig_in = np.bincount(ghost.adjacency_indices[:, 1], minlength=ghost.n_anchors)
    null_in = np.bincount(null_ghost.adjacency_indices[:, 1], minlength=ghost.n_anchors)
    assert np.array_equal(np.sort(orig_out), np.sort(null_out))
    assert np.array_equal(np.sort(orig_in), np.sort(null_in))

    # Edge correspondence must actually differ from the original graph.
    assert not np.array_equal(null_ghost.adjacency_indices, ghost.adjacency_indices)


@pytest.mark.slow
def test_end_to_end_three_condition_control_and_registry_export(tmp_path: Path) -> None:
    """R7A-4(7): End-to-end --quick run verifying real_ghost beats untrained & shuffled_null on unseen eval."""
    import exp03_mini_genesis

    out_dir = tmp_path / "exp03_mini_genesis"
    summary = exp03_mini_genesis.run_experiment(
        output_dir=out_dir,
        artifacts_root=tmp_path,
        quick=True,
    )

    assert (out_dir / "summary.json").is_file()

    # Experiment A: vision + seq -> numeric_mlp
    exp_a = summary["experiment_a_vision_seq_to_numeric_mlp"]["conditions"]
    a_untrained = exp_a["untrained"]["primary_metrics"]
    a_null = exp_a["shuffled_null_ghost"]["primary_metrics"]
    a_real_l2 = exp_a["real_ghost_layer_2"]["primary_metrics"]
    a_real_lat = exp_a["real_ghost_latent"]["primary_metrics"]

    assert a_real_l2["is_collapsed"] is False
    assert a_real_l2["effective_rank"] > 2.0
    assert a_real_lat["is_collapsed"] is False
    assert a_real_lat["effective_rank"] > 2.0

    # Experiment A: numeric_mlp starts from raw [sin, cos, omega] (initial-geometry effect),
    # so the decisive test is reproducing the unseen vision+seq reference Ghost while keeping R^2 high.
    assert a_real_l2["ref_ghost_calibrated_alignment"] > a_null["ref_ghost_calibrated_alignment"] + 0.05
    assert a_real_l2["ref_ghost_calibrated_alignment"] > a_untrained["ref_ghost_calibrated_alignment"] + 0.15
    assert a_real_l2["linear_probe_r2"] > 0.95

    # Experiment B: numeric + seq -> vision_cnn (zero initial phase-space geometry in raw pixels)
    exp_b = summary["experiment_b_numeric_seq_to_vision_cnn"]["conditions"]
    b_untrained = exp_b["untrained"]["primary_metrics"]
    b_null = exp_b["shuffled_null_ghost"]["primary_metrics"]
    b_real = exp_b["real_ghost"]["primary_metrics"]

    assert b_real["is_collapsed"] is False
    assert b_real["effective_rank"] > 2.0
    assert b_real["gt_calibrated_alignment"] > b_null["gt_calibrated_alignment"] + 0.05
    assert b_real["gt_calibrated_alignment"] > b_untrained["gt_calibrated_alignment"] + 0.05
    assert b_real["ref_ghost_calibrated_alignment"] > b_null["ref_ghost_calibrated_alignment"] + 0.15
    assert b_real["ref_ghost_calibrated_alignment"] > b_untrained["ref_ghost_calibrated_alignment"] + 0.10
    assert b_real["linear_probe_r2"] > b_null["linear_probe_r2"] + 0.30
    assert b_real["linear_probe_r2"] > b_untrained["linear_probe_r2"] + 0.30

    # Verify BodyRegistryEntry JSON round-trip and .pt files exist.
    exports = summary["registry_exports"]
    assert len(exports) == 2
    for item in exports:
        assert item["roundtrip_ok"] is True
        pt_path = Path(item["weights_path"])
        json_path = Path(item["json_path"])
        assert pt_path.is_file() and pt_path.stat().st_size > 0
        assert json_path.is_file()
        entry = load_body_registry_entry(json_path)
        assert BodyRegistryEntry.from_json(entry.to_json()) == entry

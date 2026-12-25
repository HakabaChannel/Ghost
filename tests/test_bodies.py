"""Heterogeneous Body architecture, non-leakage holdout, and persistence tests (M3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from torch import nn

from ghost.bodies import (
    BaseBody,
    HistorySeqBody,
    NumericMLPBody,
    VisionCNNBody,
    compute_mse,
    compute_r2,
    load_body_registry_entry,
    save_body_registry_entry,
)
from ghost.core.types import BodyRegistryEntry, EmbeddingBundle, ObservationView
from ghost.worlds import PendulumWorld


# ---------------------------------------------------------------------------
# Shared lightweight world fixture (CPU-friendly, non-leaking train/eval split)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pendulum_dataset() -> dict[str, object]:
    world = PendulumWorld(image_size=32, sequence_length=8)
    train_anchors = world.sample_anchors(n=600, seed=101)
    eval_anchors = world.sample_anchors(n=180, seed=202)

    train_views = world.render_views(train_anchors)
    eval_views = world.render_views(eval_anchors)

    train_targets = world.render_targets(train_anchors, horizon_steps=1)["next_state"]
    eval_targets = world.render_targets(eval_anchors, horizon_steps=1)["next_state"]

    return {
        "world": world,
        "train_anchors": train_anchors,
        "eval_anchors": eval_anchors,
        "train_views": train_views,
        "eval_views": eval_views,
        "train_targets": train_targets,
        "eval_targets": eval_targets,
    }


# ---------------------------------------------------------------------------
# 1. Structural inspection tests (R3-3, R3-4, R3-5, R3-7 #1)
# ---------------------------------------------------------------------------


def test_body_architecture_inspection_and_base_inheritance() -> None:
    """Verify genuine Conv2d in VisionCNNBody, Conv1d in HistorySeqBody, and BaseBody contract."""
    numeric_body = NumericMLPBody()
    vision_body = VisionCNNBody()
    seq_body = HistorySeqBody()

    for body in (numeric_body, vision_body, seq_body):
        assert isinstance(body, BaseBody)
        spec = body.spec()
        assert spec.body_id == body.body_id
        assert len(body.available_layers) >= 3
        assert set(spec.layer_dims.keys()) == set(body.available_layers)
        assert body.parameter_count > 0

    # NumericMLPBody must have Linear layers.
    numeric_linears = [m for m in numeric_body.model.modules() if isinstance(m, nn.Linear)]
    assert len(numeric_linears) >= 3

    # VisionCNNBody must contain genuine nn.Conv2d layers (no flat-MLP shortcut).
    vision_convs = [m for m in vision_body.model.modules() if isinstance(m, nn.Conv2d)]
    assert len(vision_convs) >= 2

    # HistorySeqBody must contain genuine temporal Conv1d (or TransformerEncoderLayer).
    seq_temporal = [
        m
        for m in seq_body.model.modules()
        if isinstance(m, (nn.Conv1d, nn.TransformerEncoderLayer))
    ]
    assert len(seq_temporal) >= 2


# ---------------------------------------------------------------------------
# 2. Modality and shape mismatch guard tests (R3-3, R3-4, R3-5, R3-7 #2)
# ---------------------------------------------------------------------------


def test_modality_and_shape_mismatch_guards(pendulum_dataset: dict[str, object]) -> None:
    """Verify wrong modality or invalid tensor shape raises ValueError."""
    eval_views: dict[str, ObservationView] = pendulum_dataset["eval_views"]  # type: ignore[assignment]
    n_eval = eval_views["numeric"].n_anchors
    ids = eval_views["numeric"].anchor_ids
    dummy_targets = np.zeros((n_eval, 3), dtype=np.float64)

    numeric_body = NumericMLPBody()
    vision_body = VisionCNNBody()
    seq_body = HistorySeqBody()

    # Cross-modality rejections
    for wrong_view in (eval_views["image"], eval_views["sequence"]):
        with pytest.raises(ValueError):
            numeric_body.predict(wrong_view)
        with pytest.raises(ValueError):
            numeric_body.extract_embeddings(wrong_view, numeric_body.available_layers)
        with pytest.raises(ValueError):
            numeric_body.fit(wrong_view, dummy_targets, seed=0)

    for wrong_view in (eval_views["numeric"], eval_views["sequence"]):
        with pytest.raises(ValueError):
            vision_body.predict(wrong_view)
        with pytest.raises(ValueError):
            vision_body.extract_embeddings(wrong_view, vision_body.available_layers)

    for wrong_view in (eval_views["numeric"], eval_views["image"]):
        with pytest.raises(ValueError):
            seq_body.predict(wrong_view)
        with pytest.raises(ValueError):
            seq_body.extract_embeddings(wrong_view, seq_body.available_layers)

    # Same-modality bad shapes
    bad_numeric = ObservationView(
        view_name="bad_num", modality="numeric", anchor_ids=ids, data=np.zeros((n_eval, 4))
    )
    with pytest.raises(ValueError):
        numeric_body.predict(bad_numeric)

    bad_image = ObservationView(
        view_name="bad_img",
        modality="image",
        anchor_ids=ids,
        data=np.zeros((n_eval, 1, 32, 32), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        vision_body.predict(bad_image)

    bad_seq_feat = ObservationView(
        view_name="bad_seq",
        modality="sequence",
        anchor_ids=ids,
        data=np.zeros((n_eval, 8, 3), dtype=np.float64),
    )
    with pytest.raises(ValueError):
        seq_body.predict(bad_seq_feat)

    bad_seq_short = ObservationView(
        view_name="bad_seq_short",
        modality="sequence",
        anchor_ids=ids,
        data=np.zeros((n_eval, 1, 2), dtype=np.float64),
    )
    with pytest.raises(ValueError):
        seq_body.predict(bad_seq_short)

    # Unknown or empty layer selection
    with pytest.raises(ValueError):
        numeric_body.extract_embeddings(eval_views["numeric"], ["nonexistent_layer"])
    with pytest.raises(ValueError):
        numeric_body.extract_embeddings(eval_views["numeric"], [])


# ---------------------------------------------------------------------------
# 3. Untrained embedding extraction & weight export tests (R3-7 #3)
# ---------------------------------------------------------------------------


def test_untrained_embedding_extraction_and_weight_export(
    pendulum_dataset: dict[str, object],
    tmp_path: Path,
) -> None:
    """Verify extract_embeddings and export_weights work before fit() for all 3 Bodies."""
    eval_views: dict[str, ObservationView] = pendulum_dataset["eval_views"]  # type: ignore[assignment]
    bodies = [
        (NumericMLPBody(init_seed=11), eval_views["numeric"]),
        (VisionCNNBody(init_seed=12), eval_views["image"]),
        (HistorySeqBody(init_seed=13), eval_views["sequence"]),
    ]

    for body, view in bodies:
        spec = body.spec()
        bundles = body.extract_embeddings(view, body.available_layers)
        assert set(bundles.keys()) == set(body.available_layers)
        for layer_name, bundle in bundles.items():
            assert isinstance(bundle, EmbeddingBundle)
            assert bundle.body_id == body.body_id
            assert bundle.layer_name == layer_name
            assert bundle.embeddings.ndim == 2
            assert bundle.embeddings.shape == (view.n_anchors, spec.layer_dims[layer_name])
            assert bool(np.all(np.isfinite(bundle.embeddings)))
            assert np.array_equal(bundle.anchor_ids, view.anchor_ids)

        ckpt = body.export_weights(tmp_path / f"{body.body_id}_untrained.pt")
        assert ckpt.is_file()


# ---------------------------------------------------------------------------
# 4. Holdout prediction accuracy & non-leakage test (R3-7 #4)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_holdout_training_accuracy_and_non_leakage(
    pendulum_dataset: dict[str, object],
) -> None:
    """Train all 3 Bodies strictly on seed=101 and evaluate on independent seed=202 holdout."""
    train_views: dict[str, ObservationView] = pendulum_dataset["train_views"]  # type: ignore[assignment]
    eval_views: dict[str, ObservationView] = pendulum_dataset["eval_views"]  # type: ignore[assignment]
    train_targets: np.ndarray = pendulum_dataset["train_targets"]  # type: ignore[assignment]
    eval_targets: np.ndarray = pendulum_dataset["eval_targets"]  # type: ignore[assignment]

    # Constant mean predictor fitted strictly on train_targets.
    mean_pred = np.broadcast_to(np.mean(train_targets, axis=0, keepdims=True), eval_targets.shape)
    baseline_mse = compute_mse(eval_targets, mean_pred)

    cases: list[tuple[BaseBody, str, float, dict[str, int | float]]] = [
        (NumericMLPBody(init_seed=0), "numeric", 0.90, {"epochs": 80, "batch_size": 64, "lr": 3e-3}),
        (VisionCNNBody(init_seed=0), "image", 0.70, {"epochs": 60, "batch_size": 64, "lr": 2e-3}),
        (HistorySeqBody(init_seed=0), "sequence", 0.70, {"epochs": 80, "batch_size": 64, "lr": 3e-3}),
    ]

    for body, modality, min_r2, fit_kwargs in cases:
        tr_view = train_views[modality]
        ev_view = eval_views[modality]

        pre_pred = body.predict(ev_view)  # type: ignore[attr-defined]
        pre_mse = compute_mse(eval_targets, pre_pred)

        body.fit(tr_view, train_targets, seed=42, **fit_kwargs)

        post_pred = body.predict(ev_view)  # type: ignore[attr-defined]
        post_mse = compute_mse(eval_targets, post_pred)
        post_r2 = compute_r2(eval_targets, post_pred)

        assert post_mse < pre_mse * 0.25, (
            f"{body.body_id}: post_mse ({post_mse:.5f}) did not sufficiently improve over "
            f"pre_mse ({pre_mse:.5f})"
        )
        assert post_mse < baseline_mse * 0.30, (
            f"{body.body_id}: post_mse ({post_mse:.5f}) did not sufficiently beat "
            f"constant-mean baseline ({baseline_mse:.5f})"
        )
        assert post_r2 > min_r2, (
            f"{body.body_id}: holdout R^2 = {post_r2:.4f} did not exceed required {min_r2:.2f}"
        )

        # Confirm post-training embeddings are finite and match spec dimensions.
        bundles = body.extract_embeddings(ev_view, body.available_layers)  # type: ignore[attr-defined]
        spec = body.spec()
        for layer_name, bundle in bundles.items():
            assert bundle.embeddings.shape == (ev_view.n_anchors, spec.layer_dims[layer_name])
            assert bool(np.all(np.isfinite(bundle.embeddings)))


# ---------------------------------------------------------------------------
# 5. Weight export/load + BodyRegistryEntry JSON round-trip (R3-2, R3-7 #5)
# ---------------------------------------------------------------------------


def test_weights_export_load_and_registry_entry_round_trip(
    pendulum_dataset: dict[str, object],
    tmp_path: Path,
) -> None:
    """Verify exact weight restoration (atol=1e-6) and BodyRegistryEntry JSON round-trip."""
    world: PendulumWorld = pendulum_dataset["world"]  # type: ignore[assignment]
    train_views: dict[str, ObservationView] = pendulum_dataset["train_views"]  # type: ignore[assignment]
    eval_views: dict[str, ObservationView] = pendulum_dataset["eval_views"]  # type: ignore[assignment]
    train_targets: np.ndarray = pendulum_dataset["train_targets"]  # type: ignore[assignment]
    eval_targets: np.ndarray = pendulum_dataset["eval_targets"]  # type: ignore[assignment]

    body_pairs = [
        (NumericMLPBody(init_seed=1), NumericMLPBody(init_seed=999), "numeric"),
        (VisionCNNBody(init_seed=2), VisionCNNBody(init_seed=999), "image"),
        (HistorySeqBody(init_seed=3), HistorySeqBody(init_seed=999), "sequence"),
    ]

    saved_paths: dict[str, Path] = {}
    for src_body, dst_body, modality in body_pairs:
        tr_view = train_views[modality]
        ev_view = eval_views[modality]
        src_body.fit(tr_view, train_targets, seed=7, epochs=5, batch_size=64)

        ckpt_path = src_body.export_weights(tmp_path / "weights" / f"{src_body.body_id}.pt")
        saved_paths[modality] = ckpt_path
        dst_body.load_weights(ckpt_path)

        src_pred = src_body.predict(ev_view)
        dst_pred = dst_body.predict(ev_view)
        np.testing.assert_allclose(dst_pred, src_pred, atol=1e-6, rtol=0.0)

        src_emb = src_body.extract_embeddings(ev_view, src_body.available_layers)
        dst_emb = dst_body.extract_embeddings(ev_view, dst_body.available_layers)
        for layer_name in src_body.available_layers:
            np.testing.assert_allclose(
                dst_emb[layer_name].embeddings,
                src_emb[layer_name].embeddings,
                atol=1e-6,
                rtol=0.0,
            )

        entry = BodyRegistryEntry(
            entry_id=f"entry_{src_body.body_id}",
            body_spec=src_body.spec(),
            atlas_id="atlas_pendulum_m3",
            world_id=world.world_id,
            weights_path=str(ckpt_path),
            metrics={
                "holdout_mse": compute_mse(eval_targets, src_pred),
                "holdout_r2": compute_r2(eval_targets, src_pred),
            },
            created_at="2026-12-20T00:00:00Z",
            metadata={"seed": 7, "modality": modality},
        )
        json_path = save_body_registry_entry(
            entry, tmp_path / "registry" / f"{src_body.body_id}.json"
        )
        restored = load_body_registry_entry(json_path)
        assert restored == entry
        assert restored.body_spec == entry.body_spec

    # Cross-architecture weight load must be rejected.
    with pytest.raises(ValueError, match="architecture mismatch"):
        NumericMLPBody().load_weights(saved_paths["image"])


# ---------------------------------------------------------------------------
# 6. Training determinism test (R3-2, R3-7)
# ---------------------------------------------------------------------------


def test_training_determinism_with_same_seed(pendulum_dataset: dict[str, object]) -> None:
    """Identical init_seed and fit seed must produce identical predictions and embeddings."""
    train_views: dict[str, ObservationView] = pendulum_dataset["train_views"]  # type: ignore[assignment]
    eval_views: dict[str, ObservationView] = pendulum_dataset["eval_views"]  # type: ignore[assignment]
    train_targets: np.ndarray = pendulum_dataset["train_targets"]  # type: ignore[assignment]

    a = NumericMLPBody(init_seed=5)
    b = NumericMLPBody(init_seed=5)
    a.fit(train_views["numeric"], train_targets, seed=123, epochs=5, batch_size=64)
    b.fit(train_views["numeric"], train_targets, seed=123, epochs=5, batch_size=64)

    np.testing.assert_allclose(
        a.predict(eval_views["numeric"]),
        b.predict(eval_views["numeric"]),
        atol=1e-6,
        rtol=0.0,
    )
    emb_a = a.extract_embeddings(eval_views["numeric"], a.available_layers)
    emb_b = b.extract_embeddings(eval_views["numeric"], b.available_layers)
    for layer in a.available_layers:
        np.testing.assert_allclose(
            emb_a[layer].embeddings,
            emb_b[layer].embeddings,
            atol=1e-6,
            rtol=0.0,
        )

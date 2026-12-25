"""Contract, fail-fast validation, non-leakage, and smoke tests for Phase 4 modular Bodies (M8A-2)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from ghost.bodies import (
    BaseBody,
    ModBinaryMLPBody,
    ModOneHotMLPBody,
    ModTransformerBody,
)
from ghost.bodies.modular import (
    compute_weight_l2_norm,
    evaluate_classifier,
    validate_class_targets,
)
from ghost.core.types import BodySpec, EmbeddingBundle, ObservationView
from ghost.worlds.modular import ModularArithWorld


@pytest.fixture(scope="module")
def modular_p23_dataset() -> dict[str, Any]:
    world = ModularArithWorld(p=23, operation="add")
    train_anchors, val_anchors = world.sample_split_anchors(train_fraction=0.5, seed=7)
    return {
        "world": world,
        "train_anchors": train_anchors,
        "val_anchors": val_anchors,
        "train_views": world.render_views(train_anchors),
        "val_views": world.render_views(val_anchors),
        "train_targets": world.targets_for_anchors(train_anchors),
        "val_targets": world.targets_for_anchors(val_anchors),
    }


def _make_three_bodies(p: int, world_id: str) -> list[tuple[BaseBody, str]]:
    return [
        (ModTransformerBody(p=p, world_id=world_id, init_seed=1), "tokens"),
        (ModOneHotMLPBody(p=p, world_id=world_id, init_seed=2), "onehot"),
        (ModBinaryMLPBody(p=p, world_id=world_id, init_seed=3), "binary"),
    ]


# ---------------------------------------------------------------------------
# 1. Contract, Spec JSON round-trip, Architecture, & Frozen EmbeddingBundle
# ---------------------------------------------------------------------------


def test_contract_spec_and_frozen_embeddings(modular_p23_dataset: dict[str, Any]) -> None:
    """Verify BaseBody contract, JSON-roundtrip BodySpec, and 2D float32 frozen embeddings."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    val_views: dict[str, ObservationView] = modular_p23_dataset["val_views"]

    bodies = _make_three_bodies(world.p, world.world_id)
    expected_arch = {
        "tokens": ("mod_transformer", ("token_embed", "block_1", "latent")),
        "onehot": ("mod_onehot_mlp", ("layer_1", "layer_2", "latent")),
        "binary": ("mod_binary_mlp", ("layer_1", "layer_2", "latent")),
    }

    for body, modality in bodies:
        assert isinstance(body, BaseBody)
        spec = body.spec()
        assert isinstance(spec, BodySpec)
        assert spec.body_id == body.body_id
        arch_name, expected_layers = expected_arch[modality]
        assert spec.architecture == arch_name
        assert spec.input_modality == modality
        assert body.available_layers == expected_layers  # type: ignore[attr-defined]
        assert set(spec.layer_dims.keys()) == set(expected_layers)
        assert body.parameter_count > 0  # type: ignore[attr-defined]

        # Verify required fields in hyperparams and strict JSON round-trip
        assert spec.hyperparams["world_id"] == world.world_id
        assert spec.hyperparams["modality"] == modality
        assert spec.hyperparams["parameter_count"] == body.parameter_count  # type: ignore[attr-defined]
        roundtripped = BodySpec.from_json(spec.to_json())
        assert roundtripped == spec

        # Verify genuine PyTorch layers
        if modality == "tokens":
            assert any(isinstance(m, nn.Embedding) for m in body.model.modules())  # type: ignore[attr-defined]
            assert any(isinstance(m, nn.TransformerEncoderLayer) for m in body.model.modules())  # type: ignore[attr-defined]
        else:
            linears = [m for m in body.model.modules() if isinstance(m, nn.Linear)]  # type: ignore[attr-defined]
            assert len(linears) >= 4

        # Verify extract_embeddings returns frozen 2D float32 finite aligned EmbeddingBundles
        view = val_views[modality]
        bundles = body.extract_embeddings(view, body.available_layers)  # type: ignore[attr-defined]
        assert set(bundles.keys()) == set(expected_layers)
        for layer_name, bundle in bundles.items():
            assert isinstance(bundle, EmbeddingBundle)
            assert bundle.body_id == body.body_id
            assert bundle.layer_name == layer_name
            assert bundle.embeddings.ndim == 2
            assert bundle.embeddings.dtype == np.float32
            assert bundle.embeddings.shape == (view.n_anchors, spec.layer_dims[layer_name])
            assert bool(np.all(np.isfinite(bundle.embeddings)))
            assert np.array_equal(bundle.anchor_ids, view.anchor_ids)
            assert bundle.embeddings.flags.writeable is False
            with pytest.raises(ValueError):
                bundle.embeddings[0, 0] = 0.0


def test_lazy_export_does_not_import_torch_on_base() -> None:
    """Verify PEP 562 lazy export preserves torch-free import of ghost.bodies.base."""
    code = (
        "import sys; "
        "import ghost.bodies.base; "
        "assert 'torch' not in sys.modules, 'torch was imported unexpectedly'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Fail-Fast Validation Guards
# ---------------------------------------------------------------------------


def test_fail_fast_validation_guards(modular_p23_dataset: dict[str, Any]) -> None:
    """Verify modality/shape/layer/target mismatches immediately raise ValueError."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    val_views: dict[str, ObservationView] = modular_p23_dataset["val_views"]
    val_targets: np.ndarray = modular_p23_dataset["val_targets"]
    ids = val_views["tokens"].anchor_ids
    n_val = val_views["tokens"].n_anchors

    transformer = ModTransformerBody(p=world.p)
    onehot = ModOneHotMLPBody(p=world.p)
    binary = ModBinaryMLPBody(p=world.p)

    # Cross-modality rejections
    for wrong_view in (val_views["onehot"], val_views["binary"]):
        with pytest.raises(ValueError):
            transformer.predict_logits(wrong_view)
        with pytest.raises(ValueError):
            transformer.extract_embeddings(wrong_view, transformer.available_layers)
        with pytest.raises(ValueError):
            transformer.evaluate_accuracy(wrong_view, val_targets)
        with pytest.raises(ValueError):
            transformer.fit(wrong_view, val_targets, seed=0, steps=2)

    for wrong_view in (val_views["tokens"], val_views["binary"]):
        with pytest.raises(ValueError):
            onehot.predict_logits(wrong_view)
        with pytest.raises(ValueError):
            onehot.extract_embeddings(wrong_view, onehot.available_layers)

    for wrong_view in (val_views["tokens"], val_views["onehot"]):
        with pytest.raises(ValueError):
            binary.predict_logits(wrong_view)
        with pytest.raises(ValueError):
            binary.extract_embeddings(wrong_view, binary.available_layers)

    # Shape & dtype & value-range rejections
    bad_tok_shape = ObservationView("bad", "tokens", ids, np.zeros((n_val, 3), dtype=np.int64))
    with pytest.raises(ValueError):
        transformer.predict_logits(bad_tok_shape)

    bad_tok_float = ObservationView("bad", "tokens", ids, np.zeros((n_val, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        transformer.predict_logits(bad_tok_float)

    bad_tok_oob = ObservationView(
        "bad", "tokens", ids, np.full((n_val, 2), world.p, dtype=np.int64)
    )
    with pytest.raises(ValueError):
        transformer.predict_logits(bad_tok_oob)

    bad_oh_shape = ObservationView("bad", "onehot", ids, np.zeros((n_val, 2 * world.p + 1), dtype=np.float32))
    with pytest.raises(ValueError):
        onehot.predict_logits(bad_oh_shape)

    bad_bin_shape = ObservationView("bad", "binary", ids, np.zeros((n_val, 2 * world.bit_width + 2), dtype=np.float32))
    with pytest.raises(ValueError):
        binary.predict_logits(bad_bin_shape)

    # Unknown and empty layer names
    for body, mod in ((transformer, "tokens"), (onehot, "onehot"), (binary, "binary")):
        with pytest.raises(ValueError):
            body.extract_embeddings(val_views[mod], ["unknown_layer"])
        with pytest.raises(ValueError):
            body.extract_embeddings(val_views[mod], [])

    # Target validation guards (negative, >= p, bool, float, 2D, wrong length)
    bad_neg = val_targets.copy()
    bad_neg[0] = -1
    with pytest.raises(ValueError):
        validate_class_targets(bad_neg, n_val, world.p)
    with pytest.raises(ValueError):
        onehot.evaluate_accuracy(val_views["onehot"], bad_neg)

    bad_high = val_targets.copy()
    bad_high[0] = world.p
    with pytest.raises(ValueError):
        validate_class_targets(bad_high, n_val, world.p)

    with pytest.raises(ValueError):
        validate_class_targets(np.ones(n_val, dtype=bool), n_val, world.p)
    with pytest.raises(ValueError):
        validate_class_targets(val_targets.astype(np.float32), n_val, world.p)
    with pytest.raises(ValueError):
        validate_class_targets(val_targets[:, None], n_val, world.p)
    with pytest.raises(ValueError):
        validate_class_targets(val_targets[:-1], n_val, world.p)

    # evaluate_classifier restores training mode faithfully
    onehot.model.train(True)
    x_t = torch.from_numpy(np.array(val_views["onehot"].data, dtype=np.float32, copy=True))
    y_t = torch.from_numpy(np.array(val_targets, dtype=np.int64, copy=True))
    acc, loss = evaluate_classifier(onehot.model, x_t, y_t)
    assert 0.0 <= acc <= 1.0 and np.isfinite(loss)
    assert onehot.model.training is True

    onehot.model.train(False)
    evaluate_classifier(onehot.model, x_t, y_t)
    assert onehot.model.training is False


# ---------------------------------------------------------------------------
# 3. Checkpoint Weight Export & Reload Round-Trip
# ---------------------------------------------------------------------------


def test_weight_export_load_roundtrip(
    modular_p23_dataset: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Verify export_weights -> load_weights reproduces logits & embeddings within atol=1e-6."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    train_views: dict[str, ObservationView] = modular_p23_dataset["train_views"]
    val_views: dict[str, ObservationView] = modular_p23_dataset["val_views"]
    train_targets: np.ndarray = modular_p23_dataset["train_targets"]

    factories = [
        (ModTransformerBody, "tokens"),
        (ModOneHotMLPBody, "onehot"),
        (ModBinaryMLPBody, "binary"),
    ]

    saved_paths: dict[str, Path] = {}
    for cls, mod in factories:
        body = cls(p=world.p, world_id=world.world_id)
        body.fit(train_views[mod], train_targets, seed=17, steps=15, lr=1e-3, weight_decay=0.5)

        logits_before = body.predict_logits(val_views[mod])
        embs_before = body.extract_embeddings(val_views[mod], body.available_layers)

        ckpt_path = body.export_weights(tmp_path / f"{mod}.pt")
        assert ckpt_path.is_file()
        saved_paths[mod] = ckpt_path

        reloaded = cls(p=world.p, world_id=world.world_id, init_seed=999)
        reloaded.load_weights(ckpt_path)

        logits_after = reloaded.predict_logits(val_views[mod])
        embs_after = reloaded.extract_embeddings(val_views[mod], reloaded.available_layers)

        np.testing.assert_allclose(logits_after, logits_before, atol=1e-6, rtol=0.0)
        for layer_name in body.available_layers:
            np.testing.assert_allclose(
                embs_after[layer_name].embeddings,
                embs_before[layer_name].embeddings,
                atol=1e-6,
                rtol=0.0,
            )

    # Cross-architecture & wrong-p load must fail fast
    with pytest.raises(ValueError):
        ModOneHotMLPBody(p=world.p).load_weights(saved_paths["tokens"])
    with pytest.raises(ValueError):
        ModOneHotMLPBody(p=11).load_weights(saved_paths["onehot"])


# ---------------------------------------------------------------------------
# 4. Determinism & Strict Eval Non-Leakage Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body_cls,modality",
    [
        (ModTransformerBody, "tokens"),
        (ModOneHotMLPBody, "onehot"),
        (ModBinaryMLPBody, "binary"),
    ],
)
def test_determinism_and_strict_eval_non_leakage(
    modular_p23_dataset: dict[str, Any],
    body_cls: type[BaseBody],
    modality: str,
) -> None:
    """Prove same-seed determinism and bit-level zero leakage from eval_view/callback."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    train_view: ObservationView = modular_p23_dataset["train_views"][modality]
    val_view: ObservationView = modular_p23_dataset["val_views"][modality]
    train_targets: np.ndarray = modular_p23_dataset["train_targets"]
    val_targets: np.ndarray = modular_p23_dataset["val_targets"]

    ckpt_steps = (0, 10, 20, 30)

    # Run A: train without eval_view / eval_targets
    body_a = body_cls(p=world.p, world_id=world.world_id, init_seed=10)  # type: ignore[call-arg]
    hist_a = body_a.fit_with_checkpoints(  # type: ignore[attr-defined]
        train_view,
        train_targets,
        seed=42,
        steps=30,
        lr=1e-3,
        weight_decay=1.0,
        checkpoint_steps=ckpt_steps,
        eval_view=None,
        eval_targets=None,
    )
    assert [r["step"] for r in hist_a] == list(ckpt_steps)
    for rec in hist_a:
        assert rec["val_loss"] is None
        assert rec["val_acc"] is None
        assert rec["weight_l2_norm"] > 0.0

    # Run B: train with eval_view + eval_targets + RNG-mutating callback
    cb_steps: list[int] = []

    def noisy_callback(step: int, metrics: dict[str, Any], model: nn.Module) -> None:
        cb_steps.append(step)
        assert set(metrics.keys()) == {
            "step",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "weight_l2_norm",
        }
        assert metrics["val_loss"] is not None
        assert metrics["val_acc"] is not None
        # Deliberately perturb global torch RNG & training flag inside callback
        _ = torch.rand(32)
        model.train(True)

    body_b = body_cls(p=world.p, world_id=world.world_id, init_seed=99)  # type: ignore[call-arg]
    hist_b = body_b.fit_with_checkpoints(  # type: ignore[attr-defined]
        train_view,
        train_targets,
        seed=42,
        steps=30,
        lr=1e-3,
        weight_decay=1.0,
        checkpoint_steps=ckpt_steps,
        eval_view=val_view,
        eval_targets=val_targets,
        checkpoint_callback=noisy_callback,
    )
    assert cb_steps == list(ckpt_steps)
    assert [r["step"] for r in hist_b] == list(ckpt_steps)

    # Final logits and every parameter tensor must match strictly within atol=1e-7
    logits_a = body_a.predict_logits(val_view)  # type: ignore[attr-defined]
    logits_b = body_b.predict_logits(val_view)  # type: ignore[attr-defined]
    np.testing.assert_allclose(logits_a, logits_b, atol=1e-7, rtol=0.0)

    state_a = body_a.model.state_dict()  # type: ignore[attr-defined]
    state_b = body_b.model.state_dict()  # type: ignore[attr-defined]
    assert set(state_a.keys()) == set(state_b.keys())
    for key in state_a:
        np.testing.assert_allclose(
            state_a[key].detach().cpu().numpy(),
            state_b[key].detach().cpu().numpy(),
            atol=1e-7,
            rtol=0.0,
        )

    # Same-seed repeat check via fit()
    body_c = body_cls(p=world.p, world_id=world.world_id, init_seed=5)  # type: ignore[call-arg]
    body_c.fit(train_view, train_targets, seed=42, steps=30, lr=1e-3, weight_decay=1.0)  # type: ignore[call-arg]
    logits_c = body_c.predict_logits(val_view)  # type: ignore[attr-defined]
    np.testing.assert_allclose(logits_a, logits_c, atol=1e-7, rtol=0.0)
    assert compute_weight_l2_norm(body_a.model) > 0.0  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 5. Lightweight Grokking Smoke Test (p=23)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_grokking_minimal_smoke(modular_p23_dataset: dict[str, Any]) -> None:
    """Verify lightweight p=23 Grokking reaches high train & val accuracy well above chance."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    train_view: ObservationView = modular_p23_dataset["train_views"]["binary"]
    val_view: ObservationView = modular_p23_dataset["val_views"]["binary"]
    train_targets: np.ndarray = modular_p23_dataset["train_targets"]
    val_targets: np.ndarray = modular_p23_dataset["val_targets"]

    body = ModBinaryMLPBody(p=world.p, world_id=world.world_id)
    pre_val_acc, _ = body.evaluate_accuracy(val_view, val_targets)

    history = body.fit_with_checkpoints(
        train_view,
        train_targets,
        seed=42,
        steps=2000,
        lr=3e-3,
        weight_decay=1.0,
        checkpoint_steps=(0, 500, 1000, 2000),
        eval_view=val_view,
        eval_targets=val_targets,
    )
    final_rec = history[-1]
    post_train_acc, _ = body.evaluate_accuracy(train_view, train_targets)
    post_val_acc, _ = body.evaluate_accuracy(val_view, val_targets)

    assert post_train_acc >= 0.99, f"Expected train_acc >= 0.99, got {post_train_acc:.4f}"
    assert post_val_acc >= 0.80, f"Expected val_acc >= 0.80, got {post_val_acc:.4f}"
    assert post_val_acc > pre_val_acc + 0.50
    assert abs(final_rec["val_acc"] - post_val_acc) < 1e-6


# ---------------------------------------------------------------------------
# 6. Continuation Fit & reset_weights Public Contract (Task A-3)
# ---------------------------------------------------------------------------


def test_base_body_continue_fit_default_raises_not_implemented(
    modular_p23_dataset: dict[str, Any],
) -> None:
    """Minimal BaseBody subclasses stay instantiable and raise NotImplementedError on continue_fit."""
    class _MinimalBody(BaseBody):
        @property
        def body_id(self) -> str:
            return "minimal_body"

        def spec(self) -> BodySpec:
            raise NotImplementedError

        def fit(self, train_view: ObservationView, targets: np.ndarray, seed: int) -> None:
            raise NotImplementedError

        def extract_embeddings(
            self, view: ObservationView, layers: Any
        ) -> dict[str, EmbeddingBundle]:
            raise NotImplementedError

        def export_weights(self, path: str | Path) -> Path:
            raise NotImplementedError

    body = _MinimalBody()
    with pytest.raises(NotImplementedError, match="continue_fit"):
        body.continue_fit(
            modular_p23_dataset["train_views"]["onehot"],
            modular_p23_dataset["train_targets"],
            seed=0,
        )


@pytest.mark.parametrize(
    "body_cls,modality",
    [
        (ModOneHotMLPBody, "onehot"),
        (ModBinaryMLPBody, "binary"),
        (ModTransformerBody, "tokens"),
    ],
)
def test_continue_fit_and_reset_weights_contract(
    modular_p23_dataset: dict[str, Any],
    body_cls: type[BaseBody],
    modality: str,
) -> None:
    """continue_fit / reset_weights=False preserve weights bit-for-bit at step=0; True resets; non-bool raises."""
    world: ModularArithWorld = modular_p23_dataset["world"]
    train_view: ObservationView = modular_p23_dataset["train_views"][modality]
    val_view: ObservationView = modular_p23_dataset["val_views"][modality]
    train_targets: np.ndarray = modular_p23_dataset["train_targets"]
    val_targets: np.ndarray = modular_p23_dataset["val_targets"]

    body = body_cls(p=world.p, world_id=world.world_id, init_seed=11)  # type: ignore[call-arg]
    body.fit(train_view, train_targets, seed=11, steps=10, lr=2e-3, weight_decay=0.5)  # type: ignore[call-arg]
    state_before = copy.deepcopy(body.model.state_dict())  # type: ignore[attr-defined]
    exp_tr_acc, exp_tr_loss = body.evaluate_accuracy(train_view, train_targets)  # type: ignore[attr-defined]
    exp_ev_acc, exp_ev_loss = body.evaluate_accuracy(val_view, val_targets)  # type: ignore[attr-defined]

    # 1. continue_fit preserves exact step=0 weights & metrics (using a distinct seed=77)
    step0_continue_sd: dict[str, torch.Tensor] = {}

    def _capture_continue(step: int, _metrics: dict[str, Any], model: nn.Module) -> None:
        if step == 0:
            step0_continue_sd.update({k: v.detach().clone() for k, v in model.state_dict().items()})

    hist_cont = body.continue_fit(  # type: ignore[attr-defined]
        train_view,
        train_targets,
        seed=77,
        steps=5,
        lr=1e-3,
        betas=(0.9, 0.98),
        weight_decay=1.0,
        checkpoint_steps=(0, 5),
        eval_view=val_view,
        eval_targets=val_targets,
        checkpoint_callback=_capture_continue,
    )
    assert set(step0_continue_sd.keys()) == set(state_before.keys())
    for key in state_before:
        assert torch.equal(step0_continue_sd[key], state_before[key])
    assert hist_cont[0]["train_acc"] == exp_tr_acc
    assert hist_cont[0]["train_loss"] == exp_tr_loss
    assert hist_cont[0]["val_acc"] == exp_ev_acc
    assert hist_cont[0]["val_loss"] == exp_ev_loss
    assert any(
        not torch.equal(body.model.state_dict()[k], state_before[k])  # type: ignore[attr-defined]
        for k in state_before
    )

    # 2. fit_with_checkpoints(..., reset_weights=False) matches continue_fit bit-for-bit
    body.model.load_state_dict(copy.deepcopy(state_before), strict=True)  # type: ignore[attr-defined]
    step0_noreset_sd: dict[str, torch.Tensor] = {}

    def _capture_noreset(step: int, _metrics: dict[str, Any], model: nn.Module) -> None:
        if step == 0:
            step0_noreset_sd.update({k: v.detach().clone() for k, v in model.state_dict().items()})

    hist_noreset = body.fit_with_checkpoints(  # type: ignore[attr-defined]
        train_view,
        train_targets,
        seed=77,
        steps=5,
        lr=1e-3,
        betas=(0.9, 0.98),
        weight_decay=1.0,
        checkpoint_steps=(0, 5),
        eval_view=val_view,
        eval_targets=val_targets,
        checkpoint_callback=_capture_noreset,
        reset_weights=False,
    )
    for key in state_before:
        assert torch.equal(step0_noreset_sd[key], state_before[key])
    assert hist_noreset == hist_cont

    # 3. Default reset_weights=True re-initializes weights from seed=77
    body.model.load_state_dict(copy.deepcopy(state_before), strict=True)  # type: ignore[attr-defined]
    step0_reset_sd: dict[str, torch.Tensor] = {}

    def _capture_reset(step: int, _metrics: dict[str, Any], model: nn.Module) -> None:
        if step == 0:
            step0_reset_sd.update({k: v.detach().clone() for k, v in model.state_dict().items()})

    body.fit_with_checkpoints(  # type: ignore[attr-defined]
        train_view,
        train_targets,
        seed=77,
        steps=5,
        lr=1e-3,
        betas=(0.9, 0.98),
        weight_decay=1.0,
        checkpoint_steps=(0, 5),
        eval_view=val_view,
        eval_targets=val_targets,
        checkpoint_callback=_capture_reset,
    )
    assert any(not torch.equal(step0_reset_sd[k], state_before[k]) for k in state_before)

    ref_fresh = body_cls(p=world.p, world_id=world.world_id, init_seed=77)  # type: ignore[call-arg]
    ref_sd = ref_fresh.model.state_dict()  # type: ignore[attr-defined]
    for key in ref_sd:
        assert torch.equal(step0_reset_sd[key], ref_sd[key])

    # 4. Non-bool reset_weights must fail fast with ValueError
    for bad_flag in (1, 0, "false", "true", None):
        with pytest.raises(ValueError, match="reset_weights"):
            body.fit_with_checkpoints(  # type: ignore[attr-defined]
                train_view,
                train_targets,
                seed=77,
                steps=2,
                reset_weights=bad_flag,
            )

"""Contract, isolation, fail-fast, and non-leakage tests for M8C-1 Instant Grokking core."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ghost.bodies import ModBinaryMLPBody, ModOneHotMLPBody, ModTransformerBody
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.types import AnchorSet, GhostGraph, LocalChart, ObservationView
from ghost.genesis import (
    ClassificationProbeResult,
    GenesisConfig,
    evaluate_frozen_classification_probe,
    ghost_contrastive_loss,
    sculpt_body_from_ghost,
)
from ghost.worlds.modular import ModularArithWorld

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_imported_modules(py_path: Path) -> set[str]:
    """Parse a Python file via AST and return all imported module paths and top-level packages."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                imported.add(node.module)
                imported.add(node.module.split(".")[0])
                for alias in node.names:
                    imported.add(f"{node.module}.{alias.name}")
    return imported


def _build_modular_sculpt_fixture(
    p: int = 11,
    n_points: int = 60,
    seed: int = 101,
) -> tuple[ModularArithWorld, dict[str, ObservationView], GhostGraph]:
    """Create a deterministic ModularArithWorld val subsample with aligned views and GhostGraph."""
    world = ModularArithWorld(p=p, operation="add")
    _, val_anchors = world.sample_split_anchors(train_fraction=0.5, seed=seed)
    sub_ids = val_anchors.anchor_ids[:n_points]
    sub_anchors = AnchorSet(world_id=world.world_id, anchor_ids=sub_ids)

    views = world.render_views(sub_anchors)
    gt_chart = world.ground_truth_chart(sub_anchors, k=6)
    chart_copy = LocalChart(
        source_id="gt_copy",
        layer_name=gt_chart.layer_name,
        anchor_ids=gt_chart.anchor_ids,
        k=gt_chart.k,
        neighbors=gt_chart.neighbors,
        weights=gt_chart.weights,
    )
    cons = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[gt_chart, chart_copy],
        min_agreement=0.67,
        mutual=False,
        n_permutations=10,
        seed=seed + 1,
    )
    assert cons.ghost is not None
    return world, views, cons.ghost


def _bypass_observation_view(
    view_name: str,
    modality: str,
    anchor_ids: np.ndarray,
    data: np.ndarray,
) -> ObservationView:
    """Construct an ObservationView bypassing __post_init__ to test sculptor fail-fast guards."""
    view = object.__new__(ObservationView)
    object.__setattr__(view, "view_name", view_name)
    object.__setattr__(view, "modality", modality)
    object.__setattr__(view, "anchor_ids", anchor_ids)
    object.__setattr__(view, "data", data)
    return view


def test_m8c1_module_isolation_ast() -> None:
    """R8C1-3(1): Enforce strict import isolation for sculptor.py and probe.py via AST."""
    sculptor_path = _REPO_ROOT / "src" / "ghost" / "genesis" / "sculptor.py"
    probe_path = _REPO_ROOT / "src" / "ghost" / "genesis" / "probe.py"

    sculptor_imports = _collect_imported_modules(sculptor_path)
    assert not any(
        mod == "ghost.worlds" or mod.startswith("ghost.worlds.") for mod in sculptor_imports
    ), f"sculptor.py must not import ghost.worlds (found: {sorted(sculptor_imports)})"

    probe_imports = _collect_imported_modules(probe_path)
    assert not any(
        mod == "ghost.worlds" or mod.startswith("ghost.worlds.") for mod in probe_imports
    ), f"probe.py must not import ghost.worlds (found: {sorted(probe_imports)})"
    for forbidden_pkg in ("torch", "sklearn", "scipy"):
        assert forbidden_pkg not in probe_imports, (
            f"probe.py must remain pure NumPy without {forbidden_pkg!r}."
        )


def test_sculpt_mod_transformer_tokens_and_head_frozen() -> None:
    """R8C1-3(2): ModTransformerBody sculpts on int64 tokens with head strictly bit-frozen."""
    world, views, ghost = _build_modular_sculpt_fixture(p=11, n_points=60, seed=101)
    token_view = views["tokens"]
    assert np.issubdtype(token_view.data.dtype, np.integer)

    body = ModTransformerBody(p=world.p, world_id=world.world_id, init_seed=11)
    before = {name: param.detach().clone() for name, param in body.model.named_parameters()}

    cfg = GenesisConfig(epochs=10, lr=3e-3, seed=42)
    result = sculpt_body_from_ghost(body, token_view, ghost, "latent", cfg)
    after = {name: param.detach().clone() for name, param in body.model.named_parameters()}

    assert result.final_loss < result.initial_loss
    assert "head.weight" in result.frozen_param_names
    assert "head.bias" in result.frozen_param_names
    assert "token_embedding.weight" in result.updated_param_names

    for frozen_name in result.frozen_param_names:
        assert torch.equal(before[frozen_name], after[frozen_name]), (
            f"Frozen parameter {frozen_name!r} mutated during token sculpting."
        )
    assert not torch.equal(before["token_embedding.weight"], after["token_embedding.weight"])


def test_sculpt_mod_onehot_and_binary_and_head_frozen() -> None:
    """R8C1-3(3): ModOneHotMLPBody and ModBinaryMLPBody sculpt cleanly with head bit-frozen."""
    world, views, ghost = _build_modular_sculpt_fixture(p=11, n_points=60, seed=202)
    cfg = GenesisConfig(epochs=10, lr=3e-3, seed=43)

    cases = [
        (ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=12), views["onehot"]),
        (ModBinaryMLPBody(p=world.p, world_id=world.world_id, init_seed=13), views["binary"]),
    ]

    for body, view in cases:
        before = {name: param.detach().clone() for name, param in body.model.named_parameters()}
        result = sculpt_body_from_ghost(body, view, ghost, "latent", cfg)
        after = {name: param.detach().clone() for name, param in body.model.named_parameters()}

        assert result.final_loss < result.initial_loss
        assert "head.weight" in result.frozen_param_names
        assert "head.bias" in result.frozen_param_names
        for frozen_name in result.frozen_param_names:
            assert torch.equal(before[frozen_name], after[frozen_name]), (
                f"Frozen parameter {frozen_name!r} mutated on {body.body_id!r}."
            )


def test_sculpt_token_fail_fast_guards() -> None:
    """R8C1-3(4): Bool view, NaN float32 view, anchor mismatch, and unknown layer raise ValueError."""
    world, views, ghost = _build_modular_sculpt_fixture(p=11, n_points=40, seed=303)
    token_view = views["tokens"]
    onehot_view = views["onehot"]
    cfg = GenesisConfig(epochs=3, lr=3e-3, seed=0)

    transformer = ModTransformerBody(p=world.p, world_id=world.world_id, init_seed=21)
    onehot_mlp = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=22)

    # 1. Bool dtype ObservationView: rejected at ObservationView and at sculptor boundary.
    bool_data = np.zeros_like(token_view.data, dtype=bool)
    with pytest.raises(ValueError):
        ObservationView(
            view_name=token_view.view_name,
            modality=token_view.modality,
            anchor_ids=token_view.anchor_ids,
            data=bool_data,
        )
    bypassed_bool_view = _bypass_observation_view(
        token_view.view_name,
        token_view.modality,
        token_view.anchor_ids,
        bool_data,
    )
    with pytest.raises(ValueError):
        sculpt_body_from_ghost(transformer, bypassed_bool_view, ghost, "latent", cfg)

    # 2. NaN in float32 view: rejected at ObservationView and at sculptor boundary.
    nan_data = np.array(onehot_view.data, dtype=np.float32, copy=True)
    nan_data[0, 0] = np.nan
    with pytest.raises(ValueError):
        ObservationView(
            view_name=onehot_view.view_name,
            modality=onehot_view.modality,
            anchor_ids=onehot_view.anchor_ids,
            data=nan_data,
        )
    bypassed_nan_view = _bypass_observation_view(
        onehot_view.view_name,
        onehot_view.modality,
        onehot_view.anchor_ids,
        nan_data,
    )
    with pytest.raises(ValueError):
        sculpt_body_from_ghost(onehot_mlp, bypassed_nan_view, ghost, "latent", cfg)

    # 3. anchor_ids mismatch -> ValueError
    mismatched_view = ObservationView(
        view_name=token_view.view_name,
        modality=token_view.modality,
        anchor_ids=token_view.anchor_ids + 500,
        data=token_view.data,
    )
    with pytest.raises(ValueError, match="Anchor ID mismatch"):
        sculpt_body_from_ghost(transformer, mismatched_view, ghost, "latent", cfg)

    # 4. Unknown target_layer -> ValueError
    with pytest.raises(ValueError, match="Unknown target_layer"):
        sculpt_body_from_ghost(transformer, token_view, ghost, "does_not_exist", cfg)


def test_classification_probe_accuracy_and_non_leakage() -> None:
    """R8C1-3(5): Pure-NumPy classification probe achieves high accuracy, chance on shuffle, zero leakage."""
    rng = np.random.default_rng(2026)
    num_classes = 6
    n_per_class_train = 40
    n_per_class_eval = 20

    angles = np.linspace(0.0, 2.0 * np.pi, num_classes, endpoint=False)
    centers = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (K, 2)

    # Embed 2D unit-circle clusters cleanly into 6D via an orthonormal-like basis + tiny noise.
    y_train = np.repeat(np.arange(num_classes, dtype=np.int64), n_per_class_train)
    y_eval = np.repeat(np.arange(num_classes, dtype=np.int64), n_per_class_eval)

    # Use polynomial/trig features on the unit circle so all 6 classes are linearly separable.
    def _make_features(labels: np.ndarray, noise_std: float) -> np.ndarray:
        xy = centers[labels] + rng.normal(0.0, noise_std, size=(labels.shape[0], 2))
        x_c, y_c = xy[:, 0], xy[:, 1]
        return np.stack(
            [x_c, y_c, x_c**2 - y_c**2, 2.0 * x_c * y_c, x_c**3 - 3.0 * x_c * (y_c**2)],
            axis=1,
        )

    x_train = _make_features(y_train, noise_std=0.06)
    x_eval = _make_features(y_eval, noise_std=0.06)

    res = evaluate_frozen_classification_probe(
        x_train,
        y_train,
        x_eval,
        y_eval,
        num_classes=num_classes,
        ridge_alpha=1e-2,
    )
    assert isinstance(res, ClassificationProbeResult)
    assert res.accuracy >= 0.95
    assert res.train_accuracy >= 0.95
    assert res.num_classes == num_classes
    assert res.n_train == x_train.shape[0]
    assert res.n_eval == x_eval.shape[0]
    assert res.feature_dim == x_train.shape[1]
    assert set(res.to_dict().keys()) == {
        "accuracy",
        "train_accuracy",
        "mse",
        "train_mse",
        "ridge_alpha",
        "num_classes",
        "n_train",
        "n_eval",
        "feature_dim",
    }

    # Shuffled labels -> accuracy near chance level (< 0.45 for K=6, chance ~ 0.167).
    y_train_shuf = rng.permutation(y_train)
    y_eval_shuf = rng.permutation(y_eval)
    res_shuf = evaluate_frozen_classification_probe(
        x_train,
        y_train_shuf,
        x_eval,
        y_eval_shuf,
        num_classes=num_classes,
        ridge_alpha=1e-2,
    )
    assert res_shuf.accuracy < 0.45

    # Strict non-leakage: extreme tampering with eval_emb and eval_labels must leave train metrics identical.
    x_eval_extreme = x_eval * 1e5 + 98765.0
    y_eval_extreme = (y_eval + 3) % num_classes
    res_extreme = evaluate_frozen_classification_probe(
        x_train,
        y_train,
        x_eval_extreme,
        y_eval_extreme,
        num_classes=num_classes,
        ridge_alpha=1e-2,
    )
    assert res_extreme.train_accuracy == res.train_accuracy
    assert res_extreme.train_mse == res.train_mse


def test_classification_probe_fail_fast_guards() -> None:
    """R8C1-3(6): Invalid dtypes, out-of-range labels, bad num_classes/alpha, and shape mismatches fail fast."""
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(12, 4))
    x_eval = rng.normal(size=(8, 4))
    y_train = np.arange(12, dtype=np.int64) % 3
    y_eval = np.arange(8, dtype=np.int64) % 3

    # Bool labels
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, (y_train == 0), x_eval, y_eval, num_classes=3
        )
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train, x_eval, (y_eval == 0), num_classes=3
        )

    # Float labels
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train.astype(np.float64), x_eval, y_eval, num_classes=3
        )

    # Negative labels
    y_neg = y_train.copy()
    y_neg[0] = -1
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_neg, x_eval, y_eval, num_classes=3
        )

    # Labels >= num_classes
    y_oob = y_eval.copy()
    y_oob[0] = 3
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train, x_eval, y_oob, num_classes=3
        )

    # num_classes < 2 or bool
    for bad_k in (1, 0, -2, True, False):
        with pytest.raises(ValueError):
            evaluate_frozen_classification_probe(
                x_train, y_train, x_eval, y_eval, num_classes=bad_k  # type: ignore[arg-type]
            )

    # Negative / non-finite / bool ridge_alpha
    for bad_alpha in (-1e-4, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            evaluate_frozen_classification_probe(
                x_train,
                y_train,
                x_eval,
                y_eval,
                num_classes=3,
                ridge_alpha=bad_alpha,  # type: ignore[arg-type]
            )

    # Shape mismatches: rows, feature dim, 2D labels
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train[:-1], x_eval, y_eval, num_classes=3
        )
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train, x_eval, y_eval[:-1], num_classes=3
        )
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train, rng.normal(size=(8, 5)), y_eval, num_classes=3
        )
    with pytest.raises(ValueError):
        evaluate_frozen_classification_probe(
            x_train, y_train[:, None], x_eval, y_eval, num_classes=3
        )


def test_soft_norm_c_loss_math_and_legacy_equivalence() -> None:
    """M8C-3: soft_norm_c=0.0 matches legacy loss bit-for-bit; soft_norm_c>0.0 uses sqrt(||z||^2+c^2)."""
    torch.manual_seed(123)
    z = torch.randn(10, 6, dtype=torch.float32, requires_grad=True)
    adj = torch.tensor([[0, 1], [1, 0], [2, 3], [3, 2], [4, 5]], dtype=torch.long)
    w = torch.tensor([1.0, 1.0, 0.6667, 0.6667, 1.0], dtype=torch.float32)

    # 1. Exact legacy equivalence when soft_norm_c=0.0
    loss_default, comps_default = ghost_contrastive_loss(
        z, adj, w, temperature=0.15, var_weight=0.0, cov_weight=0.0, return_components=True
    )
    loss_zero, comps_zero = ghost_contrastive_loss(
        z,
        adj,
        w,
        temperature=0.15,
        var_weight=0.0,
        cov_weight=0.0,
        soft_norm_c=0.0,
        return_components=True,
    )
    assert torch.equal(loss_default, loss_zero)
    assert comps_default == comps_zero

    # 2. Exact soft-normalized formula check when soft_norm_c=0.5
    c_val = 0.5
    loss_soft, comps_soft = ghost_contrastive_loss(
        z,
        adj,
        w,
        temperature=0.15,
        var_weight=0.0,
        cov_weight=0.0,
        soft_norm_c=c_val,
        return_components=True,
    )
    norms = torch.linalg.vector_norm(z, ord=2, dim=1, keepdim=True)
    z_expected = z / torch.sqrt(norms * norms + c_val * c_val)
    sim = (z_expected @ z_expected.T) / 0.15
    sim = sim.masked_fill(torch.eye(10, dtype=torch.bool), float("-inf"))
    log_p = torch.nn.functional.log_softmax(sim, dim=1)
    expected_loss = -(w * log_p[adj[:, 0], adj[:, 1]]).sum() / w.sum()
    assert torch.allclose(loss_soft, expected_loss, atol=1e-6, rtol=1e-6)
    assert comps_soft["total_loss"] == pytest.approx(float(expected_loss.item()), abs=1e-6)

    # 3. Smooth finite loss and gradients at exact zero rows, mixed zero rows, tiny c, and disabled VICReg
    z_zeros = torch.zeros(10, 6, dtype=torch.float32, requires_grad=True)
    loss_z0 = ghost_contrastive_loss(
        z_zeros, adj, w, temperature=0.15, var_weight=0.0, cov_weight=0.0, soft_norm_c=0.5
    )
    assert torch.isfinite(loss_z0).all()
    loss_z0.backward()
    assert z_zeros.grad is not None and torch.isfinite(z_zeros.grad).all()

    z_mixed = z.detach().clone()
    z_mixed[0] = 0.0
    z_mixed.requires_grad_(True)
    loss_mixed = ghost_contrastive_loss(
        z_mixed, adj, w, temperature=0.15, var_weight=0.0, cov_weight=0.0, soft_norm_c=0.5
    )
    assert torch.isfinite(loss_mixed).all()
    loss_mixed.backward()
    assert z_mixed.grad is not None and torch.isfinite(z_mixed.grad).all()
    assert torch.linalg.vector_norm(z_mixed.grad[0]).item() > 0.0

    z_tiny_c = torch.zeros(10, 6, dtype=torch.float32, requires_grad=True)
    loss_tiny_c = ghost_contrastive_loss(
        z_tiny_c, adj, w, temperature=0.15, var_weight=0.0, cov_weight=0.0, soft_norm_c=1e-25
    )
    assert torch.isfinite(loss_tiny_c).all()
    loss_tiny_c.backward()
    assert z_tiny_c.grad is not None and torch.isfinite(z_tiny_c.grad).all()

    # Large finite embeddings whose off-diagonal cov^2 overflows float32 must not NaN when var/cov weights are 0
    z_large = (z.detach() * 1e14).requires_grad_(True)
    loss_large = ghost_contrastive_loss(
        z_large, adj, w, temperature=0.15, var_weight=0.0, cov_weight=0.0, soft_norm_c=0.5
    )
    assert torch.isfinite(loss_large).all()
    loss_large.backward()
    assert z_large.grad is not None and torch.isfinite(z_large.grad).all()

    # 4. Fail-fast validation on invalid soft_norm_c
    for bad_c in (-0.1, -1e-6, float("nan"), float("inf"), True, False, "0.5"):
        with pytest.raises(ValueError, match="soft_norm_c"):
            ghost_contrastive_loss(z.detach(), adj, w, soft_norm_c=bad_c)  # type: ignore[arg-type]


@pytest.mark.parametrize("return_components", [False, True])
def test_soft_norm_c_numerical_stability_extremes_and_short_circuit(
    return_components: bool,
) -> None:
    """Task A-1: Scale-invariant normalization stays finite across extreme scales and short-circuits VICReg."""
    torch.manual_seed(2026)
    base_z = torch.randn(10, 6, dtype=torch.float32)
    adj = torch.tensor([[0, 1], [1, 0], [2, 3], [3, 2], [4, 5], [5, 4]], dtype=torch.long)
    w = torch.tensor([1.0, 1.0, 0.6667, 0.6667, 0.5, 0.5], dtype=torch.float32)

    def _run_and_assert_finite(
        z_in: torch.Tensor,
        *,
        soft_norm_c: float,
        eps: float = 1e-8,
        var_weight: float = 0.0,
        cov_weight: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float] | None, torch.Tensor]:
        z_var = z_in.detach().clone().requires_grad_(True)
        out = ghost_contrastive_loss(
            z_var,
            adj,
            w,
            temperature=0.15,
            var_weight=var_weight,
            var_target=0.5,
            cov_weight=cov_weight,
            soft_norm_c=soft_norm_c,
            eps=eps,
            return_components=return_components,
        )
        if return_components:
            loss, comps = out  # type: ignore[misc]
            assert isinstance(comps, dict)
            for k_name, v_val in comps.items():
                assert math.isfinite(v_val), f"Non-finite component {k_name}={v_val!r}"
            assert comps["total_loss"] == pytest.approx(float(loss.detach().item()), abs=1e-6)
        else:
            loss = out  # type: ignore[assignment]
            comps = None
        assert torch.isfinite(loss).all()
        loss.backward()
        assert z_var.grad is not None and torch.isfinite(z_var.grad).all()
        return loss.detach(), comps, z_var.grad.detach()

    # 1. All-zero rows (soft_norm_c > 0 and soft_norm_c == 0)
    z_zeros = torch.zeros(10, 6, dtype=torch.float32)
    _run_and_assert_finite(z_zeros, soft_norm_c=0.5)
    _run_and_assert_finite(z_zeros, soft_norm_c=0.0, eps=1e-30)

    # 2. Mixed zero rows: zero row grad is finite and strictly non-zero when soft_norm_c > 0
    z_mixed = base_z.clone()
    z_mixed[0] = 0.0
    _, _, grad_mixed_soft = _run_and_assert_finite(z_mixed, soft_norm_c=0.5)
    assert float(torch.linalg.vector_norm(grad_mixed_soft[0]).item()) > 0.0
    _run_and_assert_finite(z_mixed, soft_norm_c=0.0, eps=1e-30)

    # 3. Tiny constant / tiny input (1e-25) with tiny eps (1e-30)
    z_tiny = base_z * 1e-25
    _run_and_assert_finite(z_tiny, soft_norm_c=1e-25, eps=1e-30)
    _run_and_assert_finite(z_tiny, soft_norm_c=0.5, eps=1e-30)
    _run_and_assert_finite(z_tiny, soft_norm_c=0.0, eps=1e-30)
    z_tiny_const = torch.full((10, 6), 1e-25, dtype=torch.float32)
    _run_and_assert_finite(z_tiny_const, soft_norm_c=1e-25, eps=1e-30)

    # 4. Huge input (1e20) with soft_norm_c=0.5 and soft_norm_c=0.0, var_weight=cov_weight=0.0
    z_huge = base_z * 1e20
    loss_huge_soft, _, _ = _run_and_assert_finite(z_huge, soft_norm_c=0.5)
    loss_huge_hard, _, _ = _run_and_assert_finite(z_huge, soft_norm_c=0.0)

    # Reference float64 computation at 1e20 confirms scale-invariant forward matches exact math
    z_huge_64 = base_z.to(dtype=torch.float64) * 1e20
    w_64 = w.to(dtype=torch.float64)
    for c_val, actual_loss in ((0.5, loss_huge_soft), (0.0, loss_huge_hard)):
        norms_64 = torch.linalg.vector_norm(z_huge_64, ord=2, dim=1, keepdim=True)
        denom_64 = torch.hypot(norms_64, torch.tensor(c_val, dtype=torch.float64)).clamp(min=1e-8)
        zu_64 = z_huge_64 / denom_64
        sim_64 = (zu_64 @ zu_64.T) / 0.15
        sim_64 = sim_64.masked_fill(torch.eye(10, dtype=torch.bool), float("-inf"))
        lp_64 = torch.nn.functional.log_softmax(sim_64, dim=1)
        ref_64 = -(w_64 * lp_64[adj[:, 0], adj[:, 1]]).sum() / w_64.sum()
        assert torch.allclose(actual_loss.to(dtype=torch.float64), ref_64, atol=1e-6, rtol=1e-6)

    # 5. Weight 0.0 short-circuit: VICReg adds zero to loss and gradient, distinct from >0 weights
    z_small = base_z * 0.1
    loss_w0, comps_w0, grad_w0 = _run_and_assert_finite(
        z_small, soft_norm_c=0.5, var_weight=0.0, cov_weight=0.0
    )
    loss_wpos, _, grad_wpos = _run_and_assert_finite(
        z_small, soft_norm_c=0.5, var_weight=1.0, cov_weight=0.5
    )
    if comps_w0 is not None:
        assert comps_w0["total_loss"] == pytest.approx(comps_w0["contrastive_loss"], abs=0.0)
        assert comps_w0["variance_loss"] > 0.0
        assert comps_w0["covariance_loss"] > 0.0
    # Contrastive-only float64 reference confirms exact zero contribution from VICReg terms
    z_s64 = z_small.to(dtype=torch.float64).detach().requires_grad_(True)
    norms_s64 = torch.linalg.vector_norm(z_s64, ord=2, dim=1, keepdim=True)
    zu_s64 = z_s64 / torch.hypot(norms_s64, torch.tensor(0.5, dtype=torch.float64))
    sim_s64 = (zu_s64 @ zu_s64.T) / 0.15
    sim_s64 = sim_s64.masked_fill(torch.eye(10, dtype=torch.bool), float("-inf"))
    lp_s64 = torch.nn.functional.log_softmax(sim_s64, dim=1)
    ref_s64 = -(w_64 * lp_s64[adj[:, 0], adj[:, 1]]).sum() / w_64.sum()
    ref_s64.backward()
    assert z_s64.grad is not None
    assert torch.allclose(loss_w0.to(dtype=torch.float64), ref_s64.detach(), atol=1e-6, rtol=0.0)
    assert torch.allclose(grad_w0.to(dtype=torch.float64), z_s64.grad.detach(), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(loss_w0, loss_wpos)
    assert not torch.allclose(grad_w0, grad_wpos)

    # 6. Normal-scale exact agreement with float64 reference (soft_norm_c=0.5 and 0.0)
    for c_val in (0.0, 0.5):
        loss_f32, _, grad_f32 = _run_and_assert_finite(base_z, soft_norm_c=c_val)
        z_ref = base_z.to(dtype=torch.float64).detach().requires_grad_(True)
        norms_r = torch.linalg.vector_norm(z_ref, ord=2, dim=1, keepdim=True)
        denom_r = torch.hypot(norms_r, torch.tensor(c_val, dtype=torch.float64)).clamp(min=1e-8)
        zu_r = z_ref / denom_r
        sim_r = (zu_r @ zu_r.T) / 0.15
        sim_r = sim_r.masked_fill(torch.eye(10, dtype=torch.bool), float("-inf"))
        lp_r = torch.nn.functional.log_softmax(sim_r, dim=1)
        ref_loss = -(w_64 * lp_r[adj[:, 0], adj[:, 1]]).sum() / w_64.sum()
        ref_loss.backward()
        assert z_ref.grad is not None
        assert torch.allclose(loss_f32.to(dtype=torch.float64), ref_loss.detach(), atol=1e-6, rtol=0.0)
        assert torch.allclose(grad_f32.to(dtype=torch.float64), z_ref.grad.detach(), atol=1e-5, rtol=1e-5)


def test_genesis_config_m8c3_fields_validation_and_sculpting() -> None:
    """M8C-3: GenesisConfig validates soft_norm_c, lr_schedule, betas and wires them into sculpting."""
    # 1. Backward-compatible defaults
    cfg_default = GenesisConfig()
    assert cfg_default.soft_norm_c == 0.0
    assert cfg_default.lr_schedule == "cosine"
    assert cfg_default.betas == (0.9, 0.999)
    d_default = cfg_default.to_dict()
    assert d_default["soft_norm_c"] == 0.0
    assert d_default["lr_schedule"] == "cosine"
    assert d_default["betas"] == [0.9, 0.999]

    # 2. Custom M8C-3 config accepts list/tuple betas and serializes to list
    cfg_m8c3 = GenesisConfig(
        epochs=12,
        lr=3e-3,
        weight_decay=2.0,
        var_weight=0.0,
        cov_weight=0.0,
        soft_norm_c=0.5,
        lr_schedule="constant",
        betas=[0.9, 0.98],  # type: ignore[arg-type]
        seed=42,
    )
    assert cfg_m8c3.betas == (0.9, 0.98)
    assert isinstance(cfg_m8c3.betas, tuple)
    assert cfg_m8c3.to_dict()["betas"] == [0.9, 0.98]
    assert cfg_m8c3.to_dict()["lr_schedule"] == "constant"
    assert cfg_m8c3.to_dict()["soft_norm_c"] == 0.5

    # 3. Fail-fast validation for invalid soft_norm_c, lr_schedule, betas
    for bad_c in (-0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="soft_norm_c"):
            GenesisConfig(soft_norm_c=bad_c)  # type: ignore[arg-type]
    for bad_sched in ("linear", "step", "", 123, None):
        with pytest.raises(ValueError, match="lr_schedule"):
            GenesisConfig(lr_schedule=bad_sched)  # type: ignore[arg-type]
    for bad_betas in (
        (0.9,),
        (0.9, 0.98, 0.99),
        (-0.1, 0.98),
        (0.9, 1.0),
        (1.0, 0.98),
        (0.9, float("nan")),
        (0.9, float("inf")),
        (True, 0.98),
        "09",
        0.9,
    ):
        with pytest.raises(ValueError, match="betas"):
            GenesisConfig(betas=bad_betas)  # type: ignore[arg-type]

    # 4. Wiring into sculpt_body_from_ghost: isolated 1-factor checks for soft_norm_c, lr_schedule, and betas
    world, views, ghost = _build_modular_sculpt_fixture(p=11, n_points=50, seed=404)
    base_kwargs = dict(
        epochs=12,
        lr=3e-3,
        weight_decay=2.0,
        var_weight=0.0,
        cov_weight=0.0,
        soft_norm_c=0.0,
        lr_schedule="cosine",
        betas=(0.9, 0.999),
        seed=42,
    )

    def _run_cfg(cfg_override: dict[str, object]) -> tuple[object, dict[str, torch.Tensor]]:
        body = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=31)
        merged = {**base_kwargs, **cfg_override}
        res = sculpt_body_from_ghost(body, views["onehot"], ghost, "latent", GenesisConfig(**merged))  # type: ignore[arg-type]
        return res, {k: v.detach().clone() for k, v in body.model.state_dict().items()}

    body_ref = ModOneHotMLPBody(p=world.p, world_id=world.world_id, init_seed=31)
    before = {name: p.detach().clone() for name, p in body_ref.model.named_parameters()}
    res_base, _ = _run_cfg({})
    res_soft, _ = _run_cfg({"soft_norm_c": 0.5})
    res_const, _ = _run_cfg({"lr_schedule": "constant"})
    res_betas, _ = _run_cfg({"betas": (0.9, 0.98)})
    res_m8c3, sd_m8c3 = _run_cfg({"soft_norm_c": 0.5, "lr_schedule": "constant", "betas": (0.9, 0.98)})

    assert res_m8c3.final_loss < res_m8c3.initial_loss  # type: ignore[attr-defined]
    assert res_soft.final_loss != res_base.final_loss  # type: ignore[attr-defined]
    assert res_const.final_loss != res_base.final_loss  # type: ignore[attr-defined]
    assert res_betas.final_loss != res_base.final_loss  # type: ignore[attr-defined]
    assert res_m8c3.final_loss != res_base.final_loss  # type: ignore[attr-defined]
    for frozen_name in res_m8c3.frozen_param_names:  # type: ignore[attr-defined]
        assert torch.equal(before[frozen_name], sd_m8c3[frozen_name])

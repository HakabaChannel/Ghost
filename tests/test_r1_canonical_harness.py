"""Strict unit and anti-shortcut tests for R1-A canonical corpus infrastructure."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ghost.core.types import AnchorSet
from ghost.genesis import (
    CanonicalAlignmentReport,
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    ConditionalWeightDiffusion,
    OutputHead,
    WeightDiffusionConfig,
    align_canonical_trunk_corpus,
    assert_disjoint_anchor_sets,
    build_frozen_orthogonal_input_adapter,
    evaluate_svd_reconstruction_ceiling,
    load_canonical_trunk_safetensors,
    save_canonical_trunk_safetensors,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CANONICAL_CORPUS_PATH = _REPO_ROOT / "src" / "ghost" / "genesis" / "canonical_corpus.py"


def _permute_chain_hidden_layers(
    module: nn.Module,
    chain: tuple[str, ...],
    rng: np.random.Generator,
) -> None:
    """Apply random exact hidden-layer neuron permutations preserving forward output."""
    state = {k: v.detach().clone() for k, v in module.state_dict().items()}
    perms: list[np.ndarray] = []
    for idx in range(len(chain) - 1):
        mod = module.get_submodule(chain[idx])
        assert isinstance(mod, nn.Linear)
        perms.append(rng.permutation(mod.out_features).astype(np.int64))

    for idx, lname in enumerate(chain):
        w_key = f"{lname}.weight"
        b_key = f"{lname}.bias"
        w = state[w_key]
        if idx > 0:
            prev_p = torch.as_tensor(perms[idx - 1], dtype=torch.long)
            w = w.index_select(1, prev_p)
        if idx < len(chain) - 1:
            curr_p = torch.as_tensor(perms[idx], dtype=torch.long)
            w = w.index_select(0, curr_p)
            if b_key in state:
                state[b_key] = state[b_key].index_select(0, curr_p)
        state[w_key] = w.contiguous()
    module.load_state_dict(state, strict=True)


def _make_model(
    trunk_cfg: CanonicalTrunkConfig,
    input_dim: int,
    output_dim: int,
    *,
    adapter_seed: int,
    init_seed: int,
    use_input_norm: bool = False,
    use_target_norm: bool = False,
    task_type: str = "regression",
) -> CanonicalTrunkModel:
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        trunk_cfg.trunk_in_dim,
        seed=adapter_seed,
        use_input_norm=use_input_norm,
    )
    torch.manual_seed(init_seed)
    trunk = CanonicalMLPTrunk(trunk_cfg)
    head = OutputHead(
        trunk_cfg.latent_dim,
        output_dim,
        task_type=task_type,
        use_target_norm=use_target_norm,
    )
    return CanonicalTrunkModel(adapter, trunk, head)


# ---------------------------------------------------------------------------
# 1. AST Isolation & Security Check
# ---------------------------------------------------------------------------


def test_canonical_corpus_ast_isolation_and_no_bare_assert() -> None:
    source = _CANONICAL_CORPUS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_CANONICAL_CORPUS_PATH))

    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    forbidden_tokens = ("pendulum", "lorenz", "modular")
    torch_aliases: set[str] = set()

    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), (
            "Bare assert statement found in canonical_corpus.py; must raise ValueError/RuntimeError."
        )
        if isinstance(node, ast.Import):
            for alias in node.names:
                for prefix in forbidden_prefixes:
                    assert not (
                        alias.name == prefix or alias.name.startswith(prefix + ".")
                    ), f"Forbidden import {alias.name!r}"
                if alias.name == "torch":
                    torch_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for prefix in forbidden_prefixes:
                assert not (
                    mod == prefix or mod.startswith(prefix + ".")
                ), f"Forbidden from-import {mod!r}"
            if mod == "torch":
                for alias in node.names:
                    assert alias.name not in {"load", "save"}, f"Forbidden torch.{alias.name}"
        elif isinstance(node, ast.Name):
            assert node.id not in {"pickle", "weights_only"}, f"Forbidden identifier {node.id!r}"
        elif isinstance(node, ast.keyword):
            assert node.arg != "weights_only", "Forbidden weights_only keyword"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lowered = node.value.lower()
            for token in forbidden_tokens:
                assert token not in lowered, f"Forbidden domain token {token!r} in {node.value!r}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"load", "save"}:
            if isinstance(node.value, ast.Name):
                assert node.value.id not in torch_aliases, f"Forbidden {node.value.id}.{node.attr}"
        if isinstance(node, ast.Attribute):
            assert node.attr != "weights_only", "Forbidden .weights_only attribute"


# ---------------------------------------------------------------------------
# 2. Frozen Semi-Orthogonal InputAdapter Contract
# ---------------------------------------------------------------------------


def test_frozen_orthogonal_input_adapter_geometry_and_determinism() -> None:
    a1 = build_frozen_orthogonal_input_adapter(14, 32, seed=42, use_input_norm=False)
    a2 = build_frozen_orthogonal_input_adapter(14, 32, seed=42, use_input_norm=False)
    a_diff = build_frozen_orthogonal_input_adapter(14, 32, seed=43, use_input_norm=False)
    a_sq = build_frozen_orthogonal_input_adapter(8, 8, seed=7, use_input_norm=True)

    assert not a1.training
    assert a1.activation is None
    assert a1.proj.weight.requires_grad is False
    assert a1.proj.bias is not None and a1.proj.bias.requires_grad is False
    assert torch.equal(a1.proj.weight, a2.proj.weight)
    assert torch.equal(a1.proj.bias, a2.proj.bias)
    assert not torch.equal(a1.proj.weight, a_diff.proj.weight)
    assert torch.equal(a1.proj.bias, torch.zeros_like(a1.proj.bias))

    for adapter, in_dim in ((a1, 14), (a_sq, 8)):
        w = adapter.proj.weight.detach().cpu().numpy()
        gram = w.T @ w
        assert np.allclose(gram, np.eye(in_dim, dtype=np.float32), atol=1e-5, rtol=0.0)


@pytest.mark.parametrize(
    ("in_dim", "trunk_in_dim", "seed", "use_norm"),
    [
        (33, 32, 0, False),
        (0, 32, 0, False),
        (-3, 32, 0, False),
        (3, 0, 0, False),
        (True, 32, 0, False),
        (3, True, 0, False),
        (3, 32, True, False),
        (3, 32, 0, 1),
    ],
)
def test_frozen_orthogonal_input_adapter_rejects_invalid_args(
    in_dim: object,
    trunk_in_dim: object,
    seed: object,
    use_norm: object,
) -> None:
    with pytest.raises(ValueError):
        build_frozen_orthogonal_input_adapter(
            in_dim,  # type: ignore[arg-type]
            trunk_in_dim,  # type: ignore[arg-type]
            seed=seed,  # type: ignore[arg-type]
            use_input_norm=use_norm,  # type: ignore[arg-type]
        )


def test_frozen_orthogonal_adapter_stays_bit_identical_after_training() -> None:
    cfg = CanonicalTrunkConfig(trunk_in_dim=32, hidden_dims=(16, 16), latent_dim=8, activation="gelu")
    model = _make_model(
        cfg,
        input_dim=6,
        output_dim=3,
        adapter_seed=123,
        init_seed=456,
        use_input_norm=True,
        use_target_norm=True,
    )
    model.input_adapter.set_input_stats(
        np.array([0.2, -0.5, 1.1, 0.0, -1.0, 0.7], dtype=np.float32),
        np.array([1.2, 0.8, 1.5, 0.9, 1.1, 0.6], dtype=np.float32),
    )
    model.output_head.set_target_stats(
        np.array([0.1, -0.2, 0.3], dtype=np.float32),
        np.array([1.0, 0.7, 1.4], dtype=np.float32),
    )
    before_adapter_sd = {k: v.detach().clone() for k, v in model.input_adapter.state_dict().items()}

    trainable_params = list(model.trunk.parameters()) + list(model.output_head.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-2, weight_decay=1e-3)
    gen = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn((32, 6), generator=gen)
    y = torch.randn((32, 3), generator=gen)

    model.train()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(x) - y) ** 2)
        loss.backward()
        optimizer.step()

    assert model.input_adapter.proj.weight.grad is None
    assert model.input_adapter.proj.bias is not None and model.input_adapter.proj.bias.grad is None
    after_adapter_sd = model.input_adapter.state_dict()
    assert set(before_adapter_sd.keys()) == set(after_adapter_sd.keys())
    for key in before_adapter_sd:
        assert torch.equal(before_adapter_sd[key], after_adapter_sd[key]), (
            f"Adapter tensor {key!r} changed during training!"
        )


# ---------------------------------------------------------------------------
# 3. Two-Stage Heterogeneous 3-Domain Alignment & safetensors Roundtrip
# ---------------------------------------------------------------------------


def test_two_stage_alignment_three_heterogeneous_domains_and_safetensors(tmp_path: Path) -> None:
    cfg = CanonicalTrunkConfig(trunk_in_dim=32, hidden_dims=(24, 16), latent_dim=12, activation="gelu")
    specs = {
        "domain_a": (3, 3, 10, True, True, "regression"),
        "domain_b": (5, 2, 20, True, False, "regression"),
        "domain_c": (14, 7, 30, False, False, "classification"),
    }

    rng = np.random.default_rng(777)
    models_by_domain: dict[str, list[CanonicalTrunkModel]] = {}
    ids_by_domain: dict[str, list[str]] = {}

    for dom_idx, (dname, (in_d, out_d, a_seed, in_norm, tgt_norm, task)) in enumerate(specs.items()):
        dom_models: list[CanonicalTrunkModel] = []
        dom_ids: list[str] = []
        base_model = _make_model(
            cfg,
            input_dim=in_d,
            output_dim=out_d,
            adapter_seed=a_seed,
            init_seed=1000 + dom_idx * 100,
            use_input_norm=in_norm,
            use_target_norm=tgt_norm,
            task_type=task,
        )
        full_chain = tuple(f"trunk.{n}" for n in base_model.trunk.linear_layer_chain) + (
            "output_head.head",
        )
        dom_models.append(base_model)
        dom_ids.append(f"{dname}_m0")

        for copy_idx in range(1, 3):
            clone = _make_model(
                cfg,
                input_dim=in_d,
                output_dim=out_d,
                adapter_seed=a_seed,
                init_seed=1000 + dom_idx * 100,
                use_input_norm=in_norm,
                use_target_norm=tgt_norm,
                task_type=task,
            )
            clone.load_state_dict(base_model.state_dict(), strict=True)
            # Apply strong random neuron permutations across trunk + head to verify exact recovery.
            _permute_chain_hidden_layers(clone, full_chain, rng)
            dom_models.append(clone)
            dom_ids.append(f"{dname}_m{copy_idx}")

        models_by_domain[dname] = dom_models
        ids_by_domain[dname] = dom_ids

    report = align_canonical_trunk_corpus(
        models_by_domain,
        anchor_domain="domain_a",
        max_iters=15,
        probe_seed=55,
        model_ids_by_domain=ids_by_domain,
    )
    assert isinstance(report, CanonicalAlignmentReport)
    assert report.anchor_domain == "domain_a"
    assert report.n_total_models == 9
    assert report.max_forward_discrepancy < 1e-5

    report_dict = report.to_dict()
    assert report_dict["representative_ids"]["domain_a"] == "domain_a_m0"
    assert report_dict["representative_ids"]["domain_b"] == "domain_b_m0"
    assert report_dict["representative_ids"]["domain_c"] == "domain_c_m0"

    for dname in specs:
        before_mean = report_dict["before"]["within_domain_l2"][dname]["mean"]
        after_mean = report_dict["after"]["within_domain_l2"][dname]["mean"]
        assert after_mean < before_mean, f"Domain {dname} within-L2 did not drop: {before_mean} -> {after_mean}"
        assert after_mean < 1e-4, f"Expected exact permutation recovery in {dname}, got {after_mean}"

    assert (
        report_dict["after"]["combined_within_l2"]["mean"]
        < report_dict["before"]["combined_within_l2"]["mean"]
    )

    packed_vecs = [
        m.pack_trunk_weights() for dom in models_by_domain.values() for m in dom
    ]
    dims = {vec.shape[0] for vec in packed_vecs}
    assert len(dims) == 1
    assert next(iter(dims)) == report.trunk_param_dim

    for idx, (dname, dom_list) in enumerate(models_by_domain.items()):
        sf_path = tmp_path / f"{dname}_trunk.safetensors"
        save_canonical_trunk_safetensors(sf_path, dom_list[0].trunk, metadata={"domain": dname, "idx": idx})
        loaded_trunk, meta = load_canonical_trunk_safetensors(sf_path)
        assert meta == {"domain": dname, "idx": idx}
        orig_sd = dom_list[0].trunk.state_dict()
        loaded_sd = loaded_trunk.state_dict()
        assert set(orig_sd.keys()) == set(loaded_sd.keys())
        for k in orig_sd:
            assert torch.equal(orig_sd[k], loaded_sd[k])
        assert np.array_equal(dom_list[0].pack_trunk_weights(), loaded_trunk.pack_weights())


def test_align_canonical_trunk_corpus_rejects_mismatched_configs_and_inputs() -> None:
    cfg_a = CanonicalTrunkConfig(trunk_in_dim=16, hidden_dims=(12, 12), latent_dim=8, activation="gelu")
    cfg_b = CanonicalTrunkConfig(trunk_in_dim=16, hidden_dims=(10, 12), latent_dim=8, activation="gelu")

    m_a = _make_model(cfg_a, input_dim=4, output_dim=2, adapter_seed=1, init_seed=1)
    m_b_bad_cfg = _make_model(cfg_b, input_dim=4, output_dim=2, adapter_seed=1, init_seed=2)
    m_a_bad_out = _make_model(cfg_a, input_dim=4, output_dim=3, adapter_seed=1, init_seed=3)

    with pytest.raises(ValueError, match="CanonicalTrunkConfig"):
        align_canonical_trunk_corpus({"d1": [m_a], "d2": [m_b_bad_cfg]})

    with pytest.raises(ValueError, match="output_dim"):
        align_canonical_trunk_corpus({"d1": [m_a, m_a_bad_out]})

    with pytest.raises(ValueError, match="anchor_domain"):
        align_canonical_trunk_corpus({"d1": [m_a]}, anchor_domain="missing")

    with pytest.raises(ValueError):
        align_canonical_trunk_corpus({})

    with pytest.raises(ValueError):
        align_canonical_trunk_corpus({"d1": []})


# ---------------------------------------------------------------------------
# 4. assert_disjoint_anchor_sets Contract
# ---------------------------------------------------------------------------


def test_assert_disjoint_anchor_sets_contract() -> None:
    s1 = AnchorSet(world_id="w1", anchor_ids=np.array([0, 2, 4], dtype=np.int64))
    s2 = AnchorSet(world_id="w1", anchor_ids=np.array([1, 3, 5], dtype=np.int64))
    s3 = AnchorSet(world_id="w1", anchor_ids=np.array([6, 7], dtype=np.int32))
    assert_disjoint_anchor_sets({"train": s1, "eval": s2, "ghost": s3})
    assert_disjoint_anchor_sets({"only": s1})

    s_overlap = AnchorSet(world_id="w1", anchor_ids=np.array([4, 9], dtype=np.int32))
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_anchor_sets({"train": s1, "overlap": s_overlap})

    s_wrong_world = AnchorSet(world_id="w2", anchor_ids=np.array([10, 11], dtype=np.int64))
    with pytest.raises(ValueError, match="world_id"):
        assert_disjoint_anchor_sets({"train": s1, "other": s_wrong_world})

    s_str = AnchorSet(world_id="w1", anchor_ids=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="dtype"):
        assert_disjoint_anchor_sets({"train": s1, "str_split": s_str})

    with pytest.raises(ValueError):
        assert_disjoint_anchor_sets({})

    with pytest.raises(ValueError):
        assert_disjoint_anchor_sets({"bad": [1, 2, 3]})  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# 5. SVD Reconstruction Ceiling Mathematical Contract
# ---------------------------------------------------------------------------


def test_svd_reconstruction_ceiling_exactness_monotonicity_and_parity() -> None:
    rng = np.random.default_rng(2026)
    n_samples = 7
    raw_dim = 40
    # Include a constant column to exercise the near-zero std guard identically to _fit_subspace.
    weights = rng.standard_normal((n_samples, raw_dim)).astype(np.float64)
    weights[:, 3] = 1.25

    dims = (1, 2, 4, 6, 8)
    res = evaluate_svd_reconstruction_ceiling(weights, dims)
    assert list(res.keys()) == list(dims)

    # Full-rank truncation (latent_dim >= N - 1) must be exact up to float32 rounding.
    for full_d in (6, 8):
        assert res[full_d]["effective_latent_dim"] == n_samples - 1
        assert res[full_d]["explained_variance_ratio"] == pytest.approx(1.0, abs=1e-6)
        assert res[full_d]["max_rel_l2_error"] < 1e-5
        assert res[full_d]["reconstructed_weights"].dtype == np.float32
        assert res[full_d]["reconstructed_weights"].shape == (n_samples, raw_dim)

    # Error is monotonically non-increasing and variance ratio is monotonically non-decreasing.
    mean_errs = [res[d]["mean_rel_l2_error"] for d in dims]
    max_errs = [res[d]["max_rel_l2_error"] for d in dims]
    exp_vars = [res[d]["explained_variance_ratio"] for d in dims]
    for i in range(len(dims) - 1):
        assert mean_errs[i + 1] <= mean_errs[i] + 1e-6
        assert max_errs[i + 1] <= max_errs[i] + 1e-6
        assert exp_vars[i + 1] >= exp_vars[i] - 1e-7

    # Cross-check exact formula parity with ConditionalWeightDiffusion._fit_subspace + _decode_latent.
    wd = ConditionalWeightDiffusion(WeightDiffusionConfig(latent_dim=4, epochs=1))
    z_data, wd_exp_var = wd._fit_subspace(weights.astype(np.float32))
    wd_reconstructed = wd._decode_latent(z_data)
    assert res[4]["explained_variance_ratio"] == pytest.approx(wd_exp_var, abs=1e-7)
    assert np.allclose(res[4]["reconstructed_weights"], wd_reconstructed, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        evaluate_svd_reconstruction_ceiling(weights[:1], (1,))
    with pytest.raises(ValueError):
        evaluate_svd_reconstruction_ceiling(weights, ())
    with pytest.raises(ValueError):
        evaluate_svd_reconstruction_ceiling(weights, (0,))
    bad_w = weights.copy()
    bad_w[0, 0] = np.nan
    with pytest.raises(ValueError):
        evaluate_svd_reconstruction_ceiling(bad_w, (2,))

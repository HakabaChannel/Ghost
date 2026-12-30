"""Contract, AST isolation, real-shard CPU feasibility, PyTorch tail-vs-hook bit-exactness,
adversarial distortion, OFAT, gate-branch, and E2E tests for ``ghost.probe.sheaf_steer`` (exp17d)."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import ghost.probe as ghost_probe

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp17_llm_extract import DEFAULT_MODELS, ModelSpec
from experiments.exp17d_sheaf_steer_run import (
    _evaluate_hf_missing_base_anchors,
    _evaluate_hf_mode_batches,
    capture_layer_input_and_base_logits,
    compute_steer_config_signature,
    load_exp17_activations_for_scenarios,
    resolve_aligned_injection_layer_index,
    resolve_causal_lm_tail_components,
    run_full_model_with_hook,
    run_sheaf_steer_stage1,
    run_tail_forward,
    select_steer_scenarios_for_mode,
)
from ghost.probe import (
    SHEAF_STEER_ANALYSIS_VERSION,
    SHEAF_STEER_MANIFEST_SCHEMA_VERSION,
    SHEAF_STEER_SHARD_SCHEMA_VERSION,
    SHEAF_STEER_SUMMARY_SCHEMA_VERSION,
    SheafSteerConfig,
    aggregate_steer_shards,
    alpha_to_tag,
    build_exp17_scenarios,
    build_scenario_steering_plan,
    classify_scenario_pool,
    compute_steer_condition_metrics,
    evaluate_exp17d_gates,
    load_activation_bundle,
    load_json_strict,
    save_json_atomic,
)

SHEAF_STEER_PATH = REPO_ROOT / "src" / "ghost" / "probe" / "sheaf_steer.py"
STAGE1_RUN_PATH = REPO_ROOT / "experiments" / "exp17d_sheaf_steer_run.py"
REAL_EXP17_ACT_DIR = REPO_ROOT / "artifacts" / "exp17_llm_microscope" / "activations"


# ---------------------------------------------------------------------------
# 1. AST Isolation (INV-1), Zero Bare Asserts, Zero Top-Level Torch & Exports
# ---------------------------------------------------------------------------


def test_sheaf_steer_ast_isolation_zero_bare_asserts_and_exports() -> None:
    src = SHEAF_STEER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SHEAF_STEER_PATH))

    bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert len(bare_asserts) == 0

    forbidden_prefixes = (
        "torch",
        "transformers",
        "scipy",
        "sklearn",
        "pickle",
        "matplotlib",
        "ghost.worlds",
        "ghost.bodies",
        "ghost.viz",
        "ghost.runtime",
        "ghost.substrate",
        "ghost.atlas",
    )
    allowed_ghost_subpkgs = {"core", "eval", "genesis", "probe"}
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    allowed_third_party = {"numpy", "safetensors", "ghost"}

    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        for mod in modules:
            assert not any(
                mod == bad or mod.startswith(bad + ".") for bad in forbidden_prefixes
            ), f"Forbidden import {mod!r} in sheaf_steer.py"
            root = mod.split(".")[0]
            if root == "ghost":
                parts = mod.split(".")
                if len(parts) >= 2:
                    assert parts[1] in allowed_ghost_subpkgs
            elif stdlib_names:
                assert root in stdlib_names or root in allowed_third_party

    # Zero hardcoded model IDs or scenario IDs in src/ghost/probe/sheaf_steer.py.
    lower = src.lower()
    for tok in (
        "qwen",
        "mamba",
        "smollm",
        "gemma",
        "llama",
        "mistral",
        "pythia",
        "fit_comm_dual",
        "eval_noncomm_affine",
        "eval_comm_clock",
    ):
        assert tok not in lower, f"Hardcoded token {tok!r} found in sheaf_steer.py"

    # All public symbols exported alphabetically in ghost.probe.__all__.
    expected_exports = {
        "SHEAF_STEER_ANALYSIS_VERSION",
        "SHEAF_STEER_MANIFEST_SCHEMA_VERSION",
        "SHEAF_STEER_SHARD_SCHEMA_VERSION",
        "SHEAF_STEER_SUMMARY_SCHEMA_VERSION",
        "SheafSteerConfig",
        "aggregate_steer_shards",
        "alpha_to_tag",
        "build_scenario_steering_plan",
        "compute_steer_condition_metrics",
        "evaluate_exp17d_gates",
    }
    assert expected_exports.issubset(set(ghost_probe.__all__))
    assert ghost_probe.__all__ == sorted(ghost_probe.__all__)
    for sym in expected_exports:
        assert hasattr(ghost_probe, sym)
    assert SHEAF_STEER_ANALYSIS_VERSION == "exp17d_sheaf_steer_v1"
    assert SHEAF_STEER_SHARD_SCHEMA_VERSION == "exp17d_steer_shard_v1"
    assert SHEAF_STEER_MANIFEST_SCHEMA_VERSION == "exp17d_steer_manifest_v1"
    assert SHEAF_STEER_SUMMARY_SCHEMA_VERSION == "exp17d_sheaf_steer_summary_v1"

    # Stage 1 runner: ZERO bare asserts, ZERO pickle, ZERO top-level torch/transformers imports.
    run_src = STAGE1_RUN_PATH.read_text(encoding="utf-8")
    run_tree = ast.parse(run_src, filename=str(STAGE1_RUN_PATH))
    assert len([n for n in ast.walk(run_tree) if isinstance(n, ast.Assert)]) == 0
    for node in ast.walk(run_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "pickle"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "pickle"

    for top_node in run_tree.body:
        if isinstance(top_node, ast.Import):
            for alias in top_node.names:
                assert alias.name.split(".")[0] not in ("torch", "transformers")
        elif isinstance(top_node, ast.ImportFrom) and top_node.module:
            assert top_node.module.split(".")[0] not in ("torch", "transformers")


# ---------------------------------------------------------------------------
# 2. Pre-GPU Full 16-Scenario CPU Feasibility Gate on Real exp17 Shards
# ---------------------------------------------------------------------------


def test_real_exp17_full_16_scenarios_steering_plan_feasibility() -> None:
    if not (REAL_EXP17_ACT_DIR / "manifest.json").is_file():
        pytest.skip("Real exp17 activation shards not present in artifacts/.")

    full_suite = build_exp17_scenarios(n_anchors=160, quick=False, seed=17000)
    primary = [
        sc
        for sc in full_suite
        if classify_scenario_pool(sc)["pool"] == "primary_state_normal"
    ]
    assert len(primary) == 16

    cfg = SheafSteerConfig()
    acts_by_sc, _sig = load_exp17_activations_for_scenarios(
        REAL_EXP17_ACT_DIR,
        DEFAULT_MODELS,
        primary,
        depths=(cfg.layer0_depth_pct, cfg.analysis_depth_pct),
    )
    body_families = {m.body_id: m.family for m in DEFAULT_MODELS}

    total_edges = 0
    target_body = DEFAULT_MODELS[0].body_id
    donor_bodies = [m.body_id for m in DEFAULT_MODELS[1:]]

    for sc in primary:
        plan = build_scenario_steering_plan(
            sc,
            acts_by_sc[sc.scenario_id],
            target_body,
            donor_bodies,
            body_families=body_families,
            config=cfg,
            seed=0,
        )
        hyg = plan["hygiene"]
        assert hyg["max_group_overlap_ratio"] == 0.0
        assert hyg["min_train_edge_coverage_s2s"] == 1.0
        n_edges = int(hyg["n_edges"])
        total_edges += n_edges

        # Subspace orthogonality check: ||(I - V_k V_k^T) delta_h||_F <= 1e-9.
        v_by_fold = plan["v_basis_k_by_fold"]
        edge_folds = plan["edge_fold_indices"]
        subspace_conds = [
            "self_sheaf",
            "oracle_subspace_k8",
            "rewired_action_null",
            "norm_matched_random",
        ] + [f"cross_arch_transfer__{d}" for d in donor_bodies]

        for cond in subspace_conds:
            deltas = plan["mode_a_deltas"][cond]
            assert bool(np.all(np.isfinite(deltas)))
            for f_idx, v_k in enumerate(v_by_fold):
                mask = edge_folds == f_idx
                if not bool(np.any(mask)):
                    continue
                d_sub = deltas[mask]
                proj = (d_sub @ v_k) @ v_k.T
                orth_err = float(np.linalg.norm(d_sub - proj, ord="fro"))
                assert orth_err <= 1e-9, (
                    f"{sc.scenario_id} {cond} fold {f_idx} subspace leak {orth_err:.3e}"
                )

        # Exact norm matching for norm_matched_random vs self_sheaf.
        norms_rand = np.linalg.norm(plan["mode_a_deltas"]["norm_matched_random"], axis=1)
        norms_self = np.linalg.norm(plan["mode_a_deltas"]["self_sheaf"], axis=1)
        assert float(np.max(np.abs(norms_rand - norms_self))) <= 1e-9

        # All deltas finite across all modes.
        for dmap in (
            plan["mode_a_deltas"],
            plan["mode_a2s_deltas"],
            plan["mode_b_deltas"],
        ):
            for arr in dmap.values():
                assert bool(np.all(np.isfinite(arr)))

    assert total_edges == 862


# ---------------------------------------------------------------------------
# 3. Real PyTorch Tiny-Model Tail-Forward vs Full-Hook Bit-Exactness Tests
# ---------------------------------------------------------------------------


def test_pytorch_tiny_transformer_and_mamba_tail_vs_full_hook_bit_exactness() -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)

    class _TinyTransformerBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(dim)
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)
            self.ln2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor]:
            x = self.ln1(hidden_states)
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            if position_embeddings is not None:
                cos_p, sin_p = position_embeddings
                q = q * cos_p + torch.roll(q, shifts=1, dims=-1) * sin_p
                k = k * cos_p + torch.roll(k, shifts=1, dims=-1) * sin_p
            bsz, seq_len, dim = q.shape
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(dim))
            causal = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=q.device),
                diagonal=1,
            )
            scores = scores + causal.unsqueeze(0)
            if attention_mask is not None:
                pad_mask = (attention_mask == 0).unsqueeze(1)
                scores = scores.masked_fill(pad_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            h = hidden_states + self.o_proj(torch.matmul(attn, v))
            h = h + self.mlp(self.ln2(h))
            return (h,)

    class _TinyTransformerInner(nn.Module):
        def __init__(self, vocab: int, dim: int, n_layers: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.layers = nn.ModuleList([_TinyTransformerBlock(dim) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(dim)

    class _TinyTransformerCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, n_layers: int = 4) -> None:
            super().__init__()
            self.model = _TinyTransformerInner(vocab, dim, n_layers)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            h = self.model.embed(input_ids)
            seq_len = h.shape[1]
            pos = torch.arange(seq_len, device=h.device, dtype=h.dtype).unsqueeze(0).unsqueeze(-1)
            pos_emb = (torch.cos(pos * 0.1), torch.sin(pos * 0.1))
            for layer in self.model.layers:
                h = layer(
                    h,
                    attention_mask=attention_mask,
                    position_embeddings=pos_emb,
                )[0]
            h = self.model.norm(h)
            logits = self.lm_head(h)
            return SimpleNamespace(logits=logits)

    class _TinyMambaBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.in_proj = nn.Linear(dim, dim, bias=False)
            # Causal depthwise conv1d (kernel_size=3, left-padded by 2).
            self.conv1d = nn.Conv1d(dim, dim, kernel_size=3, groups=dim, padding=2)
            self.out_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            x = self.in_proj(self.norm(hidden_states))
            seq_len = x.shape[1]
            c = self.conv1d(x.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
            return hidden_states + self.out_proj(nn.functional.silu(c))

    class _TinyMambaBackbone(nn.Module):
        def __init__(self, vocab: int, dim: int, n_layers: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.layers = nn.ModuleList([_TinyMambaBlock(dim) for _ in range(n_layers)])
            self.norm_f = nn.LayerNorm(dim)

    class _TinyMambaCausalLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, n_layers: int = 4) -> None:
            super().__init__()
            self.backbone = _TinyMambaBackbone(vocab, dim, n_layers)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            h = self.backbone.embed(input_ids)
            for layer in self.backbone.layers:
                h = layer(h)
            h = self.backbone.norm_f(h)
            logits = self.lm_head(h)
            return SimpleNamespace(logits=logits)

    # Strictly right-padded variable-length batch (lengths 3, 5, 4 in T=6).
    input_ids = torch.tensor(
        [
            [2, 5, 9, 0, 0, 0],
            [3, 7, 1, 8, 4, 0],
            [6, 2, 11, 13, 0, 0],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 0, 0],
        ],
        dtype=torch.long,
    )
    delta_h = torch.randn((3, 16), dtype=torch.float32) * 0.5
    batch_idx = torch.tensor([0, 1, 2], dtype=torch.long)
    last_idx = attention_mask.sum(dim=1) - 1

    for model, expected_style in (
        (_TinyTransformerCausalLM(), "model_layers"),
        (_TinyMambaCausalLM(), "backbone_layers"),
    ):
        model.eval()
        comp = resolve_causal_lm_tail_components(model)
        assert comp["arch_style"] == expected_style
        l_idx = 2  # inject at input to layers[2]
        target_layer = comp["layers"][l_idx]
        tail_layers = comp["layers"][l_idx:]

        fwd_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": False,
            "use_cache": False,
            "return_dict": True,
        }
        cap = capture_layer_input_and_base_logits(
            model, target_layer, fwd_kwargs, attention_mask
        )

        # Verify both alpha=0.0 and alpha=1.0 match full-model forward pre-hook to < 1e-5.
        for alpha in (0.0, 1.0):
            h_steered = cap["h_in"].clone()
            h_steered[batch_idx, last_idx, :] += alpha * delta_h
            with torch.inference_mode():
                tail_logits = run_tail_forward(
                    tail_layers,
                    comp["norm"],
                    comp["lm_head"],
                    h_steered,
                    cap["extra_args"],
                    cap["extra_kwargs"],
                    attention_mask=attention_mask,
                    h_in_as_kwarg=bool(cap["h_in_as_kwarg"]),
                )
            full_logits = run_full_model_with_hook(
                model,
                target_layer,
                fwd_kwargs,
                attention_mask,
                delta_h,
                alpha=alpha,
            )
            diff = float(torch.max(torch.abs(tail_logits - full_logits)).item())
            assert diff < 1e-5, f"{expected_style} alpha={alpha} diff={diff:.3e}"

            if alpha == 0.0:
                base_diff = float(
                    torch.max(torch.abs(tail_logits - cap["base_logits_fp32"])).item()
                )
                assert base_diff < 1e-5
            else:
                # Steering must genuinely move logits at last_nonpad.
                move = float(
                    torch.max(torch.abs(tail_logits - cap["base_logits_fp32"])).item()
                )
                assert move > 1e-3

        # Verify modifying only last_nonpad leaves earlier token positions untouched.
        captured_after: dict[str, torch.Tensor] = {}

        def _record_after_hook(_m: Any, _args: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured_after["h_out"] = t.detach().clone()

        h_rec_base = target_layer.register_forward_hook(_record_after_hook)
        with torch.inference_mode():
            _ = model(**fwd_kwargs)
        h_rec_base.remove()
        base_h_out = captured_after["h_out"].clone()

        h_rec_steer = target_layer.register_forward_hook(_record_after_hook)
        _ = run_full_model_with_hook(
            model, target_layer, fwd_kwargs, attention_mask, delta_h, alpha=1.0
        )
        h_rec_steer.remove()
        steered_h_out = captured_after["h_out"]

        for b_i in range(3):
            li = int(last_idx[b_i].item())
            if li > 0:
                earlier_diff = float(
                    torch.max(torch.abs(steered_h_out[b_i, :li] - base_h_out[b_i, :li])).item()
                )
                assert earlier_diff == 0.0, (
                    f"{expected_style} row {b_i} leaked perturbation to earlier tokens: {earlier_diff:.3e}"
                )

    # Automatic fallback test when tail-forward raises an error.
    class _FailingTailLayer(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.fail_on_call = False

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            if self.fail_on_call:
                raise RuntimeError("Simulated tail-forward incompatibility")
            return self.inner(*args, **kwargs)

    class _DummyTokenizer:
        def __call__(self, prompts: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            b = len(prompts)
            ids = input_ids[:b]
            mask = attention_mask[:b]
            return {"input_ids": ids, "attention_mask": mask}

    m_fb = _TinyMambaCausalLM()
    m_fb.eval()
    comp_fb = resolve_causal_lm_tail_components(m_fb)
    cap_fb = capture_layer_input_and_base_logits(
        m_fb, comp_fb["layers"][2], {"input_ids": input_ids[:2]}, attention_mask[:2]
    )
    h_ref_np = np.zeros((4, 16), dtype=np.float64)
    from experiments.exp17_llm_extract import select_last_nonpad_positions

    h_last_ref = select_last_nonpad_positions(cap_fb["h_in"], attention_mask[:2]).numpy()
    h_ref_np[0] = h_last_ref[0]
    h_ref_np[1] = h_last_ref[1]

    # Replace layers[3] inside tail_comp only (NOT in model.backbone.layers!) with a failing stub
    # so run_tail_forward fails cleanly while full-model hook succeeds!
    broken_comp = dict(comp_fb)
    broken_layers = list(comp_fb["layers"])
    failing_stub = _FailingTailLayer(broken_layers[3])
    failing_stub.fail_on_call = True
    broken_layers[3] = failing_stub
    broken_comp["layers"] = broken_layers

    res_fb = _evaluate_hf_mode_batches(
        model=m_fb,
        tokenizer=_DummyTokenizer(),
        tail_comp=broken_comp,
        l_idx=2,
        prompts_text=["p0", "p1"],
        prompt_anchors=np.array([0, 1], dtype=np.int64),
        x_tgt_d75=h_ref_np,
        deltas_by_cond={"self_sheaf": delta_h[:2].numpy().astype(np.float64)},
        schedule=[("no_intervention", 0.0), ("self_sheaf", 1.0)],
        cand_token_ids=[1, 2, 3, 4],
        batch_size=2,
        device=torch.device("cpu"),
        model_dtype=torch.float32,
        dtype_label="float32",
        accepts_attention_mask=True,
        accepts_use_cache=True,
        accepts_return_dict=True,
        hook_tol=1e-4,
        use_fallback_hook=False,
        verified_hook=False,
    )
    assert res_fb["use_fallback_hook"] is True
    assert res_fb["verified_hook"] is True
    assert res_fb["max_hook_diff"] < 1e-5
    assert res_fb["min_shard_cos"] > 0.99999

    # Verify out-degree-0 missing base anchor native accuracy helper evaluates logits directly.
    base_logits_2 = cap_fb["base_logits_fp32"]
    cand_ids_2 = [1, 2, 3, 4]
    expected_top_2 = [
        int(torch.argmax(base_logits_2[i, cand_ids_2]).item()) for i in range(2)
    ]
    miss_corr = _evaluate_hf_missing_base_anchors(
        model=m_fb,
        tokenizer=_DummyTokenizer(),
        prompts_text=["p0", "p1"],
        true_cand_indices=expected_top_2,
        cand_token_ids=cand_ids_2,
        batch_size=2,
        device=torch.device("cpu"),
        model_dtype=torch.float32,
        accepts_attention_mask=True,
        accepts_use_cache=True,
        accepts_return_dict=True,
    )
    assert miss_corr == [1.0, 1.0]

    # Auto-alignment test: when frozen shard matches layers[3] (Mamba post-layer convention)
    # while nominal_l_idx=2, resolve_aligned_injection_layer_index must shift to l_idx=3 (+1).
    cap_l3 = capture_layer_input_and_base_logits(
        m_fb, comp_fb["layers"][3], {"input_ids": input_ids[:2]}, attention_mask[:2]
    )
    h_ref_l3 = np.zeros((4, 16), dtype=np.float64)
    h_last_l3 = select_last_nonpad_positions(cap_l3["h_in"], attention_mask[:2]).numpy()
    h_ref_l3[0] = h_last_l3[0]
    h_ref_l3[1] = h_last_l3[1]

    align_same = resolve_aligned_injection_layer_index(
        model=m_fb,
        tokenizer=_DummyTokenizer(),
        tail_comp=comp_fb,
        nominal_l_idx=2,
        prompts_text=["p0", "p1"],
        prompt_anchors=np.array([0, 1], dtype=np.int64),
        x_tgt_d75=h_ref_np,
        device=torch.device("cpu"),
        model_dtype=torch.float32,
        dtype_label="float32",
        accepts_attention_mask=True,
        accepts_use_cache=True,
        accepts_return_dict=True,
    )
    assert align_same["l_idx"] == 2
    assert align_same["offset"] == 0
    assert align_same["min_cos"] > 0.99999

    align_mamba_shift = resolve_aligned_injection_layer_index(
        model=m_fb,
        tokenizer=_DummyTokenizer(),
        tail_comp=comp_fb,
        nominal_l_idx=2,
        prompts_text=["p0", "p1"],
        prompt_anchors=np.array([0, 1], dtype=np.int64),
        x_tgt_d75=h_ref_l3,
        device=torch.device("cpu"),
        model_dtype=torch.float32,
        dtype_label="float32",
        accepts_attention_mask=True,
        accepts_use_cache=True,
        accepts_return_dict=True,
    )
    assert align_mamba_shift["l_idx"] == 3
    assert align_mamba_shift["offset"] == 1
    assert align_mamba_shift["min_cos"] > 0.99999
    assert align_mamba_shift["probe_scores"][2] < 0.999


# ---------------------------------------------------------------------------
# 4. Adversarial Distortions (+500 Anisotropy, +100 Action Offset) & Extreme Scales
# ---------------------------------------------------------------------------


def test_steering_plan_adversarial_distortions_and_extreme_scales() -> None:
    sc = select_steer_scenarios_for_mode("quick", seed=17000)[0]
    rng = np.random.default_rng(77)
    n = sc.n_anchors
    dims = {"body_a": 32, "body_b": 48}

    base_acts: dict[str, dict[float, np.ndarray]] = {}
    for bid, d in dims.items():
        base_acts[bid] = {
            0.0: rng.normal(0.0, 1.0, size=(n, d)),
            75.0: rng.normal(0.0, 1.0, size=(n, d)),
        }

    cfg = SheafSteerConfig(stalk_dim=8, alt_stalk_dim=12, seed=5)
    plan_ref = build_scenario_steering_plan(
        sc,
        base_acts,
        "body_a",
        ["body_b"],
        body_families={"body_a": "transformer", "body_b": "ssm"},
        config=cfg,
        seed=5,
    )

    # Apply +500 anisotropy offset on base states and +100 distinct per-action lexical offsets on action anchors!
    distorted_acts: dict[str, dict[float, np.ndarray]] = {}
    action_shifts_a = [rng.normal(0.0, 1.0, size=(dims["body_a"],)) * 100.0 for _ in range(4)]
    aniso_a = rng.normal(0.0, 1.0, size=(dims["body_a"],))
    aniso_a = (aniso_a / float(np.linalg.norm(aniso_a))) * 500.0
    aniso_b = rng.normal(0.0, 1.0, size=(dims["body_b"],))
    aniso_b = (aniso_b / float(np.linalg.norm(aniso_b))) * 500.0

    for bid in ("body_a", "body_b"):
        aniso = aniso_a if bid == "body_a" else aniso_b
        x75 = base_acts[bid][75.0] + aniso[None, :]
        if bid == "body_a":
            for idx, pr in enumerate(sc.prompts):
                if pr.action_idx is not None:
                    x75[idx] = x75[idx] + action_shifts_a[int(pr.action_idx)]
        distorted_acts[bid] = {
            0.0: base_acts[bid][0.0] + aniso[None, :],
            75.0: x75,
        }

    plan_dist = build_scenario_steering_plan(
        sc,
        distorted_acts,
        "body_a",
        ["body_b"],
        body_families={"body_a": "transformer", "body_b": "ssm"},
        config=cfg,
        seed=5,
    )

    # Mode A deltas must be strictly invariant to +500 global shift & +100 action-anchor offsets!
    for cond in ("self_sheaf", "cross_arch_transfer__body_b", "oracle_subspace_k8"):
        err = float(
            np.max(np.abs(plan_dist["mode_a_deltas"][cond] - plan_ref["mode_a_deltas"][cond]))
        )
        assert err < 1e-8, f"Mode A {cond} drifted under +500/+100 shift: {err:.3e}"

    # Mode B Formula B2 post-intervention vector (h_act + delta_h_B2) must be shifted ONLY by +aniso_a
    # (exact cancellation of +100 per-action lexical offset!).
    mb_anc = plan_ref["mode_b_prompt_anchors"]
    post_ref = base_acts["body_a"][75.0][mb_anc] + plan_ref["mode_b_deltas"]["self_sheaf_repair"]
    post_dist = (
        distorted_acts["body_a"][75.0][mb_anc]
        + plan_dist["mode_b_deltas"]["self_sheaf_repair"]
    )
    b2_err = float(np.max(np.abs((post_dist - aniso_a[None, :]) - post_ref)))
    assert b2_err < 1e-8, f"Mode B Formula B2 failed lexical offset cancellation: {b2_err:.3e}"

    # Extreme scales (1e-4 and 1e4): finite outputs & exact scale equivariance of delta_h.
    for scale in (1e-4, 1e4):
        scaled_acts = {
            bid: {d: arr * scale for d, arr in dmap.items()}
            for bid, dmap in base_acts.items()
        }
        plan_sc = build_scenario_steering_plan(
            sc,
            scaled_acts,
            "body_a",
            ["body_b"],
            body_families={"body_a": "transformer", "body_b": "ssm"},
            config=cfg,
            seed=5,
        )
        for cond in ("self_sheaf", "cross_arch_transfer__body_b", "rewired_action_null"):
            arr_sc = plan_sc["mode_a_deltas"][cond]
            assert bool(np.all(np.isfinite(arr_sc)))
            rel_err = float(
                np.max(np.abs((arr_sc / scale) - plan_ref["mode_a_deltas"][cond]))
            )
            assert rel_err < 1e-8, f"Scale {scale} equivariance err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 5. Config-Signature OFAT Mutation & --resume Cache Hit / Invalidation
# ---------------------------------------------------------------------------


def test_config_signature_ofat_and_resume_cache_hit_and_invalidation(
    tmp_path: Path,
) -> None:
    scs = select_steer_scenarios_for_mode("quick", seed=17000)
    base_cfg = SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=True, seed=17000)
    base_sig = compute_steer_config_signature(
        models=DEFAULT_MODELS,
        scenarios=scs,
        config=base_cfg,
        mode="quick",
        seed=17000,
        mock_models=True,
        bf16=False,
        force_full_hook=False,
        exp17_config_signature="mock_sig",
    )
    assert len(base_sig) == 64

    mutated_configs = [
        SheafSteerConfig(stalk_dim=6, primary_alpha=1.0, include_two_step=True, seed=17000),
        SheafSteerConfig(stalk_dim=8, primary_alpha=1.5, include_two_step=True, seed=17000),
        SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=False, seed=17000),
        SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=True, seed=17001),
    ]
    for m_cfg in mutated_configs:
        m_sig = compute_steer_config_signature(
            models=DEFAULT_MODELS,
            scenarios=scs,
            config=m_cfg,
            mode="quick",
            seed=m_cfg.seed,
            mock_models=True,
            bf16=False,
            force_full_hook=False,
            exp17_config_signature="mock_sig",
        )
        assert m_sig != base_sig

    # Run 1: fresh execution writes 3 models x 2 scenarios = 6 shards.
    out_dir = tmp_path / "resume_test"
    m1 = run_sheaf_steer_stage1(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        resume=False,
        seed=17000,
    )
    assert m1["aggregate_stats"]["total_executed"] == 6
    assert m1["aggregate_stats"]["total_cache_hits"] == 0

    # Run 2: identical signature with --resume hits 100% of cached shards.
    m2 = run_sheaf_steer_stage1(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        resume=True,
        seed=17000,
    )
    assert m2["config_signature"] == m1["config_signature"]
    assert m2["aggregate_stats"]["total_cache_hits"] == 6
    assert m2["aggregate_stats"]["total_executed"] == 0

    # Run 3: mutating stalk_dim invalidates cache and re-runs all 6 shards.
    m3 = run_sheaf_steer_stage1(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        stalk_dim=6,
        resume=True,
        seed=17000,
    )
    assert m3["config_signature"] != m1["config_signature"]
    assert m3["aggregate_stats"]["total_cache_hits"] == 0
    assert m3["aggregate_stats"]["total_executed"] == 6


# ---------------------------------------------------------------------------
# 6. OFAT Parameter Wiring (stalk_dim, primary_alpha, include_two_step, seed)
# ---------------------------------------------------------------------------


def test_ofat_parameter_wiring() -> None:
    sc = select_steer_scenarios_for_mode("quick", seed=17000)[0]
    rng = np.random.default_rng(19)
    n = sc.n_anchors
    acts = {
        "m1": {0.0: rng.normal(size=(n, 32)), 75.0: rng.normal(size=(n, 32))},
        "m2": {0.0: rng.normal(size=(n, 40)), 75.0: rng.normal(size=(n, 40))},
    }
    fams = {"m1": "transformer", "m2": "ssm"}

    p_base = build_scenario_steering_plan(
        sc, acts, "m1", ["m2"], body_families=fams, config=SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=True, seed=0)
    )
    p_k6 = build_scenario_steering_plan(
        sc, acts, "m1", ["m2"], body_families=fams, config=SheafSteerConfig(stalk_dim=6, primary_alpha=1.0, include_two_step=True, seed=0)
    )
    p_a15 = build_scenario_steering_plan(
        sc, acts, "m1", ["m2"], body_families=fams, config=SheafSteerConfig(stalk_dim=8, primary_alpha=1.5, include_two_step=True, seed=0)
    )
    p_no2s = build_scenario_steering_plan(
        sc, acts, "m1", ["m2"], body_families=fams, config=SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=False, seed=0)
    )
    p_seed9 = build_scenario_steering_plan(
        sc, acts, "m1", ["m2"], body_families=fams, config=SheafSteerConfig(stalk_dim=8, primary_alpha=1.0, include_two_step=True, seed=9)
    )

    assert float(np.max(np.abs(p_k6["mode_a_deltas"]["self_sheaf"] - p_base["mode_a_deltas"]["self_sheaf"]))) > 1e-4
    assert ("oracle_subspace_k8", 1.5) in p_a15["mode_a_schedule"]
    assert ("oracle_subspace_k8", 1.0) in p_base["mode_a_schedule"]
    assert len(p_base["mode_a2s_schedule"]) > 0
    assert len(p_no2s["mode_a2s_schedule"]) == 0
    assert p_no2s["hygiene"]["n_two_step_paths"] == 0
    assert float(np.max(np.abs(p_seed9["mode_a_deltas"]["self_sheaf"] - p_base["mode_a_deltas"]["self_sheaf"]))) > 1e-4


# ---------------------------------------------------------------------------
# 7. All 4 Pre-Registered Gate Verdict Branches (STRONG_GO, PARTIAL_GO, PIVOT, INVALID)
# ---------------------------------------------------------------------------


def _make_synthetic_aggregated(
    *,
    hook_diff: float = 1e-6,
    shard_cos: float = 0.9999,
    oracle_mf: float = 1.5,
    oracle_acc: float = 0.85,
    self_mf: float = 1.1,
    self_acc: float = 0.72,
    xarch_mf: float = 0.95,
    xarch_acc: float = 0.68,
    b_self_acc: float = 0.70,
    b_xarch_acc: float = 0.65,
    b_xarch_lpg: float = 0.85,
    ent_shift: float = 0.25,
) -> dict[str, Any]:
    def _m(mf: float, flip_acc: float, acc: float = 0.5, lpg: float = 0.0, es: float = 0.2) -> dict[str, float]:
        return {
            "target_cand_acc": acc,
            "flip_target_cand_acc": flip_acc,
            "base_cand_acc": 0.2,
            "flip_base_cand_acc": 0.2,
            "target_logprob_mean": -1.0,
            "target_logprob_gain": lpg,
            "margin_flip_all": mf,
            "margin_flip": mf,
            "mean_entropy": 1.0,
            "entropy_shift_abs": es,
            "mean_cand_kl_vs_base": 0.1,
        }

    mode_a = {
        "no_intervention": _m(0.0, 0.15, acc=0.25, es=0.0),
        "oracle_subspace_k8": _m(oracle_mf, oracle_acc, acc=0.88),
        "self_sheaf": _m(self_mf, self_acc, acc=0.75, es=ent_shift),
        "cross_arch_transfer": _m(xarch_mf, xarch_acc, acc=0.70, es=ent_shift),
        "unaligned_donor": _m(0.02, 0.16),
        "shuffled_gauge_null": _m(0.01, 0.15),
        "rewired_action_null": _m(-0.10, 0.12),
        "norm_matched_random": _m(0.03, 0.16),
        "layer0_donor_transfer": _m(0.04, 0.17),
    }
    mode_b = {
        "no_intervention": _m(0.0, 0.25, acc=0.25, lpg=0.0, es=0.0),
        "mean_shift_only": _m(0.05, 0.30, acc=0.30, lpg=0.05, es=0.1),
        "rewired_action_null_repair": _m(-0.10, 0.20, acc=0.20, lpg=-0.15, es=0.2),
        "self_sheaf_repair": _m(0.90, b_self_acc, acc=b_self_acc, lpg=0.90, es=ent_shift),
        "cross_arch_transfer_repair": _m(0.80, b_xarch_acc, acc=b_xarch_acc, lpg=b_xarch_lpg, es=ent_shift),
    }
    return {
        "hygiene": {
            "n_primary_scenarios": 16,
            "n_excluded_scenarios": 0,
            "n_bodies": 3,
            "max_group_overlap_ratio": 0.0,
            "min_train_edge_coverage_s2s": 1.0,
            "max_hook_logit_abs_diff": hook_diff,
            "min_shard_cosine": shard_cos,
            "any_low_precision_dtype": False,
            "all_metrics_finite": True,
        },
        "mode_a": mode_a,
        "mode_a_by_group": {
            "cross_family": dict(mode_a),
            "ssm_to_transformer": dict(mode_a),
            "transformer_to_ssm": dict(mode_a),
        },
        "mode_b": mode_b,
    }


def test_evaluate_exp17d_gates_all_four_verdict_branches() -> None:
    # 1. STRONG_GO
    res_strong = evaluate_exp17d_gates(_make_synthetic_aggregated())
    assert res_strong["verdict"] == "STRONG_GO"
    assert res_strong["n_scientific_gates_passed"] == 4
    assert all(g["passed"] for g in res_strong["gates"].values())

    # 2. PARTIAL_GO (G2 passes, G3/G4/G5 fail because cross-arch transfer fails)
    res_partial = evaluate_exp17d_gates(
        _make_synthetic_aggregated(
            xarch_mf=-0.2, xarch_acc=0.10, b_xarch_acc=0.20, b_xarch_lpg=-0.1
        )
    )
    assert res_partial["verdict"] == "PARTIAL_GO"
    assert res_partial["gates"]["E17D-G1"]["passed"] is True
    assert res_partial["gates"]["E17D-G2"]["passed"] is True
    assert res_partial["gates"]["E17D-G3"]["passed"] is False

    # 3. PIVOT (G1 passes, all scientific gates G2..G5 fail)
    res_pivot = evaluate_exp17d_gates(
        _make_synthetic_aggregated(
            self_mf=-0.2,
            self_acc=0.10,
            xarch_mf=-0.2,
            xarch_acc=0.10,
            b_self_acc=0.20,
            b_xarch_acc=0.20,
            b_xarch_lpg=-0.2,
            ent_shift=2.5,
        )
    )
    assert res_pivot["verdict"] == "PIVOT"
    assert res_pivot["gates"]["E17D-G1"]["passed"] is True
    assert res_pivot["n_scientific_gates_passed"] == 0

    # 4a. INVALID via E17D-G1 hook-diff failure
    res_inv_hook = evaluate_exp17d_gates(_make_synthetic_aggregated(hook_diff=1e-2))
    assert res_inv_hook["verdict"] == "INVALID"
    assert res_inv_hook["gates"]["E17D-G1"]["passed"] is False
    assert res_inv_hook["gates"]["E17D-G1"]["checks"]["hook_logit_diff_within_tol"] is False

    # 4b. INVALID via E17D-G1 shard-cosine failure
    res_inv_cos = evaluate_exp17d_gates(_make_synthetic_aggregated(shard_cos=0.95))
    assert res_inv_cos["verdict"] == "INVALID"
    assert res_inv_cos["gates"]["E17D-G1"]["checks"]["shard_cosine_within_tol"] is False

    # 4c. INVALID via E17D-G1 oracle-sanity failure
    res_inv_oracle = evaluate_exp17d_gates(
        _make_synthetic_aggregated(oracle_mf=-0.1, oracle_acc=0.10)
    )
    assert res_inv_oracle["verdict"] == "INVALID"
    assert res_inv_oracle["gates"]["E17D-G1"]["checks"]["oracle_subspace_positive_margin_flip"] is False


# ---------------------------------------------------------------------------
# 8. End-to-End --mock-models --mode quick Stage 1 -> Stage 2 Smoke Test
# ---------------------------------------------------------------------------


def test_e2e_mock_quick_stage1_to_stage2_aggregation_strong_go(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17d_e2e_mock"
    manifest = run_sheaf_steer_stage1(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        resume=False,
        seed=17000,
    )
    assert manifest["schema_version"] == SHEAF_STEER_MANIFEST_SCHEMA_VERSION
    shards_root = out_dir / "steer_shards"
    assert (shards_root / "manifest.json").is_file()

    # Load all written shards via load_activation_bundle and aggregate via Stage 2.
    scenarios = select_steer_scenarios_for_mode("quick", seed=17000)
    shards_by_body_sc: dict[str, dict[str, dict[str, Any]]] = {}
    body_families = {m.body_id: m.family for m in DEFAULT_MODELS}

    for body_id, sc_files in manifest["files"].items():
        shards_by_body_sc[body_id] = {}
        for sc_id, rel in sc_files.items():
            tensors, meta = load_activation_bundle(
                shards_root / rel["safetensors"],
                metadata_path=shards_root / rel["metadata"],
                expected_config_signature=manifest["config_signature"],
            )
            shards_by_body_sc[body_id][sc_id] = {"tensors": tensors, "metadata": meta}

    summary = aggregate_steer_shards(
        scenarios,
        shards_by_body_sc,
        body_families=body_families,
        config=SheafSteerConfig(seed=17000),
    )

    # Strict JSON roundtrip (allow_nan=False).
    sum_path = save_json_atomic(out_dir / "summary.json", summary)
    loaded_sum = load_json_strict(sum_path)
    assert loaded_sum["schema_version"] == SHEAF_STEER_SUMMARY_SCHEMA_VERSION

    hyg = loaded_sum["hygiene"]
    assert hyg["max_group_overlap_ratio"] == 0.0
    assert hyg["min_train_edge_coverage_s2s"] == 1.0
    assert hyg["max_hook_logit_abs_diff"] == 0.0
    assert hyg["min_shard_cosine"] == 1.0
    assert hyg["all_metrics_finite"] is True

    # Planted signal achieves STRONG_GO with all 5 pre-registered gates passing!
    gates = loaded_sum["gates"]
    assert gates["verdict"] == "STRONG_GO", f"Unexpected gate failure: {gates}"
    for gid in ("E17D-G1", "E17D-G2", "E17D-G3", "E17D-G4", "E17D-G5"):
        assert gates["gates"][gid]["passed"] is True, (
            f"Gate {gid} failed: {gates['gates'][gid]}"
        )

    # Verify both cross-family directions are populated dynamically.
    assert "ssm_to_transformer" in loaded_sum["mode_a_by_group"]
    assert "transformer_to_ssm" in loaded_sum["mode_a_by_group"]
    assert "commutative" in loaded_sum["mode_a_by_algebra"]
    assert "noncommutative" in loaded_sum["mode_a_by_algebra"]
    assert len(loaded_sum["mode_a2s"]) > 0
    assert len(loaded_sum["mode_a_alpha_sweep"]["cross_arch_transfer"]) == 4

    # Verify metric helper directly on known zero-shift baseline.
    lp0 = np.array([[-0.2, -1.5, -2.0], [-1.8, -0.3, -1.4]], dtype=np.float64)
    ent0 = np.array([0.8, 0.9], dtype=np.float64)
    m_zero = compute_steer_condition_metrics(
        lp0,
        lp0,
        ent0,
        ent0,
        np.array([0, 1], dtype=np.int64),
        np.array([1, 0], dtype=np.int64),
        np.array([True, True], dtype=bool),
    )
    assert m_zero["margin_flip"] == 0.0
    assert m_zero["entropy_shift_abs"] == 0.0
    assert m_zero["mean_cand_kl_vs_base"] == 0.0
    assert alpha_to_tag(1.0) == "1p0"

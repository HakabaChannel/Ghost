"""Contract, AST isolation, Layer-0 embedding stub, steering null, and E2E tests for Phase 2 follow-up (M2)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.eval.stats_audit import compute_true_push_from_cand_lp
from ghost.probe import (
    SheafSteerConfig,
    aggregate_steer_shards,
    build_scenario_steering_plan,
    load_activation_bundle,
    load_json_strict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_extract.py"
STEER_RUN_SCRIPT = REPO_ROOT / "experiments" / "exp17d_sheaf_steer_run.py"
PHASE2_RUNNER_SCRIPT = REPO_ROOT / "experiments" / "exp17_phase2_followup_runner.py"
PHASE2_NOTEBOOK = REPO_ROOT / "notebooks" / "exp17_phase2_followup_colab.ipynb"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def extract_mod() -> Any:
    return _load_module(EXTRACT_SCRIPT, "exp17_llm_extract_p2_testmod")


@pytest.fixture(scope="module")
def steer_run_mod() -> Any:
    return _load_module(STEER_RUN_SCRIPT, "exp17d_sheaf_steer_run_p2_testmod")


@pytest.fixture(scope="module")
def runner_mod() -> Any:
    return _load_module(PHASE2_RUNNER_SCRIPT, "exp17_phase2_followup_runner_p2_testmod")


# ---------------------------------------------------------------------------
# 1. Static AST Isolation, Zero Bare Asserts, Zero Top-Level Torch, No Private Haar Import
# ---------------------------------------------------------------------------


def test_phase2_scripts_ast_isolation_and_no_private_imports() -> None:
    for script_path in (EXTRACT_SCRIPT, STEER_RUN_SCRIPT, PHASE2_RUNNER_SCRIPT):
        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(script_path))

        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Found bare assert in {script_path.name} at {bare_asserts}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "pickle"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "pickle"
                if script_path == STEER_RUN_SCRIPT and node.module == "ghost.core.sheaf":
                    imported_names = {alias.name for alias in node.names}
                    assert "_sample_haar_orthogonal" not in imported_names

        for top_stmt in tree.body:
            if isinstance(top_stmt, ast.Import):
                for alias in top_stmt.names:
                    assert alias.name.split(".")[0] not in ("torch", "transformers")
            elif isinstance(top_stmt, ast.ImportFrom) and top_stmt.module:
                assert top_stmt.module.split(".")[0] not in ("torch", "transformers")


# ---------------------------------------------------------------------------
# 2. True Layer-0 Embedding Resolution & Poisoned hidden_states[0] Detection
# ---------------------------------------------------------------------------


def test_resolve_input_embedding_module_order_and_failure(extract_mod: Any) -> None:
    class _WithGetInput:
        def get_input_embeddings(self) -> str:
            return "via_get_input_embeddings"

    class _MambaStyle:
        def __init__(self) -> None:
            self.backbone = types.SimpleNamespace(embeddings="via_backbone_embeddings")

    class _TransformerStyle:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(embed_tokens="via_model_embed_tokens")

    class _GPT2Style:
        def __init__(self) -> None:
            self.transformer = types.SimpleNamespace(wte="via_transformer_wte")

    class _StubStyle:
        def __init__(self) -> None:
            self.emb = "via_emb"

    class _BrokenModel:
        pass

    assert extract_mod.resolve_input_embedding_module(_WithGetInput()) == "via_get_input_embeddings"
    assert extract_mod.resolve_input_embedding_module(_MambaStyle()) == "via_backbone_embeddings"
    assert extract_mod.resolve_input_embedding_module(_TransformerStyle()) == "via_model_embed_tokens"
    assert extract_mod.resolve_input_embedding_module(_GPT2Style()) == "via_transformer_wte"
    assert extract_mod.resolve_input_embedding_module(_StubStyle()) == "via_emb"
    with pytest.raises(RuntimeError, match="Could not resolve input embedding module"):
        extract_mod.resolve_input_embedding_module(_BrokenModel())


def test_poisoned_hidden_states0_mamba_vs_clean_transformer_layer0_extraction(
    extract_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        pytest.skip("torch not installed")
    import torch
    from safetensors.numpy import load_file as st_load_file

    sc = extract_mod.select_scenarios_for_mode("pilot", seed=17000)[0]

    class _FastOffsetStubTokenizer:
        is_fast = True

        def __init__(self) -> None:
            self.padding_side = "left"
            self.pad_token = None
            self.eos_token = "<eos>"
            self.unk_token = None
            self._vocab: dict[str, int] = {}

        @classmethod
        def from_pretrained(cls, _repo_id: str) -> "_FastOffsetStubTokenizer":
            return cls()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == " ":
                return [249]
            if text not in self._vocab:
                self._vocab[text] = 180 + (len(self._vocab) % 60)
            return [self._vocab[text]]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " " if ids == [249] else "w"

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = False,
            return_offsets_mapping: bool = False,
        ) -> dict[str, Any]:
            assert self.padding_side == "right"
            seqs: list[list[int]] = []
            offs: list[list[tuple[int, int]]] = []
            for txt in texts:
                toks: list[int] = []
                tok_off: list[tuple[int, int]] = []
                pos = 0
                for chunk in txt.split(" "):
                    start = txt.find(chunk, pos)
                    end = start + len(chunk)
                    pos = end
                    tid = 1 + (sum((k + 1) * ord(ch) for k, ch in enumerate(chunk)) % 170)
                    toks.append(tid)
                    tok_off.append((start, end))
                seqs.append(toks)
                offs.append(tok_off)

            max_len = max(len(s) for s in seqs)
            input_ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            padded_offs: list[list[tuple[int, int]]] = []
            for i, (s, o) in enumerate(zip(seqs, offs)):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                attention_mask[i, : len(s)] = 1
                padded_offs.append(o + [(0, 0)] * (max_len - len(s)))

            out: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if return_offsets_mapping:
                out["offset_mapping"] = padded_offs
            return out

    class _PoisonedMambaStub(torch.nn.Module):
        def __init__(self, *, poison_hs0: bool) -> None:
            super().__init__()
            self.poison_hs0 = poison_hs0
            self.backbone = types.SimpleNamespace(embeddings=torch.nn.Embedding(256, 16))
            with torch.no_grad():
                g = torch.Generator().manual_seed(77)
                self.backbone.embeddings.weight.copy_(torch.randn(256, 16, generator=g))

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.backbone.embeddings

        @classmethod
        def from_pretrained(cls, repo_id: str, **_kw: Any) -> "_PoisonedMambaStub":
            return cls(poison_hs0=("poisoned" in repo_id))

        def forward(
            self,
            input_ids: torch.Tensor,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            x = self.backbone.embeddings(input_ids)
            h1 = torch.cumsum(x, dim=1) * 0.2
            h2 = torch.cumsum(h1, dim=1) * 0.2
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 256), dtype=x.dtype)
            logits[..., 180:240] = h2[..., 0:1]
            # Poison hidden_states[0] to simulate HF Mamba post-layers[0] contamination!
            hs0 = (h1 + 5.0 * torch.roll(x, shifts=3, dims=-1)) if self.poison_hs0 else x
            return types.SimpleNamespace(logits=logits, hidden_states=(hs0, h1, h2))

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _PoisonedMambaStub  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = _FastOffsetStubTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(
        extract_mod,
        "_resolve_torch_device_and_dtype",
        lambda torch_mod, *, device_arg, bf16: (torch_mod.device("cpu"), torch_mod.float32, "float32"),
    )

    m_poison = extract_mod.ModelSpec("poison_mamba", "stub/poisoned-mamba", "ssm")
    m_clean = extract_mod.ModelSpec("clean_tf", "stub/clean-tf", "transformer")

    res_p = extract_mod._extract_model_hf(
        m_poison,
        [sc],
        (0.0, 50.0, 100.0),
        activations_dir=tmp_path / "act_p",
        config_signature="p" * 64,
        batch_size=16,
        device_arg="cpu",
        bf16=False,
        resume=False,
        extract_layer0_controls=True,
    )
    res_c = extract_mod._extract_model_hf(
        m_clean,
        [sc],
        (0.0, 50.0, 100.0),
        activations_dir=tmp_path / "act_c",
        config_signature="c" * 64,
        batch_size=16,
        device_arg="cpu",
        bf16=False,
        resume=False,
        extract_layer0_controls=True,
    )
    assert res_p["model_summary"]["extracted_count"] == 1
    assert res_c["model_summary"]["extracted_count"] == 1

    meta_p = load_json_strict(tmp_path / "act_p" / "poison_mamba" / f"{sc.scenario_id}.json")
    meta_c = load_json_strict(tmp_path / "act_c" / "clean_tf" / f"{sc.scenario_id}.json")
    assert meta_p["layer0_source"] == "get_input_embeddings_v2"
    assert meta_p["l0_vs_hidden_states0_min_cos"] < 0.99
    assert meta_p["l0_vs_hidden_states0_max_abs_diff"] > 0.1
    assert meta_p["d0_pre_answer_max_std"] >= 0.0

    assert meta_c["l0_vs_hidden_states0_min_cos"] >= 0.99999
    assert meta_c["l0_vs_hidden_states0_max_abs_diff"] <= 1e-5

    # Because both models share the exact same embedding seed=77, emb__d0, emb__d0_query_clause,
    # and emb__d0_pre_answer MUST be bit-for-bit identical even though hidden_states[0] was poisoned!
    t_p = st_load_file(str(tmp_path / "act_p" / "poison_mamba" / f"{sc.scenario_id}.safetensors"))
    t_c = st_load_file(str(tmp_path / "act_c" / "clean_tf" / f"{sc.scenario_id}.safetensors"))
    for key in ("emb__d0", "emb__d0_query_clause", "emb__d0_pre_answer"):
        assert key in t_p and key in t_c
        assert t_p[key].shape == (sc.n_anchors, 16)
        assert np.allclose(t_p[key], t_c[key], atol=1e-6, rtol=1e-6)
    assert float(np.std(t_p["emb__d0"], axis=0).max()) > 1e-3
    assert float(np.std(t_p["emb__d0_query_clause"], axis=0).max()) > 1e-3

    # Also verify non-degenerate pre-answer separation when pre-Answer token varies.
    tok_fast = _FastOffsetStubTokenizer()
    tok_fast.padding_side = "right"
    var_prompts = [
        "Ex: a\nNow: Query state_0\nAnswer:",
        "Ex: a\nNow: Query state_1\nAnswer:",
        "Ex: a\nNow: Query state_2\nAnswer:",
    ]
    enc_var = tok_fast(var_prompts, return_offsets_mapping=True, padding=True)
    spans_var = extract_mod.locate_query_clause_token_spans(tok_fast, var_prompts)
    emb_var = np.random.default_rng(9).normal(size=(3, int(enc_var["input_ids"].shape[1]), 8))
    pa_var = extract_mod.select_layer0_pre_answer_token(
        emb_var, enc_var["attention_mask"].numpy(), spans_var
    )
    assert float(np.std(pa_var, axis=0).max()) > 1e-3


# ---------------------------------------------------------------------------
# 3. Layer-0 Control Span Locator & Pooling Invariants + Config Signature OFAT
# ---------------------------------------------------------------------------


def test_layer0_controls_pad_invariance_and_signature_ofat(extract_mod: Any) -> None:
    rng = np.random.default_rng(11)
    hs = np.full((3, 7, 8), np.nan, dtype=np.float64)
    mask = np.zeros((3, 7), dtype=np.int64)
    lengths = [4, 6, 3]
    for i, L in enumerate(lengths):
        hs[i, :L, :] = rng.normal(size=(L, 8))
        mask[i, :L] = 1
    spans = [(1, 3, 2), (2, 5, 4), (0, 2, 1)]

    qc = extract_mod.pool_layer0_query_clause_mean(hs, mask, spans)
    pa = extract_mod.select_layer0_pre_answer_token(hs, mask, spans)
    assert qc.shape == (3, 8)
    assert pa.shape == (3, 8)
    assert bool(np.all(np.isfinite(qc)))
    assert bool(np.all(np.isfinite(pa)))
    for i, (qs, qe, p_idx) in enumerate(spans):
        assert np.allclose(qc[i], np.mean(hs[i, qs:qe, :], axis=0))
        assert np.allclose(pa[i], hs[i, p_idx, :])

    # Slow fallback with empty/degenerate clamp must never return empty slice.
    class _TinySlowTok:
        def encode(self, _txt: str, add_special_tokens: bool = False) -> list[int]:
            return [1]

    spans_tiny = extract_mod.locate_query_clause_token_spans(
        _TinySlowTok(), ["Now: x\nAnswer:", "Now: y\nAnswer:"], lengths=[5, 1]
    )
    assert spans_tiny == [(0, 4, 3), (0, 1, 0)]

    # Rejects left-padding.
    with pytest.raises(ValueError, match="right-padded"):
        extract_mod.pool_layer0_query_clause_mean(
            np.zeros((2, 4, 4)),
            np.array([[0, 1, 1, 1], [1, 1, 1, 1]]),
            [(0, 2, 1), (0, 2, 1)],
        )

    # Signature OFAT for extract_layer0_controls and layer0_source.
    scs = extract_mod.select_scenarios_for_mode("pilot", seed=17000)
    s0 = extract_mod.compute_extraction_config_signature(
        models=extract_mod.DEFAULT_MODELS,
        depth_pcts=(0.0, 75.0),
        scenarios=scs,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
    )
    s_no_ctrl = extract_mod.compute_extraction_config_signature(
        models=extract_mod.DEFAULT_MODELS,
        depth_pcts=(0.0, 75.0),
        scenarios=scs,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
        extract_layer0_controls=False,
    )
    s_alt_src = extract_mod.compute_extraction_config_signature(
        models=extract_mod.DEFAULT_MODELS,
        depth_pcts=(0.0, 75.0),
        scenarios=scs,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
        layer0_source="legacy_hs0",
    )
    assert s_no_ctrl != s0
    assert s_alt_src != s0


# ---------------------------------------------------------------------------
# 4. pure_zero_out & haar_random_gauge_null Orthogonality, TRUE_PUSH == 0, & Merge
# ---------------------------------------------------------------------------


def test_pure_zero_out_and_haar_random_gauge_null_contracts(steer_run_mod: Any) -> None:
    # 1. Local QR Haar orthogonality and determinant coverage.
    rng = np.random.default_rng(123)
    dets: list[float] = []
    for _ in range(16):
        q = steer_run_mod._sample_haar_orthogonal_local(rng, 8)
        assert q.shape == (8, 8)
        assert np.allclose(q @ q.T, np.eye(8), atol=1e-11)
        dets.append(float(np.linalg.det(q)))
    assert any(d > 0.0 for d in dets) and any(d < 0.0 for d in dets)

    # 2. Subspace orthogonality & zero-projection on steering plan.
    sc = steer_run_mod.select_steer_scenarios_for_mode("quick", seed=17000)[0]
    cfg = SheafSteerConfig(stalk_dim=8, alt_stalk_dim=16, seed=17000)
    acts_by_sc, _ = steer_run_mod._build_planted_mock_activations_and_heads(
        steer_run_mod.DEFAULT_MODELS[:2], [sc], config=cfg, seed=17000
    )
    acts = acts_by_sc[sc.scenario_id]
    fams = {m.body_id: m.family for m in steer_run_mod.DEFAULT_MODELS[:2]}
    tgt = steer_run_mod.DEFAULT_MODELS[0].body_id
    don = steer_run_mod.DEFAULT_MODELS[1].body_id

    base_plan = build_scenario_steering_plan(
        sc, acts, tgt, [don], body_families=fams, config=cfg, seed=17000
    )
    aug_plan = steer_run_mod.augment_steering_plan_with_followup_controls(
        base_plan, sc, acts, tgt, [don], config=cfg, seed=17000
    )

    assert "pure_zero_out" in aug_plan["mode_a_deltas"]
    assert f"haar_random_gauge_null__{don}" in aug_plan["mode_a_deltas"]
    assert f"haar_random_gauge_null_repair__{don}" in aug_plan["mode_b_deltas"]
    assert ("pure_zero_out", 1.0) in aug_plan["mode_a_schedule"]
    assert (f"haar_random_gauge_null__{don}", 1.0) in aug_plan["mode_a_schedule"]
    assert (f"haar_random_gauge_null_repair__{don}", 1.0) in aug_plan["mode_b_schedule"]
    if len(aug_plan["mode_a2s_schedule"]) > 0:
        assert "pure_zero_out" in aug_plan["mode_a2s_deltas"]
        assert f"haar_random_gauge_null_2step__{don}" in aug_plan["mode_a2s_deltas"]

    # Check subspace orthogonality for Mode A 1-step & 2-step follow-up deltas.
    for cond in ("pure_zero_out", f"haar_random_gauge_null__{don}"):
        deltas = aug_plan["mode_a_deltas"][cond]
        for f_idx, v_k in enumerate(aug_plan["v_basis_k_by_fold"]):
            mask = aug_plan["edge_fold_indices"] == f_idx
            d_sub = deltas[mask]
            proj = (d_sub @ v_k) @ v_k.T
            assert float(np.linalg.norm(d_sub - proj, ord="fro")) <= 1e-9

    # Verify pure_zero_out yields TRUE_PUSH ~ 0.0 despite inflated margin_flip when src is peaked.
    n_edges, n_cands = 12, 6
    cand_lp_base = np.full((n_edges, n_cands), -1.0, dtype=np.float64)
    src_idx = np.arange(n_edges, dtype=np.int64) % n_cands
    dst_idx = (src_idx + 1) % n_cands
    cand_lp_base[np.arange(n_edges), src_idx] = 3.0
    # Subtract log Z so cand_lp_base are exact log-probs
    cand_lp_base -= np.log(np.sum(np.exp(cand_lp_base), axis=1, keepdims=True))
    # pure_zero_out destroys the stalk representation -> uniform logits -> log-prob = -log(C)
    cand_lp_zero = np.full((n_edges, n_cands), -np.log(float(n_cands)), dtype=np.float64)
    tp = compute_true_push_from_cand_lp(
        cand_lp_zero, cand_lp_base, src_idx, dst_idx, flip_mask=np.ones(n_edges, dtype=bool)
    )
    assert tp["true_push_valid"] is True
    assert abs(float(tp["true_push_flip"])) <= 1e-12
    assert float(tp["spillover_flip"]) > 0.2  # Softmax spillover inflates delta_lp_dst!

    # Config signature OFAT bump when include_followup_controls toggles.
    sig_on = steer_run_mod.compute_steer_config_signature(
        models=steer_run_mod.DEFAULT_MODELS,
        scenarios=[sc],
        config=cfg,
        mode="quick",
        seed=17000,
        mock_models=True,
        bf16=False,
        force_full_hook=False,
        exp17_config_signature="sig",
        include_followup_controls=True,
    )
    sig_off = steer_run_mod.compute_steer_config_signature(
        models=steer_run_mod.DEFAULT_MODELS,
        scenarios=[sc],
        config=cfg,
        mode="quick",
        seed=17000,
        mock_models=True,
        bf16=False,
        force_full_hook=False,
        exp17_config_signature="sig",
        include_followup_controls=False,
    )
    assert sig_on != sig_off


def test_followup_only_merge_preserves_base_shards_and_aggregates_controls(
    steer_run_mod: Any,
    tmp_path: Path,
) -> None:
    base_out = tmp_path / "base_steer"
    followup_out = tmp_path / "followup_steer"

    base_manifest = steer_run_mod.run_sheaf_steer_stage1(
        output_dir=base_out,
        mode="quick",
        mock_models=True,
        seed=17000,
        include_followup_controls=False,
    )
    base_hashes = {
        p.relative_to(base_out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((base_out / "steer_shards").rglob("*"))
        if p.is_file()
    }

    fu_manifest = steer_run_mod.run_sheaf_steer_stage1(
        output_dir=followup_out,
        mode="quick",
        mock_models=True,
        seed=17000,
        include_followup_controls=True,
        followup_only=True,
        base_shards_dir=base_out / "steer_shards",
    )
    assert fu_manifest["config_signature"] != base_manifest["config_signature"]
    assert fu_manifest["followup_only"] is True

    # Base shards must remain 100% untouched byte-for-byte.
    for rel, h_before in base_hashes.items():
        assert hashlib.sha256((base_out / rel).read_bytes()).hexdigest() == h_before

    # Stage 2 aggregate_steer_shards must automatically discover pure_zero_out and haar_random_gauge_null!
    scs = steer_run_mod.select_steer_scenarios_for_mode("quick", seed=17000)
    shards_by_body_sc: dict[str, dict[str, dict[str, Any]]] = {}
    for bid, sc_files in fu_manifest["files"].items():
        shards_by_body_sc[bid] = {}
        for sid, rel in sc_files.items():
            tensors, meta = load_activation_bundle(
                followup_out / "steer_shards" / rel["safetensors"],
                metadata_path=followup_out / "steer_shards" / rel["metadata"],
                expected_config_signature=fu_manifest["config_signature"],
            )
            assert meta["followup_only_merged"] is True
            assert meta["followup_no_intervention_max_cand_lp_diff"] <= 1e-6
            shards_by_body_sc[bid][sid] = {"tensors": tensors, "metadata": meta}

    summary = aggregate_steer_shards(
        scs,
        shards_by_body_sc,
        body_families={m.body_id: m.family for m in steer_run_mod.DEFAULT_MODELS},
        config=SheafSteerConfig(seed=17000),
    )
    assert "pure_zero_out" in summary["mode_a"]
    assert "haar_random_gauge_null" in summary["mode_a"]
    assert "haar_random_gauge_null_repair" in summary["mode_b"]
    tp_ma = summary["statistical_audit"]["true_push_summary"]["mode_a"]["ALL"]["target_shard"]
    assert "pure_zero_out" in tp_ma
    assert "haar_random_gauge_null" in tp_ma


# ---------------------------------------------------------------------------
# 5. End-to-End Phase 2 Runner (--mock-models) & Colab Notebook JSON Validation
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_phase2_followup_runner_mock_models_e2e_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_e2e"
    proc = subprocess.run(
        [
            sys.executable,
            str(PHASE2_RUNNER_SCRIPT),
            "--mode",
            "quick",
            "--mock-models",
            "--n-permutations",
            "30",
            "--n-action-nulls",
            "10",
            "--ood-n-null-rewires",
            "10",
            "--no-render",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Runner failed:\n{proc.stdout}\n{proc.stderr}"

    p2_sum = load_json_strict(out_dir / "phase2_followup_summary.json")
    assert p2_sum["schema_version"] == "exp17_phase2_followup_summary_v1"
    assert p2_sum["mock_models"] is True
    assert p2_sum["track_2a"] is not None
    assert p2_sum["track_2b"] is not None

    runs = p2_sum["track_2a"]["microscope_runs"]
    assert set(runs.keys()) == {"pos_weighted", "query_clause", "pre_answer"}
    for label, rinfo in runs.items():
        s_path = Path(rinfo["summary_path"])
        assert s_path.is_file()
        m_sum = load_json_strict(s_path)
        assert m_sum["extraction_metadata"]["layer0_tensor_key"] == rinfo["layer0_tensor_key"]
        assert "statistical_audit" in m_sum

    steer_sum = load_json_strict(Path(p2_sum["track_2b"]["summary_path"]))
    assert "pure_zero_out" in steer_sum["mode_a"]
    assert "haar_random_gauge_null" in steer_sum["mode_a"]
    assert steer_sum["gates"]["verdict"] == "STRONG_GO"


def test_phase2_runner_handles_constant_pre_answer_and_resumes_cached_runs(
    runner_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify constant emb__d0_pre_answer skips cleanly and resume=True reuses cached outputs."""
    from ghost.probe.io import save_activation_bundle

    out_dir = tmp_path / "phase2_const_pa"
    # First build a real merged dir in quick mock mode, then overwrite emb__d0_pre_answer with constant rows.
    first_sum = runner_mod.run_phase2_followup(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        n_permutations=20,
        n_action_nulls=5,
        ood_n_null_rewires=5,
        no_render=True,
        run_track_2a=True,
        run_track_2b=False,
    )
    assert first_sum["track_2a"]["microscope_runs"]["pos_weighted"]["status"] == "ok"
    assert first_sum["track_2a"]["microscope_runs"]["query_clause"]["status"] == "ok"

    # Second run with resume=True must reuse cached microscope runs without calling run_microscope_cli.
    calls: list[str] = []
    orig_microscope = runner_mod.run_microscope_cli

    def _spy_microscope(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(str(kwargs.get("layer0_tensor_key")))
        return orig_microscope(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "run_microscope_cli", _spy_microscope)
    resumed_sum = runner_mod.run_phase2_followup(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        n_permutations=20,
        n_action_nulls=5,
        ood_n_null_rewires=5,
        no_render=True,
        resume=True,
        run_track_2a=True,
        run_track_2b=False,
    )
    assert calls == [], f"Expected 0 microscope re-runs on resume=True, got {calls}"
    assert resumed_sum["track_2a"]["microscope_runs"]["pos_weighted"]["reused_cache"] is True
    assert resumed_sum["track_2a"]["microscope_runs"]["query_clause"]["reused_cache"] is True

    # Now make emb__d0_pre_answer strictly constant in merged shards and remove its cached summary.
    merged_dir = Path(first_sum["track_2a"]["merged_activations_dir"])
    manifest = load_json_strict(merged_dir / "manifest.json")
    sig = str(manifest["config_signature"])
    for bid, sc_map in manifest["files"].items():
        for sid, entry in sc_map.items():
            st_p = merged_dir / entry["safetensors"]
            mt_p = merged_dir / entry["metadata"]
            t_map, m_map = load_activation_bundle(
                st_p, metadata_path=mt_p, expected_config_signature=sig
            )
            pa_arr = np.asarray(t_map["emb__d0_pre_answer"], dtype=np.float32)
            t_map["emb__d0_pre_answer"] = np.broadcast_to(pa_arr[:1], pa_arr.shape).copy()
            save_activation_bundle(st_p, t_map, m_map, metadata_path=mt_p)

    pa_sum_path = out_dir / "microscope_d0_pre_answer" / "summary.json"
    if pa_sum_path.exists():
        pa_sum_path.unlink()

    const_sum = runner_mod.run_phase2_followup(
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        n_permutations=20,
        n_action_nulls=5,
        ood_n_null_rewires=5,
        no_render=True,
        resume=True,
        run_track_2a=True,
        run_track_2b=True,
    )
    assert calls == ["emb__d0_pre_answer"]
    assert (
        const_sum["track_2a"]["microscope_runs"]["pre_answer"]["status"]
        == "skipped_degenerate_constant_token"
    )
    assert const_sum["track_2a"]["microscope_runs"]["pre_answer"]["summary_path"] is None
    assert const_sum["track_2b"] is not None
    assert const_sum["track_2b"]["verdict"] == "STRONG_GO"


def test_phase2_colab_notebook_json_structure() -> None:
    assert PHASE2_NOTEBOOK.is_file(), f"Missing notebook: {PHASE2_NOTEBOOK}"
    nb = json.loads(PHASE2_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 5

    all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    for token in (
        "HakabaChannel/Ghost.git",
        "test_exp17_phase2_followup_contract.py",
        "exp17_phase2_followup_runner.py",
        "--mock-models",
        "--base-exp17-activations-dir",
        "--base-steer-shards-dir",
        "--n-permutations",
        "--allow-artifacts-output",
        "exp17_phase2_followup_bundle.zip",
    ):
        assert token in all_code, f"Missing expected token {token!r} in Phase 2 Colab notebook"

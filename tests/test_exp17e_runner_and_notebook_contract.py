"""Contract tests for Milestone M2: ``exp17e_confirmatory_run.py`` and Colab notebook.

Covers:
1. AST hygiene (``INV-1``) on ``experiments/exp17e_confirmatory_run.py`` (zero top-level
   ``torch``/``transformers``, zero ``scipy``/``sklearn``/``pickle``, zero bare ``assert``s).
2. ``validate_output_dir`` refusal under ``artifacts/`` without ``--allow-artifacts-output``,
   model role parsing, chat-template wrapping, and config signature OFAT sensitivity.
3. Stage 1A mock extraction: ``exclude_d0_pre_answer_primary_gate``, presence of
   ``emb__d0``, ``emb__d0_query_clause``, ``emb__d50``, ``emb__d75``, absence of
   ``emb__d0_pre_answer`` in tensors, and ``l0_vs_hidden_states0`` diagnostics.
4. End-to-end Stage 1A + Stage 1B ``--mock-models --mode quick --run-chat-template-control``
   (marked ``@pytest.mark.slow``), verifying separated raw vs chat-template directories,
   exact ``expected_exp17e_shard_tensor_keys``, ``max_hook_logit_abs_diff``,
   ``min_shard_cosine >= 0.999``, and ``--resume`` cache-hit behavior.
5. Colab notebook (``notebooks/exp17e_confirmatory_colab.ipynb``) structural, AST syntax,
   5-model ``AutoTokenizer`` preflight, sequential loading, ``bf16``/``fp16`` precision,
   Drive ``--resume``, Stage 1A/1B raw + chat-template control, and Stage 2 checks.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.exp17e_confirmatory_run as runner_mod
from experiments.exp17_llm_extract import ModelSpec
from experiments.exp17e_scenarios import (
    EXP17E_ALPHA_GRID,
    EXP17E_MODELS,
    EXP17E_STALK_DIMS,
    build_exp17e_steering_plan,
    expected_exp17e_shard_tensor_keys,
    resolve_target_donors,
    select_exp17e_scenarios_for_mode,
)
from ghost.probe.io import load_activation_bundle, load_json_strict

RUNNER_PATH = REPO_ROOT / "experiments" / "exp17e_confirmatory_run.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "exp17e_confirmatory_colab.ipynb"

FORBIDDEN_TOP_LEVEL = ("torch", "transformers")
FORBIDDEN_ANYWHERE = ("scipy", "sklearn", "pickle")


def _collect_top_level_imports(tree: ast.Module) -> set[str]:
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def _collect_all_imports(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


# ---------------------------------------------------------------------------
# 1. Static AST Hygiene (INV-1)
# ---------------------------------------------------------------------------


def test_runner_inv1_ast_hygiene() -> None:
    src = RUNNER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(RUNNER_PATH))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert(s) found in {RUNNER_PATH}: {bare_asserts}"

    top_imports = _collect_top_level_imports(tree)
    for mod in top_imports:
        for bad in FORBIDDEN_TOP_LEVEL:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden top-level import {mod!r} in {RUNNER_PATH}"
            )

    all_imports = _collect_all_imports(tree)
    for mod in all_imports:
        for bad in FORBIDDEN_ANYWHERE:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden import {mod!r} in {RUNNER_PATH}"
            )


# ---------------------------------------------------------------------------
# 2. Output Guard, Model Parsing, Chat Wrapper & Signature OFAT
# ---------------------------------------------------------------------------


def test_validate_output_dir_model_roles_chat_wrapper_and_signatures() -> None:
    with pytest.raises(ValueError, match="artifacts"):
        runner_mod.validate_output_dir(Path("artifacts") / "exp17e_bad")
    with pytest.raises(ValueError, match="artifacts"):
        runner_mod.validate_output_dir(Path("sub") / "ARTIFACTS" / "run")

    allowed = runner_mod.validate_output_dir(
        Path("artifacts") / "exp17e_ok", allow_artifacts_output=True
    )
    assert allowed == Path("artifacts") / "exp17e_ok"

    assert runner_mod.parse_exp17e_models_arg(None) == EXP17E_MODELS
    parsed = runner_mod.parse_exp17e_models_arg(
        "ssm_a=org/ssm-a:ssm,tf_b=org/tf-b:transformer"
    )
    assert len(parsed) == 2
    assert runner_mod.resolve_exp17e_model_role(parsed[0])[0] == "donor_ssm_base"

    # Chat wrapper: uses apply_chat_template when available and non-empty, else deterministic fallback.
    class _ChatTok:
        chat_template = "tpl"

        def apply_chat_template(
            self,
            msgs: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            _ = tokenize, add_generation_prompt
            return f"<CHAT>{msgs[0]['content']}</CHAT>"

    class _NoTplTok:
        chat_template = None

    assert runner_mod.format_chat_template_prompt("hello", _ChatTok()) == "<CHAT>hello</CHAT>"
    fallback = runner_mod.format_chat_template_prompt("hello", _NoTplTok())
    assert "<|im_start|>user\nhello" in fallback

    quick_scs = select_exp17e_scenarios_for_mode("quick")
    sig_raw = runner_mod.compute_exp17e_stage1a_config_signature(
        models=EXP17E_MODELS,
        depth_pcts=(0.0, 50.0, 75.0),
        scenarios=quick_scs,
        mode="quick",
        seed=18100,
        mock_models=True,
        bf16=False,
        storage_dtype="float32",
        prompt_mode=runner_mod.PROMPT_MODE_RAW,
    )
    sig_chat = runner_mod.compute_exp17e_stage1a_config_signature(
        models=EXP17E_MODELS,
        depth_pcts=(0.0, 50.0, 75.0),
        scenarios=quick_scs,
        mode="quick",
        seed=18100,
        mock_models=True,
        bf16=False,
        storage_dtype="float32",
        prompt_mode=runner_mod.PROMPT_MODE_CHAT,
    )
    assert len(sig_raw) == 64 and sig_raw != sig_chat

    # Verify _expected_stage1b_key_count matches exact expected_exp17e_shard_tensor_keys count.
    sc0 = quick_scs[0]
    rng = np.random.default_rng(42)
    acts = {
        m.body_id: {
            0.0: rng.normal(size=(sc0.n_anchors, 16)),
            75.0: rng.normal(size=(sc0.n_anchors, 16)),
        }
        for m in (EXP17E_MODELS[0], EXP17E_MODELS[1], EXP17E_MODELS[2])
    }
    donors = ("mamba_1p4b", "qwen25_1p5b")
    plan = build_exp17e_steering_plan(
        sc0,
        acts,
        "qwen25_1p5b_instruct",
        donors,
        include_two_step=True,
        seed=0,
    )
    assert runner_mod._expected_stage1b_key_count(
        len(donors),
        stalk_dims=EXP17E_STALK_DIMS,
        alpha_grid=EXP17E_ALPHA_GRID,
        include_two_step=True,
    ) == len(expected_exp17e_shard_tensor_keys(plan))


# ---------------------------------------------------------------------------
# 3. Fast Stage 1A Mock Extraction: d0/d50/d75, pre_answer exclusion & l0 diag
# ---------------------------------------------------------------------------


def test_stage1a_mock_extraction_layer0_diagnostics_and_resume_cache(tmp_path: Path) -> None:
    subset_models = (
        ModelSpec("mamba_1p4b", "state-spaces/mamba-1.4b-hf", "ssm"),
        ModelSpec("qwen25_1p5b_instruct", "Qwen/Qwen2.5-1.5B-Instruct", "transformer"),
    )
    out_dir = tmp_path / "fast_s1a"
    res1 = runner_mod.run_exp17e_stage1a(
        output_dir=out_dir,
        mode="quick",
        models=subset_models,
        mock_models=True,
        resume=False,
        run_chat_template_control=True,
    )
    m_raw = res1["stage1a_manifest"]
    m_chat = res1["chat_template_manifest"]
    assert m_raw["schema_version"] == runner_mod.EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION
    assert m_raw["prompt_mode"] == "raw_completion"
    assert m_raw["exclude_d0_pre_answer_primary_gate"] is True
    assert m_chat is not None and m_chat["prompt_mode"] == "chat_template"

    # Check Stage 1A shard tensor keys and exclude_d0_pre_answer_primary_gate
    sc0 = select_exp17e_scenarios_for_mode("quick")[0]
    for bid, is_ssm in (("mamba_1p4b", True), ("qwen25_1p5b_instruct", False)):
        st_path = out_dir / "stage1a_activations" / bid / f"{sc0.scenario_id}.safetensors"
        meta_path = out_dir / "stage1a_activations" / bid / f"{sc0.scenario_id}.json"
        tensors, meta = load_activation_bundle(
            st_path, metadata_path=meta_path, expected_config_signature=m_raw["config_signature"]
        )
        for req_k in (
            "emb__d0",
            "emb__d0_query_clause",
            "emb__d50",
            "emb__d75",
            "entropies",
            "candidate_correct",
            "vocab_correct",
            "prompt_token_counts",
            "cand_lp",
        ):
            assert req_k in tensors, f"Missing {req_k!r} in Stage 1A shard for {bid}"
        assert "emb__d0_pre_answer" not in tensors
        assert meta["exclude_d0_pre_answer_primary_gate"] is True
        if is_ssm:
            assert meta["l0_vs_hidden_states0_min_cos"] < 0.5
            assert meta["l0_vs_hidden_states0_max_abs_diff"] > 1.0
        else:
            assert meta["l0_vs_hidden_states0_min_cos"] == pytest.approx(1.0)
            assert meta["l0_vs_hidden_states0_max_abs_diff"] == pytest.approx(0.0)

    # Verify --resume hits cache (0 extracted, all hits)
    res2 = runner_mod.run_exp17e_stage1a(
        output_dir=out_dir,
        mode="quick",
        models=subset_models,
        mock_models=True,
        resume=True,
        run_chat_template_control=True,
    )
    agg2 = res2["stage1a_manifest"]["aggregate_stats"]
    assert agg2["total_extracted"] == 0
    assert agg2["total_cache_hits"] == 4  # 2 models x 2 quick scenarios


# ---------------------------------------------------------------------------
# 4. Full Stage 1A + Stage 1B E2E (--mock-models --mode quick --run-chat-template-control)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_e2e_stage1_all_mock_quick_with_chat_control_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "e2e_stage1_quick"
    rc1 = runner_mod.main(
        [
            "--stage",
            "all",
            "--mode",
            "quick",
            "--mock-models",
            "--run-chat-template-control",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc1 == 0

    s1a_dir = out_dir / "stage1a_activations"
    chat_s1a_dir = out_dir / "stage1a_chat_template_activations"
    s1b_dir = out_dir / "stage1b_steer_shards"
    chat_s1b_dir = out_dir / "stage1b_chat_template_shards"

    for d in (s1a_dir, chat_s1a_dir, s1b_dir, chat_s1b_dir):
        assert (d / "manifest.json").is_file(), f"Missing manifest in {d}"

    m1a = load_json_strict(s1a_dir / "manifest.json")
    cm1a = load_json_strict(chat_s1a_dir / "manifest.json")
    m1b = load_json_strict(s1b_dir / "manifest.json")
    cm1b = load_json_strict(chat_s1b_dir / "manifest.json")

    assert m1a["prompt_mode"] == "raw_completion"
    assert cm1a["prompt_mode"] == "chat_template"
    assert m1b["schema_version"] == runner_mod.EXP17E_STEER_MANIFEST_SCHEMA_VERSION
    assert m1b["prompt_mode"] == "raw_completion"
    assert cm1b["prompt_mode"] == "chat_template"
    assert m1b["config_signature"] != cm1b["config_signature"]
    assert m1b["stage1a_config_signature"] == m1a["config_signature"]
    assert cm1b["stage1a_config_signature"] == cm1a["config_signature"]
    assert cm1b["donor_stage1a_config_signature"] == m1a["config_signature"]

    # Chat Stage 1A/1B only contains target_tf_instruct models, separated from raw completion.
    assert set(cm1a["files"].keys()) == {"qwen25_1p5b_instruct", "smollm2_1p7b_instruct"}
    assert set(cm1b["files"].keys()) == {"qwen25_1p5b_instruct", "smollm2_1p7b_instruct"}

    quick_scs = select_exp17e_scenarios_for_mode("quick")
    raw_acts, _ = runner_mod.load_exp17e_stage1a_activations(
        s1a_dir, EXP17E_MODELS, quick_scs, depths=(0.0, 75.0)
    )
    target_donors = resolve_target_donors(EXP17E_MODELS)
    body_families = {m.body_id: m.family for m in EXP17E_MODELS}

    # Verify exact expected_exp17e_shard_tensor_keys and hook fidelity on Stage 1B shards.
    for tid, donor_ids in target_donors.items():
        for sc in quick_scs:
            plan = build_exp17e_steering_plan(
                sc,
                raw_acts[sc.scenario_id],
                tid,
                donor_ids,
                body_families=body_families,
                models=EXP17E_MODELS,
                seed=m1b["seed"],
            )
            exp_keys = expected_exp17e_shard_tensor_keys(plan)
            st_path = s1b_dir / tid / f"{sc.scenario_id}.safetensors"
            meta_path = s1b_dir / tid / f"{sc.scenario_id}.json"
            tensors, meta = load_activation_bundle(
                st_path,
                metadata_path=meta_path,
                expected_config_signature=m1b["config_signature"],
            )
            assert sorted(tensors.keys()) == exp_keys
            assert len(tensors) == runner_mod._expected_stage1b_key_count(
                len(donor_ids),
                stalk_dims=EXP17E_STALK_DIMS,
                alpha_grid=EXP17E_ALPHA_GRID,
                include_two_step=True,
            )
            assert meta["prompt_mode"] == "raw_completion"
            assert meta["hook_fidelity"]["max_hook_logit_abs_diff"] == 0.0
            assert meta["hook_fidelity"]["min_shard_cosine"] >= 0.999

    assert m1b["aggregate_stats"]["max_hook_logit_abs_diff"] == 0.0
    assert m1b["aggregate_stats"]["min_shard_cosine"] >= 0.999

    # Re-run with --resume and verify 100% cache hits in both Stage 1A and Stage 1B.
    res_resume = runner_mod.run_exp17e_stage1(
        stage="all",
        output_dir=out_dir,
        mode="quick",
        mock_models=True,
        run_chat_template_control=True,
        resume=True,
    )
    assert res_resume["stage1a_manifest"]["aggregate_stats"]["total_extracted"] == 0
    assert res_resume["stage1a_manifest"]["aggregate_stats"]["total_cache_hits"] == 10
    assert res_resume["stage1b_manifest"]["aggregate_stats"]["total_executed"] == 0
    assert res_resume["stage1b_manifest"]["aggregate_stats"]["total_cache_hits"] == 8
    assert res_resume["chat_template_steer_manifest"]["aggregate_stats"]["total_executed"] == 0
    assert res_resume["chat_template_steer_manifest"]["aggregate_stats"]["total_cache_hits"] == 4


# ---------------------------------------------------------------------------
# 5. Colab Notebook Structural, AST Syntax & Protocol Compliance Checks
# ---------------------------------------------------------------------------


def test_colab_notebook_structure_syntax_and_preflight_requirements() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing Colab notebook at {NOTEBOOK_PATH}"
    nb: dict[str, Any] = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    cell_sources: list[str] = []
    for idx, cell in enumerate(code_cells):
        src = (
            "".join(cell.get("source", []))
            if isinstance(cell.get("source"), list)
            else str(cell.get("source", ""))
        )
        ast.parse(src, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")
        cell_sources.append(src)

    all_code = "\n".join(cell_sources)
    preflight_cell = cell_sources[2]

    # Pre-GPU Preflight cell checks all 5 HF models with AutoTokenizer & rate >= 0.98.
    expected_hf_models = (
        "state-spaces/mamba-1.4b-hf",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    )
    for hf_id in expected_hf_models:
        assert hf_id in preflight_cell, f"{hf_id!r} missing from Pre-GPU Preflight cell"
    assert "AutoTokenizer" in preflight_cell
    assert "audit_single_token_target_rate" in preflight_cell
    assert "0.98" in preflight_cell
    assert "audit_exp17e_scenario_suite" in preflight_cell

    # Runner, analyzer, precision, Drive resume, chat-template control & gates present.
    for req_tok in (
        "exp17e_confirmatory_run.py",
        "exp17e_confirmatory_analyze.py",
        "--bf16",
        "--resume",
        "--run-chat-template-control",
        "--allow-artifacts-output",
        "/content/drive",
        "E17E-G1",
    ):
        assert req_tok in all_code, f"Required token {req_tok!r} missing from notebook"

    # Cell 6 (exp17e-cell6-report-zip) must match Stage 2 summary.json schema keys.
    cell6_objs = [c for c in code_cells if c.get("id") == "exp17e-cell6-report-zip"]
    assert len(cell6_objs) == 1
    cell6_src = (
        "".join(cell6_objs[0].get("source", []))
        if isinstance(cell6_objs[0].get("source"), list)
        else str(cell6_objs[0].get("source", ""))
    )
    for schema_key in ("paired_inst_minus_base_noncomm", "loso_sensitivity_noncomm", "point_estimate"):
        assert schema_key in cell6_src, f"Cell 6 missing Stage 2 key {schema_key!r}"
    assert "paired_instruct_vs_base" not in cell6_src
    assert re.search(r'"loso_sensitivity"', cell6_src) is None

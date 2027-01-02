"""Stage 1A & 1B Confirmatory Extraction and Causal Sheaf Steering Runner for exp17e.

Implements the pre-registered two-stage exp17e confirmatory pipeline:
- **Stage 1A (``run_exp17e_stage1a``)**:
  - Runs ``audit_exp17e_scenario_suite`` BEFORE loading any model.
  - Sequentially loads each model in ``EXP17E_MODELS`` with strict VRAM cleanup
    (``del model; del tokenizer; gc.collect(); torch.cuda.empty_cache()``).
  - Extracts ``emb__d0`` strictly via ``resolve_input_embedding_module(model)``
    (``get_input_embeddings()`` + ``pool_layer0_position_weighted``), plus
    ``emb__d0_query_clause``, ``emb__d50``, ``emb__d75``, ``entropies``,
    ``candidate_correct``, ``vocab_correct``, ``prompt_token_counts``, and
    ``cand_lp``. Excludes ``emb__d0_pre_answer`` as a primary gate and logs
    ``l0_vs_hidden_states0_min_cos`` / ``l0_vs_hidden_states0_max_abs_diff``.
  - Writes atomic ``.safetensors`` + ``.json`` shards and ``manifest.json``
    (``schema_version = "exp17e_extract_manifest_v1"``,
    ``prompt_mode = "raw_completion"``) under ``<output-dir>/stage1a_activations/``.
  - When ``--run-chat-template-control`` is set, additionally extracts
    separated chat-wrapped activations for ``target_tf_instruct`` targets on
    ``select_chat_template_control_scenarios`` into
    ``<output-dir>/stage1a_chat_template_activations/``
    (``prompt_mode = "chat_template"``, never pooled into ``stage1a_activations/``).

- **Stage 1B (``run_exp17e_stage1b``)**:
  - Loads frozen Stage 1A shards, computes ``resolve_target_donors`` and
    ``build_exp17e_steering_plan`` (``k in {4, 8, 16}``, ``alpha_grid``, all 12
    causal controls across ``mode_a_schedule`` and ``mode_a2s_schedule``).
  - Calls ``resolve_aligned_injection_layer_index`` at ``d75%``, checks
    ``max_hook_logit_abs_diff <= 0.01`` (``bf16``/``fp16``) or ``<= 1e-4``
    (``fp32``) with automatic ``run_full_model_with_hook`` fallback, and
    verifies ``min_shard_cosine >= 0.999``.
  - Writes primary matched raw-completion shards to
    ``<output-dir>/stage1b_steer_shards/``
    (``schema_version = "exp17e_steer_manifest_v1"``) using exact tensor keys
    from ``expected_exp17e_shard_tensor_keys(plan)``.
  - When ``--run-chat-template-control`` is set, pairs Instruct target
    activations from ``stage1a_chat_template_activations/`` with Base donor
    activations from ``stage1a_activations/`` and writes separated shards to
    ``<output-dir>/stage1b_chat_template_shards/``
    (``prompt_mode = "chat_template"``).

Supports ``--mock-models`` (pure NumPy, ZERO top-level ``torch`` or
``transformers`` imports), ``--resume`` with SHA-256 ``config_signature``,
and ``validate_output_dir(..., allow_artifacts_output=...)``.
ZERO ``pickle`` imports and ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.exp17_llm_extract import (
    LAYER0_EXTRACTION_MODE,
    LAYER0_QUERY_CLAUSE_KEY,
    LAYER0_SOURCE_DEFAULT,
    VALID_STORAGE_DTYPES,
    ModelSpec,
    _extract_nonpad_lengths_from_attention_mask,
    _first_token_id_and_is_single,
    _pack_embeddings_with_fp16_guard,
    _resolve_torch_device_and_dtype,
    _standalone_space_token_ids,
    _target_vocab_match_ids,
    depth_label,
    depth_tensor_key,
    locate_query_clause_token_spans,
    pool_layer0_position_weighted,
    pool_layer0_query_clause_mean,
    resolve_depth_layer_indices,
    resolve_input_embedding_module,
    select_last_nonpad_positions,
    validate_output_dir,
)
from experiments.exp17d_sheaf_steer_run import (
    _evaluate_hf_missing_base_anchors,
    _evaluate_hf_mode_batches,
    _logits_to_cand_lp_and_ent_torch,
    _mock_logits_to_cand_lp_and_ent,
    _rowwise_cosine_min,
    resolve_aligned_injection_layer_index,
    resolve_causal_lm_tail_components,
)
from experiments.exp17e_scenarios import (
    EXP17E_ALPHA_GRID,
    EXP17E_MIN_FOLD_EDGES_PER_ACTION,
    EXP17E_MODEL_ROLES,
    EXP17E_MODELS,
    EXP17E_N_CV_FOLDS,
    EXP17E_PRIMARY_ALPHA,
    EXP17E_PRIMARY_STALK_DIM,
    EXP17E_SCENARIO_VERSION,
    EXP17E_SEED_BASE,
    EXP17E_STALK_DIMS,
    audit_exp17e_scenario_suite,
    build_exp17e_steering_plan,
    exp17e_candidate_index_arrays_for_plan,
    expected_exp17e_shard_tensor_keys,
    resolve_target_donors,
    select_chat_template_control_scenarios,
    select_exp17e_scenarios_for_mode,
)
from ghost.core.sheaf import fit_action_sheaf_operators
from ghost.probe.io import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    compute_exp17_config_signature,
    load_activation_bundle,
    load_json_strict,
    save_activation_bundle,
    save_json_atomic,
)
from ghost.probe.scenarios import ScenarioSpec
from ghost.probe.sheaf_steer import alpha_to_tag
from ghost.probe.sheaf_transfer import extract_state_to_state_graph

EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION: str = "exp17e_extract_manifest_v1"
EXP17E_EXTRACT_SHARD_SCHEMA_VERSION: str = "exp17e_extract_shard_v1"
EXP17E_STEER_MANIFEST_SCHEMA_VERSION: str = "exp17e_steer_manifest_v1"
EXP17E_STEER_SHARD_SCHEMA_VERSION: str = "exp17e_steer_shard_v1"
EXP17E_ANALYSIS_VERSION: str = "exp17e_confirmatory_v1"

EXP17E_DEFAULT_DEPTH_PCTS: tuple[float, ...] = (0.0, 50.0, 75.0)
EXP17E_GATE_MAX_HOOK_LOGIT_DIFF_BF16: float = 0.01
EXP17E_GATE_MAX_HOOK_LOGIT_DIFF_FP32: float = 1e-4
EXP17E_GATE_MIN_SHARD_COSINE: float = 0.999

PROMPT_MODE_RAW: str = "raw_completion"
PROMPT_MODE_CHAT: str = "chat_template"


# ---------------------------------------------------------------------------
# Model Role Parsing, Prompt Wrapping & Config Signatures
# ---------------------------------------------------------------------------


def parse_exp17e_models_arg(models_arg: str | None) -> tuple[ModelSpec, ...]:
    """Parse ``body_id=hf_repo_id:family,...`` CLI override or return ``EXP17E_MODELS``."""
    if models_arg is None or not models_arg.strip():
        return EXP17E_MODELS

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for raw_item in models_arg.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --models entry {item!r}; expected 'body_id=hf_repo_id:family'."
            )
        body_id, rhs = item.split("=", 1)
        body_id = body_id.strip()
        rhs = rhs.strip()
        if ":" not in rhs:
            raise ValueError(
                f"Invalid --models entry {item!r}; missing ':family' suffix."
            )
        hf_model_id, family = rhs.rsplit(":", 1)
        hf_model_id = hf_model_id.strip()
        family = family.strip()
        if body_id in seen_ids:
            raise ValueError(f"Duplicate body_id {body_id!r} in --models.")
        seen_ids.add(body_id)
        specs.append(ModelSpec(body_id=body_id, hf_model_id=hf_model_id, family=family))

    if len(specs) < 2:
        raise ValueError(f"--models must specify at least 2 models (got {len(specs)}).")
    return tuple(specs)


def resolve_exp17e_model_role(
    model: ModelSpec,
    model_roles: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, str | None]:
    """Resolve confirmatory ``(role, pair_group)`` metadata for a ``ModelSpec``."""
    roles_map = EXP17E_MODEL_ROLES if model_roles is None else model_roles
    if model.body_id in roles_map:
        entry = roles_map[model.body_id]
        role = str(entry.get("role", "")).strip()
        pg = entry.get("pair_group")
        pair_group = None if pg is None else str(pg)
        if role:
            return role, pair_group
    if model.family.lower() == "ssm":
        return "donor_ssm_base", None
    low_id = model.body_id.lower()
    if "instruct" in low_id:
        return "target_tf_instruct", low_id.replace("_instruct", "").replace("-instruct", "")
    return "target_tf_base", low_id


def format_chat_template_prompt(
    prompt: str,
    tokenizer: Any | None = None,
) -> str:
    """Wrap a raw completion prompt with the tokenizer's official chat template or mock wrapper."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            if getattr(tokenizer, "chat_template", None) is not None:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered
        except Exception:
            pass
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _scenario_metadata_dict(sc: ScenarioSpec) -> dict[str, Any]:
    return {
        "scenario_id": sc.scenario_id,
        "family": sc.family,
        "split": sc.split,
        "algebra_class": sc.algebra_class,
        "algebraic_family": str(sc.metadata.get("algebraic_family", "")),
        "arm": str(sc.metadata.get("arm", sc.algebra_class or "")),
        "group_order": int(sc.metadata.get("group_order", sc.n_base_states or 0)),
        "chat_template_subset": bool(sc.metadata.get("chat_template_subset", False)),
        "n_anchors": int(sc.n_anchors),
        "n_base_states": int(sc.n_base_states or 0),
    }


def compute_exp17e_stage1a_config_signature(
    *,
    models: Sequence[ModelSpec],
    depth_pcts: Sequence[float],
    scenarios: Sequence[ScenarioSpec],
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    storage_dtype: str,
    prompt_mode: str,
) -> str:
    """Compute a deterministic SHA-256 signature for exp17e Stage 1A caching."""
    return compute_exp17_config_signature(
        model_ids=[m.body_id for m in models],
        depth_pcts=depth_pcts,
        n_scenarios=len(scenarios),
        n_anchors=scenarios[0].n_anchors,
        seed=int(seed),
        scenario_version=EXP17E_SCENARIO_VERSION,
        bundle_schema_version=EXP17_BUNDLE_SCHEMA_VERSION,
        preprocess_version=EXP17_PREPROCESS_VERSION,
        extra={
            "extract_manifest_schema": EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION,
            "extract_shard_schema": EXP17E_EXTRACT_SHARD_SCHEMA_VERSION,
            "prompt_mode": str(prompt_mode),
            "mode": str(mode),
            "mock_models": bool(mock_models),
            "bf16": bool(bf16),
            "storage_dtype": str(storage_dtype),
            "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
            "layer0_source": LAYER0_SOURCE_DEFAULT,
            "exclude_d0_pre_answer_primary_gate": True,
            "models": [
                {
                    **m.to_dict(),
                    "role": resolve_exp17e_model_role(m)[0],
                    "pair_group": resolve_exp17e_model_role(m)[1],
                }
                for m in models
            ],
            "scenario_ids": [sc.scenario_id for sc in scenarios],
        },
    )


def compute_exp17e_stage1b_config_signature(
    *,
    models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    target_donors: Mapping[str, Sequence[str]],
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    force_full_hook: bool,
    include_two_step: bool,
    primary_stalk_dim: int,
    stalk_dims: Sequence[int],
    alpha_grid: Sequence[float],
    primary_alpha: float,
    stage1a_config_signature: str,
    donor_stage1a_config_signature: str | None,
    prompt_mode: str,
) -> str:
    """Compute a deterministic SHA-256 signature for exp17e Stage 1B caching."""
    return compute_exp17_config_signature(
        model_ids=[m.body_id for m in models],
        depth_pcts=[0.0, 75.0],
        n_scenarios=len(scenarios),
        n_anchors=scenarios[0].n_anchors,
        seed=int(seed),
        stalk_dim=int(primary_stalk_dim),
        scenario_version=EXP17E_SCENARIO_VERSION,
        bundle_schema_version=EXP17_BUNDLE_SCHEMA_VERSION,
        preprocess_version=EXP17_PREPROCESS_VERSION,
        extra={
            "steer_manifest_schema": EXP17E_STEER_MANIFEST_SCHEMA_VERSION,
            "steer_shard_schema": EXP17E_STEER_SHARD_SCHEMA_VERSION,
            "analysis_version": EXP17E_ANALYSIS_VERSION,
            "prompt_mode": str(prompt_mode),
            "mode": str(mode),
            "models": [
                {
                    **m.to_dict(),
                    "role": resolve_exp17e_model_role(m)[0],
                    "pair_group": resolve_exp17e_model_role(m)[1],
                }
                for m in models
            ],
            "target_donors": {k: list(v) for k, v in sorted(target_donors.items())},
            "scenario_ids": [sc.scenario_id for sc in scenarios],
            "primary_stalk_dim": int(primary_stalk_dim),
            "stalk_dims": [int(k) for k in stalk_dims],
            "n_cv_folds": int(EXP17E_N_CV_FOLDS),
            "alpha_grid": [round(float(a), 6) for a in alpha_grid],
            "primary_alpha": round(float(primary_alpha), 6),
            "include_two_step": bool(include_two_step),
            "mock_models": bool(mock_models),
            "bf16": bool(bf16),
            "force_full_hook": bool(force_full_hook),
            "stage1a_config_signature": str(stage1a_config_signature),
            "donor_stage1a_config_signature": (
                None
                if donor_stage1a_config_signature is None
                else str(donor_stage1a_config_signature)
            ),
        },
    )


# ---------------------------------------------------------------------------
# Stage 1A Cache Validation & Pure-NumPy Mock Generator (--mock-models)
# ---------------------------------------------------------------------------


def _try_load_valid_stage1a_cache(
    st_path: Path,
    meta_path: Path,
    *,
    expected_config_signature: str,
    model: ModelSpec,
    scenario: ScenarioSpec,
    depth_pcts: Sequence[float],
    prompt_mode: str,
) -> dict[str, Any] | None:
    if not st_path.is_file() or not meta_path.is_file():
        return None
    try:
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_config_signature,
        )
    except Exception:
        return None

    if meta.get("schema_version") != EXP17E_EXTRACT_SHARD_SCHEMA_VERSION:
        return None
    if meta.get("prompt_mode") != prompt_mode:
        return None
    if meta.get("body_id") != model.body_id or meta.get("scenario_id") != scenario.scenario_id:
        return None
    if meta.get("hf_model_id") != model.hf_model_id or meta.get("body_family") != model.family:
        return None
    if int(meta.get("n_anchors", -1)) != scenario.n_anchors:
        return None
    for ik in ("n_layers", "hidden_dim"):
        val = meta.get(ik)
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
            return None
    for fk in (
        "accuracy",
        "candidate_top1_acc",
        "vocab_top1_acc",
        "mean_entropy",
        "single_token_target_rate",
    ):
        val = meta.get(fk)
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            return None
        if not math.isfinite(float(val)):
            return None

    n_cands = len(scenario.prompts[0].candidate_answers)
    emb_keys = [depth_tensor_key(d) for d in depth_pcts] + [LAYER0_QUERY_CLAUSE_KEY]
    for ek in emb_keys:
        if ek not in tensors:
            return None
        arr = tensors[ek]
        if arr.ndim != 2 or arr.shape[0] != scenario.n_anchors or arr.shape[1] < 1:
            return None
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    for vk in ("entropies", "candidate_correct", "vocab_correct", "prompt_token_counts"):
        if vk not in tensors:
            return None
        arr = tensors[vk]
        if arr.ndim != 1 or arr.shape[0] != scenario.n_anchors:
            return None
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    if "cand_lp" not in tensors:
        return None
    clp = tensors["cand_lp"]
    if clp.ndim != 2 or clp.shape != (scenario.n_anchors, n_cands):
        return None
    if not bool(np.all(np.isfinite(clp))):
        return None
    return meta


def _mock_model_dims_and_layers(model: ModelSpec, model_idx: int) -> tuple[int, int]:
    preset: dict[str, tuple[int, int]] = {
        "mamba_1p4b": (80, 48),
        "qwen25_1p5b": (64, 28),
        "qwen25_1p5b_instruct": (64, 28),
        "smollm2_1p7b": (96, 24),
        "smollm2_1p7b_instruct": (96, 24),
    }
    if model.body_id in preset:
        return preset[model.body_id]
    dim = 64 + (model_idx % 4) * 16
    layers = 24 + (model_idx % 4) * 6
    return dim, layers


def _build_mock_scenario_shared_latent(
    sc: ScenarioSpec,
    *,
    stalk_dim: int,
    seed: int,
) -> dict[str, Any]:
    """Build deterministic planted scenario latent Z & action operators (Non-Comm vs Comm)."""
    graph = extract_state_to_state_graph(sc)
    base_anchors = graph["base_anchor_indices"]
    s2s_edges = graph["s2s_edges"]
    n_base = int(base_anchors.shape[0])
    n_actions = len(sc.action_labels)  # type: ignore[arg-type]
    cands = sc.prompts[0].candidate_answers
    n_cands = len(cands)
    cand_to_idx = {c: i for i, c in enumerate(cands)}
    anchor_to_local = {int(u): i for i, u in enumerate(base_anchors.tolist())}
    base_cls = np.asarray(
        [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
        dtype=np.int64,
    )

    k_lat = max(int(stalk_dim), 8)
    sc_seed = int(seed) * 1009 + int(sc.seed) * 37 + 31
    rng = np.random.default_rng(sc_seed)

    raw_proto = rng.standard_normal((n_cands, k_lat))
    if n_cands <= k_lat:
        q_p, _ = np.linalg.qr(raw_proto.T, mode="reduced")
        protos = q_p.T * 1.4
    else:
        norms = np.maximum(np.linalg.norm(raw_proto, axis=1, keepdims=True), 1e-12)
        protos = (raw_proto / norms) * 1.4

    is_noncomm = sc.algebra_class == "noncommutative"
    if is_noncomm:
        z_base = protos[base_cls] + rng.normal(0.0, 0.25, size=(n_base, k_lat))
        e_src_loc = np.asarray(
            [anchor_to_local[int(u0)] for u0 in s2s_edges[:, 0].tolist()],
            dtype=np.int64,
        )
        e_act = s2s_edges[:, 1].astype(np.int64)
        e_dst_loc = np.asarray(
            [anchor_to_local[int(u1)] for u1 in s2s_edges[:, 2].tolist()],
            dtype=np.int64,
        )
        for _it in range(18):
            z_base = z_base - np.mean(z_base, axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean(z_base * z_base)))
            if rms > 1e-12:
                z_base /= rms
            fit = fit_action_sheaf_operators(
                z_base[e_src_loc],
                z_base[e_dst_loc],
                e_act,
                n_actions,
                action_center=False,
            )
            q_ops = fit["operators"]
            acc_num = np.zeros_like(z_base)
            acc_cnt = np.zeros((n_base, 1), dtype=np.float64)
            for ei in range(e_src_loc.shape[0]):
                u0_l = int(e_src_loc[ei])
                a_i = int(e_act[ei])
                u1_l = int(e_dst_loc[ei])
                acc_num[u1_l] += z_base[u0_l] @ q_ops[a_i].T
                acc_cnt[u1_l, 0] += 1.0
                acc_num[u0_l] += z_base[u1_l] @ q_ops[a_i]
                acc_cnt[u0_l, 0] += 1.0
            has_deg = acc_cnt[:, 0] > 0.0
            z_dyn = z_base.copy()
            z_dyn[has_deg] = acc_num[has_deg] / acc_cnt[has_deg]
            z_base = 0.62 * z_dyn + 0.38 * protos[base_cls]
    else:
        # Commutative internal computation limit: noisy/collapsed state geometry at d75.
        z_base = 0.12 * protos[base_cls] + rng.normal(0.0, 1.0, size=(n_base, k_lat))

    z_base = z_base - np.mean(z_base, axis=0, keepdims=True)
    z_base /= max(float(np.sqrt(np.mean(z_base * z_base))), 1e-12)

    z_l0_surf = rng.standard_normal((sc.n_anchors, k_lat))
    return {
        "k_lat": k_lat,
        "is_noncomm": is_noncomm,
        "base_anchors": base_anchors,
        "base_cls": base_cls,
        "n_actions": n_actions,
        "n_cands": n_cands,
        "z_base": z_base,
        "z_l0_surf": z_l0_surf,
    }


def _build_mock_model_activations_and_head(
    sc: ScenarioSpec,
    shared: Mapping[str, Any],
    model: ModelSpec,
    model_idx: int,
    *,
    depth_pcts: Sequence[float],
    seed: int,
    prompt_mode: str,
) -> dict[str, Any]:
    """Generate deterministic per-model activations and calibrated readout head."""
    hidden_dim, n_layers = _mock_model_dims_and_layers(model, model_idx)
    k_lat = int(shared["k_lat"])
    is_noncomm = bool(shared["is_noncomm"])
    base_anchors = shared["base_anchors"]
    base_cls = shared["base_cls"]
    n_actions = int(shared["n_actions"])
    n_cands = int(shared["n_cands"])
    z_base = shared["z_base"]
    z_l0_surf = shared["z_l0_surf"]
    role, _pair_group = resolve_exp17e_model_role(model)

    m_seed = int(seed) * 7919 + int(sc.seed) * 19 + model_idx * 997 + 13
    if prompt_mode == PROMPT_MODE_CHAT:
        m_seed += 500009
    m_rng = np.random.default_rng(m_seed)

    w_body, _ = np.linalg.qr(m_rng.standard_normal((hidden_dim, k_lat)), mode="reduced")
    w_l0, _ = np.linalg.qr(m_rng.standard_normal((hidden_dim, k_lat)), mode="reduced")
    q_full, _ = np.linalg.qr(m_rng.standard_normal((hidden_dim, hidden_dim)))

    def _orth_vec(norm_val: float) -> np.ndarray:
        v = m_rng.standard_normal(hidden_dim)
        v = v - w_body @ (w_body.T @ v)
        nrm = float(np.linalg.norm(v))
        if nrm <= 1e-12:
            v = q_full[:, -1]
            nrm = float(np.linalg.norm(v))
        return (v / nrm) * norm_val

    mu_base = _orth_vec(8.0 * math.sqrt(float(k_lat)))
    action_offsets = [_orth_vec(4.0 * math.sqrt(float(k_lat))) for _ in range(n_actions)]

    # Build d75 embeddings (same latent geometry across Base and Instruct).
    h_d75 = np.zeros((sc.n_anchors, hidden_dim), dtype=np.float64)
    for b_l, u0 in enumerate(base_anchors.tolist()):
        h_d75[int(u0)] = (
            mu_base
            + (z_base[b_l] @ w_body.T)
            + m_rng.normal(0.0, 0.03, size=(hidden_dim,))
        )
        for a_i in range(n_actions):
            act_anc = int(u0) + 1 + a_i
            h_d75[act_anc] = (
                mu_base
                + action_offsets[a_i]
                + (0.45 * z_base[b_l] @ w_body.T)
                + m_rng.normal(0.0, 0.06, size=(hidden_dim,))
            )

    h_d0 = (
        mu_base[None, :] * 1.4
        + (z_l0_surf @ w_l0.T) * 0.6
        + m_rng.normal(0.0, 0.04, size=(sc.n_anchors, hidden_dim))
    )
    h_d0_qc = (
        mu_base[None, :] * 1.2
        + (z_l0_surf @ w_l0.T) * 0.7
        + m_rng.normal(0.0, 0.03, size=(sc.n_anchors, hidden_dim))
    )
    h_d50 = 0.35 * h_d0 + 0.65 * h_d75 + m_rng.normal(0.0, 0.03, size=(sc.n_anchors, hidden_dim))

    emb_by_depth: dict[float, np.ndarray] = {}
    for d_pct in depth_pcts:
        df = float(d_pct)
        if abs(df - 0.0) <= 1e-6:
            emb_by_depth[df] = h_d0
        elif abs(df - 75.0) <= 1e-6:
            emb_by_depth[df] = h_d75
        elif abs(df - 50.0) <= 1e-6:
            emb_by_depth[df] = h_d50
        else:
            alpha = max(0.0, min(1.0, df / 75.0))
            emb_by_depth[df] = (1.0 - alpha) * h_d0 + alpha * h_d75

    # Readout calibration: Base has partially occluded readout + distractor bias,
    # while Instruct has opened readout on Non-Commutative tasks (preserving d75 probe!).
    n_base = int(base_anchors.shape[0])
    y_oh = np.zeros((n_base, n_cands), dtype=np.float64)
    y_oh[np.arange(n_base), base_cls] = 1.0
    w_lat = np.linalg.solve(
        z_base.T @ z_base + 0.25 * np.eye(k_lat, dtype=np.float64),
        z_base.T @ y_oh,
    )

    if is_noncomm:
        if role == "target_tf_instruct":
            logit_scale = 4.2
            distractor_amp = 0.12
            vocab_pad_mass = 0.05
        elif role == "donor_ssm_base":
            logit_scale = 3.0
            distractor_amp = 0.65
            vocab_pad_mass = 0.10
        else:
            # target_tf_base: readable but gated/partially occluded vs Instruct
            logit_scale = 1.6
            distractor_amp = 1.65
            vocab_pad_mass = 0.25
    else:
        logit_scale = 1.1
        distractor_amp = 1.4
        vocab_pad_mass = 0.30

    w_head = (w_body @ w_lat) * logit_scale
    # Add orthogonal distractor bias driven by a random non-state direction so Base native
    # accuracy & readout strength are authentically lower than Instruct without altering d75 Z.
    dist_dir = _orth_vec(1.0)
    dist_weights = m_rng.normal(0.0, distractor_amp, size=(n_cands,))
    dist_weights -= np.mean(dist_weights)
    w_head = w_head + np.outer(dist_dir, dist_weights)
    b_bias = m_rng.normal(0.0, 0.85 * distractor_amp, size=(n_cands,))
    b_bias -= np.mean(b_bias)
    b_head = -(mu_base @ w_head) + b_bias

    # Mamba Block-0 leak diagnostic vs Transformer parity.
    if model.family.lower() == "ssm":
        l0_min_cos = 0.38265
        l0_max_diff = 1.65625
    else:
        l0_min_cos = 1.0
        l0_max_diff = 0.0

    return {
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "emb_by_depth": emb_by_depth,
        "d0_query_clause": h_d0_qc,
        "w_head": w_head,
        "b_head": b_head,
        "vocab_pad_mass": vocab_pad_mass,
        "l0_vs_hidden_states0_min_cos": l0_min_cos,
        "l0_vs_hidden_states0_max_abs_diff": l0_max_diff,
    }


def _calibrate_mock_head_from_loaded_d75(
    sc: ScenarioSpec,
    x_d75: np.ndarray,
    model: ModelSpec,
    *,
    stalk_dim: int,
    seed: int,
) -> dict[str, Any]:
    """Deterministically calibrate a mock readout head from loaded d75 activations."""
    graph = extract_state_to_state_graph(sc)
    base_anchors = graph["base_anchor_indices"]
    cands = sc.prompts[0].candidate_answers
    n_cands = len(cands)
    cand_to_idx = {c: i for i, c in enumerate(cands)}
    base_cls = np.asarray(
        [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
        dtype=np.int64,
    )

    x_base = np.asarray(x_d75[base_anchors], dtype=np.float64)
    mu_base = np.mean(x_base, axis=0)
    xc = x_base - mu_base[None, :]
    scale = max(float(np.max(np.abs(xc))), 1e-12)
    _, _, vt = np.linalg.svd(xc / scale, full_matrices=False)
    r_eff = min(int(stalk_dim), int(vt.shape[0]))
    v_k = vt[:r_eff].T
    z_base = xc @ v_k
    z_rms = max(float(np.sqrt(np.mean(z_base * z_base))), 1e-12)
    z_n = z_base / z_rms

    y_oh = np.zeros((base_anchors.shape[0], n_cands), dtype=np.float64)
    y_oh[np.arange(base_anchors.shape[0]), base_cls] = 1.0
    w_lat = np.linalg.solve(
        z_n.T @ z_n + 0.35 * np.eye(r_eff, dtype=np.float64),
        z_n.T @ y_oh,
    )

    role, _ = resolve_exp17e_model_role(model)
    is_noncomm = sc.algebra_class == "noncommutative"
    if is_noncomm:
        if role == "target_tf_instruct":
            logit_scale, distractor_amp, vocab_pad_mass = 4.2, 0.12, 0.05
        elif role == "donor_ssm_base":
            logit_scale, distractor_amp, vocab_pad_mass = 3.0, 0.65, 0.10
        else:
            logit_scale, distractor_amp, vocab_pad_mass = 1.6, 1.65, 0.25
    else:
        logit_scale, distractor_amp, vocab_pad_mass = 1.1, 1.4, 0.30

    rng = np.random.default_rng(int(seed) * 17 + int(sc.seed) + sum(ord(c) for c in model.body_id))
    w_head = (v_k @ w_lat) * (logit_scale / z_rms)
    dim = int(x_d75.shape[1])
    orth_dir = rng.standard_normal(dim)
    orth_dir = orth_dir - v_k @ (v_k.T @ orth_dir)
    orth_dir /= max(float(np.linalg.norm(orth_dir)), 1e-12)
    dist_w = rng.normal(0.0, distractor_amp, size=(n_cands,))
    dist_w -= np.mean(dist_w)
    w_head = w_head + np.outer(orth_dir, dist_w)
    b_bias = rng.normal(0.0, 0.85 * distractor_amp, size=(n_cands,))
    b_bias -= np.mean(b_bias)
    b_head = -(mu_base @ w_head) + b_bias

    return {
        "w_head": w_head,
        "b_head": b_head,
        "vocab_pad_mass": vocab_pad_mass,
    }


# ---------------------------------------------------------------------------
# Stage 1A Extraction (Mock & Real HuggingFace)
# ---------------------------------------------------------------------------


def _extract_model_stage1a_mock(
    model: ModelSpec,
    model_idx: int,
    scenarios: Sequence[ScenarioSpec],
    depth_pcts: Sequence[float],
    *,
    activations_dir: Path,
    config_signature: str,
    seed: int,
    resume: bool,
    storage_dtype: str,
    prompt_mode: str,
    shared_latents: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    t_model0 = time.perf_counter()
    model_dir = activations_dir / model.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    role, pair_group = resolve_exp17e_model_role(model)
    hidden_dim, n_layers = _mock_model_dims_and_layers(model, model_idx)
    layer_idx_map = resolve_depth_layer_indices(n_layers, depth_pcts)

    cache_hits = 0
    extracted_count = 0
    cand_accs: list[float] = []
    vocab_accs: list[float] = []
    mean_ents: list[float] = []
    l0_cos_vals: list[float] = []
    l0_diff_vals: list[float] = []
    file_entries: dict[str, dict[str, str]] = {}

    for sc in scenarios:
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{model.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model.body_id}/{sc.scenario_id}.json",
        }
        if resume:
            cached = _try_load_valid_stage1a_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=model,
                scenario=sc,
                depth_pcts=depth_pcts,
                prompt_mode=prompt_mode,
            )
            if cached is not None:
                cache_hits += 1
                cand_accs.append(float(cached["candidate_top1_acc"]))
                vocab_accs.append(float(cached["vocab_top1_acc"]))
                mean_ents.append(float(cached["mean_entropy"]))
                if cached.get("l0_vs_hidden_states0_min_cos") is not None:
                    l0_cos_vals.append(float(cached["l0_vs_hidden_states0_min_cos"]))
                if cached.get("l0_vs_hidden_states0_max_abs_diff") is not None:
                    l0_diff_vals.append(float(cached["l0_vs_hidden_states0_max_abs_diff"]))
                continue

        t_sc0 = time.perf_counter()
        built = _build_mock_model_activations_and_head(
            sc,
            shared_latents[sc.scenario_id],
            model,
            model_idx,
            depth_pcts=depth_pcts,
            seed=seed,
            prompt_mode=prompt_mode,
        )
        h_d75 = built["emb_by_depth"][75.0]
        cand_lp, entropies = _mock_logits_to_cand_lp_and_ent(
            h_d75,
            built["w_head"],
            built["b_head"],
            vocab_pad_mass=float(built["vocab_pad_mass"]),
        )
        cands = sc.prompts[0].candidate_answers
        cand_to_idx = {c: i for i, c in enumerate(cands)}
        true_idx = np.asarray(
            [cand_to_idx[p.target_answer] for p in sc.prompts],
            dtype=np.int64,
        )
        pred_idx = np.argmax(cand_lp, axis=1)
        cand_correct = (pred_idx == true_idx).astype(np.float32)
        vocab_correct = cand_correct.copy()

        prompt_strs = [
            (
                format_chat_template_prompt(p.prompt)
                if prompt_mode == PROMPT_MODE_CHAT
                else p.prompt
            )
            for p in sc.prompts
        ]
        prompt_token_counts = np.asarray(
            [max(8, len(txt.split())) for txt in prompt_strs],
            dtype=np.int32,
        )

        tensors, emb_dtype = _pack_embeddings_with_fp16_guard(
            built["emb_by_depth"],
            storage_dtype=storage_dtype,
            extra_emb_tensors={LAYER0_QUERY_CLAUSE_KEY: built["d0_query_clause"]},
        )
        tensors["entropies"] = np.ascontiguousarray(entropies, dtype=np.float32)
        tensors["candidate_correct"] = np.ascontiguousarray(cand_correct, dtype=np.float32)
        tensors["vocab_correct"] = np.ascontiguousarray(vocab_correct, dtype=np.float32)
        tensors["prompt_token_counts"] = np.ascontiguousarray(
            prompt_token_counts, dtype=np.int32
        )
        tensors["cand_lp"] = np.ascontiguousarray(cand_lp, dtype=np.float32)

        cand_acc = float(np.mean(cand_correct))
        vocab_acc = float(np.mean(vocab_correct))
        mean_ent = float(np.mean(entropies))
        l0_cos = float(built["l0_vs_hidden_states0_min_cos"])
        l0_diff = float(built["l0_vs_hidden_states0_max_abs_diff"])

        meta: dict[str, Any] = {
            "schema_version": EXP17E_EXTRACT_SHARD_SCHEMA_VERSION,
            "config_signature": config_signature,
            "prompt_mode": prompt_mode,
            "body_id": model.body_id,
            "hf_model_id": model.hf_model_id,
            "body_family": model.family,
            "role": role,
            "pair_group": pair_group,
            "scenario_id": sc.scenario_id,
            "algebra_class": sc.algebra_class,
            "algebraic_family": str(sc.metadata.get("algebraic_family", "")),
            "arm": str(sc.metadata.get("arm", sc.algebra_class or "")),
            "group_order": int(sc.metadata.get("group_order", sc.n_base_states or 0)),
            "chat_template_subset": bool(sc.metadata.get("chat_template_subset", False)),
            "n_anchors": int(sc.n_anchors),
            "n_base_states": int(sc.n_base_states or 0),
            "n_layers": int(n_layers),
            "hidden_dim": int(hidden_dim),
            "depth_pcts": [float(d) for d in depth_pcts],
            "layer_index_by_depth": {depth_label(d): int(layer_idx_map[d]) for d in depth_pcts},
            "depth_tensor_keys": {depth_label(d): depth_tensor_key(d) for d in depth_pcts},
            "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
            "layer0_source": LAYER0_SOURCE_DEFAULT,
            "exclude_d0_pre_answer_primary_gate": True,
            "l0_vs_hidden_states0_min_cos": l0_cos,
            "l0_vs_hidden_states0_max_abs_diff": l0_diff,
            "embedding_dtype": emb_dtype,
            "accuracy": cand_acc,
            "candidate_top1_acc": cand_acc,
            "vocab_top1_acc": vocab_acc,
            "mean_entropy": mean_ent,
            "single_token_target_rate": 1.0,
            "candidate_first_token_collision_rate": 0.0,
            "candidate_answers": list(cands),
            "mock_model": True,
            "extract_elapsed_sec": float(time.perf_counter() - t_sc0),
        }
        save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)

        extracted_count += 1
        cand_accs.append(cand_acc)
        vocab_accs.append(vocab_acc)
        mean_ents.append(mean_ent)
        l0_cos_vals.append(l0_cos)
        l0_diff_vals.append(l0_diff)

    return {
        "model_summary": {
            "body_id": model.body_id,
            "hf_model_id": model.hf_model_id,
            "family": model.family,
            "role": role,
            "pair_group": pair_group,
            "n_layers": int(n_layers),
            "hidden_dim": int(hidden_dim),
            "dtype_used": f"mock_{storage_dtype}",
            "device_used": "cpu_mock",
            "peak_vram_mb": None,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": int(cache_hits),
            "extracted_count": int(extracted_count),
            "mean_candidate_top1_acc": float(np.mean(cand_accs)) if cand_accs else 0.0,
            "mean_vocab_top1_acc": float(np.mean(vocab_accs)) if vocab_accs else 0.0,
            "mean_entropy": float(np.mean(mean_ents)) if mean_ents else 0.0,
            "mean_single_token_target_rate": 1.0,
            "mean_candidate_first_token_collision_rate": 0.0,
            "l0_vs_hidden_states0_min_cos": min(l0_cos_vals) if l0_cos_vals else None,
            "l0_vs_hidden_states0_max_abs_diff": max(l0_diff_vals) if l0_diff_vals else None,
        },
        "files": file_entries,
    }


def _extract_hf_pass_for_scenarios(
    *,
    model: Any,
    tokenizer: Any,
    model_spec: ModelSpec,
    scenarios: Sequence[ScenarioSpec],
    cached_metas: Mapping[str, dict[str, Any]],
    depth_pcts: Sequence[float],
    out_dir: Path,
    config_signature: str,
    batch_size: int,
    device: Any,
    model_dtype: Any,
    dtype_label: str,
    storage_dtype: str,
    prompt_mode: str,
    accepts_attention_mask: bool,
    accepts_use_cache: bool,
    accepts_return_dict: bool,
    space_token_ids: frozenset[int],
    embed_mod: Any,
) -> dict[str, Any]:
    """Extract Stage 1A tensors for pending scenarios on an already-loaded HF model."""
    import torch

    t_pass0 = time.perf_counter()
    model_dir = out_dir / model_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    role, pair_group = resolve_exp17e_model_role(model_spec)
    has_l0 = any(abs(float(d)) <= 1e-9 for d in depth_pcts)

    all_metas: dict[str, dict[str, Any]] = dict(cached_metas)
    file_entries: dict[str, dict[str, str]] = {
        sc.scenario_id: {
            "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
        }
        for sc in scenarios
    }
    pending = [sc for sc in scenarios if sc.scenario_id not in cached_metas]
    extracted_count = 0
    n_layers_observed: int | None = None
    hidden_dim_observed: int | None = None
    layer_idx_map: dict[float, int] | None = None

    for sc in pending:
        t_sc0 = time.perf_counter()
        cands_ref = sc.prompts[0].candidate_answers
        cand_token_ids_shared: list[int] = []
        for c_str in cands_ref:
            tid, _ = _first_token_id_and_is_single(
                tokenizer, c_str, space_token_ids=space_token_ids
            )
            cand_token_ids_shared.append(tid)

        target_cand_idx: list[int] = []
        target_vocab_sets: list[tuple[int, ...]] = []
        single_token_flags: list[float] = []
        collision_flags: list[float] = []
        prompts_text: list[str] = []

        for p in sc.prompts:
            if prompt_mode == PROMPT_MODE_CHAT:
                prompts_text.append(format_chat_template_prompt(p.prompt, tokenizer))
            else:
                prompts_text.append(p.prompt)
            _, is_single = _first_token_id_and_is_single(
                tokenizer, p.target_answer, space_token_ids=space_token_ids
            )
            target_cand_idx.append(p.candidate_answers.index(p.target_answer))
            target_vocab_sets.append(
                _target_vocab_match_ids(
                    tokenizer, p.target_answer, space_token_ids=space_token_ids
                )
            )
            single_token_flags.append(1.0 if is_single else 0.0)
            collision_flags.append(
                1.0 if len(set(cand_token_ids_shared)) < len(cand_token_ids_shared) else 0.0
            )

        emb_chunks: dict[float, list[np.ndarray]] = {float(d): [] for d in depth_pcts}
        d0_qc_chunks: list[np.ndarray] = []
        ent_chunks: list[np.ndarray] = []
        cand_lp_chunks: list[np.ndarray] = []
        cand_corr_chunks: list[np.ndarray] = []
        vocab_corr_chunks: list[np.ndarray] = []
        tok_count_chunks: list[np.ndarray] = []
        sc_l0_vs_hs0_min_cos: float | None = None
        sc_l0_vs_hs0_max_abs_diff: float | None = None

        for start in range(0, len(prompts_text), batch_size):
            end = min(start + batch_size, len(prompts_text))
            batch_prompts = prompts_text[start:end]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            lengths_list = _extract_nonpad_lengths_from_attention_mask(attention_mask)
            tok_count_chunks.append(np.asarray(lengths_list, dtype=np.int32))
            spans_batch = (
                locate_query_clause_token_spans(
                    tokenizer, batch_prompts, lengths=lengths_list
                )
                if has_l0
                else None
            )

            fwd_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "output_hidden_states": True,
            }
            if accepts_attention_mask:
                fwd_kwargs["attention_mask"] = attention_mask
            if accepts_use_cache:
                fwd_kwargs["use_cache"] = False
            if accepts_return_dict:
                fwd_kwargs["return_dict"] = True

            def _run_forward(use_amp: bool) -> Any:
                with torch.inference_mode():
                    if use_amp and device.type == "cuda" and model_dtype in (
                        torch.bfloat16,
                        torch.float16,
                    ):
                        with torch.autocast(device_type="cuda", dtype=model_dtype):
                            return model(**fwd_kwargs)
                    return model(**fwd_kwargs)

            outputs = _run_forward(use_amp=True)
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) < 2:
                raise RuntimeError(
                    f"Model {model_spec.hf_model_id!r} did not return hidden_states."
                )

            last_logits_fp32 = select_last_nonpad_positions(
                outputs.logits, attention_mask
            ).float()
            n_layers = len(hidden_states) - 1
            if layer_idx_map is None:
                layer_idx_map = resolve_depth_layer_indices(n_layers, depth_pcts)
                n_layers_observed = n_layers

            def _extract_depth_embs(hs_tuple: Any) -> tuple[dict[float, Any], Any, Any]:
                out_embs: dict[float, Any] = {}
                l0_raw: Any = None
                d0_qc_t: Any = None
                if any(layer_idx_map[float(d)] == 0 for d in depth_pcts):
                    with torch.inference_mode():
                        l0_raw = embed_mod(input_ids).float()
                    if spans_batch is not None:
                        d0_qc_t = pool_layer0_query_clause_mean(
                            l0_raw, attention_mask, spans_batch
                        ).float()
                for d_val in depth_pcts:
                    df = float(d_val)
                    l_idx = layer_idx_map[df]
                    if l_idx == 0:
                        out_embs[df] = pool_layer0_position_weighted(
                            l0_raw, attention_mask
                        ).float()
                    else:
                        out_embs[df] = select_last_nonpad_positions(
                            hs_tuple[l_idx], attention_mask
                        ).float()
                return out_embs, l0_raw, d0_qc_t

            batch_embs_t, l0_raw_t, batch_d0_qc_t = _extract_depth_embs(hidden_states)

            extra_chk = [t for t in (l0_raw_t, batch_d0_qc_t) if t is not None]
            nonfinite_detected = (not bool(torch.isfinite(last_logits_fp32).all().item())) or any(
                not bool(torch.isfinite(t).all().item())
                for t in (*batch_embs_t.values(), *extra_chk)
            )
            if nonfinite_detected and model_dtype != torch.float32:
                print(
                    f"[exp17e-1a][WARN] Non-finite activations in {dtype_label} for "
                    f"{model_spec.body_id} on {sc.scenario_id}; promoting to float32.",
                    flush=True,
                )
                del outputs, hidden_states, last_logits_fp32, batch_embs_t, l0_raw_t, batch_d0_qc_t
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                model.float()
                model_dtype = torch.float32
                dtype_label = "float32_fallback"
                outputs = _run_forward(use_amp=False)
                hidden_states = outputs.hidden_states
                last_logits_fp32 = select_last_nonpad_positions(
                    outputs.logits, attention_mask
                ).float()
                batch_embs_t, l0_raw_t, batch_d0_qc_t = _extract_depth_embs(hidden_states)

            if not bool(torch.isfinite(last_logits_fp32).all().item()):
                raise RuntimeError(
                    f"Non-finite logits persisted in fp32 for {model_spec.body_id} on {sc.scenario_id}."
                )

            if l0_raw_t is not None:
                mask_np = (attention_mask > 0).cpu().numpy()
                l0_np = l0_raw_t.detach().cpu().numpy().astype(np.float64)
                hs0_np = hidden_states[0].float().detach().cpu().numpy().astype(np.float64)
                if l0_np.shape == hs0_np.shape:
                    a_valid = l0_np[mask_np]
                    b_valid = hs0_np[mask_np]
                    if (
                        a_valid.size > 0
                        and bool(np.all(np.isfinite(a_valid)))
                        and bool(np.all(np.isfinite(b_valid)))
                    ):
                        b_diff = float(np.max(np.abs(a_valid - b_valid)))
                        na = np.linalg.norm(a_valid, axis=1)
                        nb = np.linalg.norm(b_valid, axis=1)
                        cos_vec = np.clip(
                            np.sum(a_valid * b_valid, axis=1)
                            / np.maximum(na * nb, 1e-15),
                            -1.0,
                            1.0,
                        )
                        b_cos = float(np.min(cos_vec))
                        sc_l0_vs_hs0_min_cos = (
                            b_cos
                            if sc_l0_vs_hs0_min_cos is None
                            else min(sc_l0_vs_hs0_min_cos, b_cos)
                        )
                        sc_l0_vs_hs0_max_abs_diff = (
                            b_diff
                            if sc_l0_vs_hs0_max_abs_diff is None
                            else max(sc_l0_vs_hs0_max_abs_diff, b_diff)
                        )

            batch_cand_lp, batch_ent = _logits_to_cand_lp_and_ent_torch(
                last_logits_fp32, cand_token_ids_shared
            )
            top1_ids = torch.argmax(last_logits_fp32, dim=-1).cpu().numpy()
            bsz = end - start
            b_cand = np.zeros(bsz, dtype=np.float32)
            b_vocab = np.zeros(bsz, dtype=np.float32)
            for local_i in range(bsz):
                gi = start + local_i
                b_cand[local_i] = (
                    1.0 if int(np.argmax(batch_cand_lp[local_i])) == target_cand_idx[gi] else 0.0
                )
                b_vocab[local_i] = (
                    1.0 if int(top1_ids[local_i]) in target_vocab_sets[gi] else 0.0
                )

            for d_pct in depth_pcts:
                arr_np = batch_embs_t[float(d_pct)].cpu().numpy().astype(np.float32)
                if not bool(np.all(np.isfinite(arr_np))):
                    raise RuntimeError(
                        f"Non-finite hidden states at depth={d_pct} for "
                        f"{model_spec.body_id} on {sc.scenario_id}."
                    )
                hidden_dim_observed = int(arr_np.shape[1])
                emb_chunks[float(d_pct)].append(arr_np)

            if batch_d0_qc_t is not None:
                qc_np = batch_d0_qc_t.cpu().numpy().astype(np.float32)
                if not bool(np.all(np.isfinite(qc_np))):
                    raise RuntimeError(
                        f"Non-finite emb__d0_query_clause for {model_spec.body_id} on {sc.scenario_id}."
                    )
                d0_qc_chunks.append(qc_np)

            ent_chunks.append(batch_ent)
            cand_lp_chunks.append(batch_cand_lp)
            cand_corr_chunks.append(b_cand)
            vocab_corr_chunks.append(b_vocab)

        emb_by_depth = {
            float(d): np.concatenate(emb_chunks[float(d)], axis=0) for d in depth_pcts
        }
        extra_emb: dict[str, np.ndarray] = {}
        if len(d0_qc_chunks) > 0:
            extra_emb[LAYER0_QUERY_CLAUSE_KEY] = np.concatenate(d0_qc_chunks, axis=0)

        entropies = np.concatenate(ent_chunks, axis=0).astype(np.float32)
        cand_lp = np.concatenate(cand_lp_chunks, axis=0).astype(np.float32)
        cand_correct = np.concatenate(cand_corr_chunks, axis=0).astype(np.float32)
        vocab_correct = np.concatenate(vocab_corr_chunks, axis=0).astype(np.float32)
        prompt_token_counts = np.concatenate(tok_count_chunks, axis=0).astype(np.int32)

        tensors, emb_dtype = _pack_embeddings_with_fp16_guard(
            emb_by_depth,
            storage_dtype=storage_dtype,
            extra_emb_tensors=extra_emb,
        )
        tensors["entropies"] = np.ascontiguousarray(entropies, dtype=np.float32)
        tensors["candidate_correct"] = np.ascontiguousarray(cand_correct, dtype=np.float32)
        tensors["vocab_correct"] = np.ascontiguousarray(vocab_correct, dtype=np.float32)
        tensors["prompt_token_counts"] = np.ascontiguousarray(
            prompt_token_counts, dtype=np.int32
        )
        tensors["cand_lp"] = np.ascontiguousarray(cand_lp, dtype=np.float32)

        cand_acc = float(np.mean(cand_correct))
        vocab_acc = float(np.mean(vocab_correct))
        mean_ent = float(np.mean(entropies))
        single_tok_rate = float(np.mean(single_token_flags))

        if layer_idx_map is None or n_layers_observed is None or hidden_dim_observed is None:
            raise RuntimeError(f"Failed to resolve layer metadata for {model_spec.body_id}.")

        meta: dict[str, Any] = {
            "schema_version": EXP17E_EXTRACT_SHARD_SCHEMA_VERSION,
            "config_signature": config_signature,
            "prompt_mode": prompt_mode,
            "body_id": model_spec.body_id,
            "hf_model_id": model_spec.hf_model_id,
            "body_family": model_spec.family,
            "role": role,
            "pair_group": pair_group,
            "scenario_id": sc.scenario_id,
            "algebra_class": sc.algebra_class,
            "algebraic_family": str(sc.metadata.get("algebraic_family", "")),
            "arm": str(sc.metadata.get("arm", sc.algebra_class or "")),
            "group_order": int(sc.metadata.get("group_order", sc.n_base_states or 0)),
            "chat_template_subset": bool(sc.metadata.get("chat_template_subset", False)),
            "n_anchors": int(sc.n_anchors),
            "n_base_states": int(sc.n_base_states or 0),
            "n_layers": int(n_layers_observed),
            "hidden_dim": int(hidden_dim_observed),
            "depth_pcts": [float(d) for d in depth_pcts],
            "layer_index_by_depth": {
                depth_label(d): int(layer_idx_map[float(d)]) for d in depth_pcts
            },
            "depth_tensor_keys": {depth_label(d): depth_tensor_key(d) for d in depth_pcts},
            "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
            "layer0_source": LAYER0_SOURCE_DEFAULT,
            "exclude_d0_pre_answer_primary_gate": True,
            "l0_vs_hidden_states0_min_cos": sc_l0_vs_hs0_min_cos,
            "l0_vs_hidden_states0_max_abs_diff": sc_l0_vs_hs0_max_abs_diff,
            "embedding_dtype": emb_dtype,
            "accuracy": cand_acc,
            "candidate_top1_acc": cand_acc,
            "vocab_top1_acc": vocab_acc,
            "mean_entropy": mean_ent,
            "single_token_target_rate": single_tok_rate,
            "candidate_first_token_collision_rate": float(np.mean(collision_flags)),
            "candidate_answers": list(cands_ref),
            "mock_model": False,
            "extract_elapsed_sec": float(time.perf_counter() - t_sc0),
        }
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
        all_metas[sc.scenario_id] = meta
        extracted_count += 1

    if n_layers_observed is None or hidden_dim_observed is None:
        sample_m = next(iter(all_metas.values()))
        n_layers_observed = int(sample_m["n_layers"])
        hidden_dim_observed = int(sample_m["hidden_dim"])

    l0_cos_list = [
        float(m["l0_vs_hidden_states0_min_cos"])
        for m in all_metas.values()
        if m.get("l0_vs_hidden_states0_min_cos") is not None
    ]
    l0_diff_list = [
        float(m["l0_vs_hidden_states0_max_abs_diff"])
        for m in all_metas.values()
        if m.get("l0_vs_hidden_states0_max_abs_diff") is not None
    ]

    return {
        "model_summary": {
            "body_id": model_spec.body_id,
            "hf_model_id": model_spec.hf_model_id,
            "family": model_spec.family,
            "role": role,
            "pair_group": pair_group,
            "n_layers": int(n_layers_observed),
            "hidden_dim": int(hidden_dim_observed),
            "dtype_used": dtype_label,
            "device_used": str(device),
            "peak_vram_mb": None,
            "elapsed_sec": float(time.perf_counter() - t_pass0),
            "cache_hits": len(cached_metas),
            "extracted_count": int(extracted_count),
            "mean_candidate_top1_acc": float(
                np.mean([float(m["candidate_top1_acc"]) for m in all_metas.values()])
            ),
            "mean_vocab_top1_acc": float(
                np.mean([float(m["vocab_top1_acc"]) for m in all_metas.values()])
            ),
            "mean_entropy": float(
                np.mean([float(m["mean_entropy"]) for m in all_metas.values()])
            ),
            "mean_single_token_target_rate": float(
                np.mean([float(m["single_token_target_rate"]) for m in all_metas.values()])
            ),
            "mean_candidate_first_token_collision_rate": float(
                np.mean(
                    [
                        float(m.get("candidate_first_token_collision_rate", 0.0))
                        for m in all_metas.values()
                    ]
                )
            ),
            "l0_vs_hidden_states0_min_cos": min(l0_cos_list) if l0_cos_list else None,
            "l0_vs_hidden_states0_max_abs_diff": max(l0_diff_list) if l0_diff_list else None,
        },
        "files": file_entries,
        "model_dtype": model_dtype,
        "dtype_label": dtype_label,
    }


def _build_stage1a_manifest(
    *,
    scenarios: Sequence[ScenarioSpec],
    model_summaries: Sequence[dict[str, Any]],
    files_map: Mapping[str, Mapping[str, Mapping[str, str]]],
    audit_report: Mapping[str, Any],
    config_signature: str,
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    storage_dtype: str,
    depth_pcts: Sequence[float],
    prompt_mode: str,
    elapsed_sec: float,
) -> dict[str, Any]:
    vram_vals = [
        float(m["peak_vram_mb"]) for m in model_summaries if m.get("peak_vram_mb") is not None
    ]
    return {
        "schema_version": EXP17E_EXTRACT_MANIFEST_SCHEMA_VERSION,
        "shard_schema_version": EXP17E_EXTRACT_SHARD_SCHEMA_VERSION,
        "versions": {
            "scenario_version": EXP17E_SCENARIO_VERSION,
            "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
            "preprocess_version": EXP17_PREPROCESS_VERSION,
        },
        "config_signature": config_signature,
        "prompt_mode": str(prompt_mode),
        "mode": str(mode),
        "seed": int(seed),
        "mock_models": bool(mock_models),
        "bf16_requested": bool(bf16),
        "storage_dtype_requested": str(storage_dtype),
        "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
        "layer0_source": LAYER0_SOURCE_DEFAULT,
        "exclude_d0_pre_answer_primary_gate": True,
        "depth_pcts": [float(d) for d in depth_pcts],
        "models": list(model_summaries),
        "scenarios": [_scenario_metadata_dict(sc) for sc in scenarios],
        "files": {k: dict(v) for k, v in files_map.items()},
        "scenario_audit": dict(audit_report),
        "aggregate_stats": {
            "total_elapsed_sec": float(elapsed_sec),
            "total_cache_hits": int(sum(int(m["cache_hits"]) for m in model_summaries)),
            "total_extracted": int(sum(int(m["extracted_count"]) for m in model_summaries)),
            "peak_vram_mb": max(vram_vals) if vram_vals else None,
            "per_model_accuracy": {
                m["body_id"]: float(m["mean_candidate_top1_acc"]) for m in model_summaries
            },
            "per_model_vocab_accuracy": {
                m["body_id"]: float(m["mean_vocab_top1_acc"]) for m in model_summaries
            },
            "per_model_entropy": {
                m["body_id"]: float(m["mean_entropy"]) for m in model_summaries
            },
            "per_model_single_token_target_rate": {
                m["body_id"]: float(m["mean_single_token_target_rate"])
                for m in model_summaries
            },
        },
    }


def run_exp17e_stage1a(
    *,
    output_dir: str | Path,
    allow_artifacts_output: bool = False,
    mode: str = "full",
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    depth_pcts: Sequence[float] = EXP17E_DEFAULT_DEPTH_PCTS,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    storage_dtype: str = "float32",
    resume: bool = False,
    seed: int = EXP17E_SEED_BASE,
    mock_models: bool = False,
    run_chat_template_control: bool = False,
) -> dict[str, Any]:
    """Run exp17e Stage 1A activation extraction (raw completion + optional chat control)."""
    t0 = time.perf_counter()
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or int(batch_size) < 1
    ):
        raise ValueError(f"batch_size must be an integer >= 1 (got {batch_size!r}).")
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {VALID_STORAGE_DTYPES} (got {storage_dtype!r})."
        )
    if len(models) < 2:
        raise ValueError(f"models must specify at least 2 models (got {len(models)}).")
    if len({m.body_id for m in models}) != len(models):
        raise ValueError("models must have unique body_id values.")

    out_path = validate_output_dir(
        output_dir, allow_artifacts_output=allow_artifacts_output
    )
    act_dir = out_path / "stage1a_activations"
    act_dir.mkdir(parents=True, exist_ok=True)

    # Mandatory pre-GPU confirmatory scenario audit BEFORE loading any model.
    scenarios = select_exp17e_scenarios_for_mode(mode, seed_base=int(seed))
    audit_report = audit_exp17e_scenario_suite(
        scenarios,
        check_exp17_overlap=True,
        check_cv_folds=True,
        require_full_suite=(mode == "full"),
        raise_on_failure=True,
    )

    clean_depths = tuple(sorted({float(d) for d in depth_pcts}))
    if 0.0 not in clean_depths or 75.0 not in clean_depths:
        raise ValueError("Stage 1A depth_pcts must include 0.0 and 75.0.")

    raw_sig = compute_exp17e_stage1a_config_signature(
        models=models,
        depth_pcts=clean_depths,
        scenarios=scenarios,
        mode=mode,
        seed=int(seed),
        mock_models=bool(mock_models),
        bf16=bool(bf16),
        storage_dtype=storage_dtype,
        prompt_mode=PROMPT_MODE_RAW,
    )

    chat_scenarios = select_chat_template_control_scenarios(scenarios)
    instruct_models = [
        m for m in models if resolve_exp17e_model_role(m)[0] == "target_tf_instruct"
    ]
    do_chat = bool(run_chat_template_control and len(chat_scenarios) > 0 and len(instruct_models) > 0)
    chat_dir = out_path / "stage1a_chat_template_activations"
    chat_sig: str | None = None
    chat_audit: dict[str, Any] | None = None
    if do_chat:
        chat_dir.mkdir(parents=True, exist_ok=True)
        chat_audit = audit_exp17e_scenario_suite(
            chat_scenarios,
            check_exp17_overlap=True,
            check_cv_folds=True,
            require_full_suite=False,
            raise_on_failure=True,
        )
        chat_sig = compute_exp17e_stage1a_config_signature(
            models=instruct_models,
            depth_pcts=clean_depths,
            scenarios=chat_scenarios,
            mode=mode,
            seed=int(seed),
            mock_models=bool(mock_models),
            bf16=bool(bf16),
            storage_dtype=storage_dtype,
            prompt_mode=PROMPT_MODE_CHAT,
        )

    print(
        f"[exp17e-1a] mode={mode} scenarios={len(scenarios)} models={[m.body_id for m in models]} "
        f"depths={list(clean_depths)} chat_ctrl={do_chat} ({len(chat_scenarios)} sc) "
        f"mock={mock_models} resume={resume} sig={raw_sig[:12]}",
        flush=True,
    )

    shared_latents: dict[str, dict[str, Any]] = {}
    if mock_models:
        for sc in scenarios:
            shared_latents[sc.scenario_id] = _build_mock_scenario_shared_latent(
                sc, stalk_dim=EXP17E_PRIMARY_STALK_DIM, seed=int(seed)
            )

    raw_model_summaries: list[dict[str, Any]] = []
    raw_files_map: dict[str, dict[str, dict[str, str]]] = {}
    chat_model_summaries: list[dict[str, Any]] = []
    chat_files_map: dict[str, dict[str, dict[str, str]]] = {}

    for m_idx, model_spec in enumerate(models):
        role, _ = resolve_exp17e_model_role(model_spec)
        is_chat_target = bool(do_chat and role == "target_tf_instruct" and chat_sig is not None)

        if mock_models:
            res_raw = _extract_model_stage1a_mock(
                model_spec,
                m_idx,
                scenarios,
                clean_depths,
                activations_dir=act_dir,
                config_signature=raw_sig,
                seed=int(seed),
                resume=bool(resume),
                storage_dtype=storage_dtype,
                prompt_mode=PROMPT_MODE_RAW,
                shared_latents=shared_latents,
            )
            raw_model_summaries.append(res_raw["model_summary"])
            raw_files_map[model_spec.body_id] = res_raw["files"]

            if is_chat_target and chat_sig is not None:
                res_chat = _extract_model_stage1a_mock(
                    model_spec,
                    m_idx,
                    chat_scenarios,
                    clean_depths,
                    activations_dir=chat_dir,
                    config_signature=chat_sig,
                    seed=int(seed),
                    resume=bool(resume),
                    storage_dtype=storage_dtype,
                    prompt_mode=PROMPT_MODE_CHAT,
                    shared_latents=shared_latents,
                )
                chat_model_summaries.append(res_chat["model_summary"])
                chat_files_map[model_spec.body_id] = res_chat["files"]
        else:
            # Check cache before importing torch/transformers.
            raw_cached: dict[str, dict[str, Any]] = {}
            for sc in scenarios:
                if resume:
                    c_meta = _try_load_valid_stage1a_cache(
                        act_dir / model_spec.body_id / f"{sc.scenario_id}.safetensors",
                        act_dir / model_spec.body_id / f"{sc.scenario_id}.json",
                        expected_config_signature=raw_sig,
                        model=model_spec,
                        scenario=sc,
                        depth_pcts=clean_depths,
                        prompt_mode=PROMPT_MODE_RAW,
                    )
                    if c_meta is not None:
                        raw_cached[sc.scenario_id] = c_meta

            chat_cached: dict[str, dict[str, Any]] = {}
            if is_chat_target and chat_sig is not None:
                for sc in chat_scenarios:
                    if resume:
                        c_meta = _try_load_valid_stage1a_cache(
                            chat_dir / model_spec.body_id / f"{sc.scenario_id}.safetensors",
                            chat_dir / model_spec.body_id / f"{sc.scenario_id}.json",
                            expected_config_signature=chat_sig,
                            model=model_spec,
                            scenario=sc,
                            depth_pcts=clean_depths,
                            prompt_mode=PROMPT_MODE_CHAT,
                        )
                        if c_meta is not None:
                            chat_cached[sc.scenario_id] = c_meta

            need_raw = len(raw_cached) < len(scenarios)
            need_chat = is_chat_target and (len(chat_cached) < len(chat_scenarios))

            if not need_raw and not need_chat:
                sample_raw = next(iter(raw_cached.values()))
                pair_grp = resolve_exp17e_model_role(model_spec)[1]
                raw_l0_cos = [
                    float(m["l0_vs_hidden_states0_min_cos"])
                    for m in raw_cached.values()
                    if m.get("l0_vs_hidden_states0_min_cos") is not None
                ]
                raw_l0_diff = [
                    float(m["l0_vs_hidden_states0_max_abs_diff"])
                    for m in raw_cached.values()
                    if m.get("l0_vs_hidden_states0_max_abs_diff") is not None
                ]
                raw_model_summaries.append(
                    {
                        "body_id": model_spec.body_id,
                        "hf_model_id": model_spec.hf_model_id,
                        "family": model_spec.family,
                        "role": role,
                        "pair_group": pair_grp,
                        "n_layers": int(sample_raw["n_layers"]),
                        "hidden_dim": int(sample_raw["hidden_dim"]),
                        "dtype_used": "cached",
                        "device_used": "cached",
                        "peak_vram_mb": None,
                        "elapsed_sec": 0.0,
                        "cache_hits": len(raw_cached),
                        "extracted_count": 0,
                        "mean_candidate_top1_acc": float(
                            np.mean([float(m["candidate_top1_acc"]) for m in raw_cached.values()])
                        ),
                        "mean_vocab_top1_acc": float(
                            np.mean([float(m["vocab_top1_acc"]) for m in raw_cached.values()])
                        ),
                        "mean_entropy": float(
                            np.mean([float(m["mean_entropy"]) for m in raw_cached.values()])
                        ),
                        "mean_single_token_target_rate": float(
                            np.mean(
                                [float(m["single_token_target_rate"]) for m in raw_cached.values()]
                            )
                        ),
                        "mean_candidate_first_token_collision_rate": float(
                            np.mean(
                                [
                                    float(m.get("candidate_first_token_collision_rate", 0.0))
                                    for m in raw_cached.values()
                                ]
                            )
                        ),
                        "l0_vs_hidden_states0_min_cos": min(raw_l0_cos) if raw_l0_cos else None,
                        "l0_vs_hidden_states0_max_abs_diff": (
                            max(raw_l0_diff) if raw_l0_diff else None
                        ),
                    }
                )
                raw_files_map[model_spec.body_id] = {
                    sc.scenario_id: {
                        "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
                        "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
                    }
                    for sc in scenarios
                }
                if is_chat_target:
                    sample_ch = next(iter(chat_cached.values()))
                    chat_model_summaries.append(
                        {
                            "body_id": model_spec.body_id,
                            "hf_model_id": model_spec.hf_model_id,
                            "family": model_spec.family,
                            "role": role,
                            "pair_group": pair_grp,
                            "n_layers": int(sample_ch["n_layers"]),
                            "hidden_dim": int(sample_ch["hidden_dim"]),
                            "dtype_used": "cached",
                            "device_used": "cached",
                            "peak_vram_mb": None,
                            "elapsed_sec": 0.0,
                            "cache_hits": len(chat_cached),
                            "extracted_count": 0,
                            "mean_candidate_top1_acc": float(
                                np.mean(
                                    [float(m["candidate_top1_acc"]) for m in chat_cached.values()]
                                )
                            ),
                            "mean_vocab_top1_acc": float(
                                np.mean([float(m["vocab_top1_acc"]) for m in chat_cached.values()])
                            ),
                            "mean_entropy": float(
                                np.mean([float(m["mean_entropy"]) for m in chat_cached.values()])
                            ),
                            "mean_single_token_target_rate": float(
                                np.mean(
                                    [
                                        float(m["single_token_target_rate"])
                                        for m in chat_cached.values()
                                    ]
                                )
                            ),
                            "mean_candidate_first_token_collision_rate": 0.0,
                            "l0_vs_hidden_states0_min_cos": None,
                            "l0_vs_hidden_states0_max_abs_diff": None,
                        }
                    )
                    chat_files_map[model_spec.body_id] = {
                        sc.scenario_id: {
                            "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
                            "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
                        }
                        for sc in chat_scenarios
                    }
                continue

            # Lazy heavy imports strictly inside real-HF path.
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dev_obj, model_dtype, dtype_label = _resolve_torch_device_and_dtype(
                torch, device_arg=device, bf16=bf16
            )
            if dev_obj.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev_obj)

            print(
                f"[exp17e-1a] Loading {model_spec.body_id} ({model_spec.hf_model_id}) "
                f"on {dev_obj} dtype={dtype_label}",
                flush=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_spec.hf_model_id)
            tokenizer.padding_side = "right"
            if tokenizer.pad_token is None:
                if tokenizer.eos_token is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                elif tokenizer.unk_token is not None:
                    tokenizer.pad_token = tokenizer.unk_token
                else:
                    raise ValueError(
                        f"Tokenizer for {model_spec.hf_model_id!r} has no pad/eos/unk token."
                    )

            try:
                hf_model = AutoModelForCausalLM.from_pretrained(
                    model_spec.hf_model_id,
                    low_cpu_mem_usage=True,
                    dtype=model_dtype,
                )
            except TypeError:
                hf_model = AutoModelForCausalLM.from_pretrained(
                    model_spec.hf_model_id,
                    low_cpu_mem_usage=True,
                    torch_dtype=model_dtype,
                )
            hf_model.to(dev_obj)
            hf_model.eval()

            forward_params = inspect.signature(hf_model.forward).parameters
            accepts_attention_mask = "attention_mask" in forward_params
            accepts_use_cache = "use_cache" in forward_params
            accepts_return_dict = "return_dict" in forward_params
            space_token_ids = _standalone_space_token_ids(tokenizer)
            embed_mod = resolve_input_embedding_module(hf_model)

            try:
                res_raw_hf = _extract_hf_pass_for_scenarios(
                    model=hf_model,
                    tokenizer=tokenizer,
                    model_spec=model_spec,
                    scenarios=scenarios,
                    cached_metas=raw_cached,
                    depth_pcts=clean_depths,
                    out_dir=act_dir,
                    config_signature=raw_sig,
                    batch_size=int(batch_size),
                    device=dev_obj,
                    model_dtype=model_dtype,
                    dtype_label=dtype_label,
                    storage_dtype=storage_dtype,
                    prompt_mode=PROMPT_MODE_RAW,
                    accepts_attention_mask=accepts_attention_mask,
                    accepts_use_cache=accepts_use_cache,
                    accepts_return_dict=accepts_return_dict,
                    space_token_ids=space_token_ids,
                    embed_mod=embed_mod,
                )
                model_dtype = res_raw_hf["model_dtype"]
                dtype_label = res_raw_hf["dtype_label"]
                raw_ms = dict(res_raw_hf["model_summary"])

                if is_chat_target and chat_sig is not None:
                    res_chat_hf = _extract_hf_pass_for_scenarios(
                        model=hf_model,
                        tokenizer=tokenizer,
                        model_spec=model_spec,
                        scenarios=chat_scenarios,
                        cached_metas=chat_cached,
                        depth_pcts=clean_depths,
                        out_dir=chat_dir,
                        config_signature=chat_sig,
                        batch_size=int(batch_size),
                        device=dev_obj,
                        model_dtype=model_dtype,
                        dtype_label=dtype_label,
                        storage_dtype=storage_dtype,
                        prompt_mode=PROMPT_MODE_CHAT,
                        accepts_attention_mask=accepts_attention_mask,
                        accepts_use_cache=accepts_use_cache,
                        accepts_return_dict=accepts_return_dict,
                        space_token_ids=space_token_ids,
                        embed_mod=embed_mod,
                    )
                    chat_ms = dict(res_chat_hf["model_summary"])
                    if dev_obj.type == "cuda":
                        chat_ms["peak_vram_mb"] = float(
                            torch.cuda.max_memory_allocated(dev_obj) / (1024.0 * 1024.0)
                        )
                    chat_model_summaries.append(chat_ms)
                    chat_files_map[model_spec.body_id] = res_chat_hf["files"]

                if dev_obj.type == "cuda":
                    raw_ms["peak_vram_mb"] = float(
                        torch.cuda.max_memory_allocated(dev_obj) / (1024.0 * 1024.0)
                    )
                raw_model_summaries.append(raw_ms)
                raw_files_map[model_spec.body_id] = res_raw_hf["files"]
            finally:
                del hf_model
                del tokenizer
                gc.collect()
                if dev_obj.type == "cuda":
                    torch.cuda.empty_cache()

        ms_p = raw_model_summaries[-1]
        print(
            f"  -> {model_spec.body_id:20s} ({ms_p['role']:18s}) | "
            f"cand_acc={ms_p['mean_candidate_top1_acc']:.3f} "
            f"l0_cos={ms_p['l0_vs_hidden_states0_min_cos']} "
            f"hits={ms_p['cache_hits']} ext={ms_p['extracted_count']}",
            flush=True,
        )

    raw_manifest = _build_stage1a_manifest(
        scenarios=scenarios,
        model_summaries=raw_model_summaries,
        files_map=raw_files_map,
        audit_report=audit_report,
        config_signature=raw_sig,
        mode=mode,
        seed=int(seed),
        mock_models=bool(mock_models),
        bf16=bool(bf16),
        storage_dtype=storage_dtype,
        depth_pcts=clean_depths,
        prompt_mode=PROMPT_MODE_RAW,
        elapsed_sec=float(time.perf_counter() - t0),
    )
    raw_manifest_path = save_json_atomic(act_dir / "manifest.json", raw_manifest)
    raw_manifest["manifest_path"] = str(raw_manifest_path)

    chat_manifest: dict[str, Any] | None = None
    if do_chat and chat_sig is not None and chat_audit is not None:
        chat_manifest = _build_stage1a_manifest(
            scenarios=chat_scenarios,
            model_summaries=chat_model_summaries,
            files_map=chat_files_map,
            audit_report=chat_audit,
            config_signature=chat_sig,
            mode=mode,
            seed=int(seed),
            mock_models=bool(mock_models),
            bf16=bool(bf16),
            storage_dtype=storage_dtype,
            depth_pcts=clean_depths,
            prompt_mode=PROMPT_MODE_CHAT,
            elapsed_sec=float(time.perf_counter() - t0),
        )
        chat_manifest_path = save_json_atomic(chat_dir / "manifest.json", chat_manifest)
        chat_manifest["manifest_path"] = str(chat_manifest_path)

    return {
        "stage1a_manifest": raw_manifest,
        "stage1a_dir": str(act_dir),
        "chat_template_manifest": chat_manifest,
        "chat_stage1a_dir": str(chat_dir) if chat_manifest is not None else None,
    }


# ---------------------------------------------------------------------------
# Stage 1B Loader, Cache Validation & Steering Execution
# ---------------------------------------------------------------------------


def _resolve_stage1a_manifest_dir(stage1a_dir: str | Path) -> tuple[Path, Path]:
    base = Path(stage1a_dir)
    if (base / "manifest.json").is_file():
        return base, base / "manifest.json"
    if (base / "stage1a_activations" / "manifest.json").is_file():
        return base / "stage1a_activations", base / "stage1a_activations" / "manifest.json"
    raise FileNotFoundError(
        f"Could not find Stage 1A manifest.json under {base} or {base / 'stage1a_activations'}."
    )


def load_exp17e_stage1a_activations(
    stage1a_dir: str | Path,
    models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    *,
    depths: Sequence[float] = (0.0, 75.0),
) -> tuple[dict[str, dict[str, dict[float, np.ndarray]]], str]:
    """Load frozen Stage 1A activations indexed by ``scenario_id -> body_id -> depth -> (N, D)``."""
    act_root, manifest_path = _resolve_stage1a_manifest_dir(stage1a_dir)
    manifest = load_json_strict(manifest_path)
    sig = str(manifest.get("config_signature", ""))
    if not sig:
        raise ValueError(f"Stage 1A manifest {manifest_path} missing config_signature.")
    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping):
        raise ValueError(f"Stage 1A manifest {manifest_path} missing 'files'.")

    out: dict[str, dict[str, dict[float, np.ndarray]]] = {
        sc.scenario_id: {} for sc in scenarios
    }
    for model in models:
        m_files = files_map.get(model.body_id)
        if not isinstance(m_files, Mapping):
            raise ValueError(
                f"Body {model.body_id!r} missing from Stage 1A manifest {manifest_path}."
            )
        for sc in scenarios:
            entry = m_files.get(sc.scenario_id)
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"Scenario {sc.scenario_id!r} for {model.body_id!r} missing in {manifest_path}."
                )
            st_path = act_root / str(entry["safetensors"])
            meta_path = act_root / str(entry["metadata"])
            tensors, _ = load_activation_bundle(st_path, metadata_path=meta_path)
            d_map: dict[float, np.ndarray] = {}
            for d_pct in depths:
                t_key = depth_tensor_key(float(d_pct))
                if t_key not in tensors:
                    raise ValueError(
                        f"Missing tensor {t_key!r} in Stage 1A shard {st_path}."
                    )
                d_map[float(d_pct)] = np.asarray(tensors[t_key], dtype=np.float64)
            out[sc.scenario_id][model.body_id] = d_map
    return out, sig


def _expected_stage1b_key_count(
    n_donors: int,
    *,
    stalk_dims: Sequence[int],
    alpha_grid: Sequence[float],
    include_two_step: bool,
) -> int:
    """Minimum expected tensor count for Stage 1B cache validation without building deltas."""
    pos_alphas = [float(a) for a in alpha_grid if float(a) > 0.0]
    alt_ks = [int(k) for k in stalk_dims if int(k) != EXP17E_PRIMARY_STALK_DIM]
    n_a_entries = (
        1
        + (3 + 2 * n_donors) * len(pos_alphas)
        + 3
        + 3 * n_donors
        + len(alt_ks) * (2 + n_donors)
    )
    count = 4 + 2 * n_a_entries
    if include_two_step:
        n_a2s_entries = 1 + 6 + 3 * n_donors
        count += 3 + 2 * n_a2s_entries
    return count


def _try_load_valid_stage1b_cache(
    st_path: Path,
    meta_path: Path,
    *,
    expected_config_signature: str,
    model: ModelSpec,
    scenario: ScenarioSpec,
    expected_keys: Sequence[str] | None,
    prompt_mode: str,
    min_tensor_count: int = 8,
) -> dict[str, Any] | None:
    if not st_path.is_file() or not meta_path.is_file():
        return None
    try:
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_config_signature,
        )
    except Exception:
        return None
    if meta.get("schema_version") != EXP17E_STEER_SHARD_SCHEMA_VERSION:
        return None
    if meta.get("prompt_mode") != prompt_mode:
        return None
    if meta.get("body_id") != model.body_id or meta.get("scenario_id") != scenario.scenario_id:
        return None
    if meta.get("body_family") != model.family:
        return None
    if len(tensors) < min_tensor_count or "base_native_correct" not in tensors:
        return None
    if expected_keys is not None:
        for k in expected_keys:
            if k not in tensors:
                return None
    for arr in tensors.values():
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    return meta


def _run_stage1b_target_mock(
    target_spec: ModelSpec,
    donor_ids: Sequence[str],
    all_models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    shards_dir: Path,
    config_signature: str,
    primary_stalk_dim: int,
    stalk_dims: Sequence[int],
    alpha_grid: Sequence[float],
    primary_alpha: float,
    include_two_step: bool,
    resume: bool,
    seed: int,
    force_full_hook: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    t_model0 = time.perf_counter()
    model_dir = shards_dir / target_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    role, pair_group = resolve_exp17e_model_role(target_spec)
    body_families = {m.body_id: m.family for m in all_models}

    file_entries: dict[str, dict[str, str]] = {}
    cache_hits = 0
    executed_count = 0

    for sc in scenarios:
        t_sc0 = time.perf_counter()
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{target_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{target_spec.body_id}/{sc.scenario_id}.json",
        }
        if resume:
            cached = _try_load_valid_stage1b_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=target_spec,
                scenario=sc,
                expected_keys=None,
                prompt_mode=prompt_mode,
                min_tensor_count=_expected_stage1b_key_count(
                    len(donor_ids),
                    stalk_dims=stalk_dims,
                    alpha_grid=alpha_grid,
                    include_two_step=bool(include_two_step),
                ),
            )
            if cached is not None:
                cache_hits += 1
                continue

        plan = build_exp17e_steering_plan(
            sc,
            activations_by_scenario[sc.scenario_id],
            target_spec.body_id,
            donor_ids,
            body_families=body_families,
            models=all_models,
            primary_stalk_dim=int(primary_stalk_dim),
            stalk_dims=stalk_dims,
            n_cv_folds=EXP17E_N_CV_FOLDS,
            alpha_grid=alpha_grid,
            primary_alpha=float(primary_alpha),
            include_two_step=bool(include_two_step),
            min_fold_edges_per_action=EXP17E_MIN_FOLD_EDGES_PER_ACTION,
            seed=int(seed),
        )

        x_tgt_d75 = activations_by_scenario[sc.scenario_id][target_spec.body_id][75.0]
        head = _calibrate_mock_head_from_loaded_d75(
            sc,
            x_tgt_d75,
            target_spec,
            stalk_dim=int(primary_stalk_dim),
            seed=int(seed),
        )
        w_head = head["w_head"]
        b_head = head["b_head"]
        pad_mass = float(head["vocab_pad_mass"])

        idx_tensors = exp17e_candidate_index_arrays_for_plan(sc, plan)
        tensors: dict[str, np.ndarray] = dict(idx_tensors)

        h_ma = x_tgt_d75[plan["mode_a_prompt_anchors"]]
        for cond, a_val in plan["mode_a_schedule"]:
            tag = alpha_to_tag(a_val)
            h_eval = (
                h_ma
                if (cond == "no_intervention" or a_val == 0.0)
                else h_ma + float(a_val) * plan["mode_a_deltas"][cond]
            )
            c_lp, c_ent = _mock_logits_to_cand_lp_and_ent(
                h_eval, w_head, b_head, vocab_pad_mass=pad_mass
            )
            tensors[f"mode_a__{cond}__a{tag}__cand_lp"] = c_lp
            tensors[f"mode_a__{cond}__a{tag}__ent"] = c_ent

        if len(plan["mode_a2s_schedule"]) > 0:
            h_a2s = x_tgt_d75[plan["two_step_prompt_anchors"]]
            for cond, a_val in plan["mode_a2s_schedule"]:
                tag = alpha_to_tag(a_val)
                h_eval = (
                    h_a2s
                    if (cond == "no_intervention" or a_val == 0.0)
                    else h_a2s + float(a_val) * plan["mode_a2s_deltas"][cond]
                )
                c_lp, c_ent = _mock_logits_to_cand_lp_and_ent(
                    h_eval, w_head, b_head, vocab_pad_mass=pad_mass
                )
                tensors[f"mode_a2s__{cond}__a{tag}__cand_lp"] = c_lp
                tensors[f"mode_a2s__{cond}__a{tag}__ent"] = c_ent

        base_anchors = plan["base_anchor_indices"]
        base_lp_all, _ = _mock_logits_to_cand_lp_and_ent(
            x_tgt_d75[base_anchors], w_head, b_head, vocab_pad_mass=pad_mass
        )
        cands = sc.prompts[0].candidate_answers
        cand_to_idx = {c: i for i, c in enumerate(cands)}
        base_true = np.asarray(
            [cand_to_idx[sc.prompts[int(u)].target_answer] for u in base_anchors.tolist()],
            dtype=np.int64,
        )
        base_native_correct = (np.argmax(base_lp_all, axis=1) == base_true).astype(
            np.float32
        )
        tensors["base_native_correct"] = base_native_correct

        meta: dict[str, Any] = {
            "schema_version": EXP17E_STEER_SHARD_SCHEMA_VERSION,
            "analysis_version": EXP17E_ANALYSIS_VERSION,
            "config_signature": config_signature,
            "prompt_mode": prompt_mode,
            "body_id": target_spec.body_id,
            "hf_model_id": target_spec.hf_model_id,
            "body_family": target_spec.family,
            "role": role,
            "pair_group": pair_group,
            "donor_body_ids": list(donor_ids),
            "donor_pair_directions": plan["donor_pair_directions"],
            "scenario_id": sc.scenario_id,
            "algebra_class": sc.algebra_class,
            "algebraic_family": str(sc.metadata.get("algebraic_family", "")),
            "arm": str(sc.metadata.get("arm", sc.algebra_class or "")),
            "group_order": int(sc.metadata.get("group_order", sc.n_base_states or 0)),
            "chat_template_subset": bool(sc.metadata.get("chat_template_subset", False)),
            "n_layers": 24,
            "nominal_layer_index": 18,
            "injection_layer_index": 18,
            "layer_index_offset": 0,
            "analysis_depth_pct": 75.0,
            "primary_stalk_dim": int(primary_stalk_dim),
            "stalk_dims": [int(k) for k in stalk_dims],
            "alpha_grid": [float(a) for a in alpha_grid],
            "primary_alpha": float(primary_alpha),
            "base_native_acc": float(np.mean(base_native_correct)),
            "hygiene": plan["hygiene"],
            "hook_fidelity": {
                "max_hook_logit_abs_diff": 0.0,
                "min_shard_cosine": 1.0,
                "used_fallback_hook": bool(force_full_hook),
                "force_full_hook": bool(force_full_hook),
                "dtype_used": "mock_float32",
                "arch_style": "mock_linear_tail",
            },
            "mock_model": True,
            "elapsed_sec": float(time.perf_counter() - t_sc0),
        }
        save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
        executed_count += 1

    return {
        "model_summary": {
            "body_id": target_spec.body_id,
            "hf_model_id": target_spec.hf_model_id,
            "family": target_spec.family,
            "role": role,
            "pair_group": pair_group,
            "is_target": True,
            "donor_body_ids": list(donor_ids),
            "dtype_used": "mock_float32",
            "device_used": "cpu_mock",
            "peak_vram_mb": None,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": int(cache_hits),
            "executed_count": int(executed_count),
            "used_fallback_hook": bool(force_full_hook),
            "max_hook_logit_abs_diff": 0.0,
            "min_shard_cosine": 1.0,
        },
        "files": file_entries,
    }


def _run_stage1b_target_hf(
    target_spec: ModelSpec,
    donor_ids: Sequence[str],
    all_models: Sequence[ModelSpec],
    scenarios: Sequence[ScenarioSpec],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    *,
    shards_dir: Path,
    config_signature: str,
    primary_stalk_dim: int,
    stalk_dims: Sequence[int],
    alpha_grid: Sequence[float],
    primary_alpha: float,
    include_two_step: bool,
    batch_size: int,
    device_arg: str,
    bf16: bool,
    resume: bool,
    seed: int,
    force_full_hook: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    t_model0 = time.perf_counter()
    model_dir = shards_dir / target_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    role, pair_group = resolve_exp17e_model_role(target_spec)
    body_families = {m.body_id: m.family for m in all_models}

    file_entries: dict[str, dict[str, str]] = {}
    plans_by_sc: dict[str, dict[str, Any]] = {}
    cached_metas: dict[str, dict[str, Any]] = {}
    pending_scenarios: list[ScenarioSpec] = []

    for sc in scenarios:
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{target_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{target_spec.body_id}/{sc.scenario_id}.json",
        }
        if resume:
            cached = _try_load_valid_stage1b_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=target_spec,
                scenario=sc,
                expected_keys=None,
                prompt_mode=prompt_mode,
                min_tensor_count=_expected_stage1b_key_count(
                    len(donor_ids),
                    stalk_dims=stalk_dims,
                    alpha_grid=alpha_grid,
                    include_two_step=bool(include_two_step),
                ),
            )
            if cached is not None:
                cached_metas[sc.scenario_id] = cached
                continue
        plan = build_exp17e_steering_plan(
            sc,
            activations_by_scenario[sc.scenario_id],
            target_spec.body_id,
            donor_ids,
            body_families=body_families,
            models=all_models,
            primary_stalk_dim=int(primary_stalk_dim),
            stalk_dims=stalk_dims,
            n_cv_folds=EXP17E_N_CV_FOLDS,
            alpha_grid=alpha_grid,
            primary_alpha=float(primary_alpha),
            include_two_step=bool(include_two_step),
            min_fold_edges_per_action=EXP17E_MIN_FOLD_EDGES_PER_ACTION,
            seed=int(seed),
        )
        plans_by_sc[sc.scenario_id] = plan
        pending_scenarios.append(sc)

    if len(pending_scenarios) == 0:
        return {
            "model_summary": {
                "body_id": target_spec.body_id,
                "hf_model_id": target_spec.hf_model_id,
                "family": target_spec.family,
                "role": role,
                "pair_group": pair_group,
                "is_target": True,
                "donor_body_ids": list(donor_ids),
                "dtype_used": "cached",
                "device_used": "cached",
                "peak_vram_mb": None,
                "elapsed_sec": float(time.perf_counter() - t_model0),
                "cache_hits": len(cached_metas),
                "executed_count": 0,
                "used_fallback_hook": any(
                    bool(m.get("hook_fidelity", {}).get("used_fallback_hook", False))
                    for m in cached_metas.values()
                ),
                "max_hook_logit_abs_diff": max(
                    (
                        float(m.get("hook_fidelity", {}).get("max_hook_logit_abs_diff", 0.0))
                        for m in cached_metas.values()
                    ),
                    default=0.0,
                ),
                "min_shard_cosine": min(
                    (
                        float(m.get("hook_fidelity", {}).get("min_shard_cosine", 1.0))
                        for m in cached_metas.values()
                    ),
                    default=1.0,
                ),
            },
            "files": file_entries,
        }

    # Lazy heavy imports strictly inside real-HF path.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, model_dtype, dtype_label = _resolve_torch_device_and_dtype(
        torch, device_arg=device_arg, bf16=bf16
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[exp17e-1b] Loading {target_spec.body_id} ({target_spec.hf_model_id}, "
        f"mode={prompt_mode}) on {device} dtype={dtype_label} "
        f"(pending={len(pending_scenarios)}/{len(scenarios)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(target_spec.hf_model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError(
                f"Tokenizer for {target_spec.hf_model_id!r} has no pad/eos/unk token."
            )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            target_spec.hf_model_id,
            low_cpu_mem_usage=True,
            dtype=model_dtype,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            target_spec.hf_model_id,
            low_cpu_mem_usage=True,
            torch_dtype=model_dtype,
        )
    model.to(device)
    model.eval()

    tail_comp = resolve_causal_lm_tail_components(model)
    n_layers = len(tail_comp["layers"])
    nominal_l_idx = resolve_depth_layer_indices(n_layers, [75.0])[75.0]
    if nominal_l_idx < 1 or nominal_l_idx >= n_layers:
        nominal_l_idx = max(1, min(n_layers - 1, nominal_l_idx))
    l_idx = nominal_l_idx

    forward_params = inspect.signature(model.forward).parameters
    accepts_attention_mask = "attention_mask" in forward_params
    accepts_use_cache = "use_cache" in forward_params
    accepts_return_dict = "return_dict" in forward_params
    space_token_ids = _standalone_space_token_ids(tokenizer)

    use_fallback_hook = bool(force_full_hook)
    verified_hook = False
    executed_count = 0
    model_max_hook_diff = 0.0
    model_min_shard_cos = 1.0

    def _fmt_prompt(raw_p: str) -> str:
        if prompt_mode == PROMPT_MODE_CHAT:
            return format_chat_template_prompt(raw_p, tokenizer)
        return raw_p

    try:
        first_sc = pending_scenarios[0]
        first_plan = plans_by_sc[first_sc.scenario_id]
        first_ma_anchors = first_plan["mode_a_prompt_anchors"]
        first_ma_prompts = [
            _fmt_prompt(first_sc.prompts[int(a)].prompt)
            for a in first_ma_anchors[: min(batch_size, 8)].tolist()
        ]
        first_x_d75 = activations_by_scenario[first_sc.scenario_id][target_spec.body_id][
            75.0
        ]
        align_res = resolve_aligned_injection_layer_index(
            model=model,
            tokenizer=tokenizer,
            tail_comp=tail_comp,
            nominal_l_idx=nominal_l_idx,
            prompts_text=first_ma_prompts,
            prompt_anchors=first_ma_anchors,
            x_tgt_d75=first_x_d75,
            device=device,
            model_dtype=model_dtype,
            dtype_label=dtype_label,
            accepts_attention_mask=accepts_attention_mask,
            accepts_use_cache=accepts_use_cache,
            accepts_return_dict=accepts_return_dict,
            min_shard_cosine_target=EXP17E_GATE_MIN_SHARD_COSINE,
            max_probe_prompts=min(batch_size, 8),
        )
        l_idx = int(align_res["l_idx"])
        model_dtype = align_res["model_dtype"]
        dtype_label = align_res["dtype_label"]
        if float(align_res["min_cos"]) < EXP17E_GATE_MIN_SHARD_COSINE:
            raise RuntimeError(
                f"Layer alignment min_shard_cosine={align_res['min_cos']:.5f} < "
                f"{EXP17E_GATE_MIN_SHARD_COSINE} for {target_spec.body_id} ({prompt_mode})."
            )

        for sc in pending_scenarios:
            t_sc0 = time.perf_counter()
            plan = plans_by_sc[sc.scenario_id]
            x_tgt_d75 = activations_by_scenario[sc.scenario_id][target_spec.body_id][75.0]
            cands_ref = sc.prompts[0].candidate_answers
            cand_token_ids = [
                _first_token_id_and_is_single(
                    tokenizer, c_str, space_token_ids=space_token_ids
                )[0]
                for c_str in cands_ref
            ]
            _ = _target_vocab_match_ids(
                tokenizer, sc.prompts[0].target_answer, space_token_ids=space_token_ids
            )

            is_low_prec = model_dtype in (torch.bfloat16, torch.float16)
            hook_tol = (
                EXP17E_GATE_MAX_HOOK_LOGIT_DIFF_BF16
                if is_low_prec
                else EXP17E_GATE_MAX_HOOK_LOGIT_DIFF_FP32
            )

            ma_anchors = plan["mode_a_prompt_anchors"]
            ma_prompts = [_fmt_prompt(sc.prompts[int(a)].prompt) for a in ma_anchors.tolist()]
            res_a = _evaluate_hf_mode_batches(
                model=model,
                tokenizer=tokenizer,
                tail_comp=tail_comp,
                l_idx=l_idx,
                prompts_text=ma_prompts,
                prompt_anchors=ma_anchors,
                x_tgt_d75=x_tgt_d75,
                deltas_by_cond=plan["mode_a_deltas"],
                schedule=plan["mode_a_schedule"],
                cand_token_ids=cand_token_ids,
                batch_size=int(batch_size),
                device=device,
                model_dtype=model_dtype,
                dtype_label=dtype_label,
                accepts_attention_mask=accepts_attention_mask,
                accepts_use_cache=accepts_use_cache,
                accepts_return_dict=accepts_return_dict,
                hook_tol=hook_tol,
                use_fallback_hook=use_fallback_hook,
                verified_hook=verified_hook,
            )
            use_fallback_hook = res_a["use_fallback_hook"]
            verified_hook = res_a["verified_hook"]
            model_dtype = res_a["model_dtype"]
            dtype_label = res_a["dtype_label"]
            sc_max_hdiff = float(res_a["max_hook_diff"])
            sc_min_cos = float(res_a["min_shard_cos"])

            res_a2s: dict[str, Any] | None = None
            if len(plan["mode_a2s_schedule"]) > 0:
                a2s_anchors = plan["two_step_prompt_anchors"]
                a2s_prompts = [
                    _fmt_prompt(sc.prompts[int(a)].prompt) for a in a2s_anchors.tolist()
                ]
                res_a2s = _evaluate_hf_mode_batches(
                    model=model,
                    tokenizer=tokenizer,
                    tail_comp=tail_comp,
                    l_idx=l_idx,
                    prompts_text=a2s_prompts,
                    prompt_anchors=a2s_anchors,
                    x_tgt_d75=x_tgt_d75,
                    deltas_by_cond=plan["mode_a2s_deltas"],
                    schedule=plan["mode_a2s_schedule"],
                    cand_token_ids=cand_token_ids,
                    batch_size=int(batch_size),
                    device=device,
                    model_dtype=model_dtype,
                    dtype_label=dtype_label,
                    accepts_attention_mask=accepts_attention_mask,
                    accepts_use_cache=accepts_use_cache,
                    accepts_return_dict=accepts_return_dict,
                    hook_tol=hook_tol,
                    use_fallback_hook=use_fallback_hook,
                    verified_hook=verified_hook,
                )
                use_fallback_hook = res_a2s["use_fallback_hook"]
                model_dtype = res_a2s["model_dtype"]
                dtype_label = res_a2s["dtype_label"]
                sc_max_hdiff = max(sc_max_hdiff, float(res_a2s["max_hook_diff"]))
                sc_min_cos = min(sc_min_cos, float(res_a2s["min_shard_cos"]))

            if sc_max_hdiff > hook_tol:
                raise RuntimeError(
                    f"Hook parity check failed on ({target_spec.body_id}, {sc.scenario_id}): "
                    f"max_hook_logit_abs_diff={sc_max_hdiff:.3e} > tol={hook_tol:.3e}."
                )
            if sc_min_cos < EXP17E_GATE_MIN_SHARD_COSINE:
                raise RuntimeError(
                    f"Shard cosine check failed on ({target_spec.body_id}, {sc.scenario_id}): "
                    f"min_shard_cosine={sc_min_cos:.5f} < {EXP17E_GATE_MIN_SHARD_COSINE}."
                )

            model_max_hook_diff = max(model_max_hook_diff, sc_max_hdiff)
            model_min_shard_cos = min(model_min_shard_cos, sc_min_cos)

            idx_tensors = exp17e_candidate_index_arrays_for_plan(sc, plan)
            base_lp_a = res_a["cand_lp"][("no_intervention", 0.0)]
            pred_base_a = np.argmax(base_lp_a, axis=1)
            src_cand_a = idx_tensors["mode_a_src_cand_idx"]
            base_anchors = plan["base_anchor_indices"]
            anchor_to_correct: dict[int, float] = {}
            for e_i, u0 in enumerate(ma_anchors.tolist()):
                if int(u0) not in anchor_to_correct:
                    anchor_to_correct[int(u0)] = (
                        1.0 if int(pred_base_a[e_i]) == int(src_cand_a[e_i]) else 0.0
                    )
            missing_base = [
                int(u) for u in base_anchors.tolist() if int(u) not in anchor_to_correct
            ]
            if len(missing_base) > 0:
                cand_to_idx = {c: i for i, c in enumerate(cands_ref)}
                miss_prompts = [_fmt_prompt(sc.prompts[u].prompt) for u in missing_base]
                miss_true = [cand_to_idx[sc.prompts[u].target_answer] for u in missing_base]
                miss_corr = _evaluate_hf_missing_base_anchors(
                    model=model,
                    tokenizer=tokenizer,
                    prompts_text=miss_prompts,
                    true_cand_indices=miss_true,
                    cand_token_ids=cand_token_ids,
                    batch_size=int(batch_size),
                    device=device,
                    model_dtype=model_dtype,
                    accepts_attention_mask=accepts_attention_mask,
                    accepts_use_cache=accepts_use_cache,
                    accepts_return_dict=accepts_return_dict,
                )
                for u_miss, c_val in zip(missing_base, miss_corr):
                    anchor_to_correct[u_miss] = float(c_val)
            base_native_correct = np.asarray(
                [anchor_to_correct[int(u)] for u in base_anchors.tolist()],
                dtype=np.float32,
            )

            tensors: dict[str, np.ndarray] = dict(idx_tensors)
            tensors["base_native_correct"] = base_native_correct
            for cond, a_val in plan["mode_a_schedule"]:
                tag = alpha_to_tag(a_val)
                tensors[f"mode_a__{cond}__a{tag}__cand_lp"] = res_a["cand_lp"][(cond, a_val)]
                tensors[f"mode_a__{cond}__a{tag}__ent"] = res_a["ent"][(cond, a_val)]
            if res_a2s is not None:
                for cond, a_val in plan["mode_a2s_schedule"]:
                    tag = alpha_to_tag(a_val)
                    tensors[f"mode_a2s__{cond}__a{tag}__cand_lp"] = res_a2s["cand_lp"][
                        (cond, a_val)
                    ]
                    tensors[f"mode_a2s__{cond}__a{tag}__ent"] = res_a2s["ent"][
                        (cond, a_val)
                    ]

            meta: dict[str, Any] = {
                "schema_version": EXP17E_STEER_SHARD_SCHEMA_VERSION,
                "analysis_version": EXP17E_ANALYSIS_VERSION,
                "config_signature": config_signature,
                "prompt_mode": prompt_mode,
                "body_id": target_spec.body_id,
                "hf_model_id": target_spec.hf_model_id,
                "body_family": target_spec.family,
                "role": role,
                "pair_group": pair_group,
                "donor_body_ids": list(donor_ids),
                "donor_pair_directions": plan["donor_pair_directions"],
                "scenario_id": sc.scenario_id,
                "algebra_class": sc.algebra_class,
                "algebraic_family": str(sc.metadata.get("algebraic_family", "")),
                "arm": str(sc.metadata.get("arm", sc.algebra_class or "")),
                "group_order": int(sc.metadata.get("group_order", sc.n_base_states or 0)),
                "chat_template_subset": bool(sc.metadata.get("chat_template_subset", False)),
                "n_layers": int(n_layers),
                "nominal_layer_index": int(nominal_l_idx),
                "injection_layer_index": int(l_idx),
                "layer_index_offset": int(l_idx - nominal_l_idx),
                "analysis_depth_pct": 75.0,
                "primary_stalk_dim": int(primary_stalk_dim),
                "stalk_dims": [int(k) for k in stalk_dims],
                "alpha_grid": [float(a) for a in alpha_grid],
                "primary_alpha": float(primary_alpha),
                "base_native_acc": float(np.mean(base_native_correct)),
                "hygiene": plan["hygiene"],
                "hook_fidelity": {
                    "max_hook_logit_abs_diff": float(sc_max_hdiff),
                    "min_shard_cosine": float(sc_min_cos),
                    "used_fallback_hook": bool(use_fallback_hook),
                    "force_full_hook": bool(force_full_hook),
                    "dtype_used": str(dtype_label),
                    "arch_style": str(tail_comp["arch_style"]),
                },
                "mock_model": False,
                "elapsed_sec": float(time.perf_counter() - t_sc0),
            }
            st_path = model_dir / f"{sc.scenario_id}.safetensors"
            meta_path = model_dir / f"{sc.scenario_id}.json"
            save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
            executed_count += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda"
            else None
        )
    finally:
        del model
        del tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "model_summary": {
            "body_id": target_spec.body_id,
            "hf_model_id": target_spec.hf_model_id,
            "family": target_spec.family,
            "role": role,
            "pair_group": pair_group,
            "is_target": True,
            "donor_body_ids": list(donor_ids),
            "dtype_used": str(dtype_label),
            "device_used": str(device),
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": len(cached_metas),
            "executed_count": int(executed_count),
            "used_fallback_hook": bool(use_fallback_hook),
            "max_hook_logit_abs_diff": float(model_max_hook_diff),
            "min_shard_cosine": float(model_min_shard_cos),
        },
        "files": file_entries,
    }


def _run_stage1b_shard_set(
    *,
    shards_dir: Path,
    scenarios: Sequence[ScenarioSpec],
    models: Sequence[ModelSpec],
    target_donors: Mapping[str, Sequence[str]],
    activations_by_scenario: Mapping[str, Mapping[str, Mapping[float, np.ndarray]]],
    audit_report: Mapping[str, Any],
    config_signature: str,
    stage1a_config_signature: str,
    donor_stage1a_config_signature: str | None,
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    force_full_hook: bool,
    include_two_step: bool,
    primary_stalk_dim: int,
    stalk_dims: Sequence[int],
    alpha_grid: Sequence[float],
    primary_alpha: float,
    batch_size: int,
    device: str,
    resume: bool,
    prompt_mode: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    shards_dir.mkdir(parents=True, exist_ok=True)
    by_id = {m.body_id: m for m in models}
    model_summaries: list[dict[str, Any]] = []
    files_map: dict[str, dict[str, dict[str, str]]] = {}

    for m_spec in models:
        role, pair_group = resolve_exp17e_model_role(m_spec)
        if m_spec.body_id not in target_donors:
            model_summaries.append(
                {
                    "body_id": m_spec.body_id,
                    "hf_model_id": m_spec.hf_model_id,
                    "family": m_spec.family,
                    "role": role,
                    "pair_group": pair_group,
                    "is_target": False,
                    "donor_body_ids": [],
                    "dtype_used": "donor_only",
                    "device_used": "donor_only",
                    "peak_vram_mb": None,
                    "elapsed_sec": 0.0,
                    "cache_hits": 0,
                    "executed_count": 0,
                    "used_fallback_hook": False,
                    "max_hook_logit_abs_diff": 0.0,
                    "min_shard_cosine": 1.0,
                }
            )
            continue

        donors = tuple(target_donors[m_spec.body_id])
        if mock_models:
            res = _run_stage1b_target_mock(
                m_spec,
                donors,
                models,
                scenarios,
                activations_by_scenario,
                shards_dir=shards_dir,
                config_signature=config_signature,
                primary_stalk_dim=int(primary_stalk_dim),
                stalk_dims=stalk_dims,
                alpha_grid=alpha_grid,
                primary_alpha=float(primary_alpha),
                include_two_step=bool(include_two_step),
                resume=bool(resume),
                seed=int(seed),
                force_full_hook=bool(force_full_hook),
                prompt_mode=prompt_mode,
            )
        else:
            res = _run_stage1b_target_hf(
                m_spec,
                donors,
                models,
                scenarios,
                activations_by_scenario,
                shards_dir=shards_dir,
                config_signature=config_signature,
                primary_stalk_dim=int(primary_stalk_dim),
                stalk_dims=stalk_dims,
                alpha_grid=alpha_grid,
                primary_alpha=float(primary_alpha),
                include_two_step=bool(include_two_step),
                batch_size=int(batch_size),
                device_arg=device,
                bf16=bool(bf16),
                resume=bool(resume),
                seed=int(seed),
                force_full_hook=bool(force_full_hook),
                prompt_mode=prompt_mode,
            )
        ms = res["model_summary"]
        model_summaries.append(ms)
        files_map[m_spec.body_id] = res["files"]
        print(
            f"  -> {m_spec.body_id:20s} ({prompt_mode:14s}) | "
            f"hits={ms['cache_hits']} run={ms['executed_count']} | "
            f"hdiff={ms['max_hook_logit_abs_diff']:.2e} cos={ms['min_shard_cosine']:.4f} | "
            f"t={ms['elapsed_sec']:.1f}s",
            flush=True,
        )

    target_summaries = [m for m in model_summaries if m.get("is_target", False)]
    manifest: dict[str, Any] = {
        "schema_version": EXP17E_STEER_MANIFEST_SCHEMA_VERSION,
        "shard_schema_version": EXP17E_STEER_SHARD_SCHEMA_VERSION,
        "analysis_version": EXP17E_ANALYSIS_VERSION,
        "prompt_mode": str(prompt_mode),
        "config_signature": config_signature,
        "stage1a_config_signature": stage1a_config_signature,
        "donor_stage1a_config_signature": donor_stage1a_config_signature,
        "mode": str(mode),
        "seed": int(seed),
        "mock_models": bool(mock_models),
        "bf16_requested": bool(bf16),
        "force_full_hook": bool(force_full_hook),
        "include_two_step": bool(include_two_step),
        "primary_stalk_dim": int(primary_stalk_dim),
        "stalk_dims": [int(k) for k in stalk_dims],
        "alpha_grid": [float(a) for a in alpha_grid],
        "primary_alpha": float(primary_alpha),
        "target_donors": {k: list(v) for k, v in target_donors.items()},
        "models": model_summaries,
        "scenarios": [_scenario_metadata_dict(sc) for sc in scenarios],
        "files": files_map,
        "scenario_audit": dict(audit_report),
        "aggregate_stats": {
            "total_elapsed_sec": float(time.perf_counter() - t0),
            "total_cache_hits": int(sum(int(m["cache_hits"]) for m in target_summaries)),
            "total_executed": int(sum(int(m["executed_count"]) for m in target_summaries)),
            "max_hook_logit_abs_diff": max(
                (float(m["max_hook_logit_abs_diff"]) for m in target_summaries),
                default=0.0,
            ),
            "min_shard_cosine": min(
                (float(m["min_shard_cosine"]) for m in target_summaries),
                default=1.0,
            ),
        },
    }
    manifest_path = save_json_atomic(shards_dir / "manifest.json", manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def run_exp17e_stage1b(
    *,
    output_dir: str | Path,
    stage1a_dir: str | Path | None = None,
    chat_stage1a_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    mode: str = "full",
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    primary_stalk_dim: int = EXP17E_PRIMARY_STALK_DIM,
    stalk_dims: Sequence[int] = EXP17E_STALK_DIMS,
    alpha_grid: Sequence[float] = EXP17E_ALPHA_GRID,
    primary_alpha: float = EXP17E_PRIMARY_ALPHA,
    include_two_step: bool = True,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    resume: bool = False,
    seed: int = EXP17E_SEED_BASE,
    mock_models: bool = False,
    force_full_hook: bool = False,
    run_chat_template_control: bool = False,
) -> dict[str, Any]:
    """Run exp17e Stage 1B live causal steering on frozen Stage 1A shards."""
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, (int, np.integer))
        or int(batch_size) < 1
    ):
        raise ValueError(f"batch_size must be an integer >= 1 (got {batch_size!r}).")
    if len(models) < 2:
        raise ValueError(f"models must specify at least 2 models (got {len(models)}).")
    if len({m.body_id for m in models}) != len(models):
        raise ValueError("models must have unique body_id values.")

    out_path = validate_output_dir(
        output_dir, allow_artifacts_output=allow_artifacts_output
    )
    resolved_s1a = out_path / "stage1a_activations" if stage1a_dir is None else Path(stage1a_dir)
    shards_dir = out_path / "stage1b_steer_shards"

    scenarios = select_exp17e_scenarios_for_mode(mode, seed_base=int(seed))
    audit_report = audit_exp17e_scenario_suite(
        scenarios,
        check_exp17_overlap=True,
        check_cv_folds=True,
        require_full_suite=(mode == "full"),
        raise_on_failure=True,
    )

    raw_act_by_sc, raw_s1a_sig = load_exp17e_stage1a_activations(
        resolved_s1a,
        models,
        scenarios,
        depths=(0.0, 75.0),
    )
    target_donors = resolve_target_donors(models)
    raw_s1b_sig = compute_exp17e_stage1b_config_signature(
        models=models,
        scenarios=scenarios,
        target_donors=target_donors,
        mode=mode,
        seed=int(seed),
        mock_models=bool(mock_models),
        bf16=bool(bf16),
        force_full_hook=bool(force_full_hook),
        include_two_step=bool(include_two_step),
        primary_stalk_dim=int(primary_stalk_dim),
        stalk_dims=stalk_dims,
        alpha_grid=alpha_grid,
        primary_alpha=float(primary_alpha),
        stage1a_config_signature=raw_s1a_sig,
        donor_stage1a_config_signature=raw_s1a_sig,
        prompt_mode=PROMPT_MODE_RAW,
    )

    print(
        f"[exp17e-1b] mode={mode} scenarios={len(scenarios)} targets={list(target_donors.keys())} "
        f"k={list(stalk_dims)} (primary={primary_stalk_dim}) mock={mock_models} "
        f"resume={resume} sig={raw_s1b_sig[:12]}",
        flush=True,
    )

    raw_manifest = _run_stage1b_shard_set(
        shards_dir=shards_dir,
        scenarios=scenarios,
        models=models,
        target_donors=target_donors,
        activations_by_scenario=raw_act_by_sc,
        audit_report=audit_report,
        config_signature=raw_s1b_sig,
        stage1a_config_signature=raw_s1a_sig,
        donor_stage1a_config_signature=raw_s1a_sig,
        mode=mode,
        seed=int(seed),
        mock_models=bool(mock_models),
        bf16=bool(bf16),
        force_full_hook=bool(force_full_hook),
        include_two_step=bool(include_two_step),
        primary_stalk_dim=int(primary_stalk_dim),
        stalk_dims=stalk_dims,
        alpha_grid=alpha_grid,
        primary_alpha=float(primary_alpha),
        batch_size=int(batch_size),
        device=device,
        resume=bool(resume),
        prompt_mode=PROMPT_MODE_RAW,
    )

    chat_manifest: dict[str, Any] | None = None
    chat_shards_dir = out_path / "stage1b_chat_template_shards"
    chat_scenarios = select_chat_template_control_scenarios(scenarios)
    instruct_models = [
        m for m in models if resolve_exp17e_model_role(m)[0] == "target_tf_instruct"
    ]
    if run_chat_template_control and len(chat_scenarios) > 0 and len(instruct_models) > 0:
        resolved_chat_s1a = (
            out_path / "stage1a_chat_template_activations"
            if chat_stage1a_dir is None
            else Path(chat_stage1a_dir)
        )
        chat_target_act, chat_s1a_sig = load_exp17e_stage1a_activations(
            resolved_chat_s1a,
            instruct_models,
            chat_scenarios,
            depths=(0.0, 75.0),
        )
        chat_target_donors = {
            m.body_id: target_donors[m.body_id]
            for m in instruct_models
            if m.body_id in target_donors
        }
        mixed_act_by_sc: dict[str, dict[str, dict[float, np.ndarray]]] = {}
        for sc in chat_scenarios:
            sc_map: dict[str, dict[float, np.ndarray]] = {}
            for m in instruct_models:
                sc_map[m.body_id] = chat_target_act[sc.scenario_id][m.body_id]
            for d_ids in chat_target_donors.values():
                for d_id in d_ids:
                    if d_id not in sc_map:
                        sc_map[d_id] = raw_act_by_sc[sc.scenario_id][d_id]
            mixed_act_by_sc[sc.scenario_id] = sc_map

        chat_audit = audit_exp17e_scenario_suite(
            chat_scenarios,
            check_exp17_overlap=True,
            check_cv_folds=True,
            require_full_suite=False,
            raise_on_failure=True,
        )
        chat_s1b_sig = compute_exp17e_stage1b_config_signature(
            models=models,
            scenarios=chat_scenarios,
            target_donors=chat_target_donors,
            mode=mode,
            seed=int(seed),
            mock_models=bool(mock_models),
            bf16=bool(bf16),
            force_full_hook=bool(force_full_hook),
            include_two_step=bool(include_two_step),
            primary_stalk_dim=int(primary_stalk_dim),
            stalk_dims=stalk_dims,
            alpha_grid=alpha_grid,
            primary_alpha=float(primary_alpha),
            stage1a_config_signature=chat_s1a_sig,
            donor_stage1a_config_signature=raw_s1a_sig,
            prompt_mode=PROMPT_MODE_CHAT,
        )
        chat_manifest = _run_stage1b_shard_set(
            shards_dir=chat_shards_dir,
            scenarios=chat_scenarios,
            models=models,
            target_donors=chat_target_donors,
            activations_by_scenario=mixed_act_by_sc,
            audit_report=chat_audit,
            config_signature=chat_s1b_sig,
            stage1a_config_signature=chat_s1a_sig,
            donor_stage1a_config_signature=raw_s1a_sig,
            mode=mode,
            seed=int(seed),
            mock_models=bool(mock_models),
            bf16=bool(bf16),
            force_full_hook=bool(force_full_hook),
            include_two_step=bool(include_two_step),
            primary_stalk_dim=int(primary_stalk_dim),
            stalk_dims=stalk_dims,
            alpha_grid=alpha_grid,
            primary_alpha=float(primary_alpha),
            batch_size=int(batch_size),
            device=device,
            resume=bool(resume),
            prompt_mode=PROMPT_MODE_CHAT,
        )

    return {
        "stage1b_manifest": raw_manifest,
        "stage1b_dir": str(shards_dir),
        "chat_template_steer_manifest": chat_manifest,
        "chat_stage1b_dir": str(chat_shards_dir) if chat_manifest is not None else None,
    }


def run_exp17e_stage1(
    *,
    stage: str = "all",
    output_dir: str | Path = "/tmp/exp17e_confirmatory",
    allow_artifacts_output: bool = False,
    mode: str = "full",
    models: Sequence[ModelSpec] = EXP17E_MODELS,
    depth_pcts: Sequence[float] = EXP17E_DEFAULT_DEPTH_PCTS,
    primary_stalk_dim: int = EXP17E_PRIMARY_STALK_DIM,
    stalk_dims: Sequence[int] = EXP17E_STALK_DIMS,
    alpha_grid: Sequence[float] = EXP17E_ALPHA_GRID,
    primary_alpha: float = EXP17E_PRIMARY_ALPHA,
    include_two_step: bool = True,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    storage_dtype: str = "float32",
    resume: bool = False,
    seed: int = EXP17E_SEED_BASE,
    mock_models: bool = False,
    force_full_hook: bool = False,
    run_chat_template_control: bool = False,
    stage1a_dir: str | Path | None = None,
    chat_stage1a_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Orchestrate Stage 1A, Stage 1B, or both (``stage in ('1a', '1b', 'all')``)."""
    if stage not in ("1a", "1b", "all"):
        raise ValueError(f"Unsupported --stage {stage!r}; expected '1a', '1b', or 'all'.")

    result: dict[str, Any] = {"stage": stage, "output_dir": str(output_dir)}
    resolved_s1a = stage1a_dir
    resolved_chat_s1a = chat_stage1a_dir

    if stage in ("1a", "all"):
        res_1a = run_exp17e_stage1a(
            output_dir=output_dir,
            allow_artifacts_output=allow_artifacts_output,
            mode=mode,
            models=models,
            depth_pcts=depth_pcts,
            batch_size=int(batch_size),
            device=device,
            bf16=bool(bf16),
            storage_dtype=storage_dtype,
            resume=bool(resume),
            seed=int(seed),
            mock_models=bool(mock_models),
            run_chat_template_control=bool(run_chat_template_control),
        )
        result.update(res_1a)
        resolved_s1a = res_1a["stage1a_dir"]
        if res_1a["chat_stage1a_dir"] is not None:
            resolved_chat_s1a = res_1a["chat_stage1a_dir"]

    if stage in ("1b", "all"):
        res_1b = run_exp17e_stage1b(
            output_dir=output_dir,
            stage1a_dir=resolved_s1a,
            chat_stage1a_dir=resolved_chat_s1a,
            allow_artifacts_output=allow_artifacts_output,
            mode=mode,
            models=models,
            primary_stalk_dim=int(primary_stalk_dim),
            stalk_dims=stalk_dims,
            alpha_grid=alpha_grid,
            primary_alpha=float(primary_alpha),
            include_two_step=bool(include_two_step),
            batch_size=int(batch_size),
            device=device,
            bf16=bool(bf16),
            resume=bool(resume),
            seed=int(seed),
            mock_models=bool(mock_models),
            force_full_hook=bool(force_full_hook),
            run_chat_template_control=bool(run_chat_template_control),
        )
        result.update(res_1b)

    return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="exp17e Confirmatory Stage 1A (Activation Extraction) & Stage 1B (Causal Sheaf Steering)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp17e_confirmatory",
        help="Root output directory for stage1a_activations/ and stage1b_steer_shards/.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=("1a", "1b", "all"),
        default="all",
        help="Pipeline stage(s) to execute: 1a, 1b, or all.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("full", "chat_control", "pilot", "quick"),
        default="full",
        help="Scenario subset: full (48), chat_control (12), pilot (4), or quick (2).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated body_id=hf_repo_id:family overrides.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--storage-dtype",
        type=str,
        choices=VALID_STORAGE_DTYPES,
        default="float32",
        help="Stage 1A activation storage dtype ('float32' default).",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=EXP17E_SEED_BASE)
    parser.add_argument("--mock-models", action="store_true")
    parser.add_argument("--no-two-step", action="store_true")
    parser.add_argument("--force-full-hook", action="store_true")
    parser.add_argument(
        "--run-chat-template-control",
        action="store_true",
        help="Run separated 12-scenario apply_chat_template sensitivity control on Instruct targets.",
    )
    parser.add_argument(
        "--stage1a-dir",
        type=str,
        default=None,
        help="Pre-existing stage1a_activations/ directory when running --stage 1b.",
    )
    parser.add_argument(
        "--chat-stage1a-dir",
        type=str,
        default=None,
        help="Pre-existing stage1a_chat_template_activations/ directory when running --stage 1b --run-chat-template-control.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = parse_exp17e_models_arg(args.models)
    run_exp17e_stage1(
        stage=str(args.stage),
        output_dir=args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        mode=str(args.mode),
        models=models,
        batch_size=int(args.batch_size),
        device=str(args.device),
        bf16=bool(args.bf16),
        storage_dtype=str(args.storage_dtype),
        resume=bool(args.resume),
        seed=int(args.seed),
        mock_models=bool(args.mock_models),
        force_full_hook=bool(args.force_full_hook),
        include_two_step=not bool(args.no_two_step),
        run_chat_template_control=bool(args.run_chat_template_control),
        stage1a_dir=args.stage1a_dir,
        chat_stage1a_dir=args.chat_stage1a_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

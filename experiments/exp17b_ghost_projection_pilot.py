"""Pure-NumPy local CPU pilot runner for ``exp17b_ghost_projection_pilot``.

Evaluates the four Ghost projection & readout pillars (``ghost.probe.projection``)
either on pre-extracted read-only Stage 1 ``.safetensors`` activation shards
(default full mode) or on an in-memory pure-NumPy synthetic mock bundle
(``--quick`` smoke mode).

Hard invariants (INV-1 / Local CPU Isolation):
- ZERO ``torch``, ``transformers``, ``scipy``, ``sklearn``, or ``pickle`` imports.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- ZERO hardcoded model IDs, scenario IDs, or threshold overrides.
- Refuses to write under any ``artifacts`` path segment unless
  ``--allow-artifacts-output`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.probe import (
    PROJECTION_ANALYSIS_VERSION,
    ProjectionConfig,
    ScenarioPrompt,
    ScenarioSpec,
    build_exp17_scenarios,
    load_activation_bundle,
    load_json_strict,
    run_projection_pilot_analysis,
    save_json_atomic,
)

EXP17B_SUMMARY_SCHEMA_VERSION: str = "exp17b_projection_summary_v1"
DEFAULT_ACTIVATIONS_DIR: Path = Path("artifacts") / "exp17_llm_microscope" / "activations"
_ACC_CROSSCHECK_TOL: float = 1e-4


# ---------------------------------------------------------------------------
# Output Guard & Formatting Helpers
# ---------------------------------------------------------------------------


def validate_output_dir(
    output_dir: str | Path,
    *,
    allow_artifacts_output: bool = False,
) -> Path:
    """Reject writing under any ``artifacts`` path segment unless explicitly allowed."""
    out_path = Path(output_dir)
    if any(part.lower() == "artifacts" for part in out_path.parts) and not allow_artifacts_output:
        raise ValueError(
            f"Refusing to write outputs under 'artifacts' ({out_path}) without "
            "--allow-artifacts-output. Use a temporary directory or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _depth_label(pct: float) -> str:
    fval = float(pct)
    if abs(fval - round(fval)) < 1e-9:
        return str(int(round(fval)))
    return f"{fval:g}"


def _depth_tensor_key(pct: float) -> str:
    return f"emb__d{_depth_label(pct)}"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reconstruct_scenarios_from_manifest(manifest: Mapping[str, Any]) -> tuple[ScenarioSpec, ...]:
    """Reconstruct exact deterministic ``ScenarioSpec`` tuple matching ``manifest.json``."""
    mode = str(manifest.get("mode", "full"))
    seed_raw = manifest.get("seed", 17000)
    n_anchors_raw = manifest.get("n_anchors", 160)
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise ValueError(f"manifest.json 'seed' must be an int (got {seed_raw!r}).")
    if isinstance(n_anchors_raw, bool) or not isinstance(n_anchors_raw, int):
        raise ValueError(f"manifest.json 'n_anchors' must be an int (got {n_anchors_raw!r}).")

    manifest_sc_list = manifest.get("scenarios")
    if not isinstance(manifest_sc_list, list) or len(manifest_sc_list) == 0:
        raise ValueError("manifest.json is missing a non-empty 'scenarios' list.")

    manifest_ids = [str(entry["scenario_id"]) for entry in manifest_sc_list]
    base_suite = build_exp17_scenarios(
        n_anchors=n_anchors_raw,
        quick=(mode == "quick"),
        seed=seed_raw,
    )
    by_id = {sc.scenario_id: sc for sc in base_suite}
    missing = [sid for sid in manifest_ids if sid not in by_id]
    if missing:
        raise ValueError(
            f"manifest.json references scenario IDs not found in suite (mode={mode!r}): {missing}."
        )
    return tuple(by_id[sid] for sid in manifest_ids)


# ---------------------------------------------------------------------------
# Stage 1 Activation Shard Loader (Read-Only)
# ---------------------------------------------------------------------------


def load_exp17_activation_shards(
    activations_dir: str | Path,
) -> tuple[
    dict[str, Any],
    str,
    tuple[ScenarioSpec, ...],
    dict[str, dict[str, dict[float, np.ndarray]]],
    dict[str, dict[str, np.ndarray]],
    dict[str, str],
    dict[str, dict[str, Any]],
]:
    """Strictly load read-only Stage 1 activation shards and verify shard integrity."""
    act_dir = Path(activations_dir)
    manifest_path = act_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 1 manifest not found: {manifest_path}")

    manifest_sha256 = _sha256_file(manifest_path)
    manifest = load_json_strict(manifest_path)

    expected_sig = manifest.get("config_signature")
    if not isinstance(expected_sig, str) or not expected_sig:
        raise ValueError("manifest.json is missing a valid 'config_signature' string.")

    depth_raw = manifest.get("depth_pcts")
    if not isinstance(depth_raw, list) or len(depth_raw) == 0:
        raise ValueError("manifest.json is missing a non-empty 'depth_pcts' list.")
    depth_pcts = [float(d) for d in depth_raw]
    if any(not math.isfinite(d) for d in depth_pcts):
        raise ValueError("manifest.json contains non-finite 'depth_pcts'.")

    models_list = manifest.get("models")
    if not isinstance(models_list, list) or len(models_list) < 2:
        raise ValueError("manifest.json must list at least 2 models.")

    scenarios = _reconstruct_scenarios_from_manifest(manifest)

    body_ids: list[str] = []
    body_families: dict[str, str] = {}
    source_models_metadata: dict[str, dict[str, Any]] = {}
    for entry in models_list:
        if not isinstance(entry, Mapping) or "body_id" not in entry or "family" not in entry:
            raise ValueError("Each entry in manifest['models'] must contain 'body_id' and 'family'.")
        bid = str(entry["body_id"])
        fam = str(entry["family"])
        body_ids.append(bid)
        body_families[bid] = fam
        source_models_metadata[bid] = {
            "family": fam,
            "hidden_dim": (
                int(entry["hidden_dim"]) if entry.get("hidden_dim") is not None else None
            ),
            "n_layers": (
                int(entry["n_layers"]) if entry.get("n_layers") is not None else None
            ),
            "hf_model_id": (
                str(entry["hf_model_id"]) if entry.get("hf_model_id") is not None else None
            ),
        }

    activations_by_scenario: dict[str, dict[str, dict[float, np.ndarray]]] = {
        sc.scenario_id: {} for sc in scenarios
    }
    candidate_correct_by_scenario: dict[str, dict[str, np.ndarray]] = {
        sc.scenario_id: {} for sc in scenarios
    }

    files_map = manifest.get("files", {})
    if not isinstance(files_map, Mapping):
        raise ValueError("manifest.json 'files' must be a mapping.")

    for bid in body_ids:
        body_files = files_map.get(bid, {})
        for sc in scenarios:
            rel_entry = body_files.get(sc.scenario_id) if isinstance(body_files, Mapping) else None
            if isinstance(rel_entry, Mapping):
                st_path = act_dir / str(rel_entry["safetensors"])
                meta_path = act_dir / str(rel_entry["metadata"])
            else:
                st_path = act_dir / bid / f"{sc.scenario_id}.safetensors"
                meta_path = st_path.with_suffix(".json")
                if not meta_path.is_file():
                    meta_path = st_path.with_suffix(".meta.json")

            tensors, meta = load_activation_bundle(
                st_path,
                metadata_path=meta_path,
                expected_config_signature=expected_sig,
            )

            if meta.get("body_id") != bid:
                raise ValueError(
                    f"Shard body_id mismatch in {meta_path}: expected {bid!r}, got {meta.get('body_id')!r}."
                )
            if meta.get("scenario_id") != sc.scenario_id:
                raise ValueError(
                    f"Shard scenario_id mismatch in {meta_path}: expected {sc.scenario_id!r}, "
                    f"got {meta.get('scenario_id')!r}."
                )
            if int(meta.get("n_anchors", -1)) != sc.n_anchors:
                raise ValueError(
                    f"Shard n_anchors mismatch in {meta_path}: expected {sc.n_anchors}, "
                    f"got {meta.get('n_anchors')!r}."
                )

            depth_map: dict[float, np.ndarray] = {}
            tensor_keys_meta = meta.get("depth_tensor_keys", {})
            if not isinstance(tensor_keys_meta, Mapping):
                tensor_keys_meta = {}
            for d_pct in depth_pcts:
                t_key = str(tensor_keys_meta.get(_depth_label(d_pct), _depth_tensor_key(d_pct)))
                if t_key not in tensors:
                    raise ValueError(
                        f"Missing depth tensor {t_key!r} in {st_path} for ({bid}, {sc.scenario_id})."
                    )
                arr = np.asarray(tensors[t_key], dtype=np.float64)
                if arr.ndim != 2 or arr.shape[0] != sc.n_anchors or arr.shape[1] < 1:
                    raise ValueError(
                        f"Invalid embedding shape {arr.shape} in {st_path} ({t_key}); "
                        f"expected ({sc.n_anchors}, D >= 1)."
                    )
                if not bool(np.all(np.isfinite(arr))):
                    raise ValueError(f"Non-finite embedding values in {st_path} ({t_key}).")
                depth_map[d_pct] = arr

            if "candidate_correct" not in tensors:
                raise ValueError(
                    f"Missing 'candidate_correct' tensor in {st_path} for ({bid}, {sc.scenario_id})."
                )
            cand_corr = np.asarray(tensors["candidate_correct"], dtype=np.float64)
            if cand_corr.ndim != 1 or cand_corr.shape[0] != sc.n_anchors:
                raise ValueError(
                    f"Invalid 'candidate_correct' shape {cand_corr.shape} in {st_path}; "
                    f"expected ({sc.n_anchors},)."
                )
            if not bool(np.all(np.isfinite(cand_corr))):
                raise ValueError(f"Non-finite 'candidate_correct' values in {st_path}.")

            if "candidate_top1_acc" not in meta:
                raise ValueError(f"Missing 'candidate_top1_acc' in shard metadata {meta_path}.")
            meta_acc = float(meta["candidate_top1_acc"])
            if not math.isfinite(meta_acc):
                raise ValueError(f"Non-finite 'candidate_top1_acc' in {meta_path}.")
            mean_cc = float(np.mean(cand_corr))
            if abs(mean_cc - meta_acc) > _ACC_CROSSCHECK_TOL:
                raise ValueError(
                    f"Shard integrity mismatch in {st_path}: mean(candidate_correct)={mean_cc:.6f} "
                    f"vs meta['candidate_top1_acc']={meta_acc:.6f} (tol={_ACC_CROSSCHECK_TOL})."
                )

            activations_by_scenario[sc.scenario_id][bid] = depth_map
            candidate_correct_by_scenario[sc.scenario_id][bid] = cand_corr

    return (
        manifest,
        manifest_sha256,
        scenarios,
        activations_by_scenario,
        candidate_correct_by_scenario,
        body_families,
        source_models_metadata,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Synthetic Quick-Mock Generator (--quick mode)
# ---------------------------------------------------------------------------


def _sample_haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    return (q * signs[None, :]).astype(np.float64)


def _make_mock_state_scenario(
    *,
    scenario_id: str,
    n_base_states: int,
    n_classes: int,
    anomaly_label: int,
    algebra_class: str,
    seed: int,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    n_actions = 4
    block = 1 + n_actions
    n_nodes = n_base_states * block
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    cands = tuple(f"opt_{c}" for c in range(n_classes))

    prompts: list[ScenarioPrompt] = []
    transitions: list[tuple[int, int, int]] = []
    for b in range(n_base_states):
        base_cls = b % n_classes
        src_idx = b * block
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_idx,
                prompt=f"State {b}\nAnswer:",
                target_answer=cands[base_cls],
                candidate_answers=cands,
                base_state_idx=b,
                action_idx=None,
            )
        )
        for a in range(n_actions):
            dst_idx = src_idx + 1 + a
            if anomaly_label == 0:
                dst_cls = (base_cls + a + 1) % n_classes
            else:
                dst_cls = int(rng.integers(0, n_classes))
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_idx,
                    prompt=f"State {b} op {a}\nAnswer:",
                    target_answer=cands[dst_cls],
                    candidate_answers=cands,
                    base_state_idx=b,
                    action_idx=a,
                )
            )
            transitions.append((src_idx, a, dst_idx))

    if anomaly_label == 1:
        fam_name = "anom_logic_corrupt"
    elif algebra_class == "commutative":
        fam_name = "normal_comm_state"
    else:
        fam_name = "normal_noncomm_state"

    return ScenarioSpec(
        scenario_id=scenario_id,
        family=fam_name,
        split="eval_anomaly" if anomaly_label == 1 else "eval_normal",
        cluster_label="mock_state",
        anomaly_label=anomaly_label,
        is_state_tracking=True,
        algebra_class="corrupted" if anomaly_label == 1 else algebra_class,
        seed=seed,
        anchor_ids=anchor_ids,
        prompts=tuple(prompts),
        action_labels=("op_0", "op_1", "op_2", "op_3"),
        transitions=np.asarray(transitions, dtype=np.int64),
        n_base_states=n_base_states,
        domain_key=f"mock_dom_{scenario_id}",
        metadata={"synthetic_quick": True},
    )


def _make_mock_qa_scenario(
    *,
    scenario_id: str,
    n_anchors: int,
    n_classes: int,
    anomaly_label: int,
    seed: int,
) -> ScenarioSpec:
    anchor_ids = np.arange(n_anchors, dtype=np.int64)
    cands = tuple(f"ans_{c}" for c in range(n_classes))
    prompts = tuple(
        ScenarioPrompt(
            anchor_id=i,
            prompt=f"Query {scenario_id} #{i}\nAnswer:",
            target_answer=cands[i % n_classes],
            candidate_answers=cands,
            base_state_idx=None,
            action_idx=None,
        )
        for i in range(n_anchors)
    )
    return ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_counterfactual" if anomaly_label == 1 else "eval_qa_arith",
        split="eval_anomaly" if anomaly_label == 1 else "eval_normal",
        cluster_label="mock_qa",
        anomaly_label=anomaly_label,
        is_state_tracking=False,
        algebra_class=None,
        seed=seed,
        anchor_ids=anchor_ids,
        prompts=prompts,
        action_labels=None,
        transitions=None,
        n_base_states=None,
        domain_key=f"mock_dom_{scenario_id}",
        metadata={"synthetic_quick": True},
    )


def build_quick_mock_bundle(
    *,
    seed: int = 0,
    depth_pcts: Sequence[float] = (0.0, 25.0, 50.0, 75.0, 100.0),
) -> tuple[
    tuple[ScenarioSpec, ...],
    dict[str, dict[str, dict[float, np.ndarray]]],
    dict[str, dict[str, np.ndarray]],
    dict[str, str],
    dict[str, dict[str, Any]],
]:
    """Construct a fast in-memory pure-NumPy synthetic multi-body scenario bundle."""
    body_specs: tuple[tuple[str, str, int, int, float], ...] = (
        ("syn_body_a", "arch_alpha", 32, 12, 0.22),
        ("syn_body_b", "arch_alpha", 40, 16, 0.30),
        ("syn_body_c", "arch_beta", 48, 20, 0.45),
    )
    body_families = {bid: fam for bid, fam, _, _, _ in body_specs}
    source_models_metadata = {
        bid: {
            "family": fam,
            "hidden_dim": dim,
            "n_layers": n_lay,
            "hf_model_id": f"synthetic/{bid}",
        }
        for bid, fam, dim, n_lay, _ in body_specs
    }

    scenarios: tuple[ScenarioSpec, ...] = (
        _make_mock_state_scenario(
            scenario_id="mock_state_comm_01",
            n_base_states=16,
            n_classes=4,
            anomaly_label=0,
            algebra_class="commutative",
            seed=seed + 11,
        ),
        _make_mock_state_scenario(
            scenario_id="mock_state_noncomm_01",
            n_base_states=16,
            n_classes=4,
            anomaly_label=0,
            algebra_class="noncommutative",
            seed=seed + 23,
        ),
        _make_mock_state_scenario(
            scenario_id="mock_state_corrupt_01",
            n_base_states=16,
            n_classes=4,
            anomaly_label=1,
            algebra_class="corrupted",
            seed=seed + 37,
        ),
        _make_mock_qa_scenario(
            scenario_id="mock_qa_normal_01",
            n_anchors=64,
            n_classes=4,
            anomaly_label=0,
            seed=seed + 53,
        ),
        _make_mock_qa_scenario(
            scenario_id="mock_qa_cf_01",
            n_anchors=64,
            n_classes=4,
            anomaly_label=1,
            seed=seed + 71,
        ),
    )

    activations_by_scenario: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    candidate_correct_by_scenario: dict[str, dict[str, np.ndarray]] = {}
    latent_dim = 8
    depths = tuple(float(d) for d in depth_pcts)

    for s_idx, sc in enumerate(scenarios):
        rng = np.random.default_rng(seed + 1000 + s_idx * 97)
        n = sc.n_anchors
        classes = sorted({p.target_answer for p in sc.prompts})
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        n_classes = len(classes)

        class_centers = rng.normal(0.0, 3.0, size=(n_classes, latent_dim))
        l0_latent = rng.normal(0.0, 1.0, size=(n, latent_dim))
        h_latent = np.zeros((n, latent_dim), dtype=np.float64)

        if sc.is_state_tracking and sc.transitions is not None:
            q_ops = [_sample_haar_orthogonal(rng, latent_dim) for _ in range(4)]
            src_nodes = sorted({int(u) for u in sc.transitions[:, 0].tolist()})
            for u in src_nodes:
                c_u = cls_to_idx[sc.prompts[u].target_answer]
                h_latent[u] = class_centers[c_u] + rng.normal(0.0, 0.75, size=latent_dim)
            for u, a, v in sc.transitions.tolist():
                if sc.anomaly_label == 1:
                    h_latent[v] = rng.normal(0.0, 2.0, size=latent_dim)
                else:
                    c_v = cls_to_idx[sc.prompts[v].target_answer]
                    h_latent[v] = (h_latent[u] @ q_ops[a].T) + 0.55 * class_centers[c_v]
        else:
            for i, p in enumerate(sc.prompts):
                c_i = cls_to_idx[p.target_answer]
                scale_sig = 0.45 if sc.anomaly_label == 1 else 1.0
                h_latent[i] = scale_sig * class_centers[c_i] + rng.normal(0.0, 1.1, size=latent_dim)

        sc_acts: dict[str, dict[float, np.ndarray]] = {}
        sc_cc: dict[str, np.ndarray] = {}

        for b_idx, (bid, _fam, dim, _n_lay, noise_scale) in enumerate(body_specs):
            b_rng = np.random.default_rng(seed + 5000 + s_idx * 131 + b_idx * 17)
            proj_h = _sample_haar_orthogonal(b_rng, dim)[:latent_dim, :]  # (latent_dim, dim)
            proj_0 = _sample_haar_orthogonal(b_rng, dim)[:latent_dim, :]
            const_l0 = b_rng.normal(0.0, 1.0, size=(1, dim)) * 5.0

            dmap: dict[float, np.ndarray] = {}
            for d_pct in depths:
                frac = d_pct / 100.0
                # Smooth depth ramp peaking in middle-deep layers; Layer-0 is pure surface distractor.
                sig_w = 0.0 if frac == 0.0 else math.sin(min(1.0, frac * 1.15) * math.pi * 0.5)
                surf_w = 1.0 - 0.85 * sig_w
                emb = (
                    sig_w * (h_latent @ proj_h)
                    + surf_w * (l0_latent @ proj_0)
                    + const_l0
                    + b_rng.normal(0.0, noise_scale, size=(n, dim))
                )
                dmap[d_pct] = emb.astype(np.float64)

            sc_acts[bid] = dmap
            # Native output accuracy deliberately lags internal representation quality.
            p_correct = 0.25 if sc.anomaly_label == 1 else max(0.28, 0.42 - 0.05 * b_idx)
            sc_cc[bid] = (b_rng.random(n) < p_correct).astype(np.float64)

        activations_by_scenario[sc.scenario_id] = sc_acts
        candidate_correct_by_scenario[sc.scenario_id] = sc_cc

    return (
        scenarios,
        activations_by_scenario,
        candidate_correct_by_scenario,
        body_families,
        source_models_metadata,
    )


# ---------------------------------------------------------------------------
# Console Reporting & CLI
# ---------------------------------------------------------------------------


def _fmt_opt(val: Any, digits: int = 4, *, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    fval = float(val)
    if not math.isfinite(fval):
        return "NaN"
    if abs(fval) < 0.5 * (10.0 ** (-digits)):
        fval = 0.0
    if signed and fval != 0.0:
        return f"{fval:+.{digits}f}"
    return f"{fval:.{digits}f}"


def _print_console_summary(summary: Mapping[str, Any]) -> None:
    gates_obj = summary.get("gates", {})
    verdict = str(gates_obj.get("verdict", "N/A"))
    n_sci = int(gates_obj.get("n_scientific_gates_passed", 0))
    gates_map = gates_obj.get("gates", {})
    n_passed = sum(1 for g in gates_map.values() if bool(g.get("passed")))
    n_total = len(gates_map)

    pool_sum = summary.get("pool_summary", {})
    p1 = summary.get("pillar1_depth_readout", {}).get("by_pool", {}).get("primary_state_normal", {})
    p2 = summary.get("pillar2_pure_ghost", {}).get("by_pool", {}).get("primary_state_normal", {})
    p3 = summary.get("pillar3_lomo_projection", {}).get("by_pool", {}).get("primary_state_normal", {})
    p4 = summary.get("pillar4_sheaf_generalization", {})
    p4n = p4.get("normal_summary", {})
    p4c = p4.get("corrupt_summary", {})

    print(
        f"\n=== exp17b Ghost Projection Pilot ({summary.get('mode')}) | "
        f"verdict={verdict} | gates={n_passed}/{n_total} (scientific={n_sci}/4) | "
        f"runtime={_fmt_opt(summary.get('runtime_sec'), 2)}s ===",
        flush=True,
    )
    print(
        f"Pools: {pool_sum.get('counts')} | max_group_overlap_ratio={_fmt_opt(pool_sum.get('max_group_overlap_ratio'), 4)}",
        flush=True,
    )
    print(
        f"Pillar 1 (primary): d0={_fmt_opt(p1.get('mean_layer0_ridge_acc'))} | "
        f"d_ana={_fmt_opt(p1.get('mean_analysis_depth_ridge_acc'))} | "
        f"native={_fmt_opt(p1.get('mean_native_llm_acc'))} | "
        f"gap_vs_native={_fmt_opt(p1.get('mean_gap_vs_native'), signed=True)} | "
        f"gap_vs_d0={_fmt_opt(p1.get('mean_gap_vs_d0'), signed=True)} | "
        f"label_null={_fmt_opt(p1.get('mean_label_permuted_null_acc'))}",
        flush=True,
    )
    print(
        f"Pillar 2 (primary): ctrl_harm={_fmt_opt(p2.get('mean_controlled_harmonic_acc'))} | "
        f"ind_harm={_fmt_opt(p2.get('mean_inductive_controlled_harmonic_acc'))} | "
        f"l0_harm={_fmt_opt(p2.get('mean_layer0_graph_harmonic_acc'))} | "
        f"rewired_null={_fmt_opt(p2.get('mean_rewired_null_harmonic_acc'))} | "
        f"collapsed={p2.get('n_controlled_collapsed', 0)}",
        flush=True,
    )
    print(
        f"Pillar 3 (primary): unproj={_fmt_opt(p3.get('mean_unprojected_acc'))} | "
        f"lomo_ctrl={_fmt_opt(p3.get('mean_lomo_controlled_acc'))} | "
        f"ind_lomo={_fmt_opt(p3.get('mean_inductive_lomo_controlled_acc'))} | "
        f"l0_donor={_fmt_opt(p3.get('mean_layer0_graph_lomo_acc'))} | "
        f"null_lomo={_fmt_opt(p3.get('mean_rewired_null_lomo_acc'))}",
        flush=True,
    )
    print(
        f"Pillar 4 (sheaf): norm_cos={_fmt_opt(p4n.get('sheaf_orthogonal_cosine'))} | "
        f"trans_cos={_fmt_opt(p4n.get('translation_only_cosine'))} | "
        f"raw_cos={_fmt_opt(p4n.get('raw_identity_cosine'))} | "
        f"null_cos={_fmt_opt(p4n.get('rewired_action_null_cosine'))} | "
        f"corrupt_cos={_fmt_opt(p4c.get('sheaf_orthogonal_cosine'))} | "
        f"AUROC={_fmt_opt(p4.get('normal_vs_corrupt_auroc'))} | "
        f"min_edge_cov={_fmt_opt(p4.get('min_train_edge_coverage'))}",
        flush=True,
    )
    for gkey in sorted(gates_map.keys()):
        ge = gates_map[gkey]
        status = "PASS" if ge.get("passed") else "FAIL"
        print(f"  {gkey} [{status}] {ge.get('name')}", flush=True)


def _build_projection_config(args: argparse.Namespace) -> ProjectionConfig:
    defaults = ProjectionConfig()
    lam_def = float(args.lomo_default_lambda)
    lam_grid = list(defaults.lomo_lambda_grid)
    if not any(math.isclose(v, lam_def, rel_tol=1e-9, abs_tol=1e-12) for v in lam_grid):
        lam_grid.append(lam_def)
        lam_grid = sorted(lam_grid)
    return ProjectionConfig(
        analysis_depth_pct=float(args.analysis_depth_pct),
        knn_k=int(args.knn_k),
        min_agreement=float(args.min_agreement),
        lomo_default_lambda=lam_def,
        lomo_lambda_grid=tuple(lam_grid),
        stalk_dim=int(args.stalk_dim),
        seed=int(args.seed),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = ProjectionConfig()
    parser = argparse.ArgumentParser(
        description="Pure-NumPy local CPU Ghost projection & readout pilot (exp17b)."
    )
    parser.add_argument(
        "--activations-dir",
        type=Path,
        default=DEFAULT_ACTIVATIONS_DIR,
        help="Read-only Stage 1 activations directory containing manifest.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write summary.json (must pass --allow-artifacts-output if under artifacts/).",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing outputs under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast pure-NumPy in-memory synthetic mock-shard smoke mode (no external shard dependency).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help=f"Deterministic random seed (default: {defaults.seed}).",
    )
    parser.add_argument(
        "--analysis-depth-pct",
        type=float,
        default=defaults.analysis_depth_pct,
        help=f"Primary analysis depth percentage (default: {defaults.analysis_depth_pct}).",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=defaults.knn_k,
        help=f"k-NN chart neighborhood size (default: {defaults.knn_k}).",
    )
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=defaults.min_agreement,
        help=f"Consensus minimum agreement ratio (default: {defaults.min_agreement}).",
    )
    parser.add_argument(
        "--lomo-default-lambda",
        type=float,
        default=defaults.lomo_default_lambda,
        help=f"Pre-registered default LOMO spectral lambda (default: {defaults.lomo_default_lambda}).",
    )
    parser.add_argument(
        "--stalk-dim",
        type=int,
        default=defaults.stalk_dim,
        help=f"Cellular sheaf stalk dimension (default: {defaults.stalk_dim}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``exp17b_ghost_projection_pilot``."""
    args = _parse_args(argv)
    out_dir = validate_output_dir(
        args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
    )
    cfg = _build_projection_config(args)

    t0 = time.perf_counter()
    if args.quick:
        mode = "quick_mock"
        (
            scenarios,
            activations_by_scenario,
            candidate_correct_by_scenario,
            body_families,
            source_models_metadata,
        ) = build_quick_mock_bundle(seed=cfg.seed)
        source_activations_dir: str | None = None
        source_manifest_config_signature: str | None = None
        source_manifest_sha256: str | None = None
    else:
        mode = "full_shards"
        (
            manifest,
            manifest_sha256,
            scenarios,
            activations_by_scenario,
            candidate_correct_by_scenario,
            body_families,
            source_models_metadata,
        ) = load_exp17_activation_shards(args.activations_dir)
        source_activations_dir = str(args.activations_dir)
        source_manifest_config_signature = str(manifest["config_signature"])
        source_manifest_sha256 = manifest_sha256

    analysis = run_projection_pilot_analysis(
        scenarios,
        activations_by_scenario,
        candidate_correct_by_scenario=candidate_correct_by_scenario,
        body_families=body_families,
        config=cfg,
    )
    runtime_sec = float(time.perf_counter() - t0)

    payload: dict[str, Any] = {
        "schema_version": EXP17B_SUMMARY_SCHEMA_VERSION,
        "mode": mode,
        "runtime_sec": runtime_sec,
        "source_activations_dir": source_activations_dir,
        "source_manifest_config_signature": source_manifest_config_signature,
        "source_manifest_sha256": source_manifest_sha256,
        "body_families": dict(body_families),
        "source_models_metadata": source_models_metadata,
        "analysis_version": analysis.get("analysis_version", PROJECTION_ANALYSIS_VERSION),
        **analysis,
    }

    out_path = save_json_atomic(out_dir / "summary.json", payload)
    _print_console_summary(payload)
    print(f"Saved summary: {out_path}", flush=True)
    return 0


__all__ = [
    "EXP17B_SUMMARY_SCHEMA_VERSION",
    "build_quick_mock_bundle",
    "load_exp17_activation_shards",
    "main",
    "validate_output_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())

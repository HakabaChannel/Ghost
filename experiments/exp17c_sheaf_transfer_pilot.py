"""Pure-NumPy local CPU pilot runner for ``exp17c_sheaf_transfer_pilot``.

Evaluates the lexical-free State-to-State (``s2s``) sheaf rollout, depth-resolved
``u -> v`` dynamics, zero-shot cross-architecture orthogonal gauge conjugation
transfer, end-to-end latent rollout task decoding, and pre-registered
``E17C-G1..G5`` gates (``ghost.probe.sheaf_transfer``) either on pre-extracted
read-only Stage 1 ``.safetensors`` activation shards (default full mode) or on an
in-memory pure-NumPy synthetic mock bundle (``--quick`` smoke mode).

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
    SHEAF_TRANSFER_ANALYSIS_VERSION,
    ScenarioPrompt,
    ScenarioSpec,
    SheafTransferConfig,
    build_exp17_scenarios,
    load_activation_bundle,
    load_json_strict,
    run_sheaf_transfer_pilot_analysis,
    save_json_atomic,
)

EXP17C_SUMMARY_SCHEMA_VERSION: str = "exp17c_sheaf_transfer_summary_v1"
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


def _make_quick_cyclic_state_scenario(
    *,
    scenario_id: str,
    n_base_states: int,
    algebra_class: str,
    anomaly_label: int,
    shifts: tuple[int, int, int, int],
    seed: int,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    n_actions = len(shifts)
    block = 1 + n_actions
    n_nodes = n_base_states * block
    anchor_ids = np.arange(n_nodes, dtype=np.int64)
    n_classes = 4
    cands = tuple(f"cls_{c}" for c in range(n_classes))

    prompts: list[ScenarioPrompt] = []
    uv_transitions: list[tuple[int, int, int]] = []
    s2s_transitions: list[tuple[int, int, int]] = []

    for b in range(n_base_states):
        src_idx = b * block
        base_cls = b % n_classes
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_idx,
                prompt=f"State [idx={b}] | Op: none -> cls?\nAnswer:",
                target_answer=cands[base_cls],
                candidate_answers=cands,
                base_state_idx=b,
                action_idx=None,
            )
        )
        for a in range(n_actions):
            dst_idx = src_idx + 1 + a
            next_b = (b + shifts[a]) % n_base_states
            dst_cls = (
                next_b % n_classes
                if anomaly_label == 0
                else int(rng.integers(0, n_classes))
            )
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_idx,
                    prompt=f"State [idx={b}] | Op: shift_{a} -> cls?\nAnswer:",
                    target_answer=cands[dst_cls],
                    candidate_answers=cands,
                    base_state_idx=b,
                    action_idx=a,
                )
            )
            uv_transitions.append((src_idx, a, dst_idx))
            if anomaly_label == 0:
                s2s_transitions.append((src_idx, a, next_b * block))

    metadata: dict[str, Any] = {"synthetic_quick": True}
    if anomaly_label == 0:
        metadata["state_to_state_transitions"] = np.asarray(
            s2s_transitions, dtype=np.int64
        )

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
        transitions=np.asarray(uv_transitions, dtype=np.int64),
        n_base_states=n_base_states,
        domain_key=f"mock_dom_{scenario_id}",
        metadata=metadata,
    )


def _make_quick_qa_scenario(
    *,
    scenario_id: str,
    n_anchors: int,
    n_classes: int,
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
        family="eval_qa_arith",
        split="eval_normal",
        cluster_label="mock_qa",
        anomaly_label=0,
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
    """Construct a fast in-memory pure-NumPy synthetic multi-body sheaf-transfer bundle.

    Uses 3 synthetic bodies across 2 architecture families with distinct ambient
    dimensions (24 / 32 / 40), an exact 8D Fourier orthogonal group representation
    for normal state-tracking scenarios, +500 Layer-0 surface distractors, and +100
    lexical action offsets.
    """
    body_specs: tuple[tuple[str, str, int, int, float], ...] = (
        ("syn_body_a", "arch_alpha", 24, 12, 0.04),
        ("syn_body_b", "arch_alpha", 32, 16, 0.05),
        ("syn_body_c", "arch_beta", 40, 20, 0.06),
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

    shifts_by_sc: dict[str, tuple[int, int, int, int]] = {
        "mock_state_comm_01": (1, 3, 5, 7),
        "mock_state_noncomm_01": (1, 5, 7, 11),
        "mock_state_corrupt_01": (1, 3, 5, 7),
    }

    scenarios: tuple[ScenarioSpec, ...] = (
        _make_quick_cyclic_state_scenario(
            scenario_id="mock_state_comm_01",
            n_base_states=32,
            algebra_class="commutative",
            anomaly_label=0,
            shifts=shifts_by_sc["mock_state_comm_01"],
            seed=seed + 11,
        ),
        _make_quick_cyclic_state_scenario(
            scenario_id="mock_state_noncomm_01",
            n_base_states=32,
            algebra_class="noncommutative",
            anomaly_label=0,
            shifts=shifts_by_sc["mock_state_noncomm_01"],
            seed=seed + 23,
        ),
        _make_quick_cyclic_state_scenario(
            scenario_id="mock_state_corrupt_01",
            n_base_states=32,
            algebra_class="corrupted",
            anomaly_label=1,
            shifts=shifts_by_sc["mock_state_corrupt_01"],
            seed=seed + 37,
        ),
        _make_quick_qa_scenario(
            scenario_id="mock_qa_normal_01",
            n_anchors=64,
            n_classes=4,
            seed=seed + 53,
        ),
    )

    activations_by_scenario: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    candidate_correct_by_scenario: dict[str, dict[str, np.ndarray]] = {}
    latent_dim = 8
    depths = tuple(float(d) for d in depth_pcts)
    layer0_offset = 500.0
    action_offset_scale = 100.0

    for s_idx, sc in enumerate(scenarios):
        rng = np.random.default_rng(seed + 1000 + s_idx * 97)
        n = sc.n_anchors
        l0_latent = rng.normal(0.0, 1.0, size=(n, latent_dim))
        h_latent = np.zeros((n, latent_dim), dtype=np.float64)

        if sc.is_state_tracking and sc.n_base_states is not None:
            n_base = int(sc.n_base_states)
            shifts = shifts_by_sc[sc.scenario_id]
            freqs = (1, 2, 3, max(n_base // 4, 4))
            z_base = np.zeros((n_base, latent_dim), dtype=np.float64)
            for b in range(n_base):
                for p, freq in enumerate(freqs):
                    ang = 2.0 * math.pi * float(freq * b) / float(n_base)
                    amp = 1.0 + 0.15 * float(p)
                    z_base[b, 2 * p] = amp * math.cos(ang)
                    z_base[b, 2 * p + 1] = amp * math.sin(ang)

            block = 1 + len(shifts)
            for b in range(n_base):
                src = b * block
                h_latent[src] = z_base[b]
                for a in range(len(shifts)):
                    dst = src + 1 + a
                    if sc.anomaly_label == 1:
                        h_latent[dst] = rng.normal(0.0, 1.5, size=latent_dim)
                    else:
                        next_b = (b + shifts[a]) % n_base
                        h_latent[dst] = z_base[next_b]
        else:
            classes = sorted({p.target_answer for p in sc.prompts})
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            centers = rng.normal(0.0, 2.5, size=(len(classes), latent_dim))
            for i, pr in enumerate(sc.prompts):
                h_latent[i] = centers[cls_to_idx[pr.target_answer]] + rng.normal(
                    0.0, 0.5, size=latent_dim
                )

        sc_acts: dict[str, dict[float, np.ndarray]] = {}
        sc_cc: dict[str, np.ndarray] = {}

        for b_idx, (bid, _fam, dim, _n_lay, noise_sd) in enumerate(body_specs):
            b_rng = np.random.default_rng(seed + 5000 + s_idx * 131 + b_idx * 17)
            w_deep, _ = np.linalg.qr(b_rng.standard_normal((dim, latent_dim)))
            w_l0, _ = np.linalg.qr(b_rng.standard_normal((dim, latent_dim)))

            emb_d0 = (
                layer0_offset
                + (l0_latent @ w_l0.T) * 0.4
                + b_rng.normal(0.0, 0.05, size=(n, dim))
            )
            emb_deep = (h_latent @ w_deep.T) + b_rng.normal(0.0, noise_sd, size=(n, dim))

            # Inject +100 lexical action offsets on state-tracking scenarios.
            if sc.is_state_tracking and sc.action_labels is not None:
                c_src = b_rng.standard_normal(dim)
                c_src = (c_src / float(np.linalg.norm(c_src))) * action_offset_scale
                c_acts: list[np.ndarray] = []
                for _ in range(len(sc.action_labels)):
                    va = b_rng.standard_normal(dim)
                    c_acts.append((va / float(np.linalg.norm(va))) * action_offset_scale)
                for idx, pr in enumerate(sc.prompts):
                    if pr.action_idx is None:
                        emb_deep[idx] += c_src
                    else:
                        emb_deep[idx] += c_acts[int(pr.action_idx)]

            dmap: dict[float, np.ndarray] = {}
            for d_pct in depths:
                if math.isclose(d_pct, 0.0, abs_tol=1e-9):
                    dmap[d_pct] = emb_d0.astype(np.float64)
                elif math.isclose(d_pct, 75.0, abs_tol=1e-9):
                    dmap[d_pct] = emb_deep.astype(np.float64)
                else:
                    # Smooth depth ramp peaking at d75 with partial surface bleed at shallower depths.
                    w_sig = 0.55 if d_pct < 50.0 else (0.85 if d_pct < 75.0 else 0.90)
                    mix = (
                        w_sig * emb_deep
                        + (1.0 - w_sig) * (l0_latent @ w_l0.T)
                        + b_rng.normal(0.0, noise_sd * 2.0, size=(n, dim))
                    )
                    dmap[d_pct] = mix.astype(np.float64)

            sc_acts[bid] = dmap
            p_corr = 0.25 if sc.anomaly_label == 1 else max(0.30, 0.42 - 0.04 * b_idx)
            sc_cc[bid] = (b_rng.random(n) < p_corr).astype(np.float64)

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


def _nested_get(mapping: Mapping[str, Any] | None, *keys: str) -> Any:
    cur: Any = mapping
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _print_console_summary(summary: Mapping[str, Any]) -> None:
    gates_obj = summary.get("gates", {})
    verdict = str(gates_obj.get("verdict", "N/A"))
    n_sci = int(gates_obj.get("n_scientific_gates_passed", 0))
    gates_map = gates_obj.get("gates", {})
    n_passed = sum(1 for g in gates_map.values() if bool(g.get("passed")))
    n_total = len(gates_map)

    pool_sum = summary.get("pool_summary", {})
    p1 = summary.get("pillar1_s2s_and_uv_dynamics", {})
    p1_an = p1.get("at_analysis_depth") or {}
    p1_l0 = p1.get("at_layer0") or {}
    p2 = summary.get("pillar2_cross_arch_transfer", {})
    pair_set = str(p2.get("pair_set_for_gates", "all_pairs"))
    p2_blk = _nested_get(p2, "by_pair_type", pair_set) or {}
    p3 = summary.get("pillar3_rollout_decoding", {})
    p3_an = p3.get("at_analysis_depth") or {}

    print(
        f"\n=== exp17c Sheaf Transfer Pilot ({summary.get('mode')}) | "
        f"verdict={verdict} | gates={n_passed}/{n_total} (scientific={n_sci}/4) | "
        f"runtime={_fmt_opt(summary.get('runtime_sec'), 2)}s ===",
        flush=True,
    )
    print(
        f"Pools: {pool_sum.get('counts')} | "
        f"max_group_overlap_ratio={_fmt_opt(pool_sum.get('max_group_overlap_ratio'), 4)} | "
        f"min_edge_cov(s2s/uv)={_fmt_opt(p1.get('min_train_edge_coverage_s2s'), 4)}/"
        f"{_fmt_opt(p1.get('min_train_edge_coverage_uv'), 4)}",
        flush=True,
    )
    print(
        f"Pillar 1 (d{_fmt_opt(p1.get('analysis_depth_pct'), 0)}): "
        f"s2s_1s sheaf={_fmt_opt(_nested_get(p1_an, 's2s_1step', 'sheaf_orthogonal', 'mean_cosine_sim'))} "
        f"(id={_fmt_opt(_nested_get(p1_an, 's2s_1step', 'identity', 'mean_cosine_sim'))}, "
        f"null={_fmt_opt(_nested_get(p1_an, 's2s_1step', 'rewired_action_null', 'mean_cosine_sim'))}, "
        f"d0={_fmt_opt(_nested_get(p1_l0, 's2s_1step', 'sheaf_orthogonal', 'mean_cosine_sim'))}) | "
        f"s2s_2s(NR) sheaf={_fmt_opt(_nested_get(p1_an, 's2s_2step_non_returning', 'sheaf_orthogonal', 'mean_cosine_sim'))} "
        f"(id={_fmt_opt(_nested_get(p1_an, 's2s_2step_non_returning', 'identity', 'mean_cosine_sim'))}, "
        f"null={_fmt_opt(_nested_get(p1_an, 's2s_2step_non_returning', 'rewired_action_null', 'mean_cosine_sim'))}) | "
        f"uv norm/corr={_fmt_opt(_nested_get(p1_an, 'uv_normal', 'sheaf_orthogonal', 'mean_cosine_sim'))}/"
        f"{_fmt_opt(_nested_get(p1_an, 'uv_corrupt', 'sheaf_orthogonal', 'mean_cosine_sim'))} "
        f"AUROC={_fmt_opt(p1_an.get('uv_normal_vs_corrupt_auroc'))}",
        flush=True,
    )
    print(
        f"Pillar 2 ({pair_set}): "
        f"uv trf={_fmt_opt(_nested_get(p2_blk, 'uv', 'transfer_sheaf', 'mean_cosine_sim'))} "
        f"(self={_fmt_opt(_nested_get(p2_blk, 'uv', 'target_self_sheaf', 'mean_cosine_sim'))}, "
        f"ret={_fmt_opt(p2_blk.get('uv_retention_vs_self'))}, "
        f"unaligned={_fmt_opt(_nested_get(p2_blk, 'uv', 'unaligned_donor', 'mean_cosine_sim'))}, "
        f"null={_fmt_opt(_nested_get(p2_blk, 'uv', 'rewired_action_null', 'mean_cosine_sim'))}, "
        f"shuf={_fmt_opt(_nested_get(p2_blk, 'uv', 'shuffled_gauge_null', 'mean_cosine_sim'))}, "
        f"l0={_fmt_opt(_nested_get(p2_blk, 'uv', 'layer0_donor_transfer', 'mean_cosine_sim'))}) | "
        f"s2s_1s trf={_fmt_opt(_nested_get(p2_blk, 's2s_1step', 'transfer_sheaf', 'mean_cosine_sim'))} "
        f"(ret={_fmt_opt(p2_blk.get('s2s_1step_retention_vs_self'))}) | "
        f"s2s_2s(NR) trf={_fmt_opt(_nested_get(p2_blk, 's2s_2step_non_returning', 'transfer_sheaf', 'mean_cosine_sim'))} "
        f"(ret={_fmt_opt(p2_blk.get('s2s_2step_retention_vs_self'))})",
        flush=True,
    )
    print(
        f"Pillar 3 (d{_fmt_opt(p3.get('analysis_depth_pct'), 0)} 1-step decode): "
        f"self={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'self_sheaf_rollout_acc'))} | "
        f"xarch_trf={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'cross_arch_transfer_rollout_acc'))} | "
        f"id={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'identity_no_rollout_acc'))} | "
        f"null={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'rewired_action_null_rollout_acc'))} | "
        f"l0(self/trf)={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'layer0_self_rollout_acc'))}/"
        f"{_fmt_opt(_nested_get(p3_an, 's2s_1step', 'layer0_transfer_rollout_acc'))} | "
        f"native={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'native_llm_acc'))} | "
        f"in_fold_stalk_ub={_fmt_opt(_nested_get(p3_an, 's2s_1step', 'oracle_direct_stalk_ridge_acc'))}",
        flush=True,
    )
    slices = p3.get("strict_slices") or {}
    if isinstance(slices, Mapping) and slices:
        fl_1s = _nested_get(slices, "flip_only", "s2s_1step") or {}
        uk_1s = _nested_get(slices, "unknown_dst_only", "s2s_1step") or {}
        fu_1s = _nested_get(slices, "flip_and_unknown_dst", "s2s_1step") or {}
        print(
            f"Pillar 3 Strict Slices (1-step): "
            f"flip_only(n={fl_1s.get('n_eval_edges')}, uniq={fl_1s.get('n_unique_scenario_edges')}) "
            f"self={_fmt_opt(fl_1s.get('self_sheaf_rollout_acc'))}/"
            f"xarch={_fmt_opt(fl_1s.get('cross_arch_transfer_rollout_acc'))}/"
            f"id={_fmt_opt(fl_1s.get('identity_no_rollout_acc'))} | "
            f"unknown_dst(n={uk_1s.get('n_eval_edges')}) "
            f"self={_fmt_opt(uk_1s.get('self_sheaf_rollout_acc'))}/"
            f"xarch={_fmt_opt(uk_1s.get('cross_arch_transfer_rollout_acc'))} | "
            f"flip&unk(n={fu_1s.get('n_eval_edges')}) "
            f"self={_fmt_opt(fu_1s.get('self_sheaf_rollout_acc'))}/"
            f"xarch={_fmt_opt(fu_1s.get('cross_arch_transfer_rollout_acc'))}",
            flush=True,
        )
    stat_audit = summary.get("statistical_audit") or {}
    if isinstance(stat_audit, Mapping) and stat_audit:
        shrink_1s = _nested_get(stat_audit, "scalar_shrinkage_r2_audit", "self", "s2s_1step") or {}
        shrink_trf = _nested_get(
            stat_audit, "scalar_shrinkage_r2_audit", "cross_arch_transfer", "s2s_1step"
        ) or {}
        dof_cfg = _nested_get(stat_audit, "dof_support_audit", "configured_k_audit") or {}
        print(
            f"Statistical Audit: "
            f"shrink_r2_1s(self un/sh={_fmt_opt(shrink_1s.get('unshrunk_r2'), 4, signed=True)}/"
            f"{_fmt_opt(shrink_1s.get('shrunk_r2'), 4, signed=True)}, "
            f"xarch un/sh={_fmt_opt(shrink_trf.get('unshrunk_r2'), 4, signed=True)}/"
            f"{_fmt_opt(shrink_trf.get('shrunk_r2'), 4, signed=True)}) | "
            f"dof_support(k={dof_cfg.get('k')}, ratio={_fmt_opt(dof_cfg.get('support_ratio'), 3)}, "
            f"underdet={dof_cfg.get('underdetermined')})",
            flush=True,
        )
    for gkey in sorted(gates_map.keys()):
        ge = gates_map[gkey]
        status = "PASS" if ge.get("passed") else "FAIL"
        print(f"  {gkey} [{status}] {ge.get('name')}", flush=True)


def _build_sheaf_transfer_config(args: argparse.Namespace) -> SheafTransferConfig:
    return SheafTransferConfig(
        analysis_depth_pct=float(args.analysis_depth_pct),
        layer0_depth_pct=float(args.layer0_depth_pct),
        uv_stalk_dim=int(args.uv_stalk_dim),
        s2s_stalk_dim=int(args.s2s_stalk_dim),
        n_cv_folds=int(args.n_cv_folds),
        n_null_trials=int(args.n_null_trials),
        seed=int(args.seed),
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = SheafTransferConfig()
    parser = argparse.ArgumentParser(
        description="Pure-NumPy local CPU cross-architecture sheaf transfer & rollout pilot (exp17c)."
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
        "--layer0-depth-pct",
        type=float,
        default=defaults.layer0_depth_pct,
        help=f"Layer-0 baseline depth percentage (default: {defaults.layer0_depth_pct}).",
    )
    parser.add_argument(
        "--uv-stalk-dim",
        type=int,
        default=defaults.uv_stalk_dim,
        help=f"u -> v cellular sheaf stalk dimension (default: {defaults.uv_stalk_dim}).",
    )
    parser.add_argument(
        "--s2s-stalk-dim",
        type=int,
        default=defaults.s2s_stalk_dim,
        help=f"Lexical-free s2s cellular sheaf stalk dimension (default: {defaults.s2s_stalk_dim}).",
    )
    parser.add_argument(
        "--n-cv-folds",
        type=int,
        default=defaults.n_cv_folds,
        help=f"Number of base-state grouped CV folds (default: {defaults.n_cv_folds}).",
    )
    parser.add_argument(
        "--n-null-trials",
        type=int,
        default=defaults.n_null_trials,
        help=f"Number of null permutation/derangement trials (default: {defaults.n_null_trials}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``exp17c_sheaf_transfer_pilot``."""
    args = _parse_args(argv)
    out_dir = validate_output_dir(
        args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
    )
    cfg = _build_sheaf_transfer_config(args)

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

    analysis = run_sheaf_transfer_pilot_analysis(
        scenarios,
        activations_by_scenario,
        candidate_correct_by_scenario=candidate_correct_by_scenario,
        body_families=body_families,
        config=cfg,
    )
    runtime_sec = float(time.perf_counter() - t0)

    payload: dict[str, Any] = {
        "schema_version": EXP17C_SUMMARY_SCHEMA_VERSION,
        "mode": mode,
        "runtime_sec": runtime_sec,
        "source_activations_dir": source_activations_dir,
        "source_manifest_config_signature": source_manifest_config_signature,
        "source_manifest_sha256": source_manifest_sha256,
        "source_models_metadata": source_models_metadata,
        "analysis_version": analysis.get("analysis_version", SHEAF_TRANSFER_ANALYSIS_VERSION),
        **analysis,
    }

    out_path = save_json_atomic(out_dir / "summary.json", payload)
    _print_console_summary(payload)
    print(f"Saved summary: {out_path}", flush=True)
    return 0


__all__ = [
    "EXP17C_SUMMARY_SCHEMA_VERSION",
    "build_quick_mock_bundle",
    "load_exp17_activation_shards",
    "main",
    "validate_output_dir",
]


if __name__ == "__main__":
    raise SystemExit(main())

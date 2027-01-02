"""Phase 2 Follow-Up Orchestrator (Track 2A Layer-0 Controls + Track 2B Steering Controls).

Runs both Phase 2 GPU follow-up tracks cleanly in a single session (or locally
with ``--mock-models`` for CPU contract verification) without ever mutating the
frozen ``exp17`` or ``exp17d`` baseline shard directories:

Track 2A (Layer-0 True Embedding & Pooling-Symmetry Controls):
  1. Extracts ``depth_pcts=(0.0,)`` directly from ``get_input_embeddings()``
     alongside ``emb__d0_query_clause`` and ``emb__d0_pre_answer``.
  2. Materializes a merged activations directory combining the newly extracted
     Layer-0 tensors with frozen ``d25..d100`` tensors from
     ``--base-exp17-activations-dir`` under a consistent ``config_signature``.
  3. Runs Stage 2 ``exp17_llm_microscope.py`` three times with
     ``--layer0-tensor-key`` set to ``emb__d0``, ``emb__d0_query_clause``, and
     ``emb__d0_pre_answer`` into separate output subdirectories.

Track 2B (Causal Steering Controls: ``pure_zero_out`` & ``haar_random_gauge_null``):
  1. Runs ``exp17d_sheaf_steer_run.py`` (in ``--followup-only`` mode when
     ``--base-steer-shards-dir`` is provided, or full cache-resumed mode otherwise).
  2. Runs Stage 2 ``exp17d_sheaf_steer_analyze.py`` (computing ``TRUE_PUSH`` and
     all statistical audits).

Hard invariants (INV-1):
- ZERO top-level ``torch`` or ``transformers`` imports.
- ZERO ``pickle`` imports and ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import argparse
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
    DEFAULT_MODELS,
    LAYER0_PRE_ANSWER_KEY,
    LAYER0_QUERY_CLAUSE_KEY,
    ModelSpec,
    extract_all,
    parse_models_arg,
    validate_output_dir,
)
from experiments.exp17_llm_microscope import run_microscope_cli
from experiments.exp17d_sheaf_steer_analyze import run_sheaf_steer_stage2
from experiments.exp17d_sheaf_steer_run import run_sheaf_steer_stage1
from ghost.probe.io import (
    load_activation_bundle,
    load_json_strict,
    save_activation_bundle,
    save_json_atomic,
)

PHASE2_FOLLOWUP_SCHEMA_VERSION: str = "exp17_phase2_followup_summary_v1"

LAYER0_CONTROL_RUNS: tuple[tuple[str, str], ...] = (
    ("pos_weighted", "emb__d0"),
    ("query_clause", LAYER0_QUERY_CLAUSE_KEY),
    ("pre_answer", LAYER0_PRE_ANSWER_KEY),
)


def _resolve_activations_root(path_like: str | Path) -> tuple[Path, Path]:
    base = Path(path_like)
    if (base / "manifest.json").is_file():
        return base, base / "manifest.json"
    if (base / "activations" / "manifest.json").is_file():
        return base / "activations", base / "activations" / "manifest.json"
    raise FileNotFoundError(
        f"Could not find exp17 activations manifest.json under {base} or {base / 'activations'}."
    )


def _try_reuse_merged_activations(
    out_root: Path,
    *,
    l0_sig: str,
    base_sig: str,
    body_ids: Sequence[str],
    scenario_ids: Sequence[str],
) -> dict[str, Any] | None:
    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        existing = load_json_strict(manifest_path)
    except Exception:
        return None
    if str(existing.get("config_signature", "")) != str(l0_sig):
        return None
    if str(existing.get("merged_from_layer0_config_signature", "")) != str(l0_sig):
        return None
    if str(existing.get("merged_from_base_config_signature", "")) != str(base_sig):
        return None
    files_map = existing.get("files")
    if not isinstance(files_map, Mapping):
        return None
    for bid in body_ids:
        b_map = files_map.get(bid)
        if not isinstance(b_map, Mapping):
            return None
        for sid in scenario_ids:
            entry = b_map.get(sid)
            if not isinstance(entry, Mapping):
                return None
            if not (out_root / str(entry.get("safetensors", ""))).is_file():
                return None
            if not (out_root / str(entry.get("metadata", ""))).is_file():
                return None
    return existing


def _try_load_cached_microscope_summary(
    summary_path: Path,
    *,
    expected_config_signature: str,
    layer0_tensor_key: str,
    n_permutations: int,
    n_action_nulls: int,
    ood_n_null_rewires: int,
) -> dict[str, Any] | None:
    if not summary_path.is_file():
        return None
    try:
        cached = load_json_strict(summary_path)
    except Exception:
        return None
    em = cached.get("extraction_metadata")
    if not isinstance(em, Mapping):
        return None
    if str(em.get("config_signature", "")) != str(expected_config_signature):
        return None
    if str(em.get("layer0_tensor_key", "")) != str(layer0_tensor_key):
        return None
    cfg = cached.get("config")
    if isinstance(cfg, Mapping):
        if int(cfg.get("n_permutations", -1)) != int(n_permutations):
            return None
        if int(cfg.get("n_action_nulls", -1)) != int(n_action_nulls):
            return None
        if int(cfg.get("ood_n_null_rewires", -1)) != int(ood_n_null_rewires):
            return None
    return cached


def _is_degenerate_constant_layer0_error(exc: ValueError) -> bool:
    msg = str(exc).lower()
    return (
        "degenerate constant/zero-variance embeddings" in msg
        or "degenerate all-zero" in msg
        or "degenerate rank-1 embeddings" in msg
    )


def merge_layer0_with_frozen_depths(
    *,
    layer0_activations_dir: str | Path,
    base_activations_dir: str | Path,
    merged_output_dir: str | Path,
    allow_artifacts_output: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Merge new Layer-0 tensors with frozen ``d25..d100`` shards into a new directory.

    Never modifies ``layer0_activations_dir`` or ``base_activations_dir``.
    """
    l0_root, l0_manifest_path = _resolve_activations_root(layer0_activations_dir)
    base_root, base_manifest_path = _resolve_activations_root(base_activations_dir)
    out_root = validate_output_dir(
        merged_output_dir, allow_artifacts_output=allow_artifacts_output
    )
    if out_root.resolve() == base_root.resolve():
        raise ValueError(
            "Refusing to overwrite --base-exp17-activations-dir with merged activations."
        )
    if out_root.resolve() == l0_root.resolve():
        raise ValueError(
            "Refusing to overwrite raw Layer-0 activations directory in place."
        )
    out_root.mkdir(parents=True, exist_ok=True)

    l0_manifest = load_json_strict(l0_manifest_path)
    base_manifest = load_json_strict(base_manifest_path)

    l0_sig = str(l0_manifest.get("config_signature", ""))
    base_sig = str(base_manifest.get("config_signature", ""))
    if not l0_sig or not base_sig:
        raise ValueError("Both Layer-0 and base manifests must contain config_signature.")

    l0_models = {str(m["body_id"]): m for m in l0_manifest.get("models", [])}
    base_models = {str(m["body_id"]): m for m in base_manifest.get("models", [])}
    if set(l0_models.keys()) != set(base_models.keys()):
        raise ValueError(
            f"Model ID mismatch between Layer-0 ({sorted(l0_models)}) and base ({sorted(base_models)})."
        )

    l0_scenarios = [str(s["scenario_id"]) for s in l0_manifest.get("scenarios", [])]
    base_scenarios = [str(s["scenario_id"]) for s in base_manifest.get("scenarios", [])]
    if l0_scenarios != base_scenarios:
        raise ValueError("Scenario list mismatch between Layer-0 and base manifests.")

    if resume:
        cached_manifest = _try_reuse_merged_activations(
            out_root,
            l0_sig=l0_sig,
            base_sig=base_sig,
            body_ids=[str(m["body_id"]) for m in base_manifest.get("models", [])],
            scenario_ids=base_scenarios,
        )
        if cached_manifest is not None:
            print(
                f"[phase2_followup] Reusing cached merged Layer-0 activations -> {out_root / 'manifest.json'}",
                flush=True,
            )
            return cached_manifest

    base_depths = [float(d) for d in base_manifest.get("depth_pcts", [])]
    if 0.0 not in base_depths:
        base_depths = sorted({0.0, *base_depths})

    merged_sig = str(l0_sig)
    l0_files = l0_manifest.get("files", {})
    base_files = base_manifest.get("files", {})
    merged_files: dict[str, dict[str, dict[str, str]]] = {}

    l0_diag_by_body: dict[str, dict[str, Any]] = {}

    for m_entry in base_manifest.get("models", []):
        bid = str(m_entry["body_id"])
        body_out_dir = out_root / bid
        body_out_dir.mkdir(parents=True, exist_ok=True)
        merged_files[bid] = {}

        cos_vals: list[float] = []
        diff_vals: list[float] = []
        pa_std_vals: list[float] = []

        for sid in base_scenarios:
            l0_entry = l0_files[bid][sid]
            base_entry = base_files[bid][sid]
            l0_t, l0_meta = load_activation_bundle(
                l0_root / str(l0_entry["safetensors"]),
                metadata_path=l0_root / str(l0_entry["metadata"]),
                expected_config_signature=l0_sig,
            )
            base_t, base_meta = load_activation_bundle(
                base_root / str(base_entry["safetensors"]),
                metadata_path=base_root / str(base_entry["metadata"]),
                expected_config_signature=base_sig,
            )

            merged_t: dict[str, np.ndarray] = dict(base_t)
            for l0_key in ("emb__d0", LAYER0_QUERY_CLAUSE_KEY, LAYER0_PRE_ANSWER_KEY):
                if l0_key in l0_t:
                    merged_t[l0_key] = l0_t[l0_key]

            merged_meta = dict(base_meta)
            merged_meta["config_signature"] = merged_sig
            merged_meta["depth_pcts"] = list(base_depths)
            merged_meta["layer0_source"] = l0_meta.get("layer0_source")
            merged_meta["extract_layer0_controls"] = l0_meta.get(
                "extract_layer0_controls"
            )
            merged_meta["l0_vs_hidden_states0_min_cos"] = l0_meta.get(
                "l0_vs_hidden_states0_min_cos"
            )
            merged_meta["l0_vs_hidden_states0_max_abs_diff"] = l0_meta.get(
                "l0_vs_hidden_states0_max_abs_diff"
            )
            merged_meta["d0_pre_answer_max_std"] = l0_meta.get("d0_pre_answer_max_std")
            merged_meta["merged_from_base_config_signature"] = base_sig
            merged_meta["merged_from_layer0_config_signature"] = l0_sig

            if l0_meta.get("l0_vs_hidden_states0_min_cos") is not None:
                cos_vals.append(float(l0_meta["l0_vs_hidden_states0_min_cos"]))
            if l0_meta.get("l0_vs_hidden_states0_max_abs_diff") is not None:
                diff_vals.append(float(l0_meta["l0_vs_hidden_states0_max_abs_diff"]))
            if l0_meta.get("d0_pre_answer_max_std") is not None:
                pa_std_vals.append(float(l0_meta["d0_pre_answer_max_std"]))

            out_st = body_out_dir / f"{sid}.safetensors"
            out_meta = body_out_dir / f"{sid}.json"
            save_activation_bundle(out_st, merged_t, merged_meta, metadata_path=out_meta)
            merged_files[bid][sid] = {
                "safetensors": f"{bid}/{sid}.safetensors",
                "metadata": f"{bid}/{sid}.json",
            }

        l0_diag_by_body[bid] = {
            "min_l0_vs_hidden_states0_cos": min(cos_vals) if cos_vals else None,
            "max_l0_vs_hidden_states0_abs_diff": max(diff_vals) if diff_vals else None,
            "min_d0_pre_answer_max_std": min(pa_std_vals) if pa_std_vals else None,
        }

    merged_manifest = dict(base_manifest)
    merged_manifest["config_signature"] = merged_sig
    merged_manifest["depth_pcts"] = list(base_depths)
    merged_manifest["files"] = merged_files
    merged_manifest["layer0_source"] = l0_manifest.get("layer0_source")
    merged_manifest["extract_layer0_controls"] = l0_manifest.get(
        "extract_layer0_controls"
    )
    merged_manifest["merged_from_base_config_signature"] = base_sig
    merged_manifest["merged_from_layer0_config_signature"] = l0_sig
    merged_manifest["layer0_diagnostics_by_body"] = l0_diag_by_body

    save_json_atomic(out_root / "manifest.json", merged_manifest)
    return merged_manifest


def _extract_microscope_highlights(summary: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(summary.get("mode", "unknown"))
    if mode == "pilot":
        pd = summary.get("pilot_diagnostics", {})
        sel_d = pd.get("selected_depth_pct")
        ds = pd.get("depth_summary_normal", {})
        step = ds.get(str(int(round(float(sel_d))))) if sel_d is not None else {}
        return {
            "mode": mode,
            "selected_depth_pct": sel_d,
            "mean_surface_controlled_cal": step.get("mean_surface_controlled_cal"),
            "mean_novel_edge_retention_ratio": step.get("mean_novel_edge_retention_ratio"),
            "self_atlas_ood_ratio_auroc": None,
            "verdict": None,
        }

    sel_d = summary.get("selected_depth_pct")
    ds = summary.get("depth_summary_eval_normal", {})
    step = ds.get(str(int(round(float(sel_d))))) if sel_d is not None else {}
    sa_audit = summary.get("statistical_audit", {})
    a_od = sa_audit.get("anomaly_one_directional", {})
    ov = a_od.get("overall_12v12", {}) if isinstance(a_od, Mapping) else {}
    sa_det = ov.get("self_atlas_ood_ratio") if isinstance(ov, Mapping) else None
    return {
        "mode": mode,
        "selected_depth_pct": sel_d,
        "mean_surface_controlled_cal": step.get("mean_surface_controlled_cal"),
        "mean_novel_edge_retention_ratio": step.get("mean_novel_edge_retention_ratio"),
        "self_atlas_ood_ratio_auroc": (
            sa_det.get("auroc") if isinstance(sa_det, Mapping) else None
        ),
        "verdict": summary.get("gate_evaluation", {}).get("verdict"),
    }


def run_phase2_followup(
    *,
    output_dir: str | Path,
    base_exp17_activations_dir: str | Path | None = None,
    base_steer_shards_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    mode: str = "full",
    models: Sequence[ModelSpec] = DEFAULT_MODELS,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    resume: bool = True,
    seed: int = 17000,
    mock_models: bool = False,
    n_permutations: int = 2000,
    n_action_nulls: int = 25,
    ood_n_null_rewires: int = 25,
    no_render: bool = False,
    run_track_2a: bool = True,
    run_track_2b: bool = True,
) -> dict[str, Any]:
    """Execute Phase 2 Track 2A (Layer-0 controls) and Track 2B (Steering controls)."""
    t0 = time.perf_counter()
    out_dir = validate_output_dir(
        output_dir, allow_artifacts_output=bool(allow_artifacts_output)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not mock_models and run_track_2a and base_exp17_activations_dir is None:
        raise ValueError(
            "--base-exp17-activations-dir is required for Track 2A unless --mock-models is set."
        )

    effective_base_exp17_dir: Path | None = (
        Path(base_exp17_activations_dir)
        if base_exp17_activations_dir is not None
        else None
    )
    if mock_models and effective_base_exp17_dir is None:
        mock_base_dir = out_dir / "_mock_base_exp17"
        extract_all(
            output_dir=mock_base_dir,
            allow_artifacts_output=bool(allow_artifacts_output),
            mode=mode,
            models=models,
            depth_pcts=(0.0, 25.0, 50.0, 75.0, 100.0),
            batch_size=int(batch_size),
            device=device,
            bf16=bool(bf16),
            resume=bool(resume),
            seed=int(seed),
            mock_models=True,
            extract_layer0_controls=True,
        )
        effective_base_exp17_dir = mock_base_dir / "activations"

    track_2a_result: dict[str, Any] | None = None
    if run_track_2a:
        assert_base_dir = effective_base_exp17_dir
        if assert_base_dir is None:
            raise ValueError("Missing base exp17 activations directory for Track 2A.")
        raw_l0_dir = out_dir / "exp17_layer0_raw"
        extract_all(
            output_dir=raw_l0_dir,
            allow_artifacts_output=bool(allow_artifacts_output),
            mode=mode,
            models=models,
            depth_pcts=(0.0,),
            batch_size=int(batch_size),
            device=device,
            bf16=bool(bf16),
            resume=bool(resume),
            seed=int(seed),
            mock_models=bool(mock_models),
            extract_layer0_controls=True,
        )
        merged_act_dir = out_dir / "exp17_layer0_followup" / "activations"
        merged_manifest = merge_layer0_with_frozen_depths(
            layer0_activations_dir=raw_l0_dir / "activations",
            base_activations_dir=assert_base_dir,
            merged_output_dir=merged_act_dir,
            allow_artifacts_output=bool(allow_artifacts_output),
            resume=bool(resume),
        )
        merged_sig = str(merged_manifest.get("config_signature", ""))

        microscope_runs: dict[str, Any] = {}
        for label, tensor_key in LAYER0_CONTROL_RUNS:
            sub_out = out_dir / f"microscope_d0_{label}"
            sub_summary_path = sub_out / "summary.json"
            if resume:
                cached_sum = _try_load_cached_microscope_summary(
                    sub_summary_path,
                    expected_config_signature=merged_sig,
                    layer0_tensor_key=tensor_key,
                    n_permutations=int(n_permutations),
                    n_action_nulls=int(n_action_nulls),
                    ood_n_null_rewires=int(ood_n_null_rewires),
                )
                if cached_sum is not None:
                    print(
                        f"[phase2_followup] Reusing cached microscope summary ({label}, key={tensor_key}) -> {sub_summary_path}",
                        flush=True,
                    )
                    microscope_runs[label] = {
                        "status": "ok",
                        "reused_cache": True,
                        "layer0_tensor_key": tensor_key,
                        "summary_path": str(sub_summary_path),
                        "highlights": _extract_microscope_highlights(cached_sum),
                    }
                    continue

            try:
                m_sum = run_microscope_cli(
                    activations_dir=merged_act_dir,
                    output_dir=sub_out,
                    allow_artifacts_output=bool(allow_artifacts_output),
                    atlas_6w_json="none",
                    n_permutations=int(n_permutations),
                    n_action_nulls=int(n_action_nulls),
                    ood_n_null_rewires=int(ood_n_null_rewires),
                    run_ofat_preprocess=True,
                    layer0_tensor_key=tensor_key,
                )
            except ValueError as exc:
                if tensor_key == LAYER0_PRE_ANSWER_KEY and _is_degenerate_constant_layer0_error(exc):
                    print(
                        f"[phase2_followup] Skipping microscope ({label}, key={tensor_key}): "
                        "zero-variance constant token embeddings confirm zero contextual mixing in "
                        f"get_input_embeddings() on fixed-suffix prompts ({exc}).",
                        flush=True,
                    )
                    microscope_runs[label] = {
                        "status": "skipped_degenerate_constant_token",
                        "reused_cache": False,
                        "layer0_tensor_key": tensor_key,
                        "reason": str(exc),
                        "summary_path": None,
                        "highlights": {},
                    }
                    continue
                raise

            microscope_runs[label] = {
                "status": "ok",
                "reused_cache": False,
                "layer0_tensor_key": tensor_key,
                "summary_path": str(sub_summary_path),
                "highlights": _extract_microscope_highlights(m_sum),
            }

        track_2a_result = {
            "merged_activations_dir": str(merged_act_dir),
            "layer0_diagnostics_by_body": merged_manifest.get(
                "layer0_diagnostics_by_body", {}
            ),
            "microscope_runs": microscope_runs,
        }

    track_2b_result: dict[str, Any] | None = None
    if run_track_2b:
        steer_mode = "full" if mode == "full" else ("pilot" if mode == "pilot" else "quick")
        steer_out_dir = out_dir / "exp17d_followup"
        followup_only = base_steer_shards_dir is not None

        if not mock_models and effective_base_exp17_dir is None:
            raise ValueError(
                "--base-exp17-activations-dir is required for Track 2B unless --mock-models is set."
            )

        steer_exp17_dir = (
            None
            if (mock_models and mode != "full" and base_steer_shards_dir is None)
            else effective_base_exp17_dir
        )

        stage1_manifest = run_sheaf_steer_stage1(
            output_dir=steer_out_dir,
            exp17_activations_dir=steer_exp17_dir,
            allow_artifacts_output=bool(allow_artifacts_output),
            mode=steer_mode,
            models=models,
            batch_size=int(batch_size),
            device=device,
            bf16=bool(bf16),
            resume=bool(resume),
            seed=int(seed),
            mock_models=bool(mock_models),
            include_followup_controls=True,
            followup_only=followup_only,
            base_shards_dir=base_steer_shards_dir,
        )
        stage2_summary = run_sheaf_steer_stage2(
            output_dir=steer_out_dir,
            shards_dir=steer_out_dir / "steer_shards",
            allow_artifacts_output=bool(allow_artifacts_output),
            no_render=bool(no_render),
        )

        tp_hi = (
            stage2_summary.get("statistical_audit", {})
            .get("true_push_summary", {})
            .get("mode_a", {})
            .get("HIGH_READOUT", {})
            .get("target_shard", {})
        )
        track_2b_result = {
            "steer_mode": steer_mode,
            "followup_only": followup_only,
            "output_dir": str(steer_out_dir),
            "summary_path": str(steer_out_dir / "summary.json"),
            "config_signature": stage1_manifest.get("config_signature"),
            "verdict": stage2_summary.get("gates", {}).get("verdict"),
            "high_readout_mode_a_true_push": {
                cond: tp_hi[cond]
                for cond in (
                    "cross_arch_transfer",
                    "pure_zero_out",
                    "haar_random_gauge_null",
                    "shuffled_gauge_null",
                    "rewired_action_null",
                )
                if isinstance(tp_hi, Mapping) and cond in tp_hi
            },
        }

    summary = {
        "schema_version": PHASE2_FOLLOWUP_SCHEMA_VERSION,
        "mode": str(mode),
        "mock_models": bool(mock_models),
        "seed": int(seed),
        "runtime_sec": float(time.perf_counter() - t0),
        "track_2a": track_2a_result,
        "track_2b": track_2b_result,
    }
    json.dumps(summary, sort_keys=True, allow_nan=False)
    save_json_atomic(out_dir / "phase2_followup_summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 Colab Follow-Up Runner (Track 2A Layer-0 Controls + Track 2B Steering Controls)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp17_phase2_followup",
        help="Output directory for Phase 2 follow-up artifacts.",
    )
    parser.add_argument(
        "--base-exp17-activations-dir",
        type=str,
        default=None,
        help="Read-only frozen exp17 activations directory containing d25..d100.",
    )
    parser.add_argument(
        "--base-steer-shards-dir",
        type=str,
        default=None,
        help="Optional read-only frozen exp17d steer_shards directory for --followup-only merge.",
    )
    parser.add_argument("--allow-artifacts-output", action="store_true")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("full", "pilot", "quick"),
        default="full",
    )
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
    )
    parser.add_argument("--seed", type=int, default=17000)
    parser.add_argument("--mock-models", action="store_true")
    parser.add_argument("--n-permutations", type=int, default=2000)
    parser.add_argument("--n-action-nulls", type=int, default=25)
    parser.add_argument("--ood-n-null-rewires", type=int, default=25)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--skip-track-2a", action="store_true")
    parser.add_argument("--skip-track-2b", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = parse_models_arg(args.models)
    run_phase2_followup(
        output_dir=args.output_dir,
        base_exp17_activations_dir=args.base_exp17_activations_dir,
        base_steer_shards_dir=args.base_steer_shards_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        mode=str(args.mode),
        models=models,
        batch_size=int(args.batch_size),
        device=str(args.device),
        bf16=bool(args.bf16),
        resume=bool(args.resume),
        seed=int(args.seed),
        mock_models=bool(args.mock_models),
        n_permutations=int(args.n_permutations),
        n_action_nulls=int(args.n_action_nulls),
        ood_n_null_rewires=int(args.ood_n_null_rewires),
        no_render=bool(args.no_render),
        run_track_2a=not bool(args.skip_track_2a),
        run_track_2b=not bool(args.skip_track_2b),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

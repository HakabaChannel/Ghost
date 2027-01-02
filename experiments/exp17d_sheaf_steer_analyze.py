"""Stage 2 pure-NumPy local CPU analyzer CLI for ``exp17d_sheaf_steer``.

Loads frozen read-only Stage 1 steering shards (``.safetensors`` + ``.json``)
written by ``exp17d_sheaf_steer_run.py``, verifies ``config_signature`` and
schema integrity, aggregates Mode A (1-step & 2-step), Mode B, readout
stratification, and pre-registered gates ``E17D-G1..G5`` via
``ghost.probe.aggregate_steer_shards``, writes atomic strict JSON
``summary.json``, and renders all 4 P-6 PNG figures + standalone ``report.html``.

Also supports ``--render-only`` mode to re-render PNGs and ``report.html`` from
an existing ``summary.json`` strictly read-only (never modifying ``summary.json``).

Hard invariants (INV-1 / Local CPU Isolation):
- ZERO imports of ``torch``, ``transformers``, ``scipy``, ``sklearn``, or ``pickle``.
- ZERO bare ``assert`` statements (raises explicit ``ValueError`` / ``FileNotFoundError``).
- ZERO hardcoded model IDs, scenario IDs, or threshold overrides.
- Refuses to write under any ``artifacts`` path segment unless
  ``--allow-artifacts-output`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.probe import (
    SHEAF_STEER_MANIFEST_SCHEMA_VERSION,
    SHEAF_STEER_SHARD_SCHEMA_VERSION,
    ScenarioSpec,
    SheafSteerConfig,
    aggregate_steer_shards,
    build_exp17_scenarios,
    load_activation_bundle,
    load_json_strict,
    save_json_atomic,
)
from ghost.viz import render_all_exp17d_sheaf_steer_artifacts


# ---------------------------------------------------------------------------
# Output Guard & Read-Only Manifest / Shard Loading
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


def _resolve_steer_manifest_path(shards_dir: str | Path) -> tuple[Path, Path]:
    base = Path(shards_dir)
    if (base / "manifest.json").is_file():
        return base, base / "manifest.json"
    if (base / "steer_shards" / "manifest.json").is_file():
        return base / "steer_shards", base / "steer_shards" / "manifest.json"
    raise FileNotFoundError(
        f"Could not find Stage 1 steering manifest.json under {base} or {base / 'steer_shards'}."
    )


def _reconstruct_scenarios_from_manifest(
    manifest: Mapping[str, Any],
) -> tuple[ScenarioSpec, ...]:
    """Reconstruct exact deterministic ``ScenarioSpec`` objects matching ``manifest.json``."""
    seed_raw = manifest.get("seed", 17000)
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise ValueError(f"manifest.json 'seed' must be an int (got {seed_raw!r}).")

    sc_entries = manifest.get("scenarios")
    if not isinstance(sc_entries, list) or len(sc_entries) == 0:
        raise ValueError("manifest.json is missing a non-empty 'scenarios' list.")

    first_n_anchors = sc_entries[0].get("n_anchors") if isinstance(sc_entries[0], Mapping) else None
    if isinstance(first_n_anchors, bool) or not isinstance(first_n_anchors, int) or first_n_anchors < 1:
        raise ValueError(
            f"manifest.json scenarios[0]['n_anchors'] must be a positive int (got {first_n_anchors!r})."
        )

    manifest_ids: list[str] = []
    for idx, entry in enumerate(sc_entries):
        if not isinstance(entry, Mapping) or "scenario_id" not in entry:
            raise ValueError(f"manifest.json scenarios[{idx}] missing 'scenario_id'.")
        if int(entry.get("n_anchors", -1)) != first_n_anchors:
            raise ValueError(
                f"manifest.json scenarios[{idx}] has inconsistent n_anchors "
                f"({entry.get('n_anchors')!r} != {first_n_anchors})."
            )
        manifest_ids.append(str(entry["scenario_id"]))

    base_suite = build_exp17_scenarios(
        n_anchors=first_n_anchors,
        quick=False,
        seed=seed_raw,
    )
    by_id = {sc.scenario_id: sc for sc in base_suite}
    missing = [sid for sid in manifest_ids if sid not in by_id]
    if missing:
        raise ValueError(
            f"manifest.json references scenario IDs not found in suite (n_anchors={first_n_anchors}, seed={seed_raw}): {missing}."
        )
    return tuple(by_id[sid] for sid in manifest_ids)


def _reconstruct_config_from_manifest(
    manifest: Mapping[str, Any],
    *,
    high_base_readout_threshold: float | None = None,
) -> SheafSteerConfig:
    raw_cfg = manifest.get("config")
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("manifest.json is missing a 'config' mapping.")

    kwargs: dict[str, Any] = dict(raw_cfg)
    if "alpha_grid" in kwargs and isinstance(kwargs["alpha_grid"], Sequence) and not isinstance(
        kwargs["alpha_grid"], (str, bytes)
    ):
        kwargs["alpha_grid"] = tuple(float(v) for v in kwargs["alpha_grid"])

    if high_base_readout_threshold is not None:
        kwargs["high_base_readout_threshold"] = float(high_base_readout_threshold)

    return SheafSteerConfig(**kwargs)


def load_stage1_steer_shards(
    shards_dir: str | Path,
) -> tuple[
    dict[str, Any],
    tuple[ScenarioSpec, ...],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, str],
]:
    """Strictly load read-only Stage 1 steering shards and validate manifest integrity."""
    root_dir, manifest_path = _resolve_steer_manifest_path(shards_dir)
    manifest = load_json_strict(manifest_path)

    schema_ver = manifest.get("schema_version")
    if schema_ver != SHEAF_STEER_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported Stage 1 manifest schema_version {schema_ver!r}; "
            f"expected {SHEAF_STEER_MANIFEST_SCHEMA_VERSION!r}."
        )

    expected_sig = manifest.get("config_signature")
    if not isinstance(expected_sig, str) or not expected_sig:
        raise ValueError("Stage 1 manifest.json is missing a valid 'config_signature'.")

    models_list = manifest.get("models")
    if not isinstance(models_list, list) or len(models_list) < 2:
        raise ValueError("Stage 1 manifest.json must list at least 2 models.")

    body_ids: list[str] = []
    body_families: dict[str, str] = {}
    for entry in models_list:
        if not isinstance(entry, Mapping) or "body_id" not in entry or "family" not in entry:
            raise ValueError(
                "Each entry in manifest['models'] must contain 'body_id' and 'family'."
            )
        bid = str(entry["body_id"])
        fam = str(entry["family"])
        body_ids.append(bid)
        body_families[bid] = fam

    scenarios = _reconstruct_scenarios_from_manifest(manifest)

    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping):
        raise ValueError("Stage 1 manifest.json is missing a 'files' mapping.")

    shards_by_body_sc: dict[str, dict[str, dict[str, Any]]] = {}
    for bid in body_ids:
        body_files = files_map.get(bid)
        if not isinstance(body_files, Mapping):
            raise ValueError(f"Body {bid!r} missing from manifest['files'].")
        shards_by_body_sc[bid] = {}
        for sc in scenarios:
            rel_entry = body_files.get(sc.scenario_id)
            if not isinstance(rel_entry, Mapping):
                raise ValueError(
                    f"Scenario {sc.scenario_id!r} for body {bid!r} missing from manifest['files']."
                )
            st_path = root_dir / str(rel_entry["safetensors"])
            meta_path = root_dir / str(rel_entry["metadata"])
            tensors, meta = load_activation_bundle(
                st_path,
                metadata_path=meta_path,
                expected_config_signature=expected_sig,
            )
            if meta.get("schema_version") != SHEAF_STEER_SHARD_SCHEMA_VERSION:
                raise ValueError(
                    f"Shard {meta_path} has schema_version {meta.get('schema_version')!r}; "
                    f"expected {SHEAF_STEER_SHARD_SCHEMA_VERSION!r}."
                )
            if meta.get("body_id") != bid or meta.get("scenario_id") != sc.scenario_id:
                raise ValueError(
                    f"Shard identity mismatch in {meta_path}: expected ({bid!r}, {sc.scenario_id!r}), "
                    f"got ({meta.get('body_id')!r}, {meta.get('scenario_id')!r})."
                )
            shards_by_body_sc[bid][sc.scenario_id] = {
                "tensors": tensors,
                "metadata": meta,
            }

    return manifest, scenarios, shards_by_body_sc, body_families


# ---------------------------------------------------------------------------
# Stage 2 Orchestrator & Console Summary
# ---------------------------------------------------------------------------


def _fmt_opt(val: Any, digits: int = 3, *, signed: bool = False) -> str:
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


def _nested_get(mapping: Any, *keys: str) -> Any:
    cur: Any = mapping
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _print_one_line_summary(summary: Mapping[str, Any]) -> None:
    gates_root = summary.get("gates", {})
    verdict = str(gates_root.get("verdict", "N/A"))
    gates_map = gates_root.get("gates", {})
    n_pass = sum(1 for g in gates_map.values() if isinstance(g, Mapping) and g.get("passed") is True)
    n_tot = len(gates_map)
    n_sci = int(gates_root.get("n_scientific_gates_passed", 0))

    mode_a = summary.get("mode_a", {})
    mode_a_cf = _nested_get(summary, "mode_a_by_group", "cross_family") or mode_a
    mode_b = summary.get("mode_b", {})

    self_mf = _fmt_opt(_nested_get(mode_a, "self_sheaf", "margin_flip"), 3, signed=True)
    xa_mf = _fmt_opt(_nested_get(mode_a_cf, "cross_arch_transfer", "margin_flip"), 3, signed=True)
    xa_acc = _fmt_opt(_nested_get(mode_a_cf, "cross_arch_transfer", "flip_target_cand_acc"), 3)
    b_base = _fmt_opt(_nested_get(mode_b, "no_intervention", "target_cand_acc"), 3)
    b_xa = _fmt_opt(_nested_get(mode_b, "cross_arch_transfer_repair", "target_cand_acc"), 3)
    b_lpg = _fmt_opt(_nested_get(mode_b, "cross_arch_transfer_repair", "target_logprob_gain"), 3, signed=True)
    hi_xa_tp = _fmt_opt(
        _nested_get(
            summary,
            "statistical_audit",
            "true_push_summary",
            "mode_a",
            "HIGH_READOUT",
            "target_shard",
            "cross_arch_transfer",
            "true_push",
        ),
        4,
        signed=True,
    )
    rt = _fmt_opt(summary.get("runtime_sec"), 2)

    print(
        f"[exp17d_analyze] verdict={verdict} gates={n_pass}/{n_tot} (sci={n_sci}/4) | "
        f"ModeA self_mf={self_mf} xarch_mf={xa_mf} xarch_flip_acc={xa_acc} hi_xarch_tp={hi_xa_tp} | "
        f"ModeB base={b_base} xarch={b_xa} lpg={b_lpg} | runtime={rt}s",
        flush=True,
    )


def run_sheaf_steer_stage2(
    *,
    output_dir: str | Path,
    shards_dir: str | Path | None = None,
    allow_artifacts_output: bool = False,
    render_only: bool = False,
    no_render: bool = False,
    high_base_readout_threshold: float | None = None,
) -> dict[str, Any]:
    """Execute Stage 2 pure-NumPy aggregation + P-6 rendering (or strict ``--render-only``)."""
    out_dir = validate_output_dir(
        output_dir,
        allow_artifacts_output=bool(allow_artifacts_output),
    )

    if render_only:
        summary_path = out_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"--render-only requires an existing summary.json at {summary_path}."
            )
        summary = load_json_strict(summary_path)
        if not no_render:
            render_all_exp17d_sheaf_steer_artifacts(summary, out_dir)
        _print_one_line_summary(summary)
        return summary

    if shards_dir is None:
        raise ValueError("--shards-dir is required unless --render-only is set.")

    t0 = time.perf_counter()
    manifest, scenarios, shards_by_body_sc, body_families = load_stage1_steer_shards(shards_dir)
    cfg = _reconstruct_config_from_manifest(
        manifest,
        high_base_readout_threshold=high_base_readout_threshold,
    )

    summary = aggregate_steer_shards(
        scenarios,
        shards_by_body_sc,
        body_families=body_families,
        config=cfg,
    )
    summary["runtime_sec"] = float(time.perf_counter() - t0)
    summary["mode"] = str(manifest.get("mode", "unknown"))
    summary["mock_models"] = bool(manifest.get("mock_models", False))
    summary["stage1_manifest_summary"] = {
        "config_signature": str(manifest.get("config_signature", "")),
        "exp17_config_signature": str(manifest.get("exp17_config_signature", "")),
        "seed": int(manifest.get("seed", 0)),
        "bf16_requested": bool(manifest.get("bf16_requested", False)),
        "force_full_hook": bool(manifest.get("force_full_hook", False)),
        "models": list(manifest.get("models", [])),
        "aggregate_stats": dict(manifest.get("aggregate_stats", {})),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "summary.json", summary)

    if not no_render:
        render_all_exp17d_sheaf_steer_artifacts(summary, out_dir)

    _print_one_line_summary(summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 pure-NumPy analyzer & P-6 viewer CLI for exp17d_sheaf_steer."
    )
    parser.add_argument(
        "--shards-dir",
        type=Path,
        default=None,
        help="Path to Stage 1 steer_shards/ directory (or parent containing steer_shards/manifest.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for summary.json, 4 PNG figures, and report.html.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing outputs under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Read existing <output-dir>/summary.json strictly read-only and render PNGs + report.html.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip rendering PNG figures and report.html (write summary.json only).",
    )
    parser.add_argument(
        "--high-base-readout-threshold",
        type=float,
        default=None,
        help="Optional override in [0, 1] for Stage 2 read-only base-readout stratification.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 2 ``exp17d_sheaf_steer_analyze``."""
    args = build_arg_parser().parse_args(argv)
    run_sheaf_steer_stage2(
        output_dir=args.output_dir,
        shards_dir=args.shards_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        render_only=bool(args.render_only),
        no_render=bool(args.no_render),
        high_base_readout_threshold=args.high_base_readout_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

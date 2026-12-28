"""Unit and E2E verification tests for Phase G-0 (experiments/exp14_g0_direct_ghost_exec.py)."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXP_PATH = _REPO_ROOT / "experiments" / "exp14_g0_direct_ghost_exec.py"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import exp14_g0_direct_ghost_exec as exp14  # noqa: E402


def _make_synthetic_worlds(
    *,
    m1_wins: int = 3,
    m2_wins: int = 3,
    oracle_gt_random: bool = True,
    cont_delta_vs_raw: float = 0.12,
    maze_delta_vs_raw: float = 0.10,
    cont_m2_direct: float = 0.80,
    mod_acc: float = 0.98,
    mod_delta_scalar: float = 0.95,
    dyck_exact: float = 0.85,
    dyck_delta_scalar: float = 0.84,
    latency_ratio: float = 1.4,
) -> dict[str, dict[str, Any]]:
    worlds: dict[str, dict[str, Any]] = {}
    for u in exp14.UNIVERSE_ORDER:
        if u in exp14.CONTINUOUS_GRAPH_UNIVERSES:
            delta_raw = maze_delta_vs_raw if u == "maze" else cont_delta_vs_raw
            worlds[u] = {
                "mode1": {
                    "n_causal_wins": m1_wins,
                    "delta_vs_raw_input_kernel": delta_raw,
                },
                "mode2": {
                    "n_causal_wins": m2_wins,
                    "oracle_gt_random": oracle_gt_random,
                    "conditions": {
                        "matched_frozen_substrate": {"direct_metric": cont_m2_direct}
                    },
                    "latency_telemetry": {
                        "latency_ratio_vs_transformer": latency_ratio,
                    },
                },
            }
        else:
            acc = mod_acc if u == "modular" else dyck_exact
            delta_sc = mod_delta_scalar if u == "modular" else dyck_delta_scalar
            worlds[u] = {
                "mode1": {
                    "n_causal_wins": m1_wins,
                    "delta_vs_scalar_diffusion": delta_sc,
                    "conditions": {
                        "matched_action_householder": {"direct_metric": acc}
                    },
                },
                "mode2": {
                    "n_causal_wins": m2_wins,
                    "oracle_gt_random": oracle_gt_random,
                    "conditions": {
                        "matched_frozen_substrate": {"direct_metric": acc}
                    },
                    "latency_telemetry": {
                        "latency_ratio_vs_transformer": latency_ratio,
                    },
                },
            }
    return worlds


def _assert_all_finite_json(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{i}]")


def test_ast_zero_bare_assert_and_no_unsafe_io() -> None:
    """Enforce zero bare assert statements and no pickle / torch.load in exp14."""
    source = _EXP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_EXP_PATH))

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in exp14 at lines: {bare_asserts}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "pickle", "pickle import is forbidden."
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "pickle", "pickle import is forbidden."
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                pytest.fail("Unsafe torch.load call is forbidden in exp14.")


def test_cli_parser_and_config_resolution() -> None:
    """Verify CLI parser flags and quick vs full config construction."""
    parser = exp14.build_arg_parser()

    args_default = parser.parse_args([])
    assert args_default.quick is False
    assert args_default.device == "auto"
    assert args_default.bf16 is False
    assert args_default.output_dir == "artifacts/exp14_g0_direct_ghost_exec"
    assert args_default.seed == 42

    cfg_full = exp14.build_config_from_args(args_default)
    assert cfg_full.quick is False
    assert cfg_full.dyck_stalk_dim >= 128

    args_quick = parser.parse_args(
        ["--quick", "--device", "cpu", "--bf16", "--seed", "7", "--output-dir", "/tmp/x"]
    )
    cfg_quick = exp14.build_config_from_args(args_quick)
    assert cfg_quick.quick is True
    assert cfg_quick.device == "cpu"
    assert cfg_quick.use_bf16 is True
    assert cfg_quick.seed == 7
    assert cfg_quick.output_dir == "/tmp/x"
    assert cfg_quick.cont_train_size < cfg_full.cont_train_size
    assert cfg_quick.mode2_epochs_cont < cfg_full.mode2_epochs_cont


def test_schema_constants() -> None:
    assert exp14.SCHEMA_VERSION == "exp14_g0_direct_ghost_exec.v1"
    assert exp14.UNIVERSE_ORDER == ("pendulum", "lorenz", "maze", "modular", "dyck")


def test_evaluate_gates_pass_partial_and_pivot() -> None:
    """Verify pre-registered mechanical gate logic without threshold relaxation."""
    sf_ok = {"exact_zero_roundtrip": True}
    sf_bad = {"exact_zero_roundtrip": False}

    # 1. All 4 gates pass -> PASS
    res_pass = exp14.evaluate_gates(_make_synthetic_worlds(), sf_ok)
    assert res_pass["overall_verdict"] == "PASS"
    assert res_pass["n_gates_passed"] == 4
    for gid in ("G0-1", "G0-2", "G0-3", "G0-4"):
        assert res_pass["gates"][gid]["passed"] is True

    # 2. Mode 2 causal incomplete + latency > 2.0 -> G0-1 PARTIAL, G0-4 FAIL -> PARTIAL
    res_partial = exp14.evaluate_gates(
        _make_synthetic_worlds(m2_wins=1, latency_ratio=2.5), sf_ok
    )
    assert res_partial["gates"]["G0-1"]["passed"] is False
    assert res_partial["gates"]["G0-1"]["status"] == "PARTIAL"
    assert res_partial["gates"]["G0-2"]["passed"] is True
    assert res_partial["gates"]["G0-3"]["passed"] is True
    assert res_partial["gates"]["G0-4"]["passed"] is False
    assert res_partial["overall_verdict"] == "PARTIAL"

    # 3. Threshold boundaries: G0-2 delta < 0.05 or direct < 0.70 fails
    res_g2_low_delta = exp14.evaluate_gates(
        _make_synthetic_worlds(cont_delta_vs_raw=0.04, maze_delta_vs_raw=0.04), sf_ok
    )
    assert res_g2_low_delta["gates"]["G0-2"]["passed"] is False

    res_g2_low_m2 = exp14.evaluate_gates(
        _make_synthetic_worlds(cont_m2_direct=0.69), sf_ok
    )
    assert res_g2_low_m2["gates"]["G0-2"]["passed"] is False

    # 4. Threshold boundaries: G0-3 discrete < 0.60 or delta < 0.40 fails
    res_g3_low = exp14.evaluate_gates(
        _make_synthetic_worlds(dyck_exact=0.59, dyck_delta_scalar=0.58), sf_ok
    )
    assert res_g3_low["gates"]["G0-3"]["passed"] is False

    # 5. G0-1 oracle > random sanity failure
    res_oracle_fail = exp14.evaluate_gates(
        _make_synthetic_worlds(oracle_gt_random=False), sf_ok
    )
    assert res_oracle_fail["gates"]["G0-1"]["passed"] is False
    assert res_oracle_fail["gates"]["G0-1"]["status"] == "FAIL"

    # 6. G0-4 safetensors failure
    res_sf_fail = exp14.evaluate_gates(_make_synthetic_worlds(), sf_bad)
    assert res_sf_fail["gates"]["G0-4"]["passed"] is False

    # 7. PIVOT when <= 1 gate passes
    res_pivot = exp14.evaluate_gates(
        _make_synthetic_worlds(
            m1_wins=1,
            m2_wins=1,
            cont_delta_vs_raw=-0.1,
            dyck_exact=0.1,
            dyck_delta_scalar=0.05,
            latency_ratio=4.0,
        ),
        sf_ok,
    )
    assert res_pivot["n_gates_passed"] == 0
    assert res_pivot["overall_verdict"] == "PIVOT"


@pytest.mark.slow
def test_exp14_quick_e2e(tmp_path: Path) -> None:
    """Run exp14 --quick end-to-end and verify strict schema, finiteness, and gate keys."""
    out_dir = tmp_path / "exp14_quick_out"
    rc = exp14.main(
        ["--quick", "--device", "cpu", "--seed", "42", "--output-dir", str(out_dir)]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()

    def _reject_nan(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    data = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    _assert_all_finite_json(data)

    assert data["schema_version"] == exp14.SCHEMA_VERSION
    assert data["safetensors_audit"]["exact_zero_roundtrip"] is True
    assert set(data["worlds"].keys()) == set(exp14.UNIVERSE_ORDER)

    # Verify all 4 gates are evaluated with valid statuses
    ge = data["gate_evaluation"]
    assert set(ge["gates"].keys()) == {"G0-1", "G0-2", "G0-3", "G0-4"}
    assert ge["overall_verdict"] in ("PASS", "PARTIAL", "PIVOT")

    # Verify discrete commutator physics: Dyck-2 non-commutative (> 0.1), Modular abelian (< 1e-6)
    assert data["worlds"]["dyck"]["commutator_norm"] > 0.1
    assert data["worlds"]["modular"]["commutator_norm"] < 1e-6

    # Verify P-2 zero anchor overlap & P-4 health fields present on every world
    for u in exp14.UNIVERSE_ORDER:
        w = data["worlds"][u]
        assert w["anchor_overlap_ratio"] == 0.0
        assert w["connectivity"]["n_nodes"] > 0
        assert w["connectivity"]["n_edges"] > 0
        for mode_key in ("mode1", "mode2"):
            for cond_data in w[mode_key]["conditions"].values():
                assert "direct_metric" in cond_data
                assert "probe_metric" in cond_data
                assert "health" in cond_data
                assert "effective_rank" in cond_data["health"]
                assert "is_collapsed" in cond_data["health"]

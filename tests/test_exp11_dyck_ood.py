"""Contract, AST, Notebook Schema, World-Spec, and Quick/Resume tests for R2W5-B (exp11_dyck_ood)."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP11_SCRIPT = REPO_ROOT / "experiments" / "exp11_dyck_ood.py"
EXP11_NOTEBOOK = REPO_ROOT / "notebooks" / "exp11_dyck_ood_colab.ipynb"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _load_exp11_module() -> Any:
    spec = importlib.util.spec_from_file_location("_test_exp11_dyck_ood_mod", str(EXP11_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _max_abs_diff_nested(a: Any, b: Any) -> float:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        assert a == b
        return 0.0
    if isinstance(a, str) and isinstance(b, str):
        assert a == b
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b)
        return max((_max_abs_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        assert set(a.keys()) == set(b.keys())
        return max((_max_abs_diff_nested(a[k], b[k]) for k in a.keys()), default=0.0)
    raise AssertionError(f"Type mismatch: {type(a)} vs {type(b)}")


def test_exp11_ast_no_bare_assert_no_pickle() -> None:
    src = EXP11_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(EXP11_SCRIPT))

    bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(bare_asserts) == 0, f"Found {len(bare_asserts)} bare assert statements in {EXP11_SCRIPT}"

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "pickle" not in imported_roots, f"Forbidden pickle import in {EXP11_SCRIPT}"

    # Also enforce zero torch.save / torch.load calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                raise AssertionError(f"Forbidden torch.{node.attr} call in {EXP11_SCRIPT}")


def test_exp11_colab_notebook_valid_schema() -> None:
    raw_text = EXP11_NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(raw_text, parse_constant=_reject_json_constant)

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int)
    assert isinstance(nb.get("metadata"), dict)
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 5

    for idx, cell in enumerate(cells):
        assert cell.get("cell_type") in ("markdown", "code"), f"Invalid cell_type at {idx}"
        assert isinstance(cell.get("metadata"), dict)
        assert isinstance(cell.get("source"), list)
        if cell["cell_type"] == "code":
            assert "outputs" in cell and isinstance(cell["outputs"], list)
            assert "execution_count" in cell

    combined_code = "\n".join("".join(c["source"]) for c in code_cells)
    for flag in (
        "--device",
        "--bf16",
        "--resume",
        "--atlas-4w-json",
        "--u25-summary-json",
    ):
        assert flag in combined_code, f"Missing required CLI flag {flag!r} in Colab notebook"

    assert "pickle" not in combined_code.lower(), "Forbidden pickle reference in Colab notebook"

    secret_patterns = [
        r"AIza[0-9A-Za-z\-_]{20,}",
        r"ghp_[0-9A-Za-z]{20,}",
        r"sk-[0-9A-Za-z]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"BEGIN\s+(RSA\s+)?PRIVATE\s+KEY",
    ]
    for pat in secret_patterns:
        assert re.search(pat, raw_text) is None, f"Potential hardcoded credential matched pattern {pat!r}"


def test_exp11_world_specs_valid_and_disjoint_keys() -> None:
    mod = _load_exp11_module()
    full_specs = mod.build_world_specs(quick=False)
    assert len(full_specs) == 20

    keys = [sp.key for sp in full_specs]
    assert len(set(keys)) == 20, "Duplicate world keys detected"

    # Verify role counts
    by_role: dict[str, list[Any]] = {}
    for sp in full_specs:
        by_role.setdefault(sp.role, []).append(sp)
        assert sp.params.seq_len == 20
        assert sp.params.n_total_states >= 200
        assert sp.params.max_depth <= 8

    assert len(by_role["corpus"]) == 12
    assert len(by_role["ladder_shallow"]) == 2
    assert len(by_role["holdout_deep"]) == 3
    assert len(by_role["holdout_shallow"]) == 1
    assert len(by_role["dfa_contrast"]) == 2

    # 5-step Depth Ladder D = 4, 5, 6, 7, 8 at world_seed=42, sharing D=6,7,8 from corpus
    ladder = [sp for sp in full_specs if sp.is_depth_ladder]
    assert len(ladder) == 5
    assert sorted(sp.params.max_depth for sp in ladder) == [4, 5, 6, 7, 8]
    assert all(sp.params.world_seed == 42 for sp in ladder)
    shared_depths = sorted(sp.params.max_depth for sp in ladder if sp.role == "corpus")
    assert shared_depths == [6, 7, 8]

    # Strict disjointness of (mode, n_types, max_depth, world_seed) between corpus and holdouts
    corpus_tuples = {
        (sp.params.mode, sp.params.n_types, sp.params.max_depth, sp.params.world_seed)
        for sp in by_role["corpus"]
    }
    holdout_tuples = {
        (sp.params.mode, sp.params.n_types, sp.params.max_depth, sp.params.world_seed)
        for sp in (by_role["holdout_deep"] + by_role["holdout_shallow"])
    }
    assert len(corpus_tuples) == 12
    assert len(holdout_tuples) == 4
    assert corpus_tuples.isdisjoint(holdout_tuples)

    # Quick mode subset contract: 7 worlds (4 corpus + 1 shallow + 1 deep holdout + 1 DFA)
    quick_specs = mod.build_world_specs(quick=True)
    assert len(quick_specs) == 7
    assert set(sp.key for sp in quick_specs).issubset(set(keys))
    assert sum(1 for sp in quick_specs if sp.role == "corpus") == 4
    assert sum(1 for sp in quick_specs if sp.role == "ladder_shallow") == 1
    assert sum(1 for sp in quick_specs if sp.role == "holdout_deep") == 1
    assert sum(1 for sp in quick_specs if sp.role == "dfa_contrast") == 1


@pytest.mark.slow
def test_exp11_quick_and_resume_exact_reproducibility(tmp_path: Path) -> None:
    from ghost.genesis import TwoAxisOODDetector

    out1 = tmp_path / "out_fresh"
    out2 = tmp_path / "out_resume"
    ckpt_dir = tmp_path / "checkpoints"

    base_cmd = [
        sys.executable,
        str(EXP11_SCRIPT),
        "--quick",
        "--device",
        "cpu",
        "--checkpoint-dir",
        str(ckpt_dir),
    ]

    # 1. Fresh --quick run
    subprocess.run(
        base_cmd + ["--output-dir", str(out1)],
        cwd=str(REPO_ROOT),
        check=True,
    )

    s1_path = out1 / "summary.json"
    d1_path = out1 / "ood_detector_5world.json"
    assert s1_path.exists()
    assert d1_path.exists()

    s1 = json.loads(s1_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert s1["schema_version"] == "exp11_dyck_ood_v1"
    assert s1["quick_mode"] is True
    assert s1["resume_audit"]["n_trained"] == 7
    assert s1["resume_audit"]["n_resumed"] == 0

    s3_1 = s1["section3_4w_to_5w_closure"]
    assert s3_1["atlas_4w_reconstruction_audit"]["max_abs_diff"] <= 1e-10
    assert s3_1["atlas_5w_expansion_audit"]["max_existing_4_cluster_threshold_drift"] == 0.0
    assert s3_1["atlas_5w_expansion_audit"]["roundtrip_max_abs_diff"] == 0.0
    assert s3_1["known_3w_holdout_zero_drift"]["max_atlas_ood_ratio_drift"] == 0.0
    assert s3_1["known_3w_holdout_zero_drift"]["known_in_atlas_4w"] == 6
    assert s3_1["known_3w_holdout_zero_drift"]["known_in_atlas_5w"] == 6
    assert s3_1["broken_noise_5w"]["unstructured_rejection_rate"] == 1.0
    assert s3_1["broken_noise_5w"]["quadrant_rejection_rate"] == 1.0

    # Verify 5W detector JSON loads cleanly and contains dyck cluster
    det_5w = TwoAxisOODDetector.from_json(d1_path.read_text(encoding="utf-8"))
    assert "dyck" in det_5w.per_cluster_thresholds
    assert set(det_5w.per_cluster_thresholds.keys()) == {
        "pendulum",
        "lorenz",
        "modular",
        "maze",
        "dyck",
    }

    # Verify per-world overlap == 0.0 and atomic safetensors checkpoints exist
    for w_key, w_rec in s1["section1_worlds_and_bodies"].items():
        assert w_rec["string_overlap_rate"] == 0.0
        w_ckpt = ckpt_dir / w_key
        assert (w_ckpt / "world_result.json").exists()
        assert (w_ckpt / "transformer.safetensors").exists()
        assert (w_ckpt / "gru.safetensors").exists()
        assert (w_ckpt / "pair_cnn.safetensors").exists()

    # 2. Exact --resume run against the same checkpoint dir
    subprocess.run(
        base_cmd + ["--resume", "--output-dir", str(out2)],
        cwd=str(REPO_ROOT),
        check=True,
    )

    s2_path = out2 / "summary.json"
    d2_path = out2 / "ood_detector_5world.json"
    assert s2_path.exists()
    assert d2_path.exists()

    s2 = json.loads(s2_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert s2["resume_audit"]["n_resumed"] == 7
    assert s2["resume_audit"]["n_trained"] == 0

    # Verify 5W detector JSON is bit-for-bit identical between fresh and resumed runs
    d1_obj = json.loads(d1_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    d2_obj = json.loads(d2_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert _max_abs_diff_nested(d1_obj, d2_obj) == 0.0

    # Verify deterministic metrics across bodies, consensus ghosts, ladder, and 4W/5W OOD have max_abs_diff == 0.0
    max_metric_diff = 0.0

    for w_key in s1["section1_worlds_and_bodies"]:
        w1 = s1["section1_worlds_and_bodies"][w_key]
        w2 = s2["section1_worlds_and_bodies"][w_key]
        for b_name in ("transformer", "gru", "pair_cnn"):
            max_metric_diff = max(
                max_metric_diff,
                _max_abs_diff_nested(
                    w1["bodies"][b_name]["eval_metrics"],
                    w2["bodies"][b_name]["eval_metrics"],
                ),
            )
        max_metric_diff = max(
            max_metric_diff,
            _max_abs_diff_nested(w1["consensus_ghost"], w2["consensus_ghost"]),
        )

    def _strip_timing(ood_dict: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in ood_dict.items()
            if k not in ("axis1_latency_ms", "axis2_latency_ms", "total_latency_ms", "speedup_ratio")
        }

    s3_2 = s2["section3_4w_to_5w_closure"]
    for w_key in s3_1["dyck_corpus_4w_detection"]["worlds"]:
        for sk in ("score_4w", "score_5w"):
            max_metric_diff = max(
                max_metric_diff,
                _max_abs_diff_nested(
                    _strip_timing(s3_1["dyck_corpus_4w_detection"]["worlds"][w_key][sk]),
                    _strip_timing(s3_2["dyck_corpus_4w_detection"]["worlds"][w_key][sk]),
                ),
            )
    for hk in s3_1["unseen_deep_dyck_holdouts"]:
        for sk in ("score_4w", "score_5w"):
            max_metric_diff = max(
                max_metric_diff,
                _max_abs_diff_nested(
                    _strip_timing(s3_1["unseen_deep_dyck_holdouts"][hk][sk]),
                    _strip_timing(s3_2["unseen_deep_dyck_holdouts"][hk][sk]),
                ),
            )
    for dk in s3_1["dfa_contrasts"]:
        for sk in ("gt_4w", "gt_5w", "consensus_4w", "consensus_5w"):
            max_metric_diff = max(
                max_metric_diff,
                _max_abs_diff_nested(
                    _strip_timing(s3_1["dfa_contrasts"][dk][sk]),
                    _strip_timing(s3_2["dfa_contrasts"][dk][sk]),
                ),
            )
    for it1, it2 in zip(
        s3_1["known_3w_holdout_zero_drift"]["items"],
        s3_2["known_3w_holdout_zero_drift"]["items"],
    ):
        for sk in ("score_4w", "score_5w"):
            max_metric_diff = max(
                max_metric_diff,
                _max_abs_diff_nested(_strip_timing(it1[sk]), _strip_timing(it2[sk])),
            )

    assert max_metric_diff == 0.0, f"Resume reproducibility drift detected: {max_metric_diff}"

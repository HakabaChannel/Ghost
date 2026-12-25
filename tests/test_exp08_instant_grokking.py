"""Verification tests for M8C-2 Instant Grokking experiment, viewer, and weight preservation (R8C2-4)."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ghost.bodies.modular import ModOneHotMLPBody, ModTransformerBody
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.types import AnchorSet, LocalChart
from ghost.genesis import GenesisConfig, sculpt_body_from_ghost
from ghost.viz import (
    plot_frozen_probe_and_speedup_bars,
    plot_geometry_and_fourier_shift,
    plot_instant_grokking_curves,
    plot_teacher_ghost_and_controls,
    render_instant_grokking_html_report,
)
from ghost.worlds.modular import ModularArithWorld

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exp08_module() -> Any:
    exp_path = _REPO_ROOT / "experiments" / "exp08_instant_grokking.py"
    spec = importlib.util.spec_from_file_location("exp08_instant_grokking", exp_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Domain-agnostic AST isolation test for instant_grokking_viewer.py
# ---------------------------------------------------------------------------


def test_instant_grokking_viewer_is_domain_agnostic_ast() -> None:
    """R8C2-4 (1): instant_grokking_viewer.py MUST NEVER import ghost.worlds."""
    viewer_path = _REPO_ROOT / "src" / "ghost" / "viz" / "instant_grokking_viewer.py"
    tree = ast.parse(viewer_path.read_text(encoding="utf-8"), filename=str(viewer_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (
                    alias.name == "ghost.worlds" or alias.name.startswith("ghost.worlds.")
                ), f"Forbidden import in instant_grokking_viewer.py: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not (
                mod == "ghost.worlds" or mod.startswith("ghost.worlds.")
            ), f"Forbidden from-import in instant_grokking_viewer.py: {mod!r}"

    # Verify all 5 public viewer functions are cleanly re-exported from ghost.viz
    for fn in (
        plot_instant_grokking_curves,
        plot_frozen_probe_and_speedup_bars,
        plot_geometry_and_fourier_shift,
        plot_teacher_ghost_and_controls,
        render_instant_grokking_html_report,
    ):
        assert callable(fn)


def test_exp08_no_private_validate_view_ast() -> None:
    """Task A-3: exp08_instant_grokking.py must not reference private _validate_view."""
    exp_path = _REPO_ROOT / "experiments" / "exp08_instant_grokking.py"
    tree = ast.parse(exp_path.read_text(encoding="utf-8"), filename=str(exp_path))
    bad_attrs = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "_validate_view"
    ]
    assert bad_attrs == [], f"Found forbidden _validate_view attribute access at lines {bad_attrs}"
    bad_consts = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == "_validate_view"
    ]
    assert bad_consts == [], f"Found forbidden '_validate_view' string literal at lines {bad_consts}"


# ---------------------------------------------------------------------------
# 2. Direct proof that continuation preserves sculpted weights at step = 0
# ---------------------------------------------------------------------------


def test_continuation_preserves_sculpted_weights_at_step0() -> None:
    """R8C2-4 (2): Sculpted weights match step=0 continuation outputs bit-for-bit (no weight reset)."""
    exp08 = _load_exp08_module()
    world = ModularArithWorld(p=11, operation="add")
    train_anchors, val_anchors = world.sample_split_anchors(train_fraction=0.5, seed=77)
    gen_anchors = AnchorSet(world_id=world.world_id, anchor_ids=val_anchors.anchor_ids[:30])
    eval_anchors = AnchorSet(world_id=world.world_id, anchor_ids=val_anchors.anchor_ids[30:])

    train_views = world.render_views(train_anchors)
    train_targets = world.targets_for_anchors(train_anchors)
    gen_views = world.render_views(gen_anchors)
    eval_views = world.render_views(eval_anchors)
    eval_targets = world.targets_for_anchors(eval_anchors)

    gt_chart = world.ground_truth_chart(gen_anchors, k=5)
    chart_copy = LocalChart(
        source_id="gt_copy",
        layer_name=gt_chart.layer_name,
        anchor_ids=gt_chart.anchor_ids,
        k=gt_chart.k,
        neighbors=gt_chart.neighbors,
        weights=gt_chart.weights,
    )
    cons = extract_consensus_ghost(
        world_id=world.world_id,
        charts=[gt_chart, chart_copy],
        min_agreement=0.67,
        mutual=False,
        n_permutations=10,
        seed=88,
    )
    assert cons.ghost is not None
    cfg = GenesisConfig(epochs=8, lr=3e-3, seed=42)

    for body_cls, modality in ((ModOneHotMLPBody, "onehot"), (ModTransformerBody, "tokens")):
        body = body_cls(p=world.p, world_id=world.world_id, init_seed=101)
        sculpt_body_from_ghost(body, gen_views[modality], cons.ghost, "latent", cfg)
        sculpted_sd = copy.deepcopy(body.model.state_dict())

        # Direct evaluation right after sculpting via public API
        expected_tr_acc, expected_tr_loss = body.evaluate_accuracy(
            train_views[modality], train_targets
        )
        expected_ev_acc, expected_ev_loss = body.evaluate_accuracy(
            eval_views[modality], eval_targets
        )

        # Capture exact step=0 weights inside continuation by running on a fresh body instance
        fresh_body = body_cls(p=world.p, world_id=world.world_id, init_seed=999)
        fresh_body.model.load_state_dict(copy.deepcopy(sculpted_sd), strict=True)
        for name, param in fresh_body.model.named_parameters():
            assert torch.equal(param.detach(), sculpted_sd[name])

        hist = exp08.continue_modular_finetuning(
            fresh_body,
            sculpted_sd,
            train_views[modality],
            train_targets,
            eval_views[modality],
            eval_targets,
            seed=123,
            steps=5,
            lr=1e-3,
            weight_decay=1.0,
            checkpoint_steps=(0, 5),
        )
        assert hist[0]["step"] == 0
        assert hist[0]["train_acc"] == expected_tr_acc
        assert hist[0]["train_loss"] == expected_tr_loss
        assert hist[0]["val_acc"] == expected_ev_acc
        assert hist[0]["val_loss"] == expected_ev_loss


# ---------------------------------------------------------------------------
# 3. End-to-end --quick execution test in isolated tmp_path
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_exp08_quick_end_to_end(tmp_path: Path) -> None:
    """R8C2-4 (3): --quick end-to-end run verifies 3-way disjointness, 3-view teachers, and artifacts."""
    exp08 = _load_exp08_module()
    out_dir = tmp_path / "exp08_quick_out"
    prod_exp08_dir = _REPO_ROOT / "artifacts" / "exp08_instant_grokking"
    existed_before = prod_exp08_dir.exists()
    before_files = (
        sorted(p.name for p in prod_exp08_dir.iterdir()) if existed_before else []
    )

    summary = exp08.run_experiment(
        output_dir=out_dir,
        registry_dir=None,
        quick=True,
    )

    # 1. Verify strict 3-way disjoint split (train / genesis / holdout_val)
    splits = summary["splits"]
    assert splits["all_disjoint"] is True
    train_ids = set(splits["train_anchor_ids"])
    genesis_ids = set(splits["genesis_anchor_ids"])
    holdout_ids = set(splits["holdout_val_anchor_ids"])
    geo_ids = set(splits["holdout_geo_anchor_ids"])

    assert len(train_ids) == splits["n_train"] > 0
    assert len(genesis_ids) == splits["n_genesis"] > 0
    assert len(holdout_ids) == splits["n_holdout_val"] > 0
    assert train_ids.isdisjoint(genesis_ids)
    assert train_ids.isdisjoint(holdout_ids)
    assert genesis_ids.isdisjoint(holdout_ids)
    assert geo_ids.issubset(holdout_ids)

    # 2. Verify both Exp A and Exp B built 3-view Teacher Consensus Ghosts (n_sources == 3)
    for exp_key in ("exp_a_onehot", "exp_b_transformer"):
        exp_data = summary["experiments"][exp_key]
        tg = exp_data["teacher_ghost"]
        assert tg["n_sources"] == 3
        assert len(tg["source_ids"]) == 3
        assert len(exp_data["teachers"]) == 3
        # Verify all 6 conditions are populated
        for cond_key in (
            "vanilla_wd_pos",
            "vanilla_wd_zero",
            "ghost_sculpt_frozen_probe",
            "ghost_sculpt_finetune_wdpos",
            "ghost_sculpt_finetune_wd0",
            "rewired_deg_null_sculpt_finetune",
        ):
            assert cond_key in exp_data["conditions"]

    # 3. Verify 4 PNGs exist and each is > 10 KB
    expected_pngs = (
        "01_instant_grokking_curves.png",
        "02_frozen_probe_and_speedup_bars.png",
        "03_geometry_and_fourier_shift.png",
        "04_teacher_ghost_and_controls.png",
    )
    for fname in expected_pngs:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing PNG: {fpath}"
        assert fpath.stat().st_size > 10_000, f"PNG too small ({fpath.stat().st_size} bytes): {fpath}"

    # 4. Verify report.html embeds all 4 Base64 PNGs
    report_path = out_dir / "report.html"
    assert report_path.is_file()
    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4

    # 5. Verify summary.json round-trips cleanly without NaN/Inf
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["experiment_id"] == "exp08_instant_grokking"
    assert loaded["world_id"] == "modular_add_p23_v1"

    # 6. Verify existing production artifacts/ was not polluted
    if not existed_before:
        assert not prod_exp08_dir.exists()
    else:
        after_files = sorted(p.name for p in prod_exp08_dir.iterdir())
        assert after_files == before_files


@pytest.fixture(scope="module")
def _m8c3_quick_summary(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """Run exp08 --quick once for M8C-3 diagnostics and legacy-viewer compatibility tests."""
    exp08 = _load_exp08_module()
    out_dir = tmp_path_factory.mktemp("exp08_m8c3_quick")
    summary = exp08.run_experiment(
        output_dir=out_dir,
        registry_dir=None,
        quick=True,
    )
    return summary, out_dir


@pytest.mark.slow
def test_exp08_m8c3_seventh_condition_diagnostics_and_quick_non_collapse(
    _m8c3_quick_summary: tuple[dict[str, Any], Path],
) -> None:
    """M8C-3: Verify 7th condition, M8C-3 unified config, quotient/geo diagnostics, and quick non-collapse."""
    summary, out_dir = _m8c3_quick_summary

    cfg = summary["config"]
    gcfg = cfg["genesis_config"]
    assert gcfg["soft_norm_c"] == 0.5
    assert gcfg["weight_decay"] == 2.0
    assert gcfg["lr"] == 3e-3
    assert gcfg["betas"] == [0.9, 0.98]
    assert gcfg["var_weight"] == 0.0
    assert gcfg["cov_weight"] == 0.0
    assert gcfg["lr_schedule"] == "constant"
    assert cfg["k_genesis"] == 10
    assert cfg["k_geo"] == 10

    for exp_key in ("exp_a_onehot", "exp_b_transformer"):
        exp = summary["experiments"][exp_key]
        conds = exp["conditions"]

        # 7th condition populated with wd=0.0 and new tracking fields
        assert "rewired_deg_null_sculpt_finetune_wd0" in conds
        c7 = conds["rewired_deg_null_sculpt_finetune_wd0"]
        assert c7["weight_decay"] == 0.0
        assert 0.0 <= c7["peak_val_acc"] <= 1.0
        assert "min_post_t90_val_acc" in c7
        assert "speedup_vs_null" in c7

        # Post-sculpt non-collapse & loss component diagnostics on --quick (p=23)
        c3 = conds["ghost_sculpt_frozen_probe"]
        assert c3["is_collapsed"] is False
        assert c3["effective_rank"] >= 1.5
        assert np.isfinite(c3["sculpt_final_contrastive_loss"])
        assert np.isfinite(c3["sculpt_final_variance_loss"])
        assert np.isfinite(c3["sculpt_final_covariance_loss"])

        null_post = exp["rewired_deg_null_post_sculpt"]
        assert null_post["is_collapsed"] is False
        assert null_post["effective_rank"] >= 1.5
        assert np.isfinite(null_post["sculpt_final_contrastive_loss"])

        # Quotient-equivalence stats on teacher_ghost + non-degenerate geo diagnostic
        qe = exp["teacher_ghost"]["quotient_equivalence_stats"]
        assert qe["n_edges"] > 0
        assert np.isclose(
            qe["d0_fraction"] + qe["d1_fraction"] + qe["d2_plus_fraction"],
            1.0,
            atol=1e-9,
        )
        assert qe["n_connected_components"] >= 1
        assert 0.0 < qe["largest_component_ratio"] <= 1.0

        geo_diag = exp["teacher_ghost_geo_diagnostic"]
        assert geo_diag["n_sources"] == 3
        assert geo_diag["n_anchors"] == cfg["n_geo"]
        assert geo_diag["k"] == cfg["k_geo"]
        assert "quotient_equivalence_stats" in geo_diag
        assert geo_diag["gt_s1_connectivity"]["n_connected_components"] >= 1

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "7. Rewired Deg-Null Sculpt + FT (wd = 0)" in html_text
    assert "Speedup vs Null" in html_text


@pytest.mark.slow
def test_viewer_backward_compatible_with_legacy_6_condition_summary(
    _m8c3_quick_summary: tuple[dict[str, Any], Path],
    tmp_path: Path,
) -> None:
    """M8C-3: Viewer cleanly renders legacy 6-condition M8C-2 summaries without the 7th condition."""
    summary, _ = _m8c3_quick_summary
    legacy_dir = tmp_path / "legacy_render"
    legacy_summary = copy.deepcopy(summary)
    legacy_summary["config"].pop("k_genesis", None)
    legacy_summary["config"].pop("k_geo", None)

    for exp_key in ("exp_a_onehot", "exp_b_transformer"):
        exp = legacy_summary["experiments"][exp_key]
        exp.pop("teacher_ghost_geo_diagnostic", None)
        exp.pop("rewired_deg_null_geo_diagnostic", None)
        exp["teacher_ghost"].pop("quotient_equivalence_stats", None)
        exp["rewired_deg_null_ghost"].pop("quotient_equivalence_stats", None)
        exp["conditions"].pop("rewired_deg_null_sculpt_finetune_wd0", None)
        for c_data in exp["conditions"].values():
            c_data.pop("speedup_vs_null", None)
            c_data.pop("peak_val_acc", None)
            c_data.pop("min_post_t90_val_acc", None)

    fig_paths = {
        "01_instant_grokking_curves": plot_instant_grokking_curves(
            legacy_summary, legacy_dir / "01_instant_grokking_curves.png"
        ),
        "02_frozen_probe_and_speedup_bars": plot_frozen_probe_and_speedup_bars(
            legacy_summary, legacy_dir / "02_frozen_probe_and_speedup_bars.png"
        ),
        "03_geometry_and_fourier_shift": plot_geometry_and_fourier_shift(
            legacy_summary, legacy_dir / "03_geometry_and_fourier_shift.png"
        ),
        "04_teacher_ghost_and_controls": plot_teacher_ghost_and_controls(
            legacy_summary, legacy_dir / "04_teacher_ghost_and_controls.png"
        ),
    }
    for fpath in fig_paths.values():
        assert fpath.is_file()
        assert fpath.stat().st_size > 10_000

    report_path = render_instant_grokking_html_report(
        legacy_summary, fig_paths, legacy_dir / "report.html"
    )
    html_text = report_path.read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 4
    assert "7. Rewired Deg-Null Sculpt + FT (wd = 0)" not in html_text


def test_exp08_has_no_bare_assert_statements_ast() -> None:
    """U2.5-B: Ensure exp08_instant_grokking.py uses explicit checks instead of bare assert."""
    exp_path = _REPO_ROOT / "experiments" / "exp08_instant_grokking.py"
    source = exp_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(exp_path))
    assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_lines == [], f"Found bare assert statements at lines {assert_lines}"
    assert "assert_disjoint_anchor_sets" in source
    assert "holdout_geo anchors must be a subset of holdout_val anchors." in source

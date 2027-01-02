"""Fast contract tests for Milestone M1: ``exp17e_scenarios.py`` and ``exp17e_protocol_spec.md``.

Covers:
1. Protocol spec & Family 6 alignment in the local exp17e protocol spec (§4.3 Family 6:
   ``\\mathbb{Z}_2^5 \\rtimes \\mathbb{Z}_8`` = 256 states, no ``\\mathbb{Z}_2^4 \\rtimes \\mathbb{Z}_{16}``).
2. 48 confirmatory scenarios (24 non-comm across 6 families x 4 + 24 comm across 6 families x 4),
   ``seed != 17000`` (``seed_base=18100``), 0.0% internal & exp17 prompt overlap, >= 2 paraphrase
   templates per family, length parity in [0.70, 1.45], candidate hygiene, fixed-point-free
   bijections, exhaustive commutativity checks, 12-scenario ``chat_template_subset``, and
   ``select_exp17e_scenarios_for_mode``.
3. K=5 CV fold-rejection guard enforcing ``min_edges_per_action >= 140`` (``support_ratio >= 5.0``),
   deterministic ``used_seed`` retry increment, and ``ValueError`` when impossible.
4. Passing mock tokenizers (with and without ``add_special_tokens`` kwarg for ``TypeError`` fallback)
   and adversarial failing mock tokenizers (multi-token split < 0.98 and candidate collision).
5. ``build_exp17e_steering_plan`` (exact 12 controls, ``k in {4, 8, 16}`` subspace orthogonality
   ``||(I - V_k V_k^T) delta||_F <= 1e-9``, ``pure_zero_out``, ``haar_random_gauge_null``,
   ``expected_exp17e_shard_tensor_keys``) and ``INV-1`` AST hygiene.
"""

from __future__ import annotations

import ast
import copy
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp17e_scenarios import (
    EXP17E_ALPHA_GRID,
    EXP17E_COMM_FAMILIES,
    EXP17E_CONTROL_CONDITIONS,
    EXP17E_MIN_BASE_STATES,
    EXP17E_MIN_DOF_SUPPORT_RATIO,
    EXP17E_MIN_FOLD_EDGES_PER_ACTION,
    EXP17E_MODEL_ROLES,
    EXP17E_MODELS,
    EXP17E_N_CV_FOLDS,
    EXP17E_NONCOMM_FAMILIES,
    EXP17E_PRIMARY_ALPHA,
    EXP17E_PRIMARY_STALK_DIM,
    EXP17E_SCENARIO_VERSION,
    EXP17E_SEED_BASE,
    EXP17E_SINGLE_TOKEN_RATE_MIN,
    EXP17E_STALK_DIMS,
    audit_exp17e_scenario_suite,
    audit_single_token_target_rate,
    build_exp17e_scenarios,
    build_exp17e_steering_plan,
    classify_exp17e_donor_pair_direction,
    exp17e_candidate_index_arrays_for_plan,
    expected_exp17e_shard_tensor_keys,
    resolve_exp17e_cv_folds,
    resolve_target_donors,
    select_chat_template_control_scenarios,
    select_exp17e_scenarios_for_mode,
)
from ghost.probe.scenarios import (
    LENGTH_PARITY_MAX_RATIO,
    LENGTH_PARITY_MIN_RATIO,
    N_STATE_ACTIONS,
)

SCENARIOS_PATH = REPO_ROOT / "experiments" / "exp17e_scenarios.py"
PROTOCOL_SPEC_PATH = REPO_ROOT / "private" / "exp17e_protocol_spec.md"

FORBIDDEN_TOP_LEVEL_IMPORTS = ("torch", "transformers", "scipy", "sklearn", "pickle")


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


class _PassingMockTokenizer:
    """Mock tokenizer supporting ``add_special_tokens`` with collision-free 1-token candidates."""

    def __init__(self, *, space_id: int = 900) -> None:
        self._space_id = space_id
        self._vocab: dict[str, int] = {" ": space_id}
        self._next_id = 1000

    def _id_for(self, key: str) -> int:
        if key not in self._vocab:
            self._vocab[key] = self._next_id
            self._next_id += 1
        return self._vocab[key]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text == " ":
            return [self._space_id]
        stripped = text[1:] if text.startswith(" ") else text
        return [self._id_for(" " + stripped)]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        if token_ids == [self._space_id]:
            return " "
        return "tok"


class _NoKwargMockTokenizer:
    """Minimal mock tokenizer omitting ``add_special_tokens`` kwarg to verify ``TypeError`` fallback."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {" ": 50}
        self._next_id = 200

    def encode(self, text: str) -> list[int]:
        if text == " ":
            return [50]
        stripped = text[1:] if text.startswith(" ") else text
        key = " " + stripped
        if key not in self._vocab:
            self._vocab[key] = self._next_id
            self._next_id += 1
        return [self._vocab[key]]


class _MultiTokenSplitMockTokenizer:
    """Adversarial mock tokenizer splitting selected candidates into 2 subword tokens."""

    def __init__(self, split_candidates: set[str]) -> None:
        self._split = split_candidates
        self._vocab: dict[str, int] = {" ": 10}
        self._next_id = 300

    def _id_for(self, key: str) -> int:
        if key not in self._vocab:
            self._vocab[key] = self._next_id
            self._next_id += 1
        return self._vocab[key]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text == " ":
            return [10]
        stripped = text[1:] if text.startswith(" ") else text
        if stripped in self._split:
            return [self._id_for(stripped + "_p1"), self._id_for(stripped + "_p2")]
        return [self._id_for(" " + stripped)]


class _SpaceCollisionMockTokenizer:
    """Adversarial mock tokenizer triggering standalone-space / unspaced candidate collision."""

    def __init__(self) -> None:
        self._space_id = 220
        self._shared_id = 777
        self._vocab: dict[str, int] = {}
        self._next_id = 1200

    def _id_for(self, key: str) -> int:
        if key not in self._vocab:
            self._vocab[key] = self._next_id
            self._next_id += 1
        return self._vocab[key]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text == " ":
            return [self._space_id]
        # Leading space token followed by candidate token; unspaced form collides onto _shared_id.
        if text.startswith(" "):
            cand = text[1:]
            return [self._space_id, self._id_for(cand)]
        return [self._shared_id]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        if token_ids == [self._space_id]:
            return " "
        return "tok"


class _FirstTokenCollisionMockTokenizer:
    """Adversarial mock tokenizer with 1-token candidates colliding onto the same token ID."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text == " ":
            return [220]
        return [555]


# ---------------------------------------------------------------------------
# 1. Protocol Spec & Family 6 Alignment
# ---------------------------------------------------------------------------


def test_protocol_spec_family6_uses_z2_5_rtimes_z8_not_z2_4_rtimes_z16() -> None:
    if not PROTOCOL_SPEC_PATH.is_file():
        pytest.skip(f"Local protocol spec not present in clean checkout: {PROTOCOL_SPEC_PATH.name}")
    text = PROTOCOL_SPEC_PATH.read_text(encoding="utf-8")

    sec43_match = re.search(
        r"###\s*4\.3\s+Multi-Task Arm Design.*?(?=\n##\s|\Z)",
        text,
        flags=re.DOTALL,
    )
    assert sec43_match is not None, "Section 4.3 missing from exp17e_protocol_spec.md"
    sec43 = sec43_match.group(0)

    fam6_match = re.search(r"Family 6\s*[—-].*", sec43)
    assert fam6_match is not None, "Family 6 line missing from Section 4.3"
    fam6_line = fam6_match.group(0)

    assert r"\mathbb{Z}_2^5 \rtimes \mathbb{Z}_8 = 256" in fam6_line
    assert r"\mathrm{UT}_3(\mathbb{Z}_7) = 343" in fam6_line
    assert r"\mathbb{Z}_5^2 \rtimes \mathbb{Z}_{12} = 300" in fam6_line
    assert r"\mathbb{Z}_7^2 \rtimes \mathbb{Z}_6 = 294" in fam6_line
    # Must NOT list Z_2^4 \rtimes Z_16 as an active Family 6 construction.
    assert r"\mathbb{Z}_2^4 \rtimes \mathbb{Z}_{16}" not in fam6_line
    assert r"Z_2^4 \rtimes Z_{16}" not in fam6_line
    assert not re.search(
        r"\\mathbb\{Z\}_2\^4\s*\\rtimes\s*\\mathbb\{Z\}_\{16\}\s*=\s*256",
        text,
    ), "Obsolete Z_2^4 rtimes Z_16 = 256 construction still listed in protocol spec"


# ---------------------------------------------------------------------------
# 2. 48 Confirmatory Scenarios & CPU Audit
# ---------------------------------------------------------------------------


def test_48_confirmatory_scenarios_full_cpu_audit_and_mode_selection() -> None:
    assert EXP17E_SCENARIO_VERSION == "exp17e_confirmatory_v1"
    assert EXP17E_SEED_BASE == 18100
    assert EXP17E_MIN_BASE_STATES == 256
    assert EXP17E_N_CV_FOLDS == 5
    assert EXP17E_MIN_FOLD_EDGES_PER_ACTION == 140
    assert EXP17E_MIN_DOF_SUPPORT_RATIO == 5.0
    assert EXP17E_PRIMARY_STALK_DIM == 8
    assert EXP17E_STALK_DIMS == (4, 8, 16)
    assert EXP17E_PRIMARY_ALPHA == 1.0
    assert EXP17E_SINGLE_TOKEN_RATE_MIN == 0.98

    scs_a = build_exp17e_scenarios()
    scs_b = build_exp17e_scenarios()
    assert len(scs_a) == 48
    assert [s.scenario_id for s in scs_a] == [s.scenario_id for s in scs_b]

    report = audit_exp17e_scenario_suite(
        scs_a,
        check_exp17_overlap=True,
        check_cv_folds=True,
        require_full_suite=True,
        raise_on_failure=True,
    )
    assert report["passed"] is True
    assert report["n_scenarios"] == 48
    assert report["internal_overlap_count"] == 0
    assert report["exp17_overlap_count"] == 0
    assert report["overlap_ratio"] == 0.0
    assert report["arm_counts"] == {"noncommutative": 24, "commutative": 24}
    assert set(report["algebraic_family_counts"]["noncommutative"].keys()) == set(
        EXP17E_NONCOMM_FAMILIES
    )
    assert set(report["algebraic_family_counts"]["commutative"].keys()) == set(
        EXP17E_COMM_FAMILIES
    )
    assert all(
        cnt == 4
        for arm_map in report["algebraic_family_counts"].values()
        for cnt in arm_map.values()
    )
    assert report["min_base_states"] >= 256
    assert report["min_edge_coverage"] == 1.0
    assert report["min_fold_edges_per_action"] >= 140
    assert report["min_o8_support_ratio"] >= 5.0
    assert (
        LENGTH_PARITY_MIN_RATIO
        <= report["noncomm_over_comm_length_ratio"]
        <= LENGTH_PARITY_MAX_RATIO
    )

    # Check per-scenario invariants: seed != 17000, candidate hygiene, bijection/fixed-point-free,
    # paraphrase templates, and exhaustive noncomm_witnesses.
    alg = report["algebra_audit"]
    assert len(alg) == 48
    exp17_seeds = {17000 + j * 101 for j in range(36)}
    family_templates: dict[str, set[int]] = {}
    for sc in scs_a:
        assert sc.seed != 17000 and sc.seed not in exp17_seeds
        assert sc.n_base_states is not None and sc.n_base_states >= 256
        assert sc.n_anchors == sc.n_base_states * 5
        assert sc.split == "eval_normal"
        assert sc.is_state_tracking is True
        s2s = np.asarray(sc.metadata["state_to_state_transitions"], dtype=np.int64)
        assert s2s.shape == (sc.n_base_states * N_STATE_ACTIONS, 3)
        assert not bool(np.any(s2s[:, 0] == s2s[:, 2]))

        alg_entry = alg[sc.scenario_id]
        assert alg_entry["bijection_ok"] is True
        assert alg_entry["fixed_point_free_ok"] is True
        if sc.algebra_class == "commutative":
            assert alg_entry["noncomm_witnesses"] == 0
        else:
            assert alg_entry["noncomm_witnesses"] > 0

        fam = str(sc.metadata["algebraic_family"])
        family_templates.setdefault(fam, set()).update(
            int(v) for v in sc.metadata["template_variants"]
        )

        # Spot-check candidate hygiene across all prompts (zero bare digits, zero whitespace, 3..9).
        cands = sc.prompts[0].candidate_answers
        assert 3 <= len(cands) <= 9
        assert len(set(cands)) == len(cands)
        for c in cands:
            assert not c.isdigit()
            assert not any(ch.isspace() for ch in c)
        for p in sc.prompts:
            assert p.target_answer in cands
            assert p.prompt.endswith("Answer:")
            assert p.prompt.count("\nAnswer: ") >= 2

    assert len(family_templates) == 12
    assert all(len(vs) >= 2 for vs in family_templates.values())

    # Chat-template subset: exact 12 scenarios (6 non-comm + 6 comm, 1 per algebraic family).
    chat_scs = select_chat_template_control_scenarios(scs_a)
    assert len(chat_scs) == 12
    assert len(report["chat_template_subset_ids"]) == 12
    noncomm_fams = {
        sc.metadata["algebraic_family"]
        for sc in chat_scs
        if sc.algebra_class == "noncommutative"
    }
    comm_fams = {
        sc.metadata["algebraic_family"]
        for sc in chat_scs
        if sc.algebra_class == "commutative"
    }
    assert noncomm_fams == set(EXP17E_NONCOMM_FAMILIES)
    assert comm_fams == set(EXP17E_COMM_FAMILIES)

    # Mode selector invariants.
    assert len(select_exp17e_scenarios_for_mode("full")) == 48
    assert len(select_exp17e_scenarios_for_mode("chat_control")) == 12
    pilot_scs = select_exp17e_scenarios_for_mode("pilot")
    assert len(pilot_scs) == 4
    assert sum(1 for s in pilot_scs if s.algebra_class == "noncommutative") == 2
    assert sum(1 for s in pilot_scs if s.algebra_class == "commutative") == 2
    quick_scs = select_exp17e_scenarios_for_mode("quick")
    assert len(quick_scs) == 2
    assert {s.algebra_class for s in quick_scs} == {"noncommutative", "commutative"}

    with pytest.raises(ValueError, match="17000"):
        build_exp17e_scenarios(seed_base=17000)
    with pytest.raises(ValueError, match="Unsupported mode"):
        select_exp17e_scenarios_for_mode("invalid_mode")


# ---------------------------------------------------------------------------
# 3. K=5 CV Fold-Rejection Guard & O(8) DOF Support
# ---------------------------------------------------------------------------


def test_k5_cv_fold_rejection_guard_enforces_dof_support_and_retry() -> None:
    quick_scs = select_exp17e_scenarios_for_mode("quick")
    for sc in quick_scs:
        res = resolve_exp17e_cv_folds(sc, n_folds=5, seed=0, min_edges_per_action=140)
        assert res["min_edges_per_action"] >= 140
        assert res["dof_audit"]["support_ratio"] >= 5.0
        assert res["dof_audit"]["underdetermined"] is False
        assert res["dof_audit"]["low_support_warning"] is False
        assert res["max_group_overlap_ratio"] == 0.0
        assert len(res["folds"]) == 5
        assert len(res["per_fold_action_counts"]) == 5
        for fold_counts in res["per_fold_action_counts"]:
            assert len(fold_counts) == N_STATE_ACTIONS
            assert all(c >= 140 for c in fold_counts)

    # Probe multiple seeds on a 256-state scenario to find an artificial threshold strictly
    # between seed=0's min_edges_per_action and a higher seed's min_edges_per_action so
    # fold-rejection search deterministically retries and increments used_seed.
    sc_256 = next(
        s for s in select_exp17e_scenarios_for_mode("pilot") if s.n_base_states == 256
    )
    mins_by_seed = [
        resolve_exp17e_cv_folds(sc_256, n_folds=5, seed=s, min_edges_per_action=140)[
            "min_edges_per_action"
        ]
        for s in range(16)
    ]
    base_min = mins_by_seed[0]
    higher_mins = [m for m in mins_by_seed[1:] if m > base_min]
    assert len(higher_mins) > 0, "Expected seed variation in 256-state CV fold edge counts"
    forced_thr = base_min + 1
    retry_res = resolve_exp17e_cv_folds(
        sc_256,
        n_folds=5,
        seed=0,
        min_edges_per_action=forced_thr,
        max_attempts=16,
    )
    assert retry_res["attempt"] >= 1
    assert retry_res["used_seed"] == retry_res["attempt"]
    assert retry_res["min_edges_per_action"] >= forced_thr

    # Impossible threshold raises ValueError after max_attempts.
    with pytest.raises(ValueError, match="Fold-rejection guard failed"):
        resolve_exp17e_cv_folds(
            sc_256,
            n_folds=5,
            seed=0,
            min_edges_per_action=999,
            max_attempts=3,
        )

    # Audit rejects a scenario whose s2s transitions contain a self-loop.
    s2s_orig = np.asarray(sc_256.metadata["state_to_state_transitions"], dtype=np.int64)
    s2s_loop = s2s_orig.copy()
    s2s_loop[0, 2] = s2s_loop[0, 0]
    bad_meta = dict(sc_256.metadata)
    bad_meta["state_to_state_transitions"] = s2s_loop
    bad_sc = replace(sc_256, metadata=bad_meta)
    with pytest.raises(ValueError, match="self-loops"):
        audit_exp17e_scenario_suite(
            [bad_sc],
            check_exp17_overlap=False,
            check_cv_folds=False,
            require_full_suite=False,
            raise_on_failure=True,
        )

    # Audit explicitly rejects candidate containing whitespace (bypassing ScenarioPrompt.__post_init__).
    p0_ws = copy.copy(sc_256.prompts[0])
    object.__setattr__(p0_ws, "candidate_answers", ("zero one",) + p0_ws.candidate_answers[1:])
    sc_ws = copy.copy(sc_256)
    object.__setattr__(sc_ws, "prompts", (p0_ws,) + sc_256.prompts[1:])
    with pytest.raises(ValueError, match="whitespace"):
        audit_exp17e_scenario_suite(
            [sc_ws],
            check_exp17_overlap=False,
            check_cv_folds=False,
            require_full_suite=False,
            raise_on_failure=True,
        )


# ---------------------------------------------------------------------------
# 4. Mock & Adversarial Tokenizer single_token_target_rate >= 0.98
# ---------------------------------------------------------------------------


def test_single_token_target_rate_passing_fallback_and_adversarial_failures() -> None:
    quick_scs = select_exp17e_scenarios_for_mode("quick")

    # Passing tokenizers: standard + minimal mock without add_special_tokens (TypeError fallback).
    passing_toks = {
        "mock_std": _PassingMockTokenizer(),
        "mock_no_kwarg": _NoKwargMockTokenizer(),
    }
    pass_rep = audit_single_token_target_rate(quick_scs, passing_toks, min_rate=0.98)
    assert pass_rep["passed"] is True
    assert pass_rep["min_single_token_target_rate"] == 1.0
    assert pass_rep["max_collision_rate"] == 0.0
    assert pass_rep["per_model"]["mock_no_kwarg"]["passed"] is True

    # Integrate passing tokenizers directly into audit_exp17e_scenario_suite.
    suite_rep = audit_exp17e_scenario_suite(
        quick_scs,
        check_exp17_overlap=False,
        check_cv_folds=True,
        require_full_suite=False,
        tokenizers_by_model=passing_toks,
        raise_on_failure=True,
    )
    assert suite_rep["passed"] is True
    assert suite_rep["tokenizer_audit"]["passed"] is True

    # Adversarial (a): multi-token split dropping single_token_target_rate < 0.98 must fail.
    split_cands = {quick_scs[0].prompts[0].target_answer}
    split_rep = audit_single_token_target_rate(
        quick_scs,
        {"adv_split": _MultiTokenSplitMockTokenizer(split_cands)},
        min_rate=0.98,
    )
    assert split_rep["passed"] is False
    assert split_rep["min_single_token_target_rate"] < 0.98
    with pytest.raises(ValueError, match="single_token_target_rate"):
        audit_exp17e_scenario_suite(
            quick_scs,
            check_exp17_overlap=False,
            check_cv_folds=False,
            require_full_suite=False,
            tokenizers_by_model={"adv_split": _MultiTokenSplitMockTokenizer(split_cands)},
            raise_on_failure=True,
        )

    # Adversarial (b): standalone-space / unspaced candidate collision must fail.
    space_coll_rep = audit_single_token_target_rate(
        quick_scs,
        {"adv_space_coll": _SpaceCollisionMockTokenizer()},
        min_rate=0.98,
    )
    assert space_coll_rep["passed"] is False
    assert space_coll_rep["max_collision_rate"] > 0.0

    # Even with single_token_target_rate == 1.0, candidate first-token collision must fail.
    first_coll_rep = audit_single_token_target_rate(
        quick_scs,
        {"adv_first_coll": _FirstTokenCollisionMockTokenizer()},
        min_rate=0.98,
    )
    assert first_coll_rep["per_model"]["adv_first_coll"]["single_token_target_rate"] == 1.0
    assert first_coll_rep["max_collision_rate"] == 1.0
    assert first_coll_rep["passed"] is False


# ---------------------------------------------------------------------------
# 5. Steering Plan (build_exp17e_steering_plan) & INV-1 AST Hygiene
# ---------------------------------------------------------------------------


def test_scenarios_module_inv1_hygiene() -> None:
    src = SCENARIOS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SCENARIOS_PATH))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare assert found in {SCENARIOS_PATH}: {bare_asserts}"

    all_imports = _collect_all_imports(tree)
    top_imports = _collect_top_level_imports(tree)
    for mod in all_imports:
        assert mod != "pickle" and not mod.startswith("pickle."), (
            f"Forbidden pickle import {mod!r} in {SCENARIOS_PATH}"
        )
    for mod in top_imports:
        for bad in FORBIDDEN_TOP_LEVEL_IMPORTS:
            assert mod != bad and not mod.startswith(f"{bad}."), (
                f"Forbidden top-level import {mod!r} in {SCENARIOS_PATH}"
            )


def test_steering_plan_controls_subspace_orthogonality_and_tensor_keys() -> None:
    assert len(EXP17E_CONTROL_CONDITIONS) == 12
    assert "pure_zero_out" in EXP17E_CONTROL_CONDITIONS
    assert "haar_random_gauge_null" in EXP17E_CONTROL_CONDITIONS
    assert "no_intervention" in EXP17E_CONTROL_CONDITIONS

    donors_map = resolve_target_donors(EXP17E_MODELS, EXP17E_MODEL_ROLES)
    assert set(donors_map.keys()) == {
        "qwen25_1p5b",
        "qwen25_1p5b_instruct",
        "smollm2_1p7b",
        "smollm2_1p7b_instruct",
    }
    assert donors_map["qwen25_1p5b_instruct"] == ("mamba_1p4b", "qwen25_1p5b")
    assert donors_map["smollm2_1p7b_instruct"] == ("mamba_1p4b", "smollm2_1p7b")
    assert donors_map["qwen25_1p5b"] == ("mamba_1p4b", "smollm2_1p7b")
    assert (
        classify_exp17e_donor_pair_direction("mamba_1p4b", "qwen25_1p5b_instruct")["pairing_kind"]
        == "ssm_to_tf"
    )
    assert (
        classify_exp17e_donor_pair_direction("qwen25_1p5b", "qwen25_1p5b_instruct")[
            "pairing_kind"
        ]
        == "tf_base_to_tf_instruct"
    )

    sc = select_exp17e_scenarios_for_mode("quick")[0]
    rng = np.random.default_rng(12345)
    n_anchors = sc.n_anchors
    acts = {
        "mamba_1p4b": {
            0.0: rng.normal(size=(n_anchors, 24)),
            75.0: rng.normal(size=(n_anchors, 24)),
        },
        "qwen25_1p5b": {
            0.0: rng.normal(size=(n_anchors, 20)),
            75.0: rng.normal(size=(n_anchors, 20)),
        },
        "qwen25_1p5b_instruct": {
            0.0: rng.normal(size=(n_anchors, 20)),
            75.0: rng.normal(size=(n_anchors, 20)),
        },
    }
    donors = ("mamba_1p4b", "qwen25_1p5b")
    plan = build_exp17e_steering_plan(
        sc,
        acts,
        target_body_id="qwen25_1p5b_instruct",
        donor_body_ids=donors,
        include_two_step=True,
        seed=0,
    )

    assert plan["hygiene"]["min_fold_edges_per_action"] >= 140
    assert plan["hygiene"]["o8_dof_audit"]["support_ratio"] >= 5.0
    assert plan["hygiene"]["min_train_edge_coverage_s2s"] == 1.0
    assert plan["hygiene"]["max_group_overlap_ratio"] == 0.0

    # Verify pure_zero_out and haar_random_gauge_null presence in deltas & schedules.
    mode_a_deltas = plan["mode_a_deltas"]
    mode_a_sched_conds = {c for c, _a in plan["mode_a_schedule"]}
    assert "pure_zero_out" in mode_a_deltas and "pure_zero_out" in mode_a_sched_conds
    for d in donors:
        haar_key = f"haar_random_gauge_null__{d}"
        assert haar_key in mode_a_deltas and haar_key in mode_a_sched_conds
        assert f"cross_arch_transfer__{d}" in mode_a_deltas
        assert f"unaligned_donor__{d}" in mode_a_deltas
        assert f"layer0_donor_transfer__{d}" in mode_a_deltas
        assert f"shuffled_gauge_null__{d}" in mode_a_deltas

    # Verify k in {4, 8, 16} subspace orthogonality: ||(I - V_k V_k^T) delta||_F <= 1e-9.
    edge_folds = plan["edge_fold_indices"]
    v_by_k = plan["v_basis_by_k_by_fold"]
    dim_b = acts["qwen25_1p5b_instruct"][75.0].shape[1]
    eye_b = np.eye(dim_b, dtype=np.float64)

    def _assert_in_subspace(deltas: np.ndarray, k_val: int, label: str) -> None:
        for f_idx in range(EXP17E_N_CV_FOLDS):
            mask = edge_folds == f_idx
            if not bool(np.any(mask)):
                continue
            v_k = v_by_k[k_val][f_idx]
            proj_orth = eye_b - v_k @ v_k.T
            resid = deltas[mask] @ proj_orth.T
            frob = float(np.linalg.norm(resid, ord="fro"))
            assert frob <= 1e-9, f"{label} fold={f_idx} k={k_val} orthogonal residual {frob} > 1e-9"

    for k_val in EXP17E_STALK_DIMS:
        _assert_in_subspace(mode_a_deltas[f"oracle_subspace_k{k_val}"], k_val, "oracle_subspace")
        self_key = "self_sheaf" if k_val == 8 else f"self_sheaf_k{k_val}"
        _assert_in_subspace(mode_a_deltas[self_key], k_val, self_key)
        for d in donors:
            xa_key = (
                f"cross_arch_transfer__{d}"
                if k_val == 8
                else f"cross_arch_transfer_k{k_val}__{d}"
            )
            _assert_in_subspace(mode_a_deltas[xa_key], k_val, xa_key)

    for k8_cond in (
        "pure_zero_out",
        "rewired_action_null",
        "norm_matched_random",
        "haar_random_gauge_null__mamba_1p4b",
        "shuffled_gauge_null__mamba_1p4b",
        "unaligned_donor__mamba_1p4b",
        "layer0_donor_transfer__mamba_1p4b",
    ):
        _assert_in_subspace(mode_a_deltas[k8_cond], 8, k8_cond)

    # Verify expected_exp17e_shard_tensor_keys & candidate index arrays.
    idx_arrays = exp17e_candidate_index_arrays_for_plan(sc, plan)
    assert set(idx_arrays.keys()) == {
        "mode_a_src_cand_idx",
        "mode_a_dst_cand_idx",
        "mode_a_flip_mask",
        "mode_a2s_src_cand_idx",
        "mode_a2s_dst_cand_idx",
        "mode_a2s_flip_mask",
    }
    expected_keys = expected_exp17e_shard_tensor_keys(plan)
    assert expected_keys == sorted(expected_keys)
    for static_k in (
        "base_native_correct",
        "mode_a_src_cand_idx",
        "mode_a_dst_cand_idx",
        "mode_a_flip_mask",
        "mode_a2s_src_cand_idx",
        "mode_a2s_dst_cand_idx",
        "mode_a2s_flip_mask",
    ):
        assert static_k in expected_keys
    assert "mode_a__no_intervention__a0p0__cand_lp" in expected_keys
    assert "mode_a__pure_zero_out__a1p0__cand_lp" in expected_keys
    assert "mode_a__haar_random_gauge_null__mamba_1p4b__a1p0__ent" in expected_keys
    assert "mode_a2s__cross_arch_transfer_2step__mamba_1p4b__a1p0__cand_lp" in expected_keys
    assert len(expected_keys) == (
        7 + 2 * len(plan["mode_a_schedule"]) + 2 * len(plan["mode_a2s_schedule"])
    )

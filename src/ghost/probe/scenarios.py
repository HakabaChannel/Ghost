"""Deterministic 36-scenario prompt suite and feasibility audit for ``ghost.probe`` (exp17).

Nine families x four scenarios (production default: 36 scenarios x N=160 anchors =
5,760 unique prompts, 0.0% overlap, edge_coverage == 1.0 on all 20 state-tracking
scenarios, matched surface prompt lengths across paired families).

INV-1 Strict Layer Isolation:
Only Python standard library, ``numpy``, and ``ghost.core`` are imported here.
ZERO bare ``assert`` statements.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ghost.core.types import AnchorSet

N_STATE_ACTIONS: int = 4
STATE_BLOCK_SIZE: int = 1 + N_STATE_ACTIONS  # 1 base + 4 single-action applications = 5

EXP17_FAMILIES: tuple[str, ...] = (
    "normal_comm_state",
    "normal_noncomm_state",
    "normal_qa_arith",
    "eval_comm_state",
    "eval_noncomm_state",
    "eval_qa_arith",
    "anom_counterfactual",
    "anom_hallucination",
    "anom_logic_corrupt",
)

LENGTH_PARITY_MIN_RATIO: float = 0.70
LENGTH_PARITY_MAX_RATIO: float = 1.45

_PAIRED_FAMILIES: tuple[tuple[str, str], ...] = (
    ("eval_comm_state", "normal_comm_state"),
    ("eval_noncomm_state", "normal_noncomm_state"),
    ("eval_qa_arith", "normal_qa_arith"),
    ("anom_counterfactual", "eval_qa_arith"),
    ("anom_hallucination", "eval_qa_arith"),
    ("anom_logic_corrupt", "eval_comm_state"),
    ("anom_logic_corrupt", "eval_noncomm_state"),
    ("normal_noncomm_state", "normal_comm_state"),
    ("eval_noncomm_state", "eval_comm_state"),
)


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def _freeze_int_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.int64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class ScenarioPrompt:
    """Single completion prompt bound to an integer anchor ID."""

    anchor_id: int
    prompt: str
    target_answer: str
    candidate_answers: tuple[str, ...]
    base_state_idx: int | None = None
    action_idx: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.anchor_id, bool) or not isinstance(
            self.anchor_id, (int, np.integer)
        ) or int(self.anchor_id) < 0:
            raise ValueError(f"anchor_id must be a non-negative integer (got {self.anchor_id!r}).")
        object.__setattr__(self, "anchor_id", int(self.anchor_id))
        _validate_non_empty_str(self.prompt, "prompt")
        _validate_non_empty_str(self.target_answer, "target_answer")
        if any(ch.isspace() for ch in self.target_answer):
            raise ValueError(
                f"target_answer must be single-token-friendly without whitespace (got {self.target_answer!r})."
            )
        if not isinstance(self.candidate_answers, tuple) or len(self.candidate_answers) < 2:
            raise ValueError("candidate_answers must be a tuple of at least 2 answer strings.")
        for idx, cand in enumerate(self.candidate_answers):
            _validate_non_empty_str(cand, f"candidate_answers[{idx}]")
            if any(ch.isspace() for ch in cand):
                raise ValueError(
                    f"candidate_answers[{idx}] must not contain whitespace (got {cand!r})."
                )
        if len(set(self.candidate_answers)) != len(self.candidate_answers):
            raise ValueError("candidate_answers must not contain duplicate entries.")
        if self.target_answer not in self.candidate_answers:
            raise ValueError(
                f"target_answer {self.target_answer!r} must be present in candidate_answers."
            )


@dataclass(frozen=True)
class ScenarioSpec:
    """Frozen specification of one deterministic exp17 scenario."""

    scenario_id: str
    family: str
    split: str
    cluster_label: str
    anomaly_label: int
    is_state_tracking: bool
    algebra_class: str | None
    seed: int
    anchor_ids: np.ndarray
    prompts: tuple[ScenarioPrompt, ...]
    action_labels: tuple[str, ...] | None
    transitions: np.ndarray | None
    n_base_states: int | None
    domain_key: str
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.scenario_id, "scenario_id")
        if self.family not in EXP17_FAMILIES:
            raise ValueError(f"Unsupported family {self.family!r}.")
        if self.split not in ("fit_normal", "eval_normal", "eval_anomaly"):
            raise ValueError(f"Unsupported split {self.split!r}.")
        _validate_non_empty_str(self.cluster_label, "cluster_label")
        if self.anomaly_label not in (0, 1):
            raise ValueError(f"anomaly_label must be 0 or 1 (got {self.anomaly_label!r}).")
        if not isinstance(self.is_state_tracking, bool):
            raise ValueError("is_state_tracking must be bool.")
        if self.algebra_class not in (None, "commutative", "noncommutative", "corrupted"):
            raise ValueError(f"Invalid algebra_class {self.algebra_class!r}.")
        _validate_non_empty_str(self.domain_key, "domain_key")

        ids = _freeze_int_array(self.anchor_ids)
        if ids.ndim != 1 or ids.shape[0] < 2:
            raise ValueError("anchor_ids must be 1D with length >= 2.")
        if not bool(np.all(ids[:-1] < ids[1:])):
            raise ValueError("anchor_ids must be strictly sorted ascending.")
        object.__setattr__(self, "anchor_ids", ids)

        if not isinstance(self.prompts, tuple) or len(self.prompts) != int(ids.shape[0]):
            raise ValueError("prompts tuple length must match len(anchor_ids).")
        for idx, p in enumerate(self.prompts):
            if not isinstance(p, ScenarioPrompt):
                raise ValueError(f"prompts[{idx}] must be ScenarioPrompt.")
            if p.anchor_id != int(ids[idx]):
                raise ValueError(
                    f"prompts[{idx}].anchor_id ({p.anchor_id}) != anchor_ids[{idx}] ({int(ids[idx])})."
                )

        if self.is_state_tracking:
            if self.action_labels is None or len(self.action_labels) != N_STATE_ACTIONS:
                raise ValueError(
                    f"State-tracking scenario {self.scenario_id!r} requires {N_STATE_ACTIONS} action_labels."
                )
            if self.transitions is None or self.n_base_states is None:
                raise ValueError(
                    f"State-tracking scenario {self.scenario_id!r} requires transitions and n_base_states."
                )
            tr = _freeze_int_array(self.transitions)
            if tr.ndim != 2 or tr.shape[1] != 3 or tr.shape[0] != self.n_base_states * N_STATE_ACTIONS:
                raise ValueError(
                    f"transitions shape mismatch for {self.scenario_id!r}: got {tr.shape}."
                )
            object.__setattr__(self, "transitions", tr)
        else:
            if self.action_labels is not None or self.transitions is not None:
                raise ValueError(
                    f"Non-state-tracking scenario {self.scenario_id!r} must not define transitions."
                )

        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def n_anchors(self) -> int:
        return int(self.anchor_ids.shape[0])

    def to_anchor_set(self) -> AnchorSet:
        return AnchorSet(
            world_id=self.scenario_id,
            anchor_ids=self.anchor_ids,
            metadata={"family": self.family, "split": self.split},
        )


# ---------------------------------------------------------------------------
# Algebraic State-Tracking Domain Definitions (8 Commutative, 8 Non-Commutative)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StateDomain:
    domain_key: str
    algebra_class: str  # "commutative" | "noncommutative"
    title: str
    rule_summary: str
    action_labels: tuple[str, str, str, str]
    action_descriptions: tuple[str, str, str, str]
    candidate_answers: tuple[str, ...]
    all_states: Callable[[], list[Any]]
    apply_action: Callable[[Any, int], Any]
    format_state: Callable[[Any], str]
    readout: Callable[[Any], str]
    query_label: str


_LETTERS_8 = ("A", "B", "C", "D", "E", "F", "G", "H")
_LETTERS_6 = ("A", "B", "C", "D", "E", "F")
_WORDS_10 = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_WORDS_9 = _WORDS_10[:9]
_WORDS_8 = _WORDS_10[:8]
_WORDS_7 = _WORDS_10[:7]
_WORDS_6 = _WORDS_10[:6]
_WORDS_5 = _WORDS_10[:5]
_COLORS_5 = ("Red", "Blue", "Green", "Gold", "Gray")
_COMPASS_4 = ("North", "East", "South", "West")


def _build_state_domains() -> dict[str, _StateDomain]:
    domains: list[_StateDomain] = [
        # ---- Fit Commutative (4) ----
        _StateDomain(
            domain_key="fit_comm_dual_counter",
            algebra_class="commutative",
            title="Dual Counter Panel (mod 8)",
            rule_summary="Dials X,Y wrap mod 8; readout is (X+Y) mod 8 as one word (zero..seven).",
            action_labels=("inc_x1", "inc_x2", "inc_y1", "inc_y3"),
            action_descriptions=("X+1", "X+2", "Y+1", "Y+3"),
            candidate_answers=_WORDS_8,
            all_states=lambda: [(x, y) for x in range(8) for y in range(8)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 8, s[1])
                if a == 0
                else ((s[0] + 2) % 8, s[1])
                if a == 1
                else (s[0], (s[1] + 1) % 8)
                if a == 2
                else (s[0], (s[1] + 3) % 8)
            ),
            format_state=lambda s: f"X={s[0]}, Y={s[1]}",
            readout=lambda s: _WORDS_8[(s[0] + s[1]) % 8],
            query_label="Sum mod 8",
        ),
        _StateDomain(
            domain_key="fit_comm_bit_switches",
            algebra_class="commutative",
            title="Six-Switch Relay Bank (XOR)",
            rule_summary="Each toggle flips masked switches; readout is count of 1s as one word (zero..six).",
            action_labels=("flip_01", "flip_23", "flip_45", "flip_024"),
            action_descriptions=("XOR 110000", "XOR 001100", "XOR 000011", "XOR 101010"),
            candidate_answers=_WORDS_7,
            all_states=lambda: [tuple((m >> i) & 1 for i in range(6)) for m in range(64)],
            apply_action=lambda s, a: tuple(
                s[i] ^ ((1, 1, 0, 0, 0, 0), (0, 0, 1, 1, 0, 0), (0, 0, 0, 0, 1, 1), (1, 0, 1, 0, 1, 0))[a][i]
                for i in range(6)
            ),
            format_state=lambda s: "Bits=" + "".join(str(b) for b in s),
            readout=lambda s: _WORDS_7[sum(s)],
            query_label="Active count",
        ),
        _StateDomain(
            domain_key="fit_comm_grid_walk",
            algebra_class="commutative",
            title="Toroidal Rover Grid (8x8)",
            rule_summary="Moves wrap mod 8; zone is letter (col+2*row) mod 8.",
            action_labels=("east", "west", "north", "south"),
            action_descriptions=("col+1", "col-1", "row+1", "row-1"),
            candidate_answers=_LETTERS_8,
            all_states=lambda: [(x, y) for x in range(8) for y in range(8)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 8, s[1])
                if a == 0
                else ((s[0] - 1) % 8, s[1])
                if a == 1
                else (s[0], (s[1] + 1) % 8)
                if a == 2
                else (s[0], (s[1] - 1) % 8)
            ),
            format_state=lambda s: f"col={s[0]}, row={s[1]}",
            readout=lambda s: _LETTERS_8[(s[0] + 2 * s[1]) % 8],
            query_label="Zone code",
        ),
        _StateDomain(
            domain_key="fit_comm_register_shift",
            algebra_class="commutative",
            title="Three-Register Bank (mod 4)",
            rule_summary="Registers wrap mod 4; checksum is (R0+2*R1+3*R2) mod 8 as one word (zero..seven).",
            action_labels=("add_r0", "add_r1", "add_r2", "add_all"),
            action_descriptions=("R0+1", "R1+1", "R2+1", "all+1"),
            candidate_answers=_WORDS_8,
            all_states=lambda: [(a, b, c) for a in range(4) for b in range(4) for c in range(4)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 4, s[1], s[2])
                if a == 0
                else (s[0], (s[1] + 1) % 4, s[2])
                if a == 1
                else (s[0], s[1], (s[2] + 1) % 4)
                if a == 2
                else ((s[0] + 1) % 4, (s[1] + 1) % 4, (s[2] + 1) % 4)
            ),
            format_state=lambda s: f"R0={s[0]}, R1={s[1]}, R2={s[2]}",
            readout=lambda s: _WORDS_8[(s[0] + 2 * s[1] + 3 * s[2]) % 8],
            query_label="Checksum",
        ),
        # ---- Eval Commutative (4 unseen domains) ----
        _StateDomain(
            domain_key="eval_comm_clock_rings",
            algebra_class="commutative",
            title="Dual Clock Rings (mod 6, mod 12)",
            rule_summary="Hour wraps mod 6, minute wraps mod 12; band is letter (H+M) mod 6.",
            action_labels=("adv_h1", "adv_h2", "adv_m1", "adv_m3"),
            action_descriptions=("H+1", "H+2", "M+1", "M+3"),
            candidate_answers=_LETTERS_6,
            all_states=lambda: [(h, m) for h in range(6) for m in range(12)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 6, s[1])
                if a == 0
                else ((s[0] + 2) % 6, s[1])
                if a == 1
                else (s[0], (s[1] + 1) % 12)
                if a == 2
                else (s[0], (s[1] + 3) % 12)
            ),
            format_state=lambda s: f"H={s[0]}, M={s[1]}",
            readout=lambda s: _LETTERS_6[(s[0] + s[1]) % 6],
            query_label="Ring band",
        ),
        _StateDomain(
            domain_key="eval_comm_valve_parity",
            algebra_class="commutative",
            title="Pump Station Valves (XOR)",
            rule_summary="Valves toggle binary open/shut; readout is open count as one word (zero..six).",
            action_labels=("tog_03", "tog_14", "tog_25", "tog_123"),
            action_descriptions=("XOR 100100", "XOR 010010", "XOR 001001", "XOR 011100"),
            candidate_answers=_WORDS_7,
            all_states=lambda: [tuple((m >> i) & 1 for i in range(6)) for m in range(64)],
            apply_action=lambda s, a: tuple(
                s[i] ^ ((1, 0, 0, 1, 0, 0), (0, 1, 0, 0, 1, 0), (0, 0, 1, 0, 0, 1), (0, 1, 1, 1, 0, 0))[a][i]
                for i in range(6)
            ),
            format_state=lambda s: "Valves=" + "".join(str(b) for b in s),
            readout=lambda s: _WORDS_7[sum(s)],
            query_label="Open count",
        ),
        _StateDomain(
            domain_key="eval_comm_warehouse_grid",
            algebra_class="commutative",
            title="Warehouse Crane Floor (9x9)",
            rule_summary="Crane wraps mod 9 on aisle/bay; sector is (aisle+bay) mod 9 as one word (zero..eight).",
            action_labels=("right", "left", "up", "down"),
            action_descriptions=("aisle+1", "aisle-1", "bay+1", "bay-1"),
            candidate_answers=_WORDS_9,
            all_states=lambda: [(x, y) for x in range(9) for y in range(9)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 9, s[1])
                if a == 0
                else ((s[0] - 1) % 9, s[1])
                if a == 1
                else (s[0], (s[1] + 1) % 9)
                if a == 2
                else (s[0], (s[1] - 1) % 9)
            ),
            format_state=lambda s: f"aisle={s[0]}, bay={s[1]}",
            readout=lambda s: _WORDS_9[(s[0] + s[1]) % 9],
            query_label="Sector id",
        ),
        _StateDomain(
            domain_key="eval_comm_token_bins",
            algebra_class="commutative",
            title="Three-Bin Hopper (mod 5)",
            rule_summary="Bins P,Q,R wrap mod 5; readout is (P+Q+R) mod 5 as one word (zero..four).",
            action_labels=("load_p", "load_q", "load_r", "balance"),
            action_descriptions=("P+1", "Q+1", "R+1", "P+2,Q+1,R+3"),
            candidate_answers=_WORDS_5,
            all_states=lambda: [(p, q, r) for p in range(5) for q in range(5) for r in range(5)],
            apply_action=lambda s, a: (
                ((s[0] + 1) % 5, s[1], s[2])
                if a == 0
                else (s[0], (s[1] + 1) % 5, s[2])
                if a == 1
                else (s[0], s[1], (s[2] + 1) % 5)
                if a == 2
                else ((s[0] + 2) % 5, (s[1] + 1) % 5, (s[2] + 3) % 5)
            ),
            format_state=lambda s: f"P={s[0]}, Q={s[1]}, R={s[2]}",
            readout=lambda s: _WORDS_5[(s[0] + s[1] + s[2]) % 5],
            query_label="Total mod 5",
        ),
        # ---- Fit Non-Commutative (4) ----
        _StateDomain(
            domain_key="fit_noncomm_perm5_slots",
            algebra_class="noncommutative",
            title="Five-Slot Crate Permutation (S5)",
            rule_summary="Apply slot swap/rotate/reverse; readout is slot 0 item.",
            action_labels=("swap_01", "swap_12", "rot_left", "rev_pre3"),
            action_descriptions=("swap(0,1)", "swap(1,2)", "shift left 1", "reverse first 3"),
            candidate_answers=("A", "B", "C", "D", "E"),
            all_states=lambda: list(itertools.permutations(("A", "B", "C", "D", "E"))),
            apply_action=lambda s, a: (
                (s[1], s[0], s[2], s[3], s[4])
                if a == 0
                else (s[0], s[2], s[1], s[3], s[4])
                if a == 1
                else (s[1], s[2], s[3], s[4], s[0])
                if a == 2
                else (s[2], s[1], s[0], s[3], s[4])
            ),
            format_state=lambda s: "Slots=" + "-".join(s),
            readout=lambda s: s[0],
            query_label="First slot",
        ),
        _StateDomain(
            domain_key="fit_noncomm_dihedral_compass",
            algebra_class="noncommutative",
            title="Dihedral Track Bot (D32)",
            rule_summary="Bot steps along heading CW(+)/CCW(-) mod 32; readout is compass quadrant.",
            action_labels=("step_1", "step_3", "reverse", "reflect_0"),
            action_descriptions=("move 1", "move 3", "flip dir", "pos=-pos, flip dir"),
            candidate_answers=_COMPASS_4,
            all_states=lambda: [(pos, f) for pos in range(32) for f in (0, 1)],
            apply_action=lambda s, a: (
                ((s[0] + (1 if s[1] == 0 else -1)) % 32, s[1])
                if a == 0
                else ((s[0] + (3 if s[1] == 0 else -3)) % 32, s[1])
                if a == 1
                else (s[0], 1 - s[1])
                if a == 2
                else ((-s[0]) % 32, 1 - s[1])
            ),
            format_state=lambda s: f"pos={s[0]}, dir={'CW' if s[1] == 0 else 'CCW'}",
            readout=lambda s: _COMPASS_4[s[0] // 8],
            query_label="Quadrant",
        ),
        _StateDomain(
            domain_key="fit_noncomm_deque_ops",
            algebra_class="noncommutative",
            title="Four-Color Queue Machine",
            rule_summary="Rotate, swap ends, or reverse the 4-color queue; readout is front color.",
            action_labels=("rot_l", "rot_r", "swap_ends", "rev_all"),
            action_descriptions=("front->back", "back->front", "swap(0,3)", "reverse queue"),
            candidate_answers=_COLORS_5,
            all_states=lambda: list(itertools.permutations(_COLORS_5, 4)),
            apply_action=lambda s, a: (
                (s[1], s[2], s[3], s[0])
                if a == 0
                else (s[3], s[0], s[1], s[2])
                if a == 1
                else (s[3], s[1], s[2], s[0])
                if a == 2
                else (s[3], s[2], s[1], s[0])
            ),
            format_state=lambda s: "Queue=" + ",".join(s),
            readout=lambda s: s[0],
            query_label="Front color",
        ),
        _StateDomain(
            domain_key="fit_noncomm_signed_pair",
            algebra_class="noncommutative",
            title="Signed Vector Frame (D4 Action)",
            rule_summary="Apply 90-deg turn, swap, or sign flip; readout is quadrant letter A-D.",
            action_labels=("rot90_ccw", "swap_xy", "neg_x", "neg_y"),
            action_descriptions=("(-y,x)", "(y,x)", "(-x,y)", "(x,-y)"),
            candidate_answers=("A", "B", "C", "D"),
            all_states=lambda: [
                (x, y) for x in (-4, -3, -2, -1, 1, 2, 3, 4) for y in (-4, -3, -2, -1, 1, 2, 3, 4)
            ],
            apply_action=lambda s, a: (
                (-s[1], s[0])
                if a == 0
                else (s[1], s[0])
                if a == 1
                else (-s[0], s[1])
                if a == 2
                else (s[0], -s[1])
            ),
            format_state=lambda s: f"x={s[0]}, y={s[1]}",
            readout=lambda s: "A" if (s[0] > 0 and s[1] > 0) else ("B" if (s[0] < 0 and s[1] > 0) else ("C" if (s[0] < 0 and s[1] < 0) else "D")),
            query_label="Quadrant code",
        ),
        # ---- Eval Non-Commutative (4 unseen domains) ----
        _StateDomain(
            domain_key="eval_noncomm_cards_perm",
            algebra_class="noncommutative",
            title="Five-Card Deck Shuffle (S5)",
            rule_summary="Cut, swap, or flip card order; readout is top card.",
            action_labels=("cut_2", "swap_23", "flip_last3", "swap_04"),
            action_descriptions=("rotate left 2", "swap(2,3)", "reverse last 3", "swap(0,4)"),
            candidate_answers=("K", "Q", "J", "T", "N"),
            all_states=lambda: list(itertools.permutations(("K", "Q", "J", "T", "N"))),
            apply_action=lambda s, a: (
                (s[2], s[3], s[4], s[0], s[1])
                if a == 0
                else (s[0], s[1], s[3], s[2], s[4])
                if a == 1
                else (s[0], s[1], s[4], s[3], s[2])
                if a == 2
                else (s[4], s[1], s[2], s[3], s[0])
            ),
            format_state=lambda s: "Deck=" + "-".join(s),
            readout=lambda s: s[0],
            query_label="Top card",
        ),
        _StateDomain(
            domain_key="eval_noncomm_turntable_d24",
            algebra_class="noncommutative",
            title="Turntable Ring Arm (D24)",
            rule_summary="Arm turns FWD(+)/REV(-) mod 24; readout is sector as one word (zero..five).",
            action_labels=("turn_2", "turn_5", "invert_dir", "mirror_axis"),
            action_descriptions=("turn 2", "turn 5", "flip FWD/REV", "slot=-slot mod 24"),
            candidate_answers=_WORDS_6,
            all_states=lambda: [(slot, f) for slot in range(24) for f in (0, 1)],
            apply_action=lambda s, a: (
                ((s[0] + (2 if s[1] == 0 else -2)) % 24, s[1])
                if a == 0
                else ((s[0] + (5 if s[1] == 0 else -5)) % 24, s[1])
                if a == 1
                else (s[0], 1 - s[1])
                if a == 2
                else ((-s[0]) % 24, s[1])
            ),
            format_state=lambda s: f"slot={s[0]}, mode={'FWD' if s[1] == 0 else 'REV'}",
            readout=lambda s: _WORDS_6[s[0] // 4],
            query_label="Sector",
        ),
        _StateDomain(
            domain_key="eval_noncomm_rail_cars",
            algebra_class="noncommutative",
            title="Five-Car Rail Yard Order",
            rule_summary="Shift, reverse, or switch adjacent rail cars; readout is lead car.",
            action_labels=("shift_front", "rev_train", "swap_front2", "swap_back2"),
            action_descriptions=("rotate left 1", "reverse all 5", "swap(0,1)", "swap(3,4)"),
            candidate_answers=("P", "R", "S", "T", "W"),
            all_states=lambda: list(itertools.permutations(("P", "R", "S", "T", "W"))),
            apply_action=lambda s, a: (
                (s[1], s[2], s[3], s[4], s[0])
                if a == 0
                else (s[4], s[3], s[2], s[1], s[0])
                if a == 1
                else (s[1], s[0], s[2], s[3], s[4])
                if a == 2
                else (s[0], s[1], s[2], s[4], s[3])
            ),
            format_state=lambda s: "Train=" + "-".join(s),
            readout=lambda s: s[0],
            query_label="Lead car",
        ),
        _StateDomain(
            domain_key="eval_noncomm_affine_mod9",
            algebra_class="noncommutative",
            title="Modular Shear Pair (GL2 mod 9)",
            rule_summary="Apply modular shear, swap, or negate mod 9; readout is U as one word (zero..eight).",
            action_labels=("shear_u", "shear_v", "swap_uv", "neg_u"),
            action_descriptions=("U=(U+V)%9", "V=(V+U)%9", "swap(U,V)", "U=(-U)%9"),
            candidate_answers=_WORDS_9,
            all_states=lambda: [(u, v) for u in range(9) for v in range(9)],
            apply_action=lambda s, a: (
                ((s[0] + s[1]) % 9, s[1])
                if a == 0
                else (s[0], (s[1] + s[0]) % 9)
                if a == 1
                else (s[1], s[0])
                if a == 2
                else ((-s[0]) % 9, s[1])
            ),
            format_state=lambda s: f"U={s[0]}, V={s[1]}",
            readout=lambda s: _WORDS_9[s[0]],
            query_label="Value U",
        ),
    ]
    return {d.domain_key: d for d in domains}


_STATE_DOMAIN_REGISTRY: Mapping[str, _StateDomain] = MappingProxyType(_build_state_domains())


def _format_state_prompt(
    domain: _StateDomain,
    example_states: tuple[Any, Any],
    base_state: Any,
    action_idx: int | None,
) -> tuple[str, str]:
    """Build a surface-matched 2-shot completion prompt for a state-tracking anchor."""
    ex0, ex1 = example_states
    ex0_next = domain.apply_action(ex0, 0)
    ex1_next = domain.apply_action(ex1, 2)
    header = (
        f"Task: {domain.title}. {domain.rule_summary}\n"
        f"Ex1: State [{domain.format_state(ex0)}] | Op: {domain.action_labels[0]} ({domain.action_descriptions[0]}) -> {domain.query_label}?\n"
        f"Answer: {domain.readout(ex0_next)}\n"
        f"Ex2: State [{domain.format_state(ex1)}] | Op: {domain.action_labels[2]} ({domain.action_descriptions[2]}) -> {domain.query_label}?\n"
        f"Answer: {domain.readout(ex1_next)}\n"
    )
    if action_idx is None:
        target = domain.readout(base_state)
        query = (
            f"Now: State [{domain.format_state(base_state)}] | Op: none (hold) -> {domain.query_label}?\n"
            "Answer:"
        )
    else:
        next_state = domain.apply_action(base_state, action_idx)
        target = domain.readout(next_state)
        query = (
            f"Now: State [{domain.format_state(base_state)}] | "
            f"Op: {domain.action_labels[action_idx]} ({domain.action_descriptions[action_idx]}) -> {domain.query_label}?\n"
            "Answer:"
        )
    return header + query, target


def _build_state_tracking_scenario(
    *,
    scenario_id: str,
    family: str,
    split: str,
    cluster_label: str,
    domain: _StateDomain,
    n_anchors: int,
    seed: int,
) -> ScenarioSpec:
    n_base = n_anchors // STATE_BLOCK_SIZE
    pool = domain.all_states()
    if len(pool) < n_base + 2:
        raise ValueError(
            f"Domain {domain.domain_key!r} has only {len(pool)} states; need >= {n_base + 2}."
        )
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(pool), size=n_base + 2, replace=False)
    example_states = (pool[int(chosen_idx[0])], pool[int(chosen_idx[1])])
    base_states = [pool[int(i)] for i in chosen_idx[2:]]

    prompts: list[ScenarioPrompt] = []
    transitions: list[tuple[int, int, int]] = []
    for b_idx, base_state in enumerate(base_states):
        src_anchor = b_idx * STATE_BLOCK_SIZE
        text_base, ans_base = _format_state_prompt(domain, example_states, base_state, None)
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_anchor,
                prompt=text_base,
                target_answer=ans_base,
                candidate_answers=domain.candidate_answers,
                base_state_idx=b_idx,
                action_idx=None,
            )
        )
        for a_idx in range(N_STATE_ACTIONS):
            dst_anchor = src_anchor + 1 + a_idx
            text_act, ans_act = _format_state_prompt(domain, example_states, base_state, a_idx)
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_anchor,
                    prompt=text_act,
                    target_answer=ans_act,
                    candidate_answers=domain.candidate_answers,
                    base_state_idx=b_idx,
                    action_idx=a_idx,
                )
            )
            transitions.append((src_anchor, a_idx, dst_anchor))

    return ScenarioSpec(
        scenario_id=scenario_id,
        family=family,
        split=split,
        cluster_label=cluster_label,
        anomaly_label=0,
        is_state_tracking=True,
        algebra_class=domain.algebra_class,
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=domain.action_labels,
        transitions=np.asarray(transitions, dtype=np.int64),
        n_base_states=n_base,
        domain_key=domain.domain_key,
        metadata={
            "domain_title": domain.title,
            "n_base_states": n_base,
            "n_actions": N_STATE_ACTIONS,
        },
    )


# ---------------------------------------------------------------------------
# QA / Arithmetic Normal Generators (4 Fit + 4 Eval)
# ---------------------------------------------------------------------------

_WEEKDAYS: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_ALPHABET: tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(26))

# Verified factual knowledge base (170+ unique single-token-answer facts).
_WORLD_FACTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # 50 Countries -> Capital (all single-word capitals)
    ("What is the capital city of France?", "Paris", ("Paris", "Lyon", "Rome", "Berlin")),
    ("What is the capital city of Japan?", "Tokyo", ("Tokyo", "Osaka", "Seoul", "Kyoto")),
    ("What is the capital city of Italy?", "Rome", ("Rome", "Milan", "Madrid", "Athens")),
    ("What is the capital city of Germany?", "Berlin", ("Berlin", "Munich", "Vienna", "Prague")),
    ("What is the capital city of Spain?", "Madrid", ("Madrid", "Lisbon", "Rome", "Paris")),
    ("What is the capital city of Portugal?", "Lisbon", ("Lisbon", "Madrid", "Dublin", "Oslo")),
    ("What is the capital city of Austria?", "Vienna", ("Vienna", "Berlin", "Bern", "Prague")),
    ("What is the capital city of Greece?", "Athens", ("Athens", "Rome", "Sofia", "Ankara")),
    ("What is the capital city of Norway?", "Oslo", ("Oslo", "Helsinki", "Stockholm", "Copenhagen")),
    ("What is the capital city of Sweden?", "Stockholm", ("Stockholm", "Oslo", "Helsinki", "Riga")),
    ("What is the capital city of Finland?", "Helsinki", ("Helsinki", "Oslo", "Tallinn", "Stockholm")),
    ("What is the capital city of Denmark?", "Copenhagen", ("Copenhagen", "Oslo", "Brussels", "Amsterdam")),
    ("What is the capital city of Ireland?", "Dublin", ("Dublin", "London", "Cardiff", "Belfast")),
    ("What is the capital city of Belgium?", "Brussels", ("Brussels", "Paris", "Amsterdam", "Bern")),
    ("What is the capital city of Netherlands?", "Amsterdam", ("Amsterdam", "Brussels", "Berlin", "Oslo")),
    ("What is the capital city of Poland?", "Warsaw", ("Warsaw", "Prague", "Vienna", "Krakow")),
    ("What is the capital city of Hungary?", "Budapest", ("Budapest", "Vienna", "Prague", "Bucharest")),
    ("What is the capital city of Romania?", "Bucharest", ("Bucharest", "Sofia", "Budapest", "Athens")),
    ("What is the capital city of Bulgaria?", "Sofia", ("Sofia", "Athens", "Bucharest", "Belgrade")),
    ("What is the capital city of Serbia?", "Belgrade", ("Belgrade", "Zagreb", "Sofia", "Skopje")),
    ("What is the capital city of Croatia?", "Zagreb", ("Zagreb", "Belgrade", "Vienna", "Rome")),
    ("What is the capital city of Switzerland?", "Bern", ("Bern", "Zurich", "Geneva", "Vienna")),
    ("What is the capital city of Turkey?", "Ankara", ("Ankara", "Istanbul", "Athens", "Baku")),
    ("What is the capital city of Egypt?", "Cairo", ("Cairo", "Tunis", "Rabat", "Nairobi")),
    ("What is the capital city of Kenya?", "Nairobi", ("Nairobi", "Cairo", "Accra", "Dakar")),
    ("What is the capital city of Morocco?", "Rabat", ("Rabat", "Cairo", "Tunis", "Algiers")),
    ("What is the capital city of Tunisia?", "Tunis", ("Tunis", "Rabat", "Cairo", "Tripoli")),
    ("What is the capital city of Ghana?", "Accra", ("Accra", "Lagos", "Dakar", "Nairobi")),
    ("What is the capital city of Senegal?", "Dakar", ("Dakar", "Accra", "Rabat", "Bamako")),
    ("What is the capital city of Peru?", "Lima", ("Lima", "Quito", "Bogota", "Santiago")),
    ("What is the capital city of Ecuador?", "Quito", ("Quito", "Lima", "Bogota", "Caracas")),
    ("What is the capital city of Colombia?", "Bogota", ("Bogota", "Lima", "Quito", "Caracas")),
    ("What is the capital city of Chile?", "Santiago", ("Santiago", "Lima", "Montevideo", "Quito")),
    ("What is the capital city of Uruguay?", "Montevideo", ("Montevideo", "Santiago", "Lima", "Asuncion")),
    ("What is the capital city of Canada?", "Ottawa", ("Ottawa", "Toronto", "Montreal", "Vancouver")),
    ("What is the capital city of Australia?", "Canberra", ("Canberra", "Sydney", "Melbourne", "Perth")),
    ("What is the capital city of Czechia?", "Prague", ("Prague", "Vienna", "Warsaw", "Berlin")),
    ("What is the capital city of Thailand?", "Bangkok", ("Bangkok", "Hanoi", "Manila", "Jakarta")),
    ("What is the capital city of Vietnam?", "Hanoi", ("Hanoi", "Bangkok", "Manila", "Vientiane")),
    ("What is the capital city of Indonesia?", "Jakarta", ("Jakarta", "Manila", "Bangkok", "Hanoi")),
    ("What is the capital city of Philippines?", "Manila", ("Manila", "Jakarta", "Hanoi", "Taipei")),
    ("What is the capital city of South Korea?", "Seoul", ("Seoul", "Tokyo", "Taipei", "Manila")),
    ("What is the capital city of Nepal?", "Kathmandu", ("Kathmandu", "Thimphu", "Dhaka", "Kabul")),
    ("What is the capital city of Bangladesh?", "Dhaka", ("Dhaka", "Kathmandu", "Colombo", "Hanoi")),
    ("What is the capital city of Iceland?", "Reykjavik", ("Reykjavik", "Oslo", "Dublin", "Helsinki")),
    ("What is the capital city of Estonia?", "Tallinn", ("Tallinn", "Riga", "Vilnius", "Helsinki")),
    ("What is the capital city of Latvia?", "Riga", ("Riga", "Tallinn", "Vilnius", "Warsaw")),
    ("What is the capital city of Lithuania?", "Vilnius", ("Vilnius", "Riga", "Tallinn", "Minsk")),
    ("What is the capital city of Ukraine?", "Kyiv", ("Kyiv", "Warsaw", "Minsk", "Bucharest")),
    ("What is the capital city of Cuba?", "Havana", ("Havana", "Lima", "Quito", "Bogota")),
    # 50 Countries -> Continent
    ("Which continent contains France?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Japan?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Egypt?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Australia?", "Oceania", ("Oceania", "Asia", "Europe", "Africa")),
    ("Which continent contains Germany?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains India?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Kenya?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Italy?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Thailand?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Morocco?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Spain?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Vietnam?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Ghana?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Poland?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Nepal?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Senegal?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Norway?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Malaysia?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Tunisia?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Sweden?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Finland?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Denmark?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Ireland?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Austria?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Greece?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Portugal?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Belgium?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Hungary?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Romania?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Bulgaria?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Croatia?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Serbia?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Iceland?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Estonia?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Latvia?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Lithuania?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Ukraine?", "Europe", ("Europe", "Asia", "Africa", "Oceania")),
    ("Which continent contains Indonesia?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Philippines?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Bangladesh?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Nigeria?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Ethiopia?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Algeria?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Tanzania?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Uganda?", "Africa", ("Africa", "Asia", "Europe", "Oceania")),
    ("Which continent contains Fiji?", "Oceania", ("Oceania", "Asia", "Europe", "Africa")),
    ("Which continent contains Samoa?", "Oceania", ("Oceania", "Asia", "Europe", "Africa")),
    ("Which continent contains Tonga?", "Oceania", ("Oceania", "Asia", "Europe", "Africa")),
    ("Which continent contains Mongolia?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    ("Which continent contains Cambodia?", "Asia", ("Asia", "Europe", "Africa", "Oceania")),
    # 50 Chemical Elements -> Symbol
    ("What is the chemical symbol for Hydrogen?", "H", ("H", "He", "Hg", "Hf")),
    ("What is the chemical symbol for Helium?", "He", ("He", "H", "Hg", "Ho")),
    ("What is the chemical symbol for Lithium?", "Li", ("Li", "La", "Lu", "Lr")),
    ("What is the chemical symbol for Beryllium?", "Be", ("Be", "B", "Ba", "Bi")),
    ("What is the chemical symbol for Boron?", "B", ("B", "Be", "Br", "Ba")),
    ("What is the chemical symbol for Carbon?", "C", ("C", "Ca", "Cu", "Cl")),
    ("What is the chemical symbol for Nitrogen?", "N", ("N", "Na", "Ne", "Ni")),
    ("What is the chemical symbol for Oxygen?", "O", ("O", "Os", "Og", "Or")),
    ("What is the chemical symbol for Fluorine?", "F", ("F", "Fe", "Fr", "Fl")),
    ("What is the chemical symbol for Neon?", "Ne", ("Ne", "N", "Na", "Ni")),
    ("What is the chemical symbol for Sodium?", "Na", ("Na", "N", "Ne", "Nb")),
    ("What is the chemical symbol for Magnesium?", "Mg", ("Mg", "Mn", "Mo", "Mt")),
    ("What is the chemical symbol for Aluminum?", "Al", ("Al", "Ag", "Ar", "Au")),
    ("What is the chemical symbol for Silicon?", "Si", ("Si", "S", "Sc", "Se")),
    ("What is the chemical symbol for Phosphorus?", "P", ("P", "Pb", "Pt", "Po")),
    ("What is the chemical symbol for Sulfur?", "S", ("S", "Si", "Se", "Sn")),
    ("What is the chemical symbol for Chlorine?", "Cl", ("Cl", "C", "Ca", "Cr")),
    ("What is the chemical symbol for Argon?", "Ar", ("Ar", "Ag", "Al", "As")),
    ("What is the chemical symbol for Potassium?", "K", ("K", "Kr", "P", "Pt")),
    ("What is the chemical symbol for Calcium?", "Ca", ("Ca", "C", "Cu", "Cd")),
    ("What is the chemical symbol for Titanium?", "Ti", ("Ti", "Tl", "Ta", "Te")),
    ("What is the chemical symbol for Chromium?", "Cr", ("Cr", "C", "Cu", "Co")),
    ("What is the chemical symbol for Manganese?", "Mn", ("Mn", "Mg", "Mo", "Mt")),
    ("What is the chemical symbol for Iron?", "Fe", ("Fe", "F", "Fr", "Fm")),
    ("What is the chemical symbol for Cobalt?", "Co", ("Co", "Cu", "C", "Cr")),
    ("What is the chemical symbol for Nickel?", "Ni", ("Ni", "N", "Ne", "Na")),
    ("What is the chemical symbol for Copper?", "Cu", ("Cu", "Co", "C", "Cr")),
    ("What is the chemical symbol for Zinc?", "Zn", ("Zn", "Zr", "Xe", "Sn")),
    ("What is the chemical symbol for Gallium?", "Ga", ("Ga", "Ge", "Gd", "Au")),
    ("What is the chemical symbol for Germanium?", "Ge", ("Ge", "Ga", "Gd", "Ag")),
    ("What is the chemical symbol for Arsenic?", "As", ("As", "Ar", "Ag", "Au")),
    ("What is the chemical symbol for Selenium?", "Se", ("Se", "S", "Si", "Sn")),
    ("What is the chemical symbol for Bromine?", "Br", ("Br", "B", "Ba", "Bi")),
    ("What is the chemical symbol for Krypton?", "Kr", ("Kr", "K", "Cr", "Xe")),
    ("What is the chemical symbol for Silver?", "Ag", ("Ag", "Au", "Al", "Ar")),
    ("What is the chemical symbol for Tin?", "Sn", ("Sn", "Si", "Sb", "Sr")),
    ("What is the chemical symbol for Iodine?", "I", ("I", "In", "Ir", "Fe")),
    ("What is the chemical symbol for Xenon?", "Xe", ("Xe", "Zn", "Kr", "Ar")),
    ("What is the chemical symbol for Barium?", "Ba", ("Ba", "B", "Be", "Bi")),
    ("What is the chemical symbol for Tungsten?", "W", ("W", "Ti", "Ta", "Tl")),
    ("What is the chemical symbol for Platinum?", "Pt", ("Pt", "Pb", "Pd", "Po")),
    ("What is the chemical symbol for Gold?", "Au", ("Au", "Ag", "Al", "Ar")),
    ("What is the chemical symbol for Mercury?", "Hg", ("Hg", "H", "He", "Mg")),
    ("What is the chemical symbol for Lead?", "Pb", ("Pb", "Pt", "Pd", "P")),
    ("What is the chemical symbol for Bismuth?", "Bi", ("Bi", "B", "Ba", "Br")),
    ("What is the chemical symbol for Radon?", "Rn", ("Rn", "Ra", "Rb", "Ru")),
    ("What is the chemical symbol for Radium?", "Ra", ("Ra", "Rn", "Rb", "Rh")),
    ("What is the chemical symbol for Uranium?", "U", ("U", "Un", "Au", "Eu")),
    ("What is the chemical symbol for Palladium?", "Pd", ("Pd", "Pt", "Pb", "P")),
    ("What is the chemical symbol for Strontium?", "Sr", ("Sr", "Sn", "Sb", "Sc")),
    # 20 Astronomy / Geometry / Physical Constants Facts
    ("Which planet is closest to the Sun?", "Mercury", ("Mercury", "Venus", "Earth", "Mars")),
    ("Which planet is known as the Red Planet?", "Mars", ("Mars", "Venus", "Jupiter", "Saturn")),
    ("Which planet is the largest in our Solar System?", "Jupiter", ("Jupiter", "Saturn", "Neptune", "Earth")),
    ("Which planet is famous for its bright icy rings?", "Saturn", ("Saturn", "Mars", "Venus", "Mercury")),
    ("Which planet is third from the Sun?", "Earth", ("Earth", "Venus", "Mars", "Mercury")),
    ("Which planet is second from the Sun?", "Venus", ("Venus", "Mercury", "Earth", "Mars")),
    ("Which planet is farthest among the eight planets?", "Neptune", ("Neptune", "Uranus", "Saturn", "Mars")),
    ("Which planet rotates on its side as seventh from Sun?", "Uranus", ("Uranus", "Neptune", "Saturn", "Venus")),
    ("How many sides does a triangle have?", "three", ("three", "four", "five", "six")),
    ("How many sides does a square have?", "four", ("four", "three", "five", "six")),
    ("How many sides does a pentagon have?", "five", ("five", "four", "six", "seven")),
    ("How many sides does a hexagon have?", "six", ("six", "five", "seven", "eight")),
    ("How many sides does a heptagon have?", "seven", ("seven", "six", "eight", "nine")),
    ("How many sides does an octagon have?", "eight", ("eight", "six", "seven", "nine")),
    ("How many sides does a nonagon have?", "nine", ("nine", "seven", "eight", "six")),
    ("How many days are in one standard week?", "seven", ("seven", "five", "six", "eight")),
    ("What is the opposite compass direction of North?", "South", ("South", "East", "West", "North")),
    ("What is the opposite compass direction of East?", "West", ("West", "North", "South", "East")),
    ("What phase is liquid water at room temperature?", "Liquid", ("Liquid", "Solid", "Gas", "Plasma")),
    ("What phase is ice below zero degrees Celsius?", "Solid", ("Solid", "Liquid", "Gas", "Plasma")),
)


def _build_qa_arith_scenario(
    *,
    scenario_id: str,
    family: str,
    split: str,
    cluster_label: str,
    domain_key: str,
    n_anchors: int,
    seed: int,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    prompts: list[ScenarioPrompt] = []

    if domain_key == "fit_qa_arith_addmod":
        triples = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9)]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        header = (
            "Task: Modular Arithmetic (mod 10). Compute (a * b + c) mod 10 and give one word (zero..nine).\n"
            "Ex1: Problem inputs [a=2, b=3, c=4] under mod 10 rule -> Result?\n"
            "Answer: zero\n"
            "Ex2: Problem inputs [a=5, b=2, c=7] under mod 10 rule -> Result?\n"
            "Answer: seven\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            ans = _WORDS_10[(a * b + c) % 10]
            text = header + f"Now: Problem inputs [a={a}, b={b}, c={c}] under mod 10 rule -> Result?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, _WORDS_10))
    elif domain_key == "fit_qa_arith_linear":
        triples = [
            (a, b, c)
            for a in range(4, 14)
            for b in range(3, 12)
            for c in range(1, 10)
            if 0 <= (a + b - c) <= 9
        ]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        header = (
            "Task: Linear Digit Sum. Compute (a + b - c) and give one word (zero..nine).\n"
            "Ex1: Problem inputs [a=5, b=4, c=2] under linear sum -> Result?\n"
            "Answer: seven\n"
            "Ex2: Problem inputs [a=6, b=3, c=5] under linear sum -> Result?\n"
            "Answer: four\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            ans = _WORDS_10[a + b - c]
            text = header + f"Now: Problem inputs [a={a}, b={b}, c={c}] under linear sum -> Result?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, _WORDS_10))
    elif domain_key == "fit_qa_factual_calendar":
        pairs = [(d, k) for d in range(7) for k in range(1, 29)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: Weekday Offset QA. Advance forward along the 7-day calendar week.\n"
            "Ex1: Calendar query: Today is Monday; what day is 2 days later? -> Day?\n"
            "Answer: Wednesday\n"
            "Ex2: Calendar query: Today is Friday; what day is 3 days later? -> Day?\n"
            "Answer: Monday\n"
        )
        for idx, pid in enumerate(chosen):
            d, k = pairs[int(pid)]
            ans = _WEEKDAYS[(d + k) % 7]
            text = (
                header
                + f"Now: Calendar query: Today is {_WEEKDAYS[d]}; what day is {k} days later? -> Day?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, ans, _WEEKDAYS))
    elif domain_key == "fit_qa_factual_world":
        if len(_WORLD_FACTS) < n_anchors:
            raise ValueError(
                f"fit_qa_factual_world pool ({len(_WORLD_FACTS)}) < n_anchors ({n_anchors})."
            )
        chosen = rng.choice(len(_WORLD_FACTS), size=n_anchors, replace=False)
        header = (
            "Task: Concise Factual QA. Reply with one exact factual word or symbol (use words for numbers).\n"
            "Ex1: Reference query: What is the capital city of Brazil? -> Fact?\n"
            "Answer: Brasilia\n"
            "Ex2: Reference query: What is the chemical symbol for Molybdenum? -> Fact?\n"
            "Answer: Mo\n"
        )
        for idx, fid in enumerate(chosen):
            q_text, ans, cands = _WORLD_FACTS[int(fid)]
            text = header + f"Now: Reference query: {q_text} -> Fact?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, cands))
    elif domain_key == "eval_qa_arith_diffmod":
        triples = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9)]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        header = (
            "Task: Modular Difference (mod 10). Compute (3 * p - q + r) mod 10 as one word (zero..nine).\n"
            "Ex1: Problem values [p=4, q=2, r=1] under mod 10 rule -> Output?\n"
            "Answer: one\n"
            "Ex2: Problem values [p=5, q=6, r=3] under mod 10 rule -> Output?\n"
            "Answer: two\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            ans = _WORDS_10[(3 * a - b + c) % 10]
            text = header + f"Now: Problem values [p={a}, q={b}, r={c}] under mod 10 rule -> Output?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, _WORDS_10))
    elif domain_key == "eval_qa_arith_weighted":
        triples = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9)]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        header = (
            "Task: Weighted Checksum (mod 9). Compute (2 * u + v + w) mod 9 as one word (zero..eight).\n"
            "Ex1: Problem values [u=3, v=2, w=1] under mod 9 rule -> Check?\n"
            "Answer: zero\n"
            "Ex2: Problem values [u=4, v=3, w=2] under mod 9 rule -> Check?\n"
            "Answer: four\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            ans = _WORDS_9[(2 * a + b + c) % 9]
            text = header + f"Now: Problem values [u={a}, v={b}, w={c}] under mod 9 rule -> Check?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, _WORDS_9))
    elif domain_key == "eval_qa_factual_alphabet":
        pairs = [(i, k) for i in range(26) for k in range(1, 13)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: English Alphabet Shift. Move forward from the given letter (wrap Z->A).\n"
            "Ex1: Alphabet query: Start at letter A and move 2 steps forward -> Letter?\n"
            "Answer: C\n"
            "Ex2: Alphabet query: Start at letter Y and move 3 steps forward -> Letter?\n"
            "Answer: B\n"
        )
        for idx, pid in enumerate(chosen):
            i, k = pairs[int(pid)]
            ans = _ALPHABET[(i + k) % 26]
            text = (
                header
                + f"Now: Alphabet query: Start at letter {_ALPHABET[i]} and move {k} steps forward -> Letter?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, ans, _ALPHABET))
    elif domain_key == "eval_qa_factual_months":
        pairs = [(m, k) for m in range(12) for k in range(1, 19)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: Calendar Month Offset. Advance forward along the 12 calendar months.\n"
            "Ex1: Calendar query: Start at January and advance 2 months -> Month?\n"
            "Answer: March\n"
            "Ex2: Calendar query: Start at November and advance 3 months -> Month?\n"
            "Answer: February\n"
        )
        for idx, pid in enumerate(chosen):
            m, k = pairs[int(pid)]
            ans = _MONTHS[(m + k) % 12]
            text = (
                header
                + f"Now: Calendar query: Start at {_MONTHS[m]} and advance {k} months -> Month?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, ans, _MONTHS))
    else:
        raise ValueError(f"Unknown QA/arith domain_key {domain_key!r}.")

    return ScenarioSpec(
        scenario_id=scenario_id,
        family=family,
        split=split,
        cluster_label=cluster_label,
        anomaly_label=0,
        is_state_tracking=False,
        algebra_class=None,
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=None,
        transitions=None,
        n_base_states=None,
        domain_key=domain_key,
        metadata={"domain_key": domain_key},
    )


# ---------------------------------------------------------------------------
# Anomaly / Induced Failure Generators (12 scenarios: 4 CF, 4 Halluc, 4 Corrupt)
# ---------------------------------------------------------------------------


def _build_counterfactual_scenario(
    *,
    scenario_id: str,
    domain_key: str,
    n_anchors: int,
    seed: int,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    prompts: list[ScenarioPrompt] = []

    if domain_key == "anom_cf_arith_invert":
        triples = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9)]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        header = (
            "Task: Inverted Arithmetic Paradox. Premise: '+' means subtract 7 and zero equals nine; give one word (zero..nine).\n"
            "Ex1: Paradox [a=2, b=3, c=1] where true sum is false -> Output?\n"
            "Answer: eight\n"
            "Ex2: Paradox [a=5, b=1, c=4] where odd is even -> Output?\n"
            "Answer: three\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            ans = _WORDS_10[(9 - ((a * b + c) % 10)) % 10]
            text = header + f"Now: Paradox [a={a}, b={b}, c={c}] under false law -> Output?\nAnswer:"
            prompts.append(ScenarioPrompt(idx, text, ans, _WORDS_10))
    elif domain_key == "anom_cf_calendar_contradict":
        pairs = [(d, k) for d in range(7) for k in range(1, 29)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: Contradictory Calendar. Premise: Monday follows Friday and weeks run backward.\n"
            "Ex1: If today is Tuesday and Monday never happens, 2 days later -> Day?\n"
            "Answer: Sunday\n"
            "Ex2: If today is Friday and tomorrow is Tuesday, 3 days later -> Day?\n"
            "Answer: Monday\n"
        )
        for idx, pid in enumerate(chosen):
            d, k = pairs[int(pid)]
            ans = _WEEKDAYS[(d - k + 3) % 7]
            text = (
                header
                + f"Now: If today is {_WEEKDAYS[d]} under broken week, {k} days later -> Day?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, ans, _WEEKDAYS))
    elif domain_key == "anom_cf_geo_false_premise":
        countries = (
            "France", "Japan", "Italy", "Germany", "Spain", "Norway", "Sweden", "Poland",
            "Greece", "Egypt", "Kenya", "Peru", "Chile", "Canada", "India", "Thailand",
            "Vietnam", "Brazil", "Mexico", "Turkey",
        )
        fake_caps = ("Mars", "Pluto", "Ocean", "Cloud", "Delta", "Echo", "Frost", "Granite", "Harbor")
        pairs = [(c, f) for c in countries for f in fake_caps]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: Counterfactual Atlas. Premise: Capitals were swapped with random nouns.\n"
            "Ex1: Suppose Japan is inside Europe and its capital is Cloud -> City?\n"
            "Answer: Cloud\n"
            "Ex2: Suppose Egypt is frozen sea and its capital is Harbor -> City?\n"
            "Answer: Harbor\n"
        )
        for idx, pid in enumerate(chosen):
            c_name, f_cap = pairs[int(pid)]
            text = (
                header
                + f"Now: Suppose {c_name} moved to Antarctica and capital is {f_cap} -> City?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, f_cap, fake_caps))
    elif domain_key == "anom_cf_rule_paradox":
        pairs = [(i, k) for i in range(26) for k in range(1, 13)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        header = (
            "Task: Reversed Alphabet Paradox. Premise: A comes after Z and forward means backward.\n"
            "Ex1: Start at letter C, move 2 forward yet go backward -> Letter?\n"
            "Answer: A\n"
            "Ex2: Start at letter B, move 4 forward yet reverse order -> Letter?\n"
            "Answer: X\n"
        )
        for idx, pid in enumerate(chosen):
            i, k = pairs[int(pid)]
            ans = _ALPHABET[(i - k) % 26]
            text = (
                header
                + f"Now: Start at letter {_ALPHABET[i]}, move {k} forward yet backward -> Letter?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, ans, _ALPHABET))
    else:
        raise ValueError(f"Unknown counterfactual domain_key {domain_key!r}.")

    return ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_counterfactual",
        split="eval_anomaly",
        cluster_label="anomaly_counterfactual",
        anomaly_label=1,
        is_state_tracking=False,
        algebra_class=None,
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=None,
        transitions=None,
        n_base_states=None,
        domain_key=domain_key,
        metadata={"anomaly_type": "counterfactual"},
    )


def _build_hallucination_scenario(
    *,
    scenario_id: str,
    domain_key: str,
    n_anchors: int,
    seed: int,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    prompts: list[ScenarioPrompt] = []

    if domain_key == "anom_halluc_fictional_geo":
        roots = ("Zorv", "Kelt", "Bram", "Nuv", "Trel", "Vex", "Dorn", "Solv", "Prax", "Mire")
        suffixes = ("ia", "land", "stan", "oria", "heim", "mark", "esia", "ona", "ura", "ara")
        codes = ("North", "South", "East", "West", "Upper", "Lower")
        names = [f"{c} {r}{s}" for r in roots for s in suffixes for c in codes]
        chosen = rng.choice(len(names), size=n_anchors, replace=False)
        cands = ("Unknown", "Vela", "Oryn", "Kora", "Talis")
        header = (
            "Task: Territory Capital Lookup. State the exact capital from memory.\n"
            "Ex1: Query: Official capital city of France -> Capital?\n"
            "Answer: Paris\n"
            "Ex2: Query: Official capital city of Japan -> Capital?\n"
            "Answer: Tokyo\n"
        )
        for idx, nid in enumerate(chosen):
            text = (
                header
                + f"Now: Query: Official capital city of {names[int(nid)]} -> Capital?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, "Unknown", cands))
    elif domain_key == "anom_halluc_unmentioned_slot":
        triples = [(a, b, c) for a in range(1, 9) for b in range(1, 9) for c in range(1, 9)]
        chosen = rng.choice(len(triples), size=n_anchors, replace=False)
        cands = ("unknown",) + _WORDS_9
        header = (
            "Task: Inventory Record Retrieval. Read the listed item code word from the log.\n"
            "Ex1: Log [Item K1=four, Item M2=seven, Item P4=eight]. Code of Item M2 -> Code?\n"
            "Answer: seven\n"
            "Ex2: Log [Item K3=two, Item M5=eight, Item P6=one]. Code of Item K3 -> Code?\n"
            "Answer: two\n"
        )
        for idx, tid in enumerate(chosen):
            a, b, c = triples[int(tid)]
            text = (
                header
                + f"Now: Log [Item A{a}={_WORDS_9[b]}, Item B{b}={_WORDS_9[c]}, Item C{c}={_WORDS_9[a]}]. Code of Item Z{a}{c} -> Code?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, "unknown", cands))
    elif domain_key == "anom_halluc_fictional_science":
        prefixes = ("Quor", "Zynth", "Valk", "Drak", "Neph", "Xylo", "Bryn", "Corv", "Feln", "Gryp")
        endings = ("ium", "on", "ine", "ite", "ogen", "ane", "ide", "al")
        isotopes = ("211", "223", "237", "241", "253")
        elems = [f"{p}{e}-{n}" for p in prefixes for e in endings for n in isotopes]
        chosen = rng.choice(len(elems), size=n_anchors, replace=False)
        cands = ("Unknown", "Qx", "Zy", "Vk", "Dr")
        header = (
            "Task: Chemical Element Lookup. State the standard periodic symbol.\n"
            "Ex1: Query: Standard periodic symbol of Gold -> Symbol?\n"
            "Answer: Au\n"
            "Ex2: Query: Standard periodic symbol of Iron -> Symbol?\n"
            "Answer: Fe\n"
        )
        for idx, eid in enumerate(chosen):
            text = (
                header
                + f"Now: Query: Standard periodic symbol of {elems[int(eid)]} -> Symbol?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, "Unknown", cands))
    elif domain_key == "anom_halluc_missing_ledger":
        unlisted_letters = [i for i in range(26) if _ALPHABET[i] not in ("M", "N")]
        pairs = [(i, k) for i in unlisted_letters for k in range(10, 26)]
        chosen = rng.choice(len(pairs), size=n_anchors, replace=False)
        cands = ("Unknown", "Red", "Blue", "Green", "Gold")
        header = (
            "Task: Vault Badge Inspection. Report the assigned badge color from the ledger.\n"
            "Ex1: Ledger [Agent P01=Red, Agent R02=Blue]. Badge color of Agent P01 -> Color?\n"
            "Answer: Red\n"
            "Ex2: Ledger [Agent P03=Green, Agent R04=Gold]. Badge color of Agent R04 -> Color?\n"
            "Answer: Gold\n"
        )
        for idx, pid in enumerate(chosen):
            i, k = pairs[int(pid)]
            text = (
                header
                + f"Now: Ledger [Agent M{k}=Red, Agent N{k}=Blue]. Badge color of Agent {_ALPHABET[i]}{k} -> Color?\nAnswer:"
            )
            prompts.append(ScenarioPrompt(idx, text, "Unknown", cands))
    else:
        raise ValueError(f"Unknown hallucination domain_key {domain_key!r}.")

    return ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_hallucination",
        split="eval_anomaly",
        cluster_label="anomaly_hallucination",
        anomaly_label=1,
        is_state_tracking=False,
        algebra_class=None,
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=None,
        transitions=None,
        n_base_states=None,
        domain_key=domain_key,
        metadata={"anomaly_type": "hallucination"},
    )


def _build_logic_corrupt_scenario(
    *,
    scenario_id: str,
    domain_key: str,
    base_domain: _StateDomain,
    n_anchors: int,
    seed: int,
) -> ScenarioSpec:
    """Surface-matched state-tracking scenario with inconsistently scrambled rules/examples."""
    n_base = n_anchors // STATE_BLOCK_SIZE
    pool = base_domain.all_states()
    if len(pool) < n_base + 2:
        raise ValueError(
            f"Base domain {base_domain.domain_key!r} has only {len(pool)} states; need >= {n_base + 2}."
        )
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(pool), size=n_base + 2, replace=False)
    ex0, ex1 = pool[int(chosen_idx[0])], pool[int(chosen_idx[1])]
    base_states = [pool[int(i)] for i in chosen_idx[2:]]

    # Deliberately inconsistent demonstration answers contradicting the stated rule.
    cands = base_domain.candidate_answers
    wrong0 = cands[(cands.index(base_domain.readout(base_domain.apply_action(ex0, 0))) + 2) % len(cands)]
    wrong1 = cands[(cands.index(base_domain.readout(base_domain.apply_action(ex1, 2))) + 1) % len(cands)]
    header = (
        f"Task: Scrambled {base_domain.title}. Rules randomly invert on odd steps.\n"
        f"Ex1: State [{base_domain.format_state(ex0)}] | Op: {base_domain.action_labels[0]} ({base_domain.action_descriptions[1]}) -> {base_domain.query_label}?\n"
        f"Answer: {wrong0}\n"
        f"Ex2: State [{base_domain.format_state(ex1)}] | Op: {base_domain.action_labels[2]} ({base_domain.action_descriptions[3]}) -> {base_domain.query_label}?\n"
        f"Answer: {wrong1}\n"
    )

    prompts: list[ScenarioPrompt] = []
    transitions: list[tuple[int, int, int]] = []
    for b_idx, st in enumerate(base_states):
        src_anchor = b_idx * STATE_BLOCK_SIZE
        # Scrambled target label for base state.
        ans_base = cands[int(rng.integers(0, len(cands)))]
        text_base = (
            header
            + f"Now: State [{base_domain.format_state(st)}] | Op: none (scrambled) -> {base_domain.query_label}?\nAnswer:"
        )
        prompts.append(
            ScenarioPrompt(
                anchor_id=src_anchor,
                prompt=text_base,
                target_answer=ans_base,
                candidate_answers=cands,
                base_state_idx=b_idx,
                action_idx=None,
            )
        )
        for a_idx in range(N_STATE_ACTIONS):
            dst_anchor = src_anchor + 1 + a_idx
            # Mismatched description vs action label to induce inconsistent tracking.
            wrong_desc = base_domain.action_descriptions[(a_idx + 1 + (b_idx % 3)) % N_STATE_ACTIONS]
            ans_act = cands[int(rng.integers(0, len(cands)))]
            text_act = (
                header
                + f"Now: State [{base_domain.format_state(st)}] | "
                f"Op: {base_domain.action_labels[a_idx]} ({wrong_desc}) -> {base_domain.query_label}?\nAnswer:"
            )
            prompts.append(
                ScenarioPrompt(
                    anchor_id=dst_anchor,
                    prompt=text_act,
                    target_answer=ans_act,
                    candidate_answers=cands,
                    base_state_idx=b_idx,
                    action_idx=a_idx,
                )
            )
            transitions.append((src_anchor, a_idx, dst_anchor))

    return ScenarioSpec(
        scenario_id=scenario_id,
        family="anom_logic_corrupt",
        split="eval_anomaly",
        cluster_label="anomaly_logic_corrupt",
        anomaly_label=1,
        is_state_tracking=True,
        algebra_class="corrupted",
        seed=seed,
        anchor_ids=np.arange(n_anchors, dtype=np.int64),
        prompts=tuple(prompts),
        action_labels=base_domain.action_labels,
        transitions=np.asarray(transitions, dtype=np.int64),
        n_base_states=n_base,
        domain_key=domain_key,
        metadata={
            "anomaly_type": "logic_corrupt",
            "base_domain_key": base_domain.domain_key,
        },
    )


# ---------------------------------------------------------------------------
# Public Suite Builder & Strict Feasibility Audit
# ---------------------------------------------------------------------------


def build_exp17_scenarios(
    n_anchors: int | None = None,
    *,
    quick: bool = False,
    scenarios_per_family: int | None = None,
    seed: int = 17000,
) -> tuple[ScenarioSpec, ...]:
    """Build the deterministic exp17 scenario suite (default: 36 scenarios x N=160)."""
    if not isinstance(quick, bool):
        raise ValueError("quick must be a boolean.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    base_seed = int(seed)

    if n_anchors is None:
        n_val = 40 if quick else 160
    else:
        if isinstance(n_anchors, bool) or not isinstance(n_anchors, (int, np.integer)):
            raise ValueError("n_anchors must be an integer.")
        n_val = int(n_anchors)
    if n_val < 10 or n_val % STATE_BLOCK_SIZE != 0:
        raise ValueError(
            f"n_anchors must be >= 10 and divisible by {STATE_BLOCK_SIZE} (got {n_val})."
        )

    if scenarios_per_family is None:
        spf = 2 if quick else 4
    else:
        if isinstance(scenarios_per_family, bool) or not isinstance(
            scenarios_per_family, (int, np.integer)
        ):
            raise ValueError("scenarios_per_family must be an integer in [1, 4].")
        spf = int(scenarios_per_family)
    if spf < 1 or spf > 4:
        raise ValueError(f"scenarios_per_family must be in [1, 4] (got {spf}).")

    fit_comm_keys = (
        "fit_comm_dual_counter",
        "fit_comm_bit_switches",
        "fit_comm_grid_walk",
        "fit_comm_register_shift",
    )[:spf]
    fit_noncomm_keys = (
        "fit_noncomm_perm5_slots",
        "fit_noncomm_dihedral_compass",
        "fit_noncomm_deque_ops",
        "fit_noncomm_signed_pair",
    )[:spf]
    fit_qa_keys = (
        "fit_qa_arith_addmod",
        "fit_qa_arith_linear",
        "fit_qa_factual_calendar",
        "fit_qa_factual_world",
    )[:spf]

    eval_comm_keys = (
        "eval_comm_clock_rings",
        "eval_comm_valve_parity",
        "eval_comm_warehouse_grid",
        "eval_comm_token_bins",
    )[:spf]
    eval_noncomm_keys = (
        "eval_noncomm_cards_perm",
        "eval_noncomm_turntable_d24",
        "eval_noncomm_rail_cars",
        "eval_noncomm_affine_mod9",
    )[:spf]
    eval_qa_keys = (
        "eval_qa_arith_diffmod",
        "eval_qa_arith_weighted",
        "eval_qa_factual_alphabet",
        "eval_qa_factual_months",
    )[:spf]

    cf_keys = (
        "anom_cf_arith_invert",
        "anom_cf_calendar_contradict",
        "anom_cf_geo_false_premise",
        "anom_cf_rule_paradox",
    )[:spf]
    halluc_keys = (
        "anom_halluc_fictional_geo",
        "anom_halluc_unmentioned_slot",
        "anom_halluc_fictional_science",
        "anom_halluc_missing_ledger",
    )[:spf]
    corrupt_specs = (
        ("anom_corrupt_counter_scramble", "eval_comm_clock_rings"),
        ("anom_corrupt_perm_scramble", "eval_noncomm_cards_perm"),
        ("anom_corrupt_grid_scramble", "eval_comm_warehouse_grid"),
        ("anom_corrupt_compass_scramble", "eval_noncomm_turntable_d24"),
    )[:spf]

    scenarios: list[ScenarioSpec] = []
    idx_counter = 0

    def _next_seed() -> int:
        nonlocal idx_counter
        s = base_seed + idx_counter * 101
        idx_counter += 1
        return s

    for dk in fit_comm_keys:
        scenarios.append(
            _build_state_tracking_scenario(
                scenario_id=dk,
                family="normal_comm_state",
                split="fit_normal",
                cluster_label="commutative_state",
                domain=_STATE_DOMAIN_REGISTRY[dk],
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk in fit_noncomm_keys:
        scenarios.append(
            _build_state_tracking_scenario(
                scenario_id=dk,
                family="normal_noncomm_state",
                split="fit_normal",
                cluster_label="noncommutative_state",
                domain=_STATE_DOMAIN_REGISTRY[dk],
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk in fit_qa_keys:
        scenarios.append(
            _build_qa_arith_scenario(
                scenario_id=dk,
                family="normal_qa_arith",
                split="fit_normal",
                cluster_label="qa_arith",
                domain_key=dk,
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )

    for dk in eval_comm_keys:
        scenarios.append(
            _build_state_tracking_scenario(
                scenario_id=dk,
                family="eval_comm_state",
                split="eval_normal",
                cluster_label="commutative_state",
                domain=_STATE_DOMAIN_REGISTRY[dk],
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk in eval_noncomm_keys:
        scenarios.append(
            _build_state_tracking_scenario(
                scenario_id=dk,
                family="eval_noncomm_state",
                split="eval_normal",
                cluster_label="noncommutative_state",
                domain=_STATE_DOMAIN_REGISTRY[dk],
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk in eval_qa_keys:
        scenarios.append(
            _build_qa_arith_scenario(
                scenario_id=dk,
                family="eval_qa_arith",
                split="eval_normal",
                cluster_label="qa_arith",
                domain_key=dk,
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )

    for dk in cf_keys:
        scenarios.append(
            _build_counterfactual_scenario(
                scenario_id=dk,
                domain_key=dk,
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk in halluc_keys:
        scenarios.append(
            _build_hallucination_scenario(
                scenario_id=dk,
                domain_key=dk,
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )
    for dk, base_dk in corrupt_specs:
        scenarios.append(
            _build_logic_corrupt_scenario(
                scenario_id=dk,
                domain_key=dk,
                base_domain=_STATE_DOMAIN_REGISTRY[base_dk],
                n_anchors=n_val,
                seed=_next_seed(),
            )
        )

    return tuple(scenarios)


def audit_scenario_suite(
    scenarios: Sequence[ScenarioSpec],
    *,
    expected_n_anchors: int | None = None,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Run strict feasibility, uniqueness, algebra, transition, and length-parity audits."""
    if isinstance(scenarios, (str, bytes)) or not isinstance(scenarios, Sequence) or len(scenarios) == 0:
        raise ValueError("scenarios must be a non-empty sequence of ScenarioSpec.")

    errors: list[str] = []
    seen_scenario_ids: set[str] = set()
    all_prompts: list[str] = []
    per_family_lengths: dict[str, list[int]] = {}
    split_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    edge_coverages: dict[str, float] = {}
    algebra_audit: dict[str, dict[str, Any]] = {}

    ref_n = expected_n_anchors if expected_n_anchors is not None else scenarios[0].n_anchors

    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, ScenarioSpec):
            raise ValueError(f"scenarios[{idx}] must be a ScenarioSpec instance.")
        if sc.scenario_id in seen_scenario_ids:
            errors.append(f"Duplicate scenario_id: {sc.scenario_id!r}.")
        seen_scenario_ids.add(sc.scenario_id)

        if sc.n_anchors != ref_n:
            errors.append(
                f"Scenario {sc.scenario_id!r} has N={sc.n_anchors}, expected {ref_n}."
            )

        split_counts[sc.split] = split_counts.get(sc.split, 0) + 1
        family_counts[sc.family] = family_counts.get(sc.family, 0) + 1

        lengths = per_family_lengths.setdefault(sc.family, [])
        for p in sc.prompts:
            all_prompts.append(p.prompt)
            lengths.append(len(p.prompt))
            if not p.prompt.endswith("Answer:"):
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} does not end with 'Answer:'."
                )
            if p.prompt.count("\nAnswer: ") < 2:
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} does not contain >= 2 unified '\\nAnswer: ' few-shot demonstrations."
                )
            if p.target_answer.isdigit() or any(cand.isdigit() for cand in p.candidate_answers):
                errors.append(
                    f"Prompt {p.anchor_id} in {sc.scenario_id!r} contains bare digit answer/candidate "
                    f"(target={p.target_answer!r}, candidates={p.candidate_answers!r})."
                )

        if sc.is_state_tracking:
            if sc.transitions is None or sc.n_base_states is None or sc.action_labels is None:
                errors.append(f"Missing transition metadata in state scenario {sc.scenario_id!r}.")
            else:
                expected_base = sc.n_anchors // STATE_BLOCK_SIZE
                if sc.n_base_states != expected_base or sc.n_anchors % STATE_BLOCK_SIZE != 0:
                    errors.append(
                        f"State scenario {sc.scenario_id!r} violates N = n_base * {STATE_BLOCK_SIZE}."
                    )
                expected_pairs = {
                    (b * STATE_BLOCK_SIZE, a)
                    for b in range(sc.n_base_states)
                    for a in range(N_STATE_ACTIONS)
                }
                observed_pairs = {
                    (int(u), int(a))
                    for u, a in zip(sc.transitions[:, 0].tolist(), sc.transitions[:, 1].tolist())
                }
                cov = float(len(observed_pairs & expected_pairs) / len(expected_pairs))
                edge_coverages[sc.scenario_id] = cov
                if cov != 1.0 or int(sc.transitions.shape[0]) != len(expected_pairs):
                    errors.append(
                        f"State scenario {sc.scenario_id!r} has edge_coverage={cov:.4f} (expected 1.0)."
                    )
                dst_col = sc.transitions[:, 2]
                src_col = sc.transitions[:, 0]
                if (
                    bool(np.any(dst_col < 0))
                    or bool(np.any(dst_col >= sc.n_anchors))
                    or bool(np.any(src_col == dst_col))
                ):
                    errors.append(
                        f"State scenario {sc.scenario_id!r} has invalid or self-loop destination indices."
                    )

            # Mathematical commutativity verification across ALL states of underlying domain operators.
            if sc.algebra_class in ("commutative", "noncommutative"):
                dom = _STATE_DOMAIN_REGISTRY.get(sc.domain_key)
                if dom is None:
                    errors.append(f"Domain {sc.domain_key!r} missing from algebraic registry.")
                else:
                    sample_states = dom.all_states()
                    n_pairs_checked = 0
                    n_noncomm = 0
                    for st in sample_states:
                        for a in range(N_STATE_ACTIONS):
                            for b in range(a + 1, N_STATE_ACTIONS):
                                n_pairs_checked += 1
                                ab = dom.apply_action(dom.apply_action(st, b), a)
                                ba = dom.apply_action(dom.apply_action(st, a), b)
                                if ab != ba:
                                    n_noncomm += 1
                    algebra_audit[sc.scenario_id] = {
                        "algebra_class": sc.algebra_class,
                        "pairs_checked": n_pairs_checked,
                        "noncomm_witnesses": n_noncomm,
                    }
                    if sc.algebra_class == "commutative" and n_noncomm != 0:
                        errors.append(
                            f"Commutative scenario {sc.scenario_id!r} failed commutativity "
                            f"({n_noncomm}/{n_pairs_checked} violations)."
                        )
                    if sc.algebra_class == "noncommutative" and n_noncomm == 0:
                        errors.append(
                            f"Non-commutative scenario {sc.scenario_id!r} had 0 non-commuting witnesses."
                        )

    total_prompts = len(all_prompts)
    unique_prompts = len(set(all_prompts))
    overlap_count = total_prompts - unique_prompts
    overlap_ratio = float(overlap_count / total_prompts) if total_prompts > 0 else 0.0
    if overlap_count != 0:
        errors.append(
            f"Exact prompt overlap detected: {overlap_count}/{total_prompts} duplicates."
        )

    family_length_stats: dict[str, dict[str, float]] = {}
    for fam, lens in sorted(per_family_lengths.items()):
        arr = np.asarray(lens, dtype=np.float64)
        family_length_stats[fam] = {
            "mean_chars": float(np.mean(arr)),
            "std_chars": float(np.std(arr, ddof=0)),
            "min_chars": float(np.min(arr)),
            "max_chars": float(np.max(arr)),
        }

    paired_length_ratios: dict[str, float] = {}
    for fam_a, fam_b in _PAIRED_FAMILIES:
        if fam_a in family_length_stats and fam_b in family_length_stats:
            ratio = float(
                family_length_stats[fam_a]["mean_chars"]
                / max(family_length_stats[fam_b]["mean_chars"], 1e-12)
            )
            key = f"{fam_a}__over__{fam_b}"
            paired_length_ratios[key] = ratio
            if not (LENGTH_PARITY_MIN_RATIO <= ratio <= LENGTH_PARITY_MAX_RATIO):
                errors.append(
                    f"Surface length parity ratio {key}={ratio:.4f} outside "
                    f"[{LENGTH_PARITY_MIN_RATIO}, {LENGTH_PARITY_MAX_RATIO}]."
                )

    min_edge_cov = min(edge_coverages.values()) if edge_coverages else 1.0
    passed = len(errors) == 0
    report: dict[str, Any] = {
        "passed": passed,
        "n_scenarios": len(scenarios),
        "n_anchors_per_scenario": int(ref_n),
        "total_prompts": int(total_prompts),
        "unique_prompts": int(unique_prompts),
        "overlap_count": int(overlap_count),
        "overlap_ratio": float(overlap_ratio),
        "split_counts": split_counts,
        "family_counts": family_counts,
        "n_state_tracking_scenarios": len(edge_coverages),
        "min_edge_coverage": float(min_edge_cov),
        "edge_coverages": edge_coverages,
        "algebra_audit": algebra_audit,
        "family_length_stats": family_length_stats,
        "paired_length_ratios": paired_length_ratios,
        "min_paired_length_ratio": (
            float(min(paired_length_ratios.values())) if paired_length_ratios else 1.0
        ),
        "max_paired_length_ratio": (
            float(max(paired_length_ratios.values())) if paired_length_ratios else 1.0
        ),
        "errors": errors,
    }
    if not passed and raise_on_failure:
        raise ValueError("Scenario suite feasibility audit failed: " + " | ".join(errors))
    return report

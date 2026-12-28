"""Phase U-3.5 Batch U3.5-A: Anchored OutputHead & 2-Stage Rocket Diagnostic Pilot.

Investigates the two research gaps remaining after Phase U-3 (``exp12_u3_5world_wd``):
1. **GL(32) direct plug-in gap**: compares independently trained ``free_head`` vs shared
   frozen orthogonal/tight-frame ``anchored_head`` across 4 representative universes
   (``pendulum``, ``maze``, ``modular``, ``dyck``) via:
   - Part 0: Anchored head ``scale`` diagnostic sweep (``0.5, 1.0, 2.0`` on ``seed=0``).
   - Part 1: Solo capacity parity, seed-pair linear interpolation plug-in test, unified
     4-universe Fixed-Basis LoRA Weight Diffusion (``norm_decoupled_group``, ``u3_preset``),
     6-condition 0-grad causal evaluation reporting ``probe_metric`` and ``direct_metric``
     separately, and 1/2/4-step Reflow distillation with ``v3 safetensors`` roundtrip.
2. **Discrete-domain 0-grad ceiling (2-Stage Rocket PoC)**: on ``anchored_head`` held-out
   test targets, compares 5 initializations (``reflow_4step_matched``,
   ``reflow_1step_matched``, ``matched_l2_random``, ``rewired_deg``, ``zero_init``) under
   identical LoRA-B-only TTT budgets across two independent tracks:
   - Track 2A (``sculpt_lora_from_ghost``): strictly labelless Ghost sculpting TTT.
   - Track 2B (``adapt_lora_supervised_ttt``): few-step supervised TTT on held-out
     ``(x_train, y_train)`` evaluated on strictly disjoint ``(x_eval, y_eval)``.

Usage:
    python experiments/exp13_u35a_pilot.py --quick --output-dir /tmp/exp13_u35a_pilot_quick
    python experiments/exp13_u35a_pilot.py --output-dir /tmp/exp13_u35a_pilot
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.core import (
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    assert_disjoint_anchor_sets,
    build_local_chart,
    calibrate_pair,
)
from ghost.genesis.canonical_corpus import (
    build_frozen_anchored_output_head,
    build_frozen_orthogonal_input_adapter,
    output_head_fingerprint_sha256,
)
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
    SequenceInputAdapter,
)
from ghost.genesis.lora_ttt import (
    LoRASculptTTTConfig,
    LoRASupervisedTTTConfig,
    adapt_lora_supervised_ttt,
    make_matched_l2_random_lora_weights,
    sculpt_lora_from_ghost,
)
from ghost.genesis.null_graphs import make_rewired_null_ghost
from ghost.genesis.probe import (
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
)
from ghost.genesis.weight_codec import OutputHead
from ghost.genesis.weight_diffusion import ConditionalWeightDiffusion, WeightDiffusionConfig
from ghost.runtime.device import (
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)
from ghost.worlds import (
    DyckParams,
    DyckWorld,
    MazeWorld,
    ModularArithWorld,
    PendulumWorld,
)

SCHEMA_VERSION: str = "exp13_u35a_pilot.v1"
PILOT_UNIVERSES: tuple[str, ...] = ("pendulum", "maze", "modular", "dyck")
DIAGNOSTIC_UNIVERSES: tuple[str, ...] = ("pendulum", "modular", "dyck")
SWAPPED_SOURCE_MAP: dict[str, str] = {
    "pendulum": "maze",
    "maze": "modular",
    "modular": "dyck",
    "dyck": "pendulum",
}
EVAL_CONDITIONS_ORDER: tuple[str, ...] = (
    "random_init",
    "matched",
    "swapped",
    "rewired_deg",
    "rewired_er",
    "supervised_oracle",
)
ROCKET_INIT_NAMES: tuple[str, ...] = (
    "reflow_4step_matched",
    "reflow_1step_matched",
    "matched_l2_random",
    "rewired_deg",
    "zero_init",
)

EXPECTED_TRAINABLE_PARAMS: int = 50_176
EXPECTED_LAYER_GROUPS: int = 13

DIAGNOSTIC_SCALES_FULL: tuple[float, ...] = (0.5, 1.0, 2.0)
DIAGNOSTIC_SCALES_QUICK: tuple[float, ...] = (1.0, 2.0)

CORPUS_SEEDS_FULL: tuple[int, ...] = (0, 1, 2, 3)
CORPUS_SEEDS_QUICK: tuple[int, ...] = (0, 1)
TEST_SEEDS_FULL: tuple[int, ...] = (100, 101)
TEST_SEEDS_QUICK: tuple[int, ...] = (100,)

ANCHORED_HEAD_SEED_BASE: int = 300
_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# 1. Canonical Config, Path Guards & Atomic Serialization Helpers
# ---------------------------------------------------------------------------


def make_canonical_lora_config() -> FixedBasisLoRAConfig:
    """Return the frozen U3-A.2 canonical backbone + Fixed-Basis LoRA configuration."""
    backbone_cfg = CanonicalBackboneConfig(
        d_model=64,
        nhead=4,
        dim_feedforward=192,
        n_blocks=3,
        latent_dim=32,
        n_loops=1,
        activation="gelu",
        base_init_scale=0.1,
    )
    return FixedBasisLoRAConfig(
        backbone_config=backbone_cfg,
        rank=32,
        alpha=64.0,
        backbone_seed=0,
        basis_seed=100,
    )


def validate_output_dir(
    output_dir: str | Path,
    *,
    allow_artifacts_output: bool = False,
) -> Path:
    """Reject writing under ``artifacts/`` unless ``allow_artifacts_output=True``."""
    out_path = Path(output_dir)
    if any(part.lower() == "artifacts" for part in out_path.parts) and not allow_artifacts_output:
        raise ValueError(
            f"Refusing to write outputs under 'artifacts' ({out_path}) without "
            "--allow-artifacts-output. Use /tmp/exp13_u35a_pilot or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _fsync_and_replace(tmp_path: Path, target_path: Path) -> Path:
    try:
        fd = os.open(str(tmp_path), os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(target_path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target_path


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return _fsync_and_replace(tmp_path, path)


def _atomic_save_wd(path: Path, wd: ConditionalWeightDiffusion) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        wd.save(tmp_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return _fsync_and_replace(tmp_path, path)


def serialize_ghost_graph(graph: GhostGraph) -> dict[str, Any]:
    """Serialize a ``GhostGraph`` losslessly into a JSON-compatible dictionary."""
    return {
        "world_id": str(graph.world_id),
        "anchor_ids": [int(x) for x in graph.anchor_ids.tolist()],
        "source_ids": [str(s) for s in graph.source_ids],
        "adjacency_indices": [[int(u), int(v)] for u, v in graph.adjacency_indices.tolist()],
        "edge_weights": [float(w) for w in graph.edge_weights.tolist()],
        "null_baseline_mean": float(graph.null_baseline_mean),
        "null_baseline_std": float(graph.null_baseline_std),
        "calibrated_alignment_score": float(graph.calibrated_alignment_score),
    }


def deserialize_ghost_graph(payload: Mapping[str, Any]) -> GhostGraph:
    """Reconstruct a ``GhostGraph`` from ``serialize_ghost_graph`` output."""
    return GhostGraph(
        world_id=str(payload["world_id"]),
        anchor_ids=np.asarray(payload["anchor_ids"], dtype=np.int64),
        source_ids=tuple(str(s) for s in payload["source_ids"]),
        adjacency_indices=np.asarray(payload["adjacency_indices"], dtype=np.int64),
        edge_weights=np.asarray(payload["edge_weights"], dtype=np.float32),
        null_baseline_mean=float(payload["null_baseline_mean"]),
        null_baseline_std=float(payload["null_baseline_std"]),
        calibrated_alignment_score=float(payload["calibrated_alignment_score"]),
    )


def _scalar_summary(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


# ---------------------------------------------------------------------------
# 2. Strictly 4-Way Disjoint Splits & Anchor Overlap Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UniverseSplits:
    world_id: str
    train_anchors: AnchorSet
    probe_anchors: AnchorSet
    eval_anchors: AnchorSet
    ghost_anchors: AnchorSet
    x_train: np.ndarray
    y_train: np.ndarray
    x_probe: np.ndarray
    y_probe: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    x_ghost: np.ndarray
    gt_ghost_chart: Any
    extra: dict[str, Any]


def _partition_anchor_set(
    anchors: AnchorSet,
    sizes: Mapping[str, int],
    seed: int,
) -> dict[str, AnchorSet]:
    total_needed = sum(sizes.values())
    all_ids = anchors.anchor_ids
    n_all = int(all_ids.shape[0])
    if total_needed > n_all:
        raise ValueError(
            f"Requested {total_needed} anchors across splits, but only {n_all} available."
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_all)
    out: dict[str, AnchorSet] = {}
    cursor = 0
    for name, count in sizes.items():
        raw_idx = perm[cursor : cursor + count]
        sorted_pos = raw_idx[np.argsort(all_ids[raw_idx])]
        chosen_ids = all_ids[sorted_pos]
        sliced_meta: dict[str, Any] = {}
        for mk, mv in anchors.metadata.items():
            if isinstance(mv, np.ndarray) and mv.ndim >= 1 and int(mv.shape[0]) == n_all:
                sliced_meta[mk] = mv[sorted_pos].copy()
            else:
                sliced_meta[mk] = mv
        out[name] = AnchorSet(
            world_id=anchors.world_id,
            anchor_ids=chosen_ids,
            metadata=sliced_meta,
        )
        cursor += count
    assert_disjoint_anchor_sets(out)
    return out


_WORLD_CACHE: dict[str, Any] = {}
_SPLITS_CACHE: dict[tuple[str, int], UniverseSplits] = {}


def _get_cached_world(universe: str) -> Any:
    if universe in _WORLD_CACHE:
        return _WORLD_CACHE[universe]
    if universe == "pendulum":
        world: Any = PendulumWorld()
    elif universe == "maze":
        world = MazeWorld()
    elif universe == "modular":
        world = ModularArithWorld(p=59, operation="add")
    elif universe == "dyck":
        params = DyckParams(
            mode="dyck_stack",
            n_types=2,
            max_depth=7,
            seq_len=20,
            world_seed=42,
            pool_size=3280,
            max_k=4,
            max_depth_slots=8,
        )
        world = DyckWorld(params)
    else:
        raise ValueError(f"Unknown pilot universe: {universe!r}")
    _WORLD_CACHE[universe] = world
    return world


def build_splits_for_universe(universe: str, seed: int) -> UniverseSplits:
    """Build strictly 4-way disjoint splits for one pilot universe and seed."""
    cache_key = (str(universe), int(seed))
    if cache_key in _SPLITS_CACHE:
        return _SPLITS_CACHE[cache_key]
    res = _build_splits_for_universe_uncached(universe, seed)
    _SPLITS_CACHE[cache_key] = res
    return res


def _build_splits_for_universe_uncached(universe: str, seed: int) -> UniverseSplits:
    """Uncached builder for strictly 4-way disjoint splits."""
    if universe == "pendulum":
        world = _get_cached_world("pendulum")
        pool = world.sample_anchors(2000, seed=seed + 10)
        splits = _partition_anchor_set(
            pool,
            {"train": 1200, "probe_train": 300, "eval": 300, "ghost_pool": 160},
            seed=seed + 11,
        )
        return UniverseSplits(
            world_id=world.world_id,
            train_anchors=splits["train"],
            probe_anchors=splits["probe_train"],
            eval_anchors=splits["eval"],
            ghost_anchors=splits["ghost_pool"],
            x_train=world.render_views(splits["train"])["numeric"].data.astype(np.float32),
            y_train=world.render_targets(splits["train"])["next_state"].astype(np.float32),
            x_probe=world.render_views(splits["probe_train"])["numeric"].data.astype(np.float32),
            y_probe=world.render_targets(splits["probe_train"])["next_state"].astype(np.float32),
            x_eval=world.render_views(splits["eval"])["numeric"].data.astype(np.float32),
            y_eval=world.render_targets(splits["eval"])["next_state"].astype(np.float32),
            x_ghost=world.render_views(splits["ghost_pool"])["numeric"].data.astype(np.float32),
            gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
            extra={"input_dim": 3, "output_dim": 3, "task_type": "regression"},
        )

    if universe == "maze":
        world = _get_cached_world("maze")
        splits = world.sample_disjoint_splits(
            {"train": 560, "probe_train": 150, "eval": 150, "ghost_pool": 140},
            seed=seed + 30,
        )
        assert_disjoint_anchor_sets(splits)
        return UniverseSplits(
            world_id=world.world_id,
            train_anchors=splits["train"],
            probe_anchors=splits["probe_train"],
            eval_anchors=splits["eval"],
            ghost_anchors=splits["ghost_pool"],
            x_train=world.render_views(splits["train"])["symbolic"].data.astype(np.float32),
            y_train=world.render_targets(splits["train"])["landmark_distances"].astype(np.float32),
            x_probe=world.render_views(splits["probe_train"])["symbolic"].data.astype(np.float32),
            y_probe=world.render_targets(splits["probe_train"])["landmark_distances"].astype(
                np.float32
            ),
            x_eval=world.render_views(splits["eval"])["symbolic"].data.astype(np.float32),
            y_eval=world.render_targets(splits["eval"])["landmark_distances"].astype(np.float32),
            x_ghost=world.render_views(splits["ghost_pool"])["symbolic"].data.astype(np.float32),
            gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
            extra={"input_dim": 60, "output_dim": 8, "task_type": "regression"},
        )

    if universe == "modular":
        p = 59
        world = _get_cached_world("modular")
        all_anchors = AnchorSet(
            world_id=world.world_id,
            anchor_ids=np.arange(world.n_total_pairs, dtype=np.int64),
        )
        splits = None
        y_pr = None
        for attempt in range(50):
            cand = _partition_anchor_set(
                all_anchors,
                {"train": 2000, "probe_train": 500, "eval": 500, "ghost_pool": 200},
                seed=seed + 40 + 10_000 * attempt,
            )
            cand_y = world.targets_for_anchors(cand["probe_train"]).astype(np.int64)
            if int(np.unique(cand_y).shape[0]) == p:
                splits = cand
                y_pr = cand_y
                break
        if splits is None or y_pr is None:
            raise RuntimeError(
                f"Failed to sample Modular probe_train covering all {p} classes for seed={seed}."
            )
        grid_a, grid_b = np.meshgrid(
            np.arange(p, dtype=np.int64), np.arange(p, dtype=np.int64), indexing="ij"
        )
        full_grid = np.stack([grid_a.reshape(-1), grid_b.reshape(-1)], axis=1)
        return UniverseSplits(
            world_id=world.world_id,
            train_anchors=splits["train"],
            probe_anchors=splits["probe_train"],
            eval_anchors=splits["eval"],
            ghost_anchors=splits["ghost_pool"],
            x_train=world.render_views(splits["train"])["tokens"].data.astype(np.int64),
            y_train=world.targets_for_anchors(splits["train"]).astype(np.int64),
            x_probe=world.render_views(splits["probe_train"])["tokens"].data.astype(np.int64),
            y_probe=y_pr,
            x_eval=world.render_views(splits["eval"])["tokens"].data.astype(np.int64),
            y_eval=world.targets_for_anchors(splits["eval"]).astype(np.int64),
            x_ghost=world.render_views(splits["ghost_pool"])["tokens"].data.astype(np.int64),
            gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
            extra={
                "p": p,
                "vocab_size": p,
                "seq_len": 2,
                "output_dim": p,
                "task_type": "classification",
                "full_grid": full_grid,
            },
        )

    if universe == "dyck":
        world = _get_cached_world("dyck")
        splits = world.sample_disjoint_splits(
            {"train": 1800, "probe_train": 450, "eval": 450, "ghost_pool": 200},
            seed=seed + 50,
        )
        assert_disjoint_anchor_sets(splits)
        y_tr = world.render_targets(splits["train"])["stack_slots"].astype(np.int64)
        return UniverseSplits(
            world_id=world.world_id,
            train_anchors=splits["train"],
            probe_anchors=splits["probe_train"],
            eval_anchors=splits["eval"],
            ghost_anchors=splits["ghost_pool"],
            x_train=world.get_tokens(splits["train"]).astype(np.int64),
            y_train=y_tr,
            x_probe=world.get_tokens(splits["probe_train"]).astype(np.int64),
            y_probe=world.render_targets(splits["probe_train"])["stack_slots"].astype(np.int64),
            x_eval=world.get_tokens(splits["eval"]).astype(np.int64),
            y_eval=world.render_targets(splits["eval"])["stack_slots"].astype(np.int64),
            x_ghost=world.get_tokens(splits["ghost_pool"]).astype(np.int64),
            gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
            extra={
                "n_types": 2,
                "max_depth": 7,
                "vocab_size": 9,
                "seq_len": 20,
                "n_slots": int(y_tr.shape[1]),
                "n_slot_classes": 3,
                "output_dim": int(y_tr.shape[1]) * 3,
                "task_type": "dyck_multislot",
            },
        )

    raise ValueError(f"Unknown pilot universe: {universe!r}")


def compute_canonical_train_stats(
    universes: Sequence[str],
    ref_seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Compute canonical train-only normalization stats from ``ref_seed`` (zero eval/probe leak)."""
    stats: dict[str, dict[str, Any]] = {}
    for u in universes:
        sp = build_splits_for_universe(u, ref_seed)
        if u in ("pendulum", "maze"):
            x_mean = np.mean(sp.x_train, axis=0).astype(np.float32)
            x_std = np.std(sp.x_train, axis=0, ddof=0).astype(np.float32)
            x_std = np.where(x_std < 1e-6, 1.0, x_std).astype(np.float32)
            y_mean = np.mean(sp.y_train, axis=0).astype(np.float32)
            y_std = np.std(sp.y_train, axis=0, ddof=0).astype(np.float32)
            y_std = np.where(y_std < 1e-6, 1.0, y_std).astype(np.float32)
            stats[u] = {
                "ref_seed": int(ref_seed),
                "source_split": "train",
                "x_mean": x_mean,
                "x_std": x_std,
                "y_mean": y_mean,
                "y_std": y_std,
            }
        else:
            stats[u] = {"ref_seed": int(ref_seed), "source_split": "train"}
    return stats


def compute_anchor_overlap_audit(
    test_ghost_anchors_by_u: Mapping[str, Sequence[AnchorSet]],
    corpus_ghost_anchors_by_u: Mapping[str, Sequence[AnchorSet]],
) -> dict[str, Any]:
    """Audit Ghost anchor ID overlap between held-out test targets and corpus trunks (P-2)."""
    per_u: dict[str, Any] = {}
    all_ratios: list[float] = []
    for u in PILOT_UNIVERSES:
        t_list = test_ghost_anchors_by_u.get(u, ())
        c_list = corpus_ghost_anchors_by_u.get(u, ())
        ratios: list[float] = []
        for t_anc in t_list:
            t_set = set(int(x) for x in t_anc.anchor_ids.tolist())
            denom = max(len(t_set), 1)
            for c_anc in c_list:
                c_set = set(int(x) for x in c_anc.anchor_ids.tolist())
                ratios.append(float(len(t_set.intersection(c_set)) / denom))
        all_ratios.extend(ratios)
        per_u[u] = {
            "n_test_targets": len(t_list),
            "n_corpus_trunks": len(c_list),
            "n_pairs": len(ratios),
            "mean_overlap_ratio": float(np.mean(ratios)) if ratios else 0.0,
            "max_overlap_ratio": float(np.max(ratios)) if ratios else 0.0,
            "min_overlap_ratio": float(np.min(ratios)) if ratios else 0.0,
        }
    return {
        "per_universe": per_u,
        "overall_mean_overlap_ratio": float(np.mean(all_ratios)) if all_ratios else 0.0,
        "overall_max_overlap_ratio": float(np.max(all_ratios)) if all_ratios else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Metrics, Probes & Ghost Extraction
# ---------------------------------------------------------------------------


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_modular_f_top5(
    model: LoRATrunkModel,
    full_grid: np.ndarray,
    p: int,
    runtime: ResolvedRuntime,
) -> float:
    model.eval()
    with torch.no_grad(), autocast_context(runtime, phase="spectral"):
        x_t = torch.from_numpy(full_grid).to(device=runtime.device)
        logits = to_fp32_cpu_numpy(model(x_t), name="modular_grid_logits")
    grid_logits = logits.reshape(p, p, p).astype(np.float64)
    centered = grid_logits - np.mean(grid_logits, axis=(0, 1), keepdims=True)
    fft2 = np.fft.fft2(centered, axes=(0, 1))
    power = np.sum(np.abs(fft2) ** 2, axis=2)
    power[0, 0] = 0.0
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        return 0.0
    half = (p - 1) // 2
    diag_pair = np.array(
        [float(power[k, k] + power[p - k, p - k]) for k in range(1, half + 1)],
        dtype=np.float64,
    )
    top5 = float(np.sum(np.sort(diag_pair)[-5:]))
    return float(np.clip(top5 / total_energy, 0.0, 1.0))


def _compute_dyck_metrics(
    logits_flat: np.ndarray,
    y_slots: np.ndarray,
    n_slots: int,
    n_classes: int,
) -> tuple[float, float]:
    preds = np.argmax(logits_flat.reshape(-1, n_slots, n_classes), axis=2)
    slot_acc = float(np.mean(preds == y_slots))
    exact_match = float(np.mean(np.all(preds == y_slots, axis=1)))
    return exact_match, slot_acc


def _evaluate_dyck_probe(
    z_probe: np.ndarray,
    y_probe: np.ndarray,
    z_eval: np.ndarray,
    y_eval: np.ndarray,
    n_slots: int,
    n_classes: int,
    ridge_alpha: float = 1e-2,
) -> tuple[float, float]:
    x_tr = z_probe.astype(np.float64)
    x_ev = z_eval.astype(np.float64)
    x_mean = np.mean(x_tr, axis=0, keepdims=True)
    xc_tr = x_tr - x_mean
    xc_ev = x_ev - x_mean
    reg_gram = xc_tr.T @ xc_tr + ridge_alpha * np.eye(xc_tr.shape[1], dtype=np.float64)

    eye_c = np.eye(n_classes, dtype=np.float64)
    pred_slots = np.empty_like(y_eval)
    for slot_idx in range(n_slots):
        y_oh = eye_c[y_probe[:, slot_idx]]
        y_mean = np.mean(y_oh, axis=0, keepdims=True)
        yc = y_oh - y_mean
        try:
            w = np.linalg.solve(reg_gram, xc_tr.T @ yc)
        except np.linalg.LinAlgError:
            w, _, _, _ = np.linalg.lstsq(reg_gram, xc_tr.T @ yc, rcond=None)
        scores = xc_ev @ w + y_mean
        pred_slots[:, slot_idx] = np.argmax(scores, axis=1)

    slot_acc = float(np.mean(pred_slots == y_eval))
    exact_match = float(np.mean(np.all(pred_slots == y_eval, axis=1)))
    return exact_match, slot_acc


def _build_ghost_graph_from_latent(
    world_id: str,
    body_id: str,
    ghost_anchors: AnchorSet,
    z_ghost: np.ndarray,
    gt_chart: Any,
    seed: int,
) -> GhostGraph:
    bundle = EmbeddingBundle(
        body_id=body_id,
        layer_name="latent",
        anchor_ids=ghost_anchors.anchor_ids,
        embeddings=z_ghost.astype(np.float32),
    )
    chart = build_local_chart(bundle, k=10, metric="cosine")
    cal = calibrate_pair(chart, gt_chart, n_permutations=40, seed=seed)

    edge_map: dict[tuple[int, int], list[float]] = {}
    n_nodes = chart.neighbors.shape[0]
    for i in range(n_nodes):
        for j_raw, w_raw in zip(chart.neighbors[i], chart.weights[i]):
            j = int(j_raw)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            edge_map.setdefault((a, b), []).append(float(max(w_raw, 1e-4)))

    sorted_edges = sorted(edge_map.keys())
    adj = np.asarray(sorted_edges, dtype=np.int64)
    ew = np.asarray([float(np.mean(edge_map[e])) for e in sorted_edges], dtype=np.float32)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=ghost_anchors.anchor_ids,
        source_ids=(body_id,),
        adjacency_indices=adj,
        edge_weights=ew,
        null_baseline_mean=float(cal.null_mean),
        null_baseline_std=float(max(cal.null_std, 1e-6)),
        calibrated_alignment_score=float(cal.calibrated_score),
    )


def _primary_probe_metric_name(universe: str) -> str:
    if universe in ("pendulum", "maze"):
        return "probe_r2"
    if universe == "modular":
        return "probe_acc"
    if universe == "dyck":
        return "probe_exact_match"
    raise ValueError(f"Unknown universe: {universe!r}")


def _primary_direct_metric_name(universe: str) -> str:
    if universe in ("pendulum", "maze"):
        return "val_r2"
    if universe == "modular":
        return "val_acc"
    if universe == "dyck":
        return "exact_match"
    raise ValueError(f"Unknown universe: {universe!r}")


def _extract_latent(
    model: LoRATrunkModel,
    x_np: np.ndarray,
    runtime: ResolvedRuntime,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad(), autocast_context(runtime, phase="geometry"):
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=runtime.device)
            _, feats = model.forward_with_features(xb)
            chunks.append(to_fp32_cpu_numpy(feats["latent"], name="latent"))
    return np.concatenate(chunks, axis=0)


def _extract_latent_and_pred(
    model: LoRATrunkModel,
    x_np: np.ndarray,
    runtime: ResolvedRuntime,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    lat_chunks: list[np.ndarray] = []
    out_chunks: list[np.ndarray] = []
    with torch.no_grad(), autocast_context(runtime, phase="geometry"):
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=runtime.device)
            out, feats = model.forward_with_features(xb)
            lat_chunks.append(to_fp32_cpu_numpy(feats["latent"], name="latent"))
            out_chunks.append(to_fp32_cpu_numpy(out, name="pred"))
    return np.concatenate(lat_chunks, axis=0), np.concatenate(out_chunks, axis=0)


def _compute_direct_metric_from_preds(
    universe: str,
    preds: np.ndarray,
    splits: UniverseSplits,
) -> dict[str, float]:
    if universe in ("pendulum", "maze"):
        return {"val_r2": _compute_r2(splits.y_eval, preds)}
    if universe == "modular":
        return {"val_acc": float(np.mean(np.argmax(preds, axis=1) == splits.y_eval))}
    if universe == "dyck":
        em, sa = _compute_dyck_metrics(
            preds,
            splits.y_eval,
            int(splits.extra["n_slots"]),
            int(splits.extra["n_slot_classes"]),
        )
        return {"exact_match": em, "slot_acc": sa}
    raise ValueError(f"Unknown universe: {universe!r}")


def _evaluate_trunk_zero_grad(
    universe: str,
    model: LoRATrunkModel,
    splits: UniverseSplits,
    runtime: ResolvedRuntime,
    *,
    body_id: str,
    include_modular_f_top5: bool = False,
) -> dict[str, Any]:
    """Evaluate a frozen trunk under strict 0-grad (probe_metric + direct_metric + health)."""
    model.eval()
    for p in model.parameters():
        p.grad = None

    z_probe = _extract_latent(model, splits.x_probe, runtime)
    z_eval, preds_eval = _extract_latent_and_pred(model, splits.x_eval, runtime)
    direct = _compute_direct_metric_from_preds(universe, preds_eval, splits)

    all_finite = bool(
        np.all(np.isfinite(z_probe))
        and np.all(np.isfinite(z_eval))
        and all(math.isfinite(v) for v in direct.values())
    )
    zero_grad_verified = bool(all(p.grad is None for p in model.parameters()))

    health = check_representation_health(
        EmbeddingBundle(
            body_id=body_id,
            layer_name="latent",
            anchor_ids=splits.eval_anchors.anchor_ids,
            embeddings=z_eval.astype(np.float32),
        )
    )

    out: dict[str, Any] = {
        "effective_rank": float(health.effective_rank),
        "participation_ratio": float(health.participation_ratio),
        "is_collapsed": bool(health.is_collapsed),
        "all_finite": all_finite,
        "zero_grad_verified": zero_grad_verified,
        "probe_metric_name": _primary_probe_metric_name(universe),
        "direct_metric_name": _primary_direct_metric_name(universe),
    }

    if universe in ("pendulum", "maze"):
        probe_res = evaluate_frozen_linear_probe(z_probe, splits.y_probe, z_eval, splits.y_eval)
        out["probe_metric"] = float(probe_res.r2)
        out["probe_r2"] = float(probe_res.r2)
        out["direct_metric"] = float(direct["val_r2"])
        out["val_r2"] = float(direct["val_r2"])
    elif universe == "modular":
        probe_res = evaluate_frozen_classification_probe(
            z_probe, splits.y_probe, z_eval, splits.y_eval, num_classes=int(splits.extra["p"])
        )
        out["probe_metric"] = float(probe_res.accuracy)
        out["probe_acc"] = float(probe_res.accuracy)
        out["direct_metric"] = float(direct["val_acc"])
        out["val_acc"] = float(direct["val_acc"])
        if include_modular_f_top5:
            out["f_top5"] = _compute_modular_f_top5(
                model, splits.extra["full_grid"], int(splits.extra["p"]), runtime
            )
    elif universe == "dyck":
        probe_em, probe_sa = _evaluate_dyck_probe(
            z_probe,
            splits.y_probe,
            z_eval,
            splits.y_eval,
            int(splits.extra["n_slots"]),
            int(splits.extra["n_slot_classes"]),
        )
        out["probe_metric"] = float(probe_em)
        out["probe_exact_match"] = float(probe_em)
        out["probe_slot_acc"] = float(probe_sa)
        out["direct_metric"] = float(direct["exact_match"])
        out["exact_match"] = float(direct["exact_match"])
        out["slot_acc"] = float(direct["slot_acc"])
    else:
        raise ValueError(f"Unknown universe: {universe!r}")

    if not (math.isfinite(out["probe_metric"]) and math.isfinite(out["direct_metric"])):
        out["all_finite"] = False
    return out


# ---------------------------------------------------------------------------
# 4. Model Construction, Recipes & Parallel Trunk Training
# ---------------------------------------------------------------------------


def build_training_recipe(universe: str, *, quick: bool) -> dict[str, Any]:
    """Return explicit, fully serialized optimization hyperparameters for ``universe``."""
    betas = (0.9, 0.98)
    eps = 1e-8
    eta_min = 2e-4
    if universe == "pendulum":
        return {
            "optimizer": "AdamW",
            "lr": 4e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 1e-2,
            "grad_clip_norm": 2.0,
            "batch_size": 128,
            "epochs": 4 if quick else 60,
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": eta_min,
            "scheduler": "CosineAnnealingLR",
        }
    if universe == "maze":
        return {
            "optimizer": "AdamW",
            "lr": 4e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 1e-2,
            "grad_clip_norm": 2.0,
            "batch_size": 64,
            "epochs": 5 if quick else 120,
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": eta_min,
            "scheduler": "CosineAnnealingLR",
        }
    if universe == "modular":
        hold = 12 if quick else 850
        cool = 8 if quick else 250
        return {
            "optimizer": "AdamW",
            "lr": 8e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 1.5,
            "grad_clip_norm": None,
            "batch_size": 256,
            "epochs": None,
            "hold_steps": hold,
            "cool_steps": cool,
            "total_steps_target": hold + cool,
            "eta_min": eta_min,
            "scheduler": "HoldThenCosineCooldownSteps",
            "eval_step_interval": 10 if quick else 200,
        }
    if universe == "dyck":
        return {
            "optimizer": "AdamW",
            "lr": 5e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 1e-2,
            "grad_clip_norm": 2.0,
            "batch_size": 256,
            "epochs": 3 if quick else 40,
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": eta_min,
            "scheduler": "CosineAnnealingLR",
        }
    raise ValueError(f"Unknown universe: {universe!r}")


def build_model_for_universe(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    *,
    seed: int,
    head_mode: str,
    anchored_scale: float = 1.0,
    canonical_stats: Mapping[str, Any] | None = None,
) -> tuple[LoRATrunkModel, dict[str, Any]]:
    """Construct ``LoRATrunkModel`` in either ``free_head`` or ``anchored_head`` mode."""
    if head_mode not in ("free_head", "anchored_head"):
        raise ValueError(f"head_mode must be 'free_head' or 'anchored_head' (got {head_mode!r}).")

    d_model = lora_cfg.backbone_config.d_model
    latent_dim = lora_cfg.backbone_config.latent_dim
    trunk = FixedBasisLoRATrunk(lora_cfg)
    u_idx = PILOT_UNIVERSES.index(universe)
    head_seed = ANCHORED_HEAD_SEED_BASE + u_idx

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 97 + u_idx * 13 + 7)
        if universe in ("pendulum", "maze"):
            in_dim = int(splits.extra["input_dim"])
            out_dim = int(splits.extra["output_dim"])
            adapter_seed = 200 + u_idx
            adapter = build_frozen_orthogonal_input_adapter(
                in_dim,
                d_model,
                seed=adapter_seed,
                use_input_norm=True,
            )
            if head_mode == "anchored_head" and canonical_stats is not None:
                x_mean = canonical_stats["x_mean"]
                x_std = canonical_stats["x_std"]
                y_mean = canonical_stats["y_mean"]
                y_std = canonical_stats["y_std"]
            else:
                x_mean = np.mean(splits.x_train, axis=0)
                x_std = np.std(splits.x_train, axis=0, ddof=0)
                x_std = np.where(x_std < 1e-6, 1.0, x_std)
                y_mean = np.mean(splits.y_train, axis=0)
                y_std = np.std(splits.y_train, axis=0, ddof=0)
                y_std = np.where(y_std < 1e-6, 1.0, y_std)
            adapter.set_input_stats(x_mean, x_std)

            if head_mode == "anchored_head":
                head = build_frozen_anchored_output_head(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    seed=head_seed,
                    task_type="regression",
                    use_target_norm=True,
                    scale=anchored_scale,
                )
            else:
                head = OutputHead(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    task_type="regression",
                    use_target_norm=True,
                )
            head.set_target_stats(y_mean, y_std)
            meta = {
                "adapter_type": "frozen_orthogonal_input_adapter",
                "input_dim": in_dim,
                "d_model": d_model,
                "adapter_seed": adapter_seed,
                "output_dim": out_dim,
                "task_type": "regression",
                "use_target_norm": True,
                "head_mode": head_mode,
                "head_seed": head_seed if head_mode == "anchored_head" else None,
                "anchored_scale": float(anchored_scale) if head_mode == "anchored_head" else None,
            }
            return LoRATrunkModel(adapter, trunk, head), meta

        if universe in ("modular", "dyck"):
            adapter_seed = 203 if universe == "modular" else 204
            pos_scale = 0.0 if universe == "modular" else 0.25
            out_dim = int(splits.extra["output_dim"])
            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=adapter_seed,
                pos_scale=pos_scale,
            )
            if head_mode == "anchored_head":
                head = build_frozen_anchored_output_head(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    seed=head_seed,
                    task_type="classification",
                    use_target_norm=False,
                    scale=anchored_scale,
                )
            else:
                head = OutputHead(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    task_type="classification",
                    use_target_norm=False,
                )
            meta = {
                "adapter_type": "sequence_input_adapter",
                "vocab_size": int(splits.extra["vocab_size"]),
                "d_model": d_model,
                "max_seq_len": int(splits.extra["seq_len"]),
                "adapter_seed": adapter_seed,
                "pos_scale": pos_scale,
                "output_dim": out_dim,
                "task_type": "classification",
                "use_target_norm": False,
                "head_mode": head_mode,
                "head_seed": head_seed if head_mode == "anchored_head" else None,
                "anchored_scale": float(anchored_scale) if head_mode == "anchored_head" else None,
            }
            return LoRATrunkModel(adapter, trunk, head), meta

    raise ValueError(f"Unknown universe: {universe!r}")


def _snapshot_frozen_state(
    model: LoRATrunkModel,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    frozen_params = {
        k: p.detach().cpu().clone()
        for k, p in model.named_parameters()
        if not p.requires_grad
    }
    buffers = {k: b.detach().cpu().clone() for k, b in model.named_buffers()}
    return frozen_params, buffers


def _verify_frozen_invariance(
    model: LoRATrunkModel,
    frozen_before: Mapping[str, torch.Tensor],
    buffers_before: Mapping[str, torch.Tensor],
) -> tuple[float, float, float]:
    adapter_max = 0.0
    backbone_max = 0.0
    head_max = 0.0
    cur_params = dict(model.named_parameters())
    for k, old_t in frozen_before.items():
        diff = float(torch.max(torch.abs(cur_params[k].detach().cpu() - old_t)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        elif k.startswith("output_head."):
            head_max = max(head_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    cur_bufs = dict(model.named_buffers())
    for k, old_b in buffers_before.items():
        diff = float(torch.max(torch.abs(cur_bufs[k].detach().cpu() - old_b)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        elif k.startswith("output_head."):
            head_max = max(head_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    return adapter_max, backbone_max, head_max


def _train_single_trunk(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    *,
    seed: int,
    role: str,
    head_mode: str,
    anchored_scale: float,
    canonical_stats: Mapping[str, Any] | None,
    recipe: Mapping[str, Any],
    runtime: ResolvedRuntime,
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]]:
    t_start = time.perf_counter()
    u_idx = PILOT_UNIVERSES.index(universe)
    torch_gen, _ = seed_runtime(seed * 1000 + u_idx * 31 + lora_cfg.rank)

    model, adapter_cfg = build_model_for_universe(
        universe,
        splits,
        lora_cfg,
        seed=seed,
        head_mode=head_mode,
        anchored_scale=anchored_scale,
        canonical_stats=canonical_stats,
    )
    model = model.to(device=runtime.device)

    init_lora_l2 = float(np.linalg.norm(model.pack_trunk_weights()))
    ref_backbone_fp = model.trunk.backbone_fingerprint_sha256()
    pre_head_fp = output_head_fingerprint_sha256(model.output_head)
    frozen_before, buffers_before = _snapshot_frozen_state(model)

    rand_ev = _evaluate_trunk_zero_grad(
        universe, model, splits, runtime, body_id=f"rand_{role}_{universe}_s{seed}"
    )

    lr = float(recipe["lr"])
    betas = (float(recipe["betas"][0]), float(recipe["betas"][1]))
    eps = float(recipe["eps"])
    weight_decay = float(recipe["weight_decay"])
    grad_clip_norm = None if recipe["grad_clip_norm"] is None else float(recipe["grad_clip_norm"])
    batch_size = int(recipe["batch_size"])
    eta_min = float(recipe["eta_min"])
    sched_name = str(recipe["scheduler"])
    hold_steps = int(recipe["hold_steps"])
    total_steps_target = (
        None if recipe["total_steps_target"] is None else int(recipe["total_steps_target"])
    )

    n_train = int(splits.x_train.shape[0])
    eff_bs = min(batch_size, n_train)
    if total_steps_target is not None:
        n_batches_per_ep = max(1, math.ceil(n_train / eff_bs))
        epochs = max(1, math.ceil(total_steps_target / n_batches_per_ep))
    else:
        epochs = int(recipe["epochs"])

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1), eta_min=eta_min
        )
        if sched_name == "CosineAnnealingLR"
        else None
    )

    x_tr_t = torch.from_numpy(splits.x_train).to(device=runtime.device)
    y_tr_t = torch.from_numpy(splits.y_train).to(device=runtime.device)
    if universe in ("pendulum", "maze"):
        y_mean_t = model.output_head.target_mean.to(device=runtime.device)
        y_std_t = model.output_head.target_std.to(device=runtime.device)
        y_tr_norm_t = (y_tr_t - y_mean_t) / y_std_t
    else:
        y_tr_norm_t = y_tr_t

    eval_step_interval = int(recipe.get("eval_step_interval", 250))
    t90_step: int | None = None
    peak_val_acc = 0.0
    min_post_t90_val_acc: float | None = None

    loss_initial: float | None = None
    loss_final = 0.0
    global_step = 0

    for _ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=torch_gen).to(device=runtime.device)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, eff_bs):
            if total_steps_target is not None and global_step >= total_steps_target:
                break

            if sched_name == "HoldThenCosineCooldownSteps" and total_steps_target is not None:
                step_next = global_step + 1
                if step_next > hold_steps:
                    cool_len = max(total_steps_target - hold_steps, 1)
                    frac = min(1.0, float(step_next - hold_steps) / float(cool_len))
                    lr_now = eta_min + 0.5 * (lr - eta_min) * (1.0 + math.cos(math.pi * frac))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

            idx = perm[start : start + eff_bs]
            xb = x_tr_t.index_select(0, idx)
            yb = y_tr_norm_t.index_select(0, idx)

            if universe in ("pendulum", "maze"):
                out = model.forward_normalized(xb)
                loss = F.mse_loss(out.float(), yb.float())
            elif universe == "modular":
                out = model(xb)
                loss = F.cross_entropy(out.float(), yb.long())
            else:
                out = model(xb)
                n_cls = int(splits.extra["n_slot_classes"])
                loss = F.cross_entropy(out.float().reshape(-1, n_cls), yb.long().reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm)
            optimizer.step()

            global_step += 1
            step_loss = float(loss.detach().cpu().item())
            if loss_initial is None:
                loss_initial = step_loss
            loss_final = step_loss
            ep_loss += step_loss
            n_batches += 1

            if universe == "modular" and total_steps_target is not None:
                if global_step % eval_step_interval == 0 or global_step == total_steps_target:
                    model.eval()
                    with torch.no_grad():
                        ev_out = to_fp32_cpu_numpy(
                            model(torch.from_numpy(splits.x_eval).to(device=runtime.device)),
                            name="mod_ev",
                        )
                    ev_acc = float(np.mean(np.argmax(ev_out, axis=1) == splits.y_eval))
                    if ev_acc > peak_val_acc:
                        peak_val_acc = ev_acc
                    if t90_step is None and ev_acc >= 0.90:
                        t90_step = global_step
                        min_post_t90_val_acc = ev_acc
                    elif t90_step is not None and min_post_t90_val_acc is not None:
                        min_post_t90_val_acc = min(min_post_t90_val_acc, ev_acc)
                    model.train()

        if scheduler is not None:
            scheduler.step()
        if n_batches > 0 and universe != "modular":
            loss_final = ep_loss / float(n_batches)
        if total_steps_target is not None and global_step >= total_steps_target:
            break

    model.eval()
    adapter_diff, backbone_diff, head_diff = _verify_frozen_invariance(
        model, frozen_before, buffers_before
    )
    post_backbone_fp = model.trunk.backbone_fingerprint_sha256()
    post_head_fp = output_head_fingerprint_sha256(model.output_head)

    body_id = f"{head_mode}_{role}_{universe}_seed{seed:03d}"
    eval_res = _evaluate_trunk_zero_grad(
        universe, model, splits, runtime, body_id=body_id, include_modular_f_top5=True
    )

    z_ghost = _extract_latent(model, splits.x_ghost, runtime)
    ghost_graph = _build_ghost_graph_from_latent(
        splits.world_id,
        body_id,
        splits.ghost_anchors,
        z_ghost,
        splits.gt_ghost_chart,
        seed=seed * 100 + u_idx,
    )

    final_lora_vec = model.pack_trunk_weights()
    final_lora_l2 = float(np.linalg.norm(final_lora_vec.astype(np.float64)))
    all_finite = bool(
        eval_res["all_finite"]
        and math.isfinite(final_lora_l2)
        and math.isfinite(loss_final)
        and bool(np.all(np.isfinite(final_lora_vec)))
    )

    if universe == "dyck":
        oracle_gt_random = bool(
            eval_res["direct_metric"] > rand_ev["direct_metric"]
            or eval_res["slot_acc"] > rand_ev["slot_acc"]
        )
    else:
        oracle_gt_random = bool(eval_res["direct_metric"] > rand_ev["direct_metric"])

    record: dict[str, Any] = {
        "role": role,
        "head_mode": head_mode,
        "anchored_scale": float(anchored_scale) if head_mode == "anchored_head" else None,
        "universe": universe,
        "seed": int(seed),
        "body_id": body_id,
        "trainable_param_count": int(model.trunk.build_manifest().total_params),
        "n_layer_groups": len(model.layer_group_slices()),
        "train_seconds": float(time.perf_counter() - t_start),
        "backbone_fingerprint_sha256": post_backbone_fp,
        "backbone_fingerprint_matched": bool(post_backbone_fp == ref_backbone_fp),
        "head_fingerprint_sha256": post_head_fp,
        "head_fingerprint_pre_sha256": pre_head_fp,
        "head_fingerprint_unchanged": bool(post_head_fp == pre_head_fp),
        "adapter_frozen_max_abs_diff": float(adapter_diff),
        "backbone_frozen_max_abs_diff": float(backbone_diff),
        "head_frozen_max_abs_diff": float(head_diff),
        "init_lora_l2": float(init_lora_l2),
        "final_lora_l2": float(final_lora_l2),
        "effective_rank": float(eval_res["effective_rank"]),
        "participation_ratio": float(eval_res["participation_ratio"]),
        "is_collapsed": bool(eval_res["is_collapsed"]),
        "all_finite": all_finite,
        "direct_metric_name": eval_res["direct_metric_name"],
        "direct_metric": float(eval_res["direct_metric"]),
        "probe_metric_name": eval_res["probe_metric_name"],
        "probe_metric": float(eval_res["probe_metric"]),
        "random_direct_metric": float(rand_ev["direct_metric"]),
        "random_probe_metric": float(rand_ev["probe_metric"]),
        "oracle_gt_random": oracle_gt_random,
        "initial_loss": float(loss_initial if loss_initial is not None else 0.0),
        "final_loss": float(loss_final),
        "adapter_config": adapter_cfg,
        "optimizer_hyperparams": {
            "optimizer": "AdamW",
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": weight_decay,
            "grad_clip_norm": grad_clip_norm,
            "batch_size": eff_bs,
            "epochs": epochs,
            "total_steps": global_step,
            "hold_steps": hold_steps,
            "cool_steps": int(recipe["cool_steps"]),
            "eta_min": eta_min,
            "scheduler": sched_name,
        },
        "ghost_n_anchors": int(ghost_graph.n_anchors),
        "ghost_n_edges": int(ghost_graph.n_edges),
        "ghost_calibrated_alignment": float(ghost_graph.calibrated_alignment_score),
    }
    if universe == "modular":
        record["f_top5"] = float(eval_res.get("f_top5", 0.0))
        record["t90"] = t90_step
        record["peak_val_acc"] = float(peak_val_acc)
        record["min_post_t90_val_acc"] = min_post_t90_val_acc
    elif universe == "dyck":
        record["slot_acc"] = float(eval_res["slot_acc"])
        record["probe_slot_acc"] = float(eval_res["probe_slot_acc"])
        record["random_slot_acc"] = float(rand_ev["slot_acc"])

    return model, ghost_graph, record


def _train_trunk_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level multiprocessing worker returning serializable trained trunk artifacts."""
    if int(job.get("single_thread", 1)) == 1:
        torch.set_num_threads(1)
    runtime = resolve_runtime(RuntimePrecisionConfig(device=str(job["device"]), use_bf16=False))
    lora_cfg = FixedBasisLoRAConfig.from_dict(job["lora_cfg_dict"])
    splits = build_splits_for_universe(str(job["universe"]), int(job["seed"]))
    model, ghost_graph, record = _train_single_trunk(
        str(job["universe"]),
        splits,
        lora_cfg,
        seed=int(job["seed"]),
        role=str(job["role"]),
        head_mode=str(job["head_mode"]),
        anchored_scale=float(job["anchored_scale"]),
        canonical_stats=job["canonical_stats"],
        recipe=job["recipe"],
        runtime=runtime,
    )
    head_sd_np = {
        k: v.detach().cpu().numpy().copy() for k, v in model.output_head.state_dict().items()
    }
    return {
        "key": job["key"],
        "lora_weights": model.pack_trunk_weights().astype(np.float32).copy(),
        "head_state_dict_np": head_sd_np,
        "ghost_graph_dict": serialize_ghost_graph(ghost_graph),
        "record": record,
    }


def _reconstruct_trained_item(
    worker_out: Mapping[str, Any],
    *,
    universe: str,
    seed: int,
    head_mode: str,
    anchored_scale: float,
    canonical_stats: Mapping[str, Any] | None,
    lora_cfg: FixedBasisLoRAConfig,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    splits = build_splits_for_universe(universe, seed)
    model, _ = build_model_for_universe(
        universe,
        splits,
        lora_cfg,
        seed=seed,
        head_mode=head_mode,
        anchored_scale=anchored_scale,
        canonical_stats=canonical_stats,
    )
    model.unpack_trunk_weights(np.asarray(worker_out["lora_weights"], dtype=np.float32))
    loaded_head_sd = {
        k: torch.from_numpy(np.asarray(v))
        for k, v in worker_out["head_state_dict_np"].items()
    }
    model.output_head.load_state_dict(loaded_head_sd, strict=True)
    model = model.to(device=runtime.device)
    model.eval()
    return {
        "universe": universe,
        "seed": int(seed),
        "head_mode": head_mode,
        "model": model,
        "splits": splits,
        "ghost_graph": deserialize_ghost_graph(worker_out["ghost_graph_dict"]),
        "record": dict(worker_out["record"]),
    }


def _run_training_jobs(
    jobs: Sequence[dict[str, Any]],
    *,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> dict[Any, dict[str, Any]]:
    if len(jobs) == 0:
        return {}
    # Longest-processing-time-first ordering for multi-core balance.
    priority = {"modular": 0, "dyck": 1, "maze": 2, "pendulum": 3}
    ordered = sorted(jobs, key=lambda j: (priority.get(str(j["universe"]), 9), str(j["key"])))
    results: dict[Any, dict[str, Any]] = {}
    if workers <= 1 or len(ordered) == 1:
        for job in ordered:
            j_local = dict(job)
            j_local["single_thread"] = 0
            out = _train_trunk_worker(j_local)
            results[out["key"]] = out
        return results

    if executor is not None:
        for out in executor.map(_train_trunk_worker, ordered):
            results[out["key"]] = out
        return results

    with ProcessPoolExecutor(max_workers=min(workers, len(ordered))) as local_ex:
        for out in local_ex.map(_train_trunk_worker, ordered):
            results[out["key"]] = out
    return results


# ---------------------------------------------------------------------------
# 5. Part 1 Helpers: Interpolation, 4-Universe WD, 6-Condition Eval & Reflow
# ---------------------------------------------------------------------------


def _evaluate_seed_pair_interpolation(
    corpus_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Direct GL(32) alignment probe: average corpus LoRA pairs 0.5*(B_i + B_j) and plug into test."""
    per_u: dict[str, Any] = {}
    all_direct_means: list[float] = []
    all_probe_means: list[float] = []
    all_finite = True

    for u in PILOT_UNIVERSES:
        c_vecs = [item["model"].pack_trunk_weights().astype(np.float64) for item in corpus_items_by_u[u]]
        pair_vecs: list[np.ndarray] = []
        for i in range(len(c_vecs)):
            for j in range(i + 1, len(c_vecs)):
                pair_vecs.append((0.5 * (c_vecs[i] + c_vecs[j])).astype(np.float32))

        direct_vals: list[float] = []
        probe_vals: list[float] = []
        for t_idx, t_item in enumerate(test_items_by_u[u]):
            model: LoRATrunkModel = t_item["model"]
            splits: UniverseSplits = t_item["splits"]
            orig_w = model.pack_trunk_weights()
            try:
                for p_idx, w_mid in enumerate(pair_vecs):
                    model.unpack_trunk_weights(w_mid)
                    ev = _evaluate_trunk_zero_grad(
                        u, model, splits, runtime, body_id=f"interp_{u}_t{t_idx}_p{p_idx}"
                    )
                    if not ev["all_finite"]:
                        all_finite = False
                    direct_vals.append(float(ev["direct_metric"]))
                    probe_vals.append(float(ev["probe_metric"]))
            finally:
                model.unpack_trunk_weights(orig_w)

        d_sum = _scalar_summary(direct_vals)
        p_sum = _scalar_summary(probe_vals)
        all_direct_means.append(float(d_sum["mean"]))
        all_probe_means.append(float(p_sum["mean"]))
        per_u[u] = {
            "n_pairs": len(pair_vecs),
            "n_evals": len(direct_vals),
            "interp_direct_metric": d_sum,
            "interp_probe_metric": p_sum,
        }

    return {
        "per_universe": per_u,
        "four_universe_mean_interp_direct_metric": float(np.mean(all_direct_means)),
        "four_universe_mean_interp_probe_metric": float(np.mean(all_probe_means)),
        "all_finite": bool(all_finite),
    }


def _verify_wd_safetensors_v3_roundtrip(
    wd: ConditionalWeightDiffusion,
    ckpt_path: Path,
    probe_graphs: Mapping[str, GhostGraph],
    *,
    steps: int | None = None,
    seed: int = 95_000,
) -> dict[str, Any]:
    _atomic_save_wd(ckpt_path, wd)
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
        fmt = handle.metadata().get("format")
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)

    per_u: dict[str, float] = {}
    max_diff = 0.0
    for u in PILOT_UNIVERSES:
        g = probe_graphs[u]
        w_orig = wd.sample_weights(g, seed=seed, steps=steps)
        w_rel = reloaded.sample_weights(g, seed=seed, steps=steps)
        diff = float(np.max(np.abs(w_orig - w_rel)))
        per_u[u] = diff
        max_diff = max(max_diff, diff)

    return {
        "path": str(ckpt_path),
        "format": str(fmt),
        "is_v3_format": bool(fmt == "ghost_conditional_weight_diffusion_safetensors_v3"),
        "config_matched": bool(reloaded.config == wd.config),
        "max_abs_diff": float(max_diff),
        "per_universe_max_abs_diff": per_u,
        "exact_roundtrip": bool(
            fmt == "ghost_conditional_weight_diffusion_safetensors_v3"
            and reloaded.config == wd.config
            and max_diff == 0.0
        ),
    }


def _evaluate_wd_on_test_targets(
    wd: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    *,
    condition_ghosts_by_u: Mapping[str, Sequence[GhostGraph]],
    condition_name: str,
    n_eval_samples: int,
    sample_seed_base: int,
    runtime: ResolvedRuntime,
    steps: int | None = None,
) -> dict[str, Any]:
    if wd._net is None:
        raise RuntimeError("WD velocity network is None.")
    for p in wd._net.parameters():
        p.grad = None

    per_u: dict[str, Any] = {}
    all_probe_means: list[float] = []
    all_direct_means: list[float] = []
    global_finite = True
    global_zg = True

    for u_idx, u in enumerate(PILOT_UNIVERSES):
        targets = test_items_by_u[u]
        cond_graphs = condition_ghosts_by_u[u]
        probe_vals: list[float] = []
        direct_vals: list[float] = []
        eff_ranks: list[float] = []
        l2_norms: list[float] = []
        slot_probe_vals: list[float] = []
        slot_direct_vals: list[float] = []
        any_collapsed = False
        u_finite = True
        u_zg = True

        for t_idx, (t_item, c_graph) in enumerate(zip(targets, cond_graphs)):
            model: LoRATrunkModel = t_item["model"]
            splits: UniverseSplits = t_item["splits"]
            orig_w = model.pack_trunk_weights()
            sample_seed = sample_seed_base + u_idx * 1000 + t_idx * 100
            sampled = wd.sample_weights(
                c_graph,
                seed=sample_seed,
                n_samples=n_eval_samples,
                steps=steps,
            )
            if sampled.ndim == 1:
                sampled = sampled[None, :]
            if not bool(all(p.grad is None for p in wd._net.parameters())):
                u_zg = False

            try:
                for s_idx in range(int(sampled.shape[0])):
                    w_vec = sampled[s_idx]
                    l2_val = float(np.linalg.norm(w_vec.astype(np.float64)))
                    if not (bool(np.all(np.isfinite(w_vec))) and math.isfinite(l2_val)):
                        u_finite = False
                        continue
                    model.unpack_trunk_weights(w_vec)
                    ev = _evaluate_trunk_zero_grad(
                        u, model, splits, runtime, body_id=f"{condition_name}_{u}_t{t_idx}_s{s_idx}"
                    )
                    if not ev["all_finite"]:
                        u_finite = False
                    if not ev["zero_grad_verified"]:
                        u_zg = False
                    if ev["is_collapsed"]:
                        any_collapsed = True
                    probe_vals.append(float(ev["probe_metric"]))
                    direct_vals.append(float(ev["direct_metric"]))
                    eff_ranks.append(float(ev["effective_rank"]))
                    l2_norms.append(l2_val)
                    if u == "dyck":
                        slot_probe_vals.append(float(ev["probe_slot_acc"]))
                        slot_direct_vals.append(float(ev["slot_acc"]))
            finally:
                model.unpack_trunk_weights(orig_w)

        p_sum = _scalar_summary(probe_vals)
        d_sum = _scalar_summary(direct_vals)
        all_probe_means.append(float(p_sum["mean"]))
        all_direct_means.append(float(d_sum["mean"]))
        global_finite = global_finite and u_finite
        global_zg = global_zg and u_zg

        entry: dict[str, Any] = {
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric": p_sum,
            "direct_metric": d_sum,
            "effective_rank": _scalar_summary(eff_ranks),
            "generated_lora_l2": _scalar_summary(l2_norms),
            "is_collapsed": bool(any_collapsed),
            "all_finite": bool(u_finite),
            "zero_grad_verified": bool(u_zg),
        }
        if u == "dyck":
            entry["probe_slot_acc"] = _scalar_summary(slot_probe_vals)
            entry["direct_slot_acc"] = _scalar_summary(slot_direct_vals)
        per_u[u] = entry

    return {
        "condition": condition_name,
        "per_universe": per_u,
        "four_universe_mean_probe_metric": float(np.mean(all_probe_means)),
        "four_universe_mean_direct_metric": float(np.mean(all_direct_means)),
        "all_finite": bool(global_finite),
        "zero_grad_verified": bool(global_zg),
    }


def _evaluate_6_conditions(
    wd_teacher: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, Sequence[GhostGraph]],
    rewired_er_by_u: Mapping[str, Sequence[GhostGraph]],
    *,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    matched_ghosts = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in PILOT_UNIVERSES
    }
    swapped_ghosts = {
        u: [item["ghost_graph"] for item in test_items_by_u[SWAPPED_SOURCE_MAP[u]]]
        for u in PILOT_UNIVERSES
    }

    random_per_u: dict[str, Any] = {}
    oracle_per_u: dict[str, Any] = {}
    rand_probes, rand_directs = [], []
    oracle_probes, oracle_directs = [], []
    non_wd_finite = True
    non_wd_zg = True

    for u in PILOT_UNIVERSES:
        r_p, r_d, r_rk = [], [], []
        o_p, o_d, o_rk = [], [], []
        r_col = False
        o_col = False
        u_fin = True
        u_zg = True

        for t_idx, t_item in enumerate(test_items_by_u[u]):
            model: LoRATrunkModel = t_item["model"]
            splits: UniverseSplits = t_item["splits"]
            oracle_w = model.pack_trunk_weights()

            ev_o = _evaluate_trunk_zero_grad(u, model, splits, runtime, body_id=f"oracle_{u}_{t_idx}")
            o_p.append(float(ev_o["probe_metric"]))
            o_d.append(float(ev_o["direct_metric"]))
            o_rk.append(float(ev_o["effective_rank"]))
            o_col = o_col or bool(ev_o["is_collapsed"])
            u_fin = u_fin and bool(ev_o["all_finite"])
            u_zg = u_zg and bool(ev_o["zero_grad_verified"])

            try:
                model.trunk.reset_lora_weights()
                ev_r = _evaluate_trunk_zero_grad(
                    u, model, splits, runtime, body_id=f"rand_{u}_{t_idx}"
                )
                r_p.append(float(ev_r["probe_metric"]))
                r_d.append(float(ev_r["direct_metric"]))
                r_rk.append(float(ev_r["effective_rank"]))
                r_col = r_col or bool(ev_r["is_collapsed"])
                u_fin = u_fin and bool(ev_r["all_finite"])
                u_zg = u_zg and bool(ev_r["zero_grad_verified"])
            finally:
                model.unpack_trunk_weights(oracle_w)

        rand_probes.append(float(np.mean(r_p)))
        rand_directs.append(float(np.mean(r_d)))
        oracle_probes.append(float(np.mean(o_p)))
        oracle_directs.append(float(np.mean(o_d)))
        non_wd_finite = non_wd_finite and u_fin
        non_wd_zg = non_wd_zg and u_zg

        random_per_u[u] = {
            "probe_metric": _scalar_summary(r_p),
            "direct_metric": _scalar_summary(r_d),
            "effective_rank": _scalar_summary(r_rk),
            "is_collapsed": bool(r_col),
            "all_finite": bool(u_fin),
            "zero_grad_verified": bool(u_zg),
        }
        oracle_per_u[u] = {
            "probe_metric": _scalar_summary(o_p),
            "direct_metric": _scalar_summary(o_d),
            "effective_rank": _scalar_summary(o_rk),
            "is_collapsed": bool(o_col),
            "all_finite": bool(u_fin),
            "zero_grad_verified": bool(u_zg),
        }

    wd_matched = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=matched_ghosts,
        condition_name="matched",
        n_eval_samples=n_eval_samples,
        sample_seed_base=50_000,
        runtime=runtime,
    )
    wd_swapped = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=swapped_ghosts,
        condition_name="swapped",
        n_eval_samples=n_eval_samples,
        sample_seed_base=60_000,
        runtime=runtime,
    )
    wd_rew_deg = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=rewired_deg_by_u,
        condition_name="rewired_deg",
        n_eval_samples=n_eval_samples,
        sample_seed_base=70_000,
        runtime=runtime,
    )
    wd_rew_er = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=rewired_er_by_u,
        condition_name="rewired_er",
        n_eval_samples=n_eval_samples,
        sample_seed_base=80_000,
        runtime=runtime,
    )

    by_u: dict[str, Any] = {}
    probe_wins = {
        "matched_gt_random_init": 0,
        "matched_gt_swapped": 0,
        "matched_gt_rewired_deg": 0,
        "matched_gt_rewired_er": 0,
    }
    direct_wins = {
        "matched_gt_random_init": 0,
        "matched_gt_swapped": 0,
        "matched_gt_rewired_deg": 0,
        "matched_gt_rewired_er": 0,
    }

    for u in PILOT_UNIVERSES:
        conds = {
            "random_init": random_per_u[u],
            "matched": wd_matched["per_universe"][u],
            "swapped": wd_swapped["per_universe"][u],
            "rewired_deg": wd_rew_deg["per_universe"][u],
            "rewired_er": wd_rew_er["per_universe"][u],
            "supervised_oracle": oracle_per_u[u],
        }
        pm = {k: float(v["probe_metric"]["mean"]) for k, v in conds.items()}
        dm = {k: float(v["direct_metric"]["mean"]) for k, v in conds.items()}

        p_w = {
            "matched_gt_random_init": bool(pm["matched"] > pm["random_init"]),
            "matched_gt_swapped": bool(pm["matched"] > pm["swapped"]),
            "matched_gt_rewired_deg": bool(pm["matched"] > pm["rewired_deg"]),
            "matched_gt_rewired_er": bool(pm["matched"] > pm["rewired_er"]),
        }
        d_w = {
            "matched_gt_random_init": bool(dm["matched"] > dm["random_init"]),
            "matched_gt_swapped": bool(dm["matched"] > dm["swapped"]),
            "matched_gt_rewired_deg": bool(dm["matched"] > dm["rewired_deg"]),
            "matched_gt_rewired_er": bool(dm["matched"] > dm["rewired_er"]),
        }
        for k in probe_wins:
            probe_wins[k] += int(p_w[k])
            direct_wins[k] += int(d_w[k])

        by_u[u] = {
            "swapped_source_universe": SWAPPED_SOURCE_MAP[u],
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "conditions": conds,
            "probe_wins": p_w,
            "direct_wins": d_w,
        }

    probe_wins["total_wins"] = int(sum(probe_wins.values()))
    probe_wins["total_comparisons"] = 16
    direct_wins["total_wins"] = int(sum(direct_wins.values()))
    direct_wins["total_comparisons"] = 16

    all_fin = bool(
        non_wd_finite
        and wd_matched["all_finite"]
        and wd_swapped["all_finite"]
        and wd_rew_deg["all_finite"]
        and wd_rew_er["all_finite"]
    )
    all_zg = bool(
        non_wd_zg
        and wd_matched["zero_grad_verified"]
        and wd_swapped["zero_grad_verified"]
        and wd_rew_deg["zero_grad_verified"]
        and wd_rew_er["zero_grad_verified"]
    )

    return {
        "n_eval_samples_per_target": int(n_eval_samples),
        "per_universe": by_u,
        "four_universe_means": {
            "random_init_probe": float(np.mean(rand_probes)),
            "matched_probe": float(wd_matched["four_universe_mean_probe_metric"]),
            "swapped_probe": float(wd_swapped["four_universe_mean_probe_metric"]),
            "rewired_deg_probe": float(wd_rew_deg["four_universe_mean_probe_metric"]),
            "rewired_er_probe": float(wd_rew_er["four_universe_mean_probe_metric"]),
            "supervised_oracle_probe": float(np.mean(oracle_probes)),
            "random_init_direct": float(np.mean(rand_directs)),
            "matched_direct": float(wd_matched["four_universe_mean_direct_metric"]),
            "swapped_direct": float(wd_swapped["four_universe_mean_direct_metric"]),
            "rewired_deg_direct": float(wd_rew_deg["four_universe_mean_direct_metric"]),
            "rewired_er_direct": float(wd_rew_er["four_universe_mean_direct_metric"]),
            "supervised_oracle_direct": float(np.mean(oracle_directs)),
        },
        "probe_win_counts": probe_wins,
        "direct_win_counts": direct_wins,
        "all_finite": all_fin,
        "zero_grad_verified": all_zg,
    }


def _benchmark_pure_ode_latency(
    wd: ConditionalWeightDiffusion,
    probe_graph: GhostGraph,
    *,
    steps: int,
    guidance_scale: float,
    n_samples: int = 8,
    repeats: int = 6,
) -> dict[str, Any]:
    cond_vec = wd._conditioner.transform(probe_graph)
    cond_t = (
        torch.from_numpy(np.array(cond_vec, dtype=np.float32, copy=True))
        .unsqueeze(0)
        .expand(n_samples, -1)
        .contiguous()
    )
    gen = torch.Generator(device="cpu").manual_seed(12345)
    z0 = torch.randn((n_samples, wd.latent_dim), dtype=torch.float32, generator=gen)

    _ = wd._integrate_ode(z0, cond_t, steps=steps, guidance_scale=guidance_scale)
    ode_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = wd._integrate_ode(z0, cond_t, steps=steps, guidance_scale=guidance_scale)
        ode_times.append((time.perf_counter() - t0) * 1000.0)

    uses_cfg = bool(guidance_scale != 1.0 and wd.config.cfg_dropout > 0.0)
    ode_vel_evals = int(2 * steps - 1)
    nfe = int(ode_vel_evals * (2 if uses_cfg else 1))
    return {
        "steps": int(steps),
        "n_samples": int(n_samples),
        "ode_velocity_evals": ode_vel_evals,
        "net_forward_nfe": nfe,
        "pure_ode_mean_ms": float(np.mean(ode_times)),
        "pure_ode_min_ms": float(np.min(ode_times)),
    }


def _fit_wd_and_reflow_for_head_mode(
    *,
    head_mode: str,
    corpus_items: Sequence[dict[str, Any]],
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, Sequence[GhostGraph]],
    rewired_er_by_u: Mapping[str, Sequence[GhostGraph]],
    layer_groups: Sequence[tuple[int, int]],
    models_dir: Path,
    quick: bool,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> tuple[ConditionalWeightDiffusion, ConditionalWeightDiffusion, dict[str, Any]]:
    w_corpus = np.stack(
        [item["model"].pack_trunk_weights() for item in corpus_items], axis=0
    ).astype(np.float32)
    corpus_graphs = [item["ghost_graph"] for item in corpus_items]

    wd_cfg = WeightDiffusionConfig.u3_preset(
        normalization_mode="norm_decoupled_group",
        svd_variance_threshold=0.95,
        max_latent_dim=64,
        hidden_dim=64 if quick else 128,
        n_blocks=2 if quick else 3,
        diffusion_steps=8 if quick else 32,
        epochs=10 if quick else 240,
        guidance_scale=1.2,
        cfg_delta_norm_clip=3.0,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.5,
        cond_norm_mode="block",
        seed=42,
    )
    t_wd = time.perf_counter()
    wd_teacher = ConditionalWeightDiffusion(wd_cfg)
    wd_train_res = wd_teacher.fit(
        w_corpus,
        corpus_graphs,
        layer_groups=layer_groups,
        runtime_config=runtime_cfg,
    )
    wd_train_seconds = float(time.perf_counter() - t_wd)

    probe_graphs = {u: test_items_by_u[u][0]["ghost_graph"] for u in PILOT_UNIVERSES}
    teacher_rt = _verify_wd_safetensors_v3_roundtrip(
        wd_teacher, models_dir / f"wd_teacher_{head_mode}.safetensors", probe_graphs, seed=95_000
    )

    causal_eval = _evaluate_6_conditions(
        wd_teacher,
        test_items_by_u,
        rewired_deg_by_u,
        rewired_er_by_u,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
    )

    # Reflow distillation (Teacher -> 4/2/1-step Student)
    n_pairs_per_graph = 1 if quick else 8
    distill_epochs = 10 if quick else 160
    t_rf = time.perf_counter()
    pairs = wd_teacher.generate_reflow_pairs(
        corpus_graphs, n_pairs_per_graph=n_pairs_per_graph, seed=4201
    )
    wd_student, distill_res = wd_teacher.distill_reflow(
        pairs,
        epochs=distill_epochs,
        student_steps=4,
        seed=4202,
        runtime_config=runtime_cfg,
    )
    reflow_seconds = float(time.perf_counter() - t_rf)

    student_rt = _verify_wd_safetensors_v3_roundtrip(
        wd_student,
        models_dir / f"wd_student_{head_mode}.safetensors",
        probe_graphs,
        steps=4,
        seed=96_000,
    )

    matched_ghosts = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in PILOT_UNIVERSES
    }
    bench_graph = probe_graphs["pendulum"]
    teacher_lat = _benchmark_pure_ode_latency(
        wd_teacher,
        bench_graph,
        steps=int(wd_teacher.config.diffusion_steps),
        guidance_scale=float(wd_teacher.config.guidance_scale),
        n_samples=4 if quick else 8,
        repeats=2 if quick else 6,
    )

    reflow_steps_eval: dict[str, Any] = {}
    reflow_all_finite = True
    reflow_all_zg = True
    for s_steps in (4, 2, 1):
        ev = _evaluate_wd_on_test_targets(
            wd_student,
            test_items_by_u,
            condition_ghosts_by_u=matched_ghosts,
            condition_name=f"{head_mode}_reflow_{s_steps}step",
            n_eval_samples=n_eval_samples,
            sample_seed_base=50_000,
            runtime=runtime,
            steps=s_steps,
        )
        lat = _benchmark_pure_ode_latency(
            wd_student,
            bench_graph,
            steps=s_steps,
            guidance_scale=float(wd_student.config.guidance_scale),
            n_samples=4 if quick else 8,
            repeats=2 if quick else 6,
        )
        reflow_all_finite = reflow_all_finite and bool(ev["all_finite"])
        reflow_all_zg = reflow_all_zg and bool(ev["zero_grad_verified"])
        reflow_steps_eval[f"step_{s_steps}"] = {
            "steps": int(s_steps),
            "four_universe_mean_probe_metric": float(ev["four_universe_mean_probe_metric"]),
            "four_universe_mean_direct_metric": float(ev["four_universe_mean_direct_metric"]),
            "per_universe_probe_metric": {
                u: float(ev["per_universe"][u]["probe_metric"]["mean"]) for u in PILOT_UNIVERSES
            },
            "per_universe_direct_metric": {
                u: float(ev["per_universe"][u]["direct_metric"]["mean"]) for u in PILOT_UNIVERSES
            },
            "latency": lat,
            "pure_ode_speedup_ratio": float(
                teacher_lat["pure_ode_mean_ms"] / max(lat["pure_ode_mean_ms"], 1e-6)
            ),
            "all_finite": bool(ev["all_finite"]),
            "zero_grad_verified": bool(ev["zero_grad_verified"]),
        }

    bundle = {
        "wd_config": wd_cfg.to_dict(),
        "wd_train_seconds": wd_train_seconds,
        "wd_train_result": wd_train_res.to_dict(),
        "teacher_checkpoint_roundtrip": teacher_rt,
        "causal_evaluation": causal_eval,
        "reflow": {
            "n_pairs_per_graph": int(n_pairs_per_graph),
            "distill_epochs": int(distill_epochs),
            "reflow_seconds": reflow_seconds,
            "distill_result": distill_res.to_dict(),
            "student_checkpoint_roundtrip": student_rt,
            "teacher_latency": teacher_lat,
            "student_steps_eval": reflow_steps_eval,
            "all_steps_finite": bool(reflow_all_finite),
            "all_steps_zero_grad_verified": bool(reflow_all_zg),
        },
    }
    return wd_teacher, wd_student, bundle


# ---------------------------------------------------------------------------
# 6. Part 2: 2-Stage Rocket PoC (Track 2A Labelless & Track 2B Supervised TTT)
# ---------------------------------------------------------------------------


def _make_supervised_loss_fn(universe: str, splits: UniverseSplits):
    if universe in ("pendulum", "maze"):
        def _loss_reg(model: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            y_mean = model.output_head.target_mean.to(device=yb.device, dtype=torch.float32)
            y_std = model.output_head.target_std.to(device=yb.device, dtype=torch.float32)
            yb_norm = (yb.float() - y_mean) / y_std
            out_norm = model.forward_normalized(xb)
            return F.mse_loss(out_norm.float(), yb_norm)

        return _loss_reg

    if universe == "modular":
        def _loss_mod(model: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(model(xb).float(), yb.long())

        return _loss_mod

    if universe == "dyck":
        n_cls = int(splits.extra["n_slot_classes"])

        def _loss_dyck(model: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            out = model(xb).float()
            return F.cross_entropy(out.reshape(-1, n_cls), yb.long().reshape(-1))

        return _loss_dyck

    raise ValueError(f"Unknown universe: {universe!r}")


def _aggregate_ttt_trajectories(
    per_target_runs: Sequence[Mapping[str, Any]],
    eval_steps: Sequence[int],
    *,
    universe: str,
) -> dict[str, Any]:
    step_rows: list[dict[str, Any]] = []
    for st in eval_steps:
        matched_rows = [
            row
            for run in per_target_runs
            for row in run["trajectory"]
            if int(row["step"]) == int(st)
        ]
        if not matched_rows:
            continue
        agg: dict[str, Any] = {
            "step": int(st),
            "direct_metric": float(np.mean([r["direct_metric"] for r in matched_rows])),
            "probe_metric": float(np.mean([r["probe_metric"] for r in matched_rows])),
            "effective_rank": float(np.mean([r["effective_rank"] for r in matched_rows])),
            "is_collapsed_any": bool(any(r["is_collapsed"] for r in matched_rows)),
            "delta_weight_l2": float(np.mean([r["delta_weight_l2"] for r in matched_rows])),
            "elapsed_ms": float(np.mean([r["elapsed_ms"] for r in matched_rows])),
            "loss": float(np.mean([r["loss"] for r in matched_rows])),
        }
        if universe == "modular":
            agg["f_top5"] = float(np.mean([r.get("f_top5", 0.0) for r in matched_rows]))
        elif universe == "dyck":
            agg["slot_acc"] = float(np.mean([r.get("slot_acc", 0.0) for r in matched_rows]))
            agg["probe_slot_acc"] = float(
                np.mean([r.get("probe_slot_acc", 0.0) for r in matched_rows])
            )
        step_rows.append(agg)

    return {
        "n_targets": len(per_target_runs),
        "all_finite": bool(all(r["all_finite"] for r in per_target_runs)),
        "max_frozen_non_lora_diff": float(
            max((r["frozen_non_lora_max_abs_diff"] for r in per_target_runs), default=0.0)
        ),
        "all_head_fingerprints_unchanged": bool(
            all(r["head_fingerprint_unchanged"] for r in per_target_runs)
        ),
        "mean_elapsed_ms": float(np.mean([r["elapsed_ms"] for r in per_target_runs]))
        if per_target_runs
        else 0.0,
        "mean_delta_weight_l2": float(np.mean([r["delta_weight_l2"] for r in per_target_runs]))
        if per_target_runs
        else 0.0,
        "trajectory_mean": step_rows,
        "per_target": list(per_target_runs),
    }


def _steps_to_reach_threshold(
    trajectory: Sequence[Mapping[str, Any]],
    threshold: float,
    metric_key: str = "direct_metric",
) -> int | None:
    for row in trajectory:
        if float(row[metric_key]) >= threshold:
            return int(row["step"])
    return None


def _run_rocket_ttt_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker running Track 2A & Track 2B for one (universe, target, init) job."""
    if int(job.get("single_thread", 1)) == 1:
        torch.set_num_threads(1)
    u = str(job["universe"])
    test_seed = int(job["test_seed"])
    t_idx = int(job["t_idx"])
    init_name = str(job["init_name"])
    runtime = resolve_runtime(RuntimePrecisionConfig(device=str(job["device"]), use_bf16=False))
    lora_cfg = FixedBasisLoRAConfig.from_dict(job["lora_cfg_dict"])
    splits = build_splits_for_universe(u, test_seed)
    model, _ = build_model_for_universe(
        u,
        splits,
        lora_cfg,
        seed=test_seed,
        head_mode="anchored_head",
        anchored_scale=float(job["anchored_scale"]),
        canonical_stats=job["canonical_stats"],
    )
    model = model.to(device=runtime.device)
    model.eval()
    expected_head_fp = output_head_fingerprint_sha256(model.output_head)
    matched_g = deserialize_ghost_graph(job["matched_ghost_dict"])
    w_init = np.asarray(job["w_init"], dtype=np.float32)

    sculpt_dict = dict(job["sculpt_cfg_dict"])
    sculpt_dict["betas"] = tuple(sculpt_dict["betas"])
    sculpt_dict["eval_steps"] = tuple(sculpt_dict["eval_steps"])
    sculpt_cfg = LoRASculptTTTConfig(**sculpt_dict)

    sup_dict = dict(job["sup_cfg_dict"])
    sup_dict["betas"] = tuple(sup_dict["betas"])
    sup_dict["eval_steps"] = tuple(sup_dict["eval_steps"])
    sup_cfg = LoRASupervisedTTTConfig(**sup_dict)

    loss_fn = _make_supervised_loss_fn(u, splits)

    def _make_eval_cb(track_label: str):
        def _cb(step_i: int, m: LoRATrunkModel) -> dict[str, Any]:
            ev = _evaluate_trunk_zero_grad(
                u,
                m,
                splits,
                runtime,
                body_id=f"{track_label}_{init_name}_{u}_t{t_idx}_st{step_i}",
                include_modular_f_top5=(u == "modular"),
            )
            out_cb: dict[str, Any] = {
                "direct_metric": float(ev["direct_metric"]),
                "probe_metric": float(ev["probe_metric"]),
                "effective_rank": float(ev["effective_rank"]),
                "is_collapsed": bool(ev["is_collapsed"]),
                "eval_all_finite": bool(ev["all_finite"]),
            }
            if u == "modular":
                out_cb["f_top5"] = float(ev.get("f_top5", 0.0))
            elif u == "dyck":
                out_cb["slot_acc"] = float(ev["slot_acc"])
                out_cb["probe_slot_acc"] = float(ev["probe_slot_acc"])
            return out_cb

        return _cb

    # Track 2A: strictly labelless Ghost sculpting
    model.unpack_trunk_weights(w_init)
    res_2a = sculpt_lora_from_ghost(
        model,
        splits.x_ghost,
        matched_g,
        sculpt_cfg,
        step_callback=_make_eval_cb("track2a"),
    )
    post_fp_2a = output_head_fingerprint_sha256(model.output_head)
    rec_2a = res_2a.to_dict()
    rec_2a["test_seed"] = test_seed
    rec_2a["head_fingerprint_unchanged"] = bool(post_fp_2a == expected_head_fp)

    # Track 2B: few-step supervised TTT (fresh reset to w_init)
    model.unpack_trunk_weights(w_init)
    res_2b = adapt_lora_supervised_ttt(
        model,
        splits.x_train,
        splits.y_train,
        loss_fn,
        sup_cfg,
        step_callback=_make_eval_cb("track2b"),
    )
    post_fp_2b = output_head_fingerprint_sha256(model.output_head)
    rec_2b = res_2b.to_dict()
    rec_2b["test_seed"] = test_seed
    rec_2b["head_fingerprint_unchanged"] = bool(post_fp_2b == expected_head_fp)

    return {
        "universe": u,
        "t_idx": t_idx,
        "init_name": init_name,
        "rec_2a": rec_2a,
        "rec_2b": rec_2b,
    }


def _run_part2_rocket_poc(
    *,
    wd_student_anchored: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, Sequence[GhostGraph]],
    layer_groups: Sequence[tuple[int, int]],
    lora_cfg_dict: Mapping[str, Any],
    anchored_scale: float,
    canonical_stats: Mapping[str, Mapping[str, Any]],
    quick: bool,
    runtime: ResolvedRuntime,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    ttt_steps = 20 if quick else 100
    eval_steps = (0, 10, 20) if quick else (0, 10, 25, 50, 100)
    mid_step = 10 if quick else 50
    final_step = ttt_steps

    sculpt_cfg = LoRASculptTTTConfig(
        steps=ttt_steps,
        lr=1e-3,
        weight_decay=0.0,
        temperature=0.15,
        soft_norm_c=0.5,
        var_weight=0.0,
        var_target=0.5,
        cov_weight=0.0,
        prox_weight=1e-2,
        betas=(0.9, 0.98),
        eps=1e-8,
        grad_clip_norm=2.0,
        eval_steps=eval_steps,
        seed=0,
    )
    sup_cfg = LoRASupervisedTTTConfig(
        steps=ttt_steps,
        lr=4e-3,
        weight_decay=1e-2,
        batch_size=128 if quick else 256,
        prox_weight=0.0,
        betas=(0.9, 0.98),
        eps=1e-8,
        grad_clip_norm=2.0,
        eval_steps=eval_steps,
        seed=0,
    )

    jobs: list[dict[str, Any]] = []
    for u_idx, u in enumerate(PILOT_UNIVERSES):
        for t_idx, (t_item, rew_g) in enumerate(zip(test_items_by_u[u], rewired_deg_by_u[u])):
            matched_g: GhostGraph = t_item["ghost_graph"]
            matched_g_dict = serialize_ghost_graph(matched_g)
            sample_seed = 710_000 + u_idx * 100 + t_idx
            w_reflow4 = wd_student_anchored.sample_weights(
                matched_g, seed=sample_seed, steps=4
            ).astype(np.float32)
            w_reflow1 = wd_student_anchored.sample_weights(
                matched_g, seed=sample_seed, steps=1
            ).astype(np.float32)
            w_matched_rand = make_matched_l2_random_lora_weights(
                w_reflow4,
                seed=720_000 + u_idx * 100 + t_idx,
                layer_groups=layer_groups,
            )
            w_rewired = wd_student_anchored.sample_weights(
                rew_g, seed=730_000 + u_idx * 100 + t_idx, steps=4
            ).astype(np.float32)
            w_zero = np.zeros_like(w_reflow4, dtype=np.float32)

            inits_map: dict[str, np.ndarray] = {
                "reflow_4step_matched": w_reflow4,
                "reflow_1step_matched": w_reflow1,
                "matched_l2_random": w_matched_rand,
                "rewired_deg": w_rewired,
                "zero_init": w_zero,
            }
            for init_name in ROCKET_INIT_NAMES:
                jobs.append(
                    {
                        "universe": u,
                        "t_idx": t_idx,
                        "test_seed": int(t_item["seed"]),
                        "init_name": init_name,
                        "w_init": inits_map[init_name],
                        "matched_ghost_dict": matched_g_dict,
                        "lora_cfg_dict": dict(lora_cfg_dict),
                        "anchored_scale": float(anchored_scale),
                        "canonical_stats": canonical_stats[u],
                        "sculpt_cfg_dict": sculpt_cfg.to_dict(),
                        "sup_cfg_dict": sup_cfg.to_dict(),
                        "device": str(runtime.device),
                        "single_thread": 1 if workers > 1 else 0,
                    }
                )

    # Run longest tasks (dyck) first when parallelized
    prio = {"dyck": 0, "modular": 1, "maze": 2, "pendulum": 3}
    ordered_jobs = sorted(
        jobs, key=lambda j: (prio.get(str(j["universe"]), 9), int(j["t_idx"]), str(j["init_name"]))
    )

    if workers <= 1 or len(ordered_jobs) == 1:
        worker_outputs = [_run_rocket_ttt_worker(j) for j in ordered_jobs]
    elif executor is not None:
        worker_outputs = list(executor.map(_run_rocket_ttt_worker, ordered_jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(ordered_jobs))) as local_ex:
            worker_outputs = list(local_ex.map(_run_rocket_ttt_worker, ordered_jobs))

    runs_2a: dict[str, dict[str, list[dict[str, Any]]]] = {
        u: {name: [] for name in ROCKET_INIT_NAMES} for u in PILOT_UNIVERSES
    }
    runs_2b: dict[str, dict[str, list[dict[str, Any]]]] = {
        u: {name: [] for name in ROCKET_INIT_NAMES} for u in PILOT_UNIVERSES
    }
    for out in sorted(worker_outputs, key=lambda o: (str(o["universe"]), int(o["t_idx"]), str(o["init_name"]))):
        runs_2a[str(out["universe"])][str(out["init_name"])].append(out["rec_2a"])
        runs_2b[str(out["universe"])][str(out["init_name"])].append(out["rec_2b"])

    track2a_by_u: dict[str, Any] = {}
    track2b_by_u: dict[str, Any] = {}

    for u in PILOT_UNIVERSES:
        agg_2a = {
            name: _aggregate_ttt_trajectories(runs_2a[u][name], eval_steps, universe=u)
            for name in ROCKET_INIT_NAMES
        }
        agg_2b = {
            name: _aggregate_ttt_trajectories(runs_2b[u][name], eval_steps, universe=u)
            for name in ROCKET_INIT_NAMES
        }

        def _metric_at(agg_init: Mapping[str, Any], step_q: int, key: str) -> float:
            for row in agg_init["trajectory_mean"]:
                if int(row["step"]) == int(step_q):
                    return float(row[key])
            raise RuntimeError(f"Missing step {step_q} in trajectory.")

        r4_mid_d = _metric_at(agg_2b["reflow_4step_matched"], mid_step, "direct_metric")
        r4_fin_d = _metric_at(agg_2b["reflow_4step_matched"], final_step, "direct_metric")
        r4_0_d = _metric_at(agg_2b["reflow_4step_matched"], 0, "direct_metric")
        r1_mid_d = _metric_at(agg_2b["reflow_1step_matched"], mid_step, "direct_metric")
        r1_fin_d = _metric_at(agg_2b["reflow_1step_matched"], final_step, "direct_metric")
        r1_0_d = _metric_at(agg_2b["reflow_1step_matched"], 0, "direct_metric")
        ml_mid_d = _metric_at(agg_2b["matched_l2_random"], mid_step, "direct_metric")
        ml_fin_d = _metric_at(agg_2b["matched_l2_random"], final_step, "direct_metric")
        rw_mid_d = _metric_at(agg_2b["rewired_deg"], mid_step, "direct_metric")
        rw_fin_d = _metric_at(agg_2b["rewired_deg"], final_step, "direct_metric")

        ctrl_ml_step = _steps_to_reach_threshold(
            agg_2b["matched_l2_random"]["trajectory_mean"], r4_mid_d, "direct_metric"
        )
        ctrl_rw_step = _steps_to_reach_threshold(
            agg_2b["rewired_deg"]["trajectory_mean"], r4_mid_d, "direct_metric"
        )
        speedup_vs_ml = (
            float(ctrl_ml_step / max(mid_step, 1))
            if ctrl_ml_step is not None
            else float(final_step / max(mid_step, 1))
        )
        speedup_vs_rw = (
            float(ctrl_rw_step / max(mid_step, 1))
            if ctrl_rw_step is not None
            else float(final_step / max(mid_step, 1))
        )

        track2a_by_u[u] = {
            "inits": agg_2a,
            "reflow_4step_step0_direct": _metric_at(
                agg_2a["reflow_4step_matched"], 0, "direct_metric"
            ),
            "reflow_4step_final_direct": _metric_at(
                agg_2a["reflow_4step_matched"], final_step, "direct_metric"
            ),
            "reflow_4step_step0_probe": _metric_at(
                agg_2a["reflow_4step_matched"], 0, "probe_metric"
            ),
            "reflow_4step_final_probe": _metric_at(
                agg_2a["reflow_4step_matched"], final_step, "probe_metric"
            ),
            "matched_l2_random_final_direct": _metric_at(
                agg_2a["matched_l2_random"], final_step, "direct_metric"
            ),
            "matched_l2_random_final_probe": _metric_at(
                agg_2a["matched_l2_random"], final_step, "probe_metric"
            ),
            "rewired_deg_final_direct": _metric_at(
                agg_2a["rewired_deg"], final_step, "direct_metric"
            ),
            "rewired_deg_final_probe": _metric_at(
                agg_2a["rewired_deg"], final_step, "probe_metric"
            ),
        }

        track2b_by_u[u] = {
            "inits": agg_2b,
            "summary_deltas": {
                "mid_step": int(mid_step),
                "final_step": int(final_step),
                "reflow4_gain_step0_to_final": float(r4_fin_d - r4_0_d),
                "reflow1_gain_step0_to_final": float(r1_fin_d - r1_0_d),
                "mid_reflow4_minus_matched_l2_random": float(r4_mid_d - ml_mid_d),
                "mid_reflow4_minus_rewired_deg": float(r4_mid_d - rw_mid_d),
                "final_reflow4_minus_matched_l2_random": float(r4_fin_d - ml_fin_d),
                "final_reflow4_minus_rewired_deg": float(r4_fin_d - rw_fin_d),
                "mid_reflow1_minus_matched_l2_random": float(r1_mid_d - ml_mid_d),
                "mid_reflow1_minus_rewired_deg": float(r1_mid_d - rw_mid_d),
                "final_reflow1_minus_matched_l2_random": float(r1_fin_d - ml_fin_d),
                "final_reflow1_minus_rewired_deg": float(r1_fin_d - rw_fin_d),
                "matched_l2_random_step_to_match_reflow4_mid": ctrl_ml_step,
                "rewired_deg_step_to_match_reflow4_mid": ctrl_rw_step,
                "speedup_vs_matched_l2_random": speedup_vs_ml,
                "speedup_vs_rewired": speedup_vs_rw,
            },
        }

    return {
        "ttt_steps": int(ttt_steps),
        "eval_steps": list(eval_steps),
        "mid_step": int(mid_step),
        "final_step": int(final_step),
        "track2a_config": sculpt_cfg.to_dict(),
        "track2b_config": sup_cfg.to_dict(),
        "track2a_labelless_sculpt": track2a_by_u,
        "track2b_supervised_ttt": track2b_by_u,
    }


# ---------------------------------------------------------------------------
# 7. AST Self-Check, Aggregation & Pre-Registered Gates U35A-G1..G5
# ---------------------------------------------------------------------------


def _run_ast_self_check() -> dict[str, Any]:
    genesis_dir = _REPO_ROOT / "src" / "ghost" / "genesis"
    checked_genesis = ("canonical_corpus.py", "lora_ttt.py")
    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    total_asserts = 0
    inv1_violations: list[str] = []

    for fname in checked_genesis:
        path = genesis_dir / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        total_asserts += sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
        for n in ast.walk(tree):
            mods: list[str] = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module is not None:
                mods = [n.module]
            for mod in mods:
                if any(mod == pref or mod.startswith(f"{pref}.") for pref in forbidden_prefixes):
                    inv1_violations.append(f"{fname}:{mod}")

    self_path = Path(__file__).resolve()
    self_tree = ast.parse(self_path.read_text(encoding="utf-8"), filename=str(self_path))
    script_asserts = sum(1 for n in ast.walk(self_tree) if isinstance(n, ast.Assert))
    total_asserts += script_asserts

    return {
        "genesis_files_checked": list(checked_genesis),
        "script_checked": self_path.name,
        "script_bare_assert_count": int(script_asserts),
        "bare_assert_count": int(total_asserts),
        "inv1_violations": inv1_violations,
        "inv1_pass": bool(len(inv1_violations) == 0),
        "pass": bool(total_asserts == 0 and len(inv1_violations) == 0),
    }


def _aggregate_solo_records(
    records: Sequence[Mapping[str, Any]],
    *,
    canonical_backbone_fp: str,
    head_mode: str,
) -> dict[str, Any]:
    by_u: dict[str, list[Mapping[str, Any]]] = {u: [] for u in PILOT_UNIVERSES}
    for r in records:
        by_u[str(r["universe"])].append(r)

    per_u: dict[str, Any] = {}
    for u, recs in by_u.items():
        head_fps = sorted({str(r["head_fingerprint_sha256"]) for r in recs})
        entry: dict[str, Any] = {
            "n_trunks": len(recs),
            "seeds": [int(r["seed"]) for r in recs],
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric_name": _primary_probe_metric_name(u),
            "mean_direct_metric": float(np.mean([r["direct_metric"] for r in recs])),
            "std_direct_metric": float(np.std([r["direct_metric"] for r in recs], ddof=0)),
            "mean_probe_metric": float(np.mean([r["probe_metric"] for r in recs])),
            "std_probe_metric": float(np.std([r["probe_metric"] for r in recs], ddof=0)),
            "mean_final_lora_l2": float(np.mean([r["final_lora_l2"] for r in recs])),
            "mean_effective_rank": float(np.mean([r["effective_rank"] for r in recs])),
            "any_collapsed": bool(any(r["is_collapsed"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "all_oracle_gt_random": bool(all(r["oracle_gt_random"] for r in recs)),
            "max_adapter_frozen_diff": float(max(r["adapter_frozen_max_abs_diff"] for r in recs)),
            "max_backbone_frozen_diff": float(max(r["backbone_frozen_max_abs_diff"] for r in recs)),
            "max_head_frozen_diff": float(max(r["head_frozen_max_abs_diff"] for r in recs)),
            "all_backbone_fp_matched": bool(
                all(
                    r["backbone_fingerprint_sha256"] == canonical_backbone_fp
                    and r["backbone_fingerprint_matched"]
                    for r in recs
                )
            ),
            "unique_head_fingerprints": head_fps,
            "single_shared_head_fingerprint": bool(len(head_fps) == 1),
            "all_head_fp_unchanged": bool(all(r["head_fingerprint_unchanged"] for r in recs)),
            "head_fingerprint_sha256": head_fps[0] if len(head_fps) == 1 else None,
        }
        if u == "modular":
            entry["mean_f_top5"] = float(np.mean([r.get("f_top5", 0.0) for r in recs]))
            entry["t90_per_seed"] = [r.get("t90") for r in recs]
        elif u == "dyck":
            entry["mean_slot_acc"] = float(np.mean([r.get("slot_acc", 0.0) for r in recs]))
            entry["mean_probe_slot_acc"] = float(
                np.mean([r.get("probe_slot_acc", 0.0) for r in recs])
            )
        per_u[u] = entry

    all_frozen_ok = bool(
        all(
            per_u[u]["all_backbone_fp_matched"]
            and per_u[u]["max_adapter_frozen_diff"] == 0.0
            and per_u[u]["max_backbone_frozen_diff"] == 0.0
            and (
                head_mode != "anchored_head"
                or (
                    per_u[u]["max_head_frozen_diff"] == 0.0
                    and per_u[u]["single_shared_head_fingerprint"]
                    and per_u[u]["all_head_fp_unchanged"]
                )
            )
            for u in PILOT_UNIVERSES
        )
    )
    return {
        "head_mode": head_mode,
        "n_total_trunks": len(records),
        "all_frozen_exact": all_frozen_ok,
        "all_finite": bool(all(per_u[u]["all_finite"] for u in PILOT_UNIVERSES)),
        "all_oracle_gt_random": bool(all(per_u[u]["all_oracle_gt_random"] for u in PILOT_UNIVERSES)),
        "per_universe": per_u,
        "runs": list(records),
    }


def evaluate_u35a_gates(
    *,
    ast_check: Mapping[str, Any],
    part1_free: Mapping[str, Any],
    part1_anchored: Mapping[str, Any],
    part2_rocket: Mapping[str, Any],
) -> dict[str, Any]:
    """Mechanically evaluate pre-registered gates ``U35A-G1..G5`` without relaxing thresholds."""
    # U35A-G1: Contract, AST & Frozen Integrity
    t2a = part2_rocket["track2a_labelless_sculpt"]
    t2b = part2_rocket["track2b_supervised_ttt"]

    ttt_frozen_exact = True
    ttt_all_finite = True
    for u in PILOT_UNIVERSES:
        for init_name in ROCKET_INIT_NAMES:
            r2a = t2a[u]["inits"][init_name]
            r2b = t2b[u]["inits"][init_name]
            if (
                float(r2a["max_frozen_non_lora_diff"]) != 0.0
                or float(r2b["max_frozen_non_lora_diff"]) != 0.0
                or not bool(r2a["all_head_fingerprints_unchanged"])
                or not bool(r2b["all_head_fingerprints_unchanged"])
            ):
                ttt_frozen_exact = False
            if not (bool(r2a["all_finite"]) and bool(r2b["all_finite"])):
                ttt_all_finite = False

    wd_rt_exact = bool(
        part1_free["wd_reflow"]["teacher_checkpoint_roundtrip"]["exact_roundtrip"]
        and part1_free["wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["exact_roundtrip"]
        and part1_anchored["wd_reflow"]["teacher_checkpoint_roundtrip"]["exact_roundtrip"]
        and part1_anchored["wd_reflow"]["reflow"]["student_checkpoint_roundtrip"]["exact_roundtrip"]
    )
    all_finite_global = bool(
        part1_free["solo_summary"]["all_finite"]
        and part1_anchored["solo_summary"]["all_finite"]
        and part1_free["interpolation"]["all_finite"]
        and part1_anchored["interpolation"]["all_finite"]
        and part1_free["wd_reflow"]["causal_evaluation"]["all_finite"]
        and part1_anchored["wd_reflow"]["causal_evaluation"]["all_finite"]
        and part1_free["wd_reflow"]["reflow"]["all_steps_finite"]
        and part1_anchored["wd_reflow"]["reflow"]["all_steps_finite"]
        and ttt_all_finite
    )
    g1_checks = {
        "ast_zero_bare_asserts_and_inv1": bool(
            int(ast_check["bare_assert_count"]) == 0 and len(ast_check["inv1_violations"]) == 0
        ),
        "anchored_training_frozen_and_shared_fp": bool(
            part1_anchored["solo_summary"]["all_frozen_exact"]
        ),
        "ttt_2a_and_2b_frozen_exact": bool(ttt_frozen_exact),
        "all_finite_everywhere": bool(all_finite_global),
        "oracle_gt_random_both_modes_all_4_universes": bool(
            part1_free["solo_summary"]["all_oracle_gt_random"]
            and part1_anchored["solo_summary"]["all_oracle_gt_random"]
        ),
        "v3_safetensors_roundtrip_exact": bool(wd_rt_exact),
    }
    g1_pass = bool(all(g1_checks.values()))

    # U35A-G2: Anchored Head Solo Capacity Parity
    g2_per_u: dict[str, bool] = {}
    for u in PILOT_UNIVERSES:
        free_d = float(part1_free["solo_summary"]["per_universe"][u]["mean_direct_metric"])
        anch_d = float(part1_anchored["solo_summary"]["per_universe"][u]["mean_direct_metric"])
        anch_col = bool(part1_anchored["solo_summary"]["per_universe"][u]["any_collapsed"])
        parity_ok = bool(anch_d >= 0.90 * free_d or (free_d - anch_d) <= 0.05)
        g2_per_u[f"{u}_parity_and_no_collapse"] = bool(parity_ok and (not anch_col))
    g2_pass = bool(all(g2_per_u.values()))

    # U35A-G3: GL(32) Direct Plug-In Resolution (Part 1 Core)
    free_wd_direct = float(
        part1_free["wd_reflow"]["causal_evaluation"]["four_universe_means"]["matched_direct"]
    )
    anch_wd_direct = float(
        part1_anchored["wd_reflow"]["causal_evaluation"]["four_universe_means"]["matched_direct"]
    )
    anch_d_wins = part1_anchored["wd_reflow"]["causal_evaluation"]["direct_win_counts"]
    g3_checks = {
        "anchored_direct_gt_free_plus_0p15": bool(anch_wd_direct > free_wd_direct + 0.15),
        "anchored_direct_gt_0": bool(anch_wd_direct > 0.0),
        "matched_direct_gt_random_ge_3_of_4": bool(int(anch_d_wins["matched_gt_random_init"]) >= 3),
        "matched_direct_gt_swapped_ge_3_of_4": bool(int(anch_d_wins["matched_gt_swapped"]) >= 3),
        "matched_direct_gt_rewired_deg_ge_3_of_4": bool(
            int(anch_d_wins["matched_gt_rewired_deg"]) >= 3
        ),
        "matched_direct_gt_rewired_er_ge_3_of_4": bool(
            int(anch_d_wins["matched_gt_rewired_er"]) >= 3
        ),
    }
    g3_pass = bool(all(g3_checks.values()))

    # U35A-G4: Track 2A Labelless Sculpting TTT Sanity & Signal
    t2a_r4_all_finite = True
    t2a_r4_frozen_zero = True
    t2a_r4_no_collapse = True
    n_t2a_preserve_or_improve = 0
    n_t2a_beats_ctrl = 0

    for u in PILOT_UNIVERSES:
        u2a = t2a[u]
        r4 = u2a["inits"]["reflow_4step_matched"]
        t2a_r4_all_finite = t2a_r4_all_finite and bool(r4["all_finite"])
        t2a_r4_frozen_zero = t2a_r4_frozen_zero and (float(r4["max_frozen_non_lora_diff"]) == 0.0)
        any_col = any(bool(row["is_collapsed_any"]) for row in r4["trajectory_mean"])
        t2a_r4_no_collapse = t2a_r4_no_collapse and (not any_col)

        d0 = float(u2a["reflow_4step_step0_direct"])
        df = float(u2a["reflow_4step_final_direct"])
        p0 = float(u2a["reflow_4step_step0_probe"])
        pf = float(u2a["reflow_4step_final_probe"])
        if (df >= d0 - 0.01) or (pf >= p0 - 0.01):
            n_t2a_preserve_or_improve += 1

        ml_d = float(u2a["matched_l2_random_final_direct"])
        ml_p = float(u2a["matched_l2_random_final_probe"])
        rw_d = float(u2a["rewired_deg_final_direct"])
        rw_p = float(u2a["rewired_deg_final_probe"])
        if (df > ml_d) or (df > rw_d) or (pf > ml_p) or (pf > rw_p):
            n_t2a_beats_ctrl += 1

    g4_checks = {
        "reflow4_all_finite": bool(t2a_r4_all_finite),
        "reflow4_frozen_zero": bool(t2a_r4_frozen_zero),
        "reflow4_no_collapse": bool(t2a_r4_no_collapse),
        "preserve_or_improve_ge_2_of_4": bool(n_t2a_preserve_or_improve >= 2),
        "beats_ctrl_at_final_ge_2_of_4": bool(n_t2a_beats_ctrl >= 2),
        "n_preserve_or_improve": int(n_t2a_preserve_or_improve),
        "n_beats_ctrl": int(n_t2a_beats_ctrl),
    }
    g4_pass = bool(
        g4_checks["reflow4_all_finite"]
        and g4_checks["reflow4_frozen_zero"]
        and g4_checks["reflow4_no_collapse"]
        and g4_checks["preserve_or_improve_ge_2_of_4"]
        and g4_checks["beats_ctrl_at_final_ge_2_of_4"]
    )

    # U35A-G5: Track 2B Few-Step Supervised Rocket Acceleration
    wins_2b_by_u: dict[str, bool] = {}
    for u in PILOT_UNIVERSES:
        sd = t2b[u]["summary_deltas"]
        # At mid_step (50) OR final_step (100), reflow_4step OR reflow_1step beats BOTH controls
        win_r4_mid = (
            float(sd["mid_reflow4_minus_matched_l2_random"]) > 0.0
            and float(sd["mid_reflow4_minus_rewired_deg"]) > 0.0
        )
        win_r4_fin = (
            float(sd["final_reflow4_minus_matched_l2_random"]) > 0.0
            and float(sd["final_reflow4_minus_rewired_deg"]) > 0.0
        )
        win_r1_mid = (
            float(sd["mid_reflow1_minus_matched_l2_random"]) > 0.0
            and float(sd["mid_reflow1_minus_rewired_deg"]) > 0.0
        )
        win_r1_fin = (
            float(sd["final_reflow1_minus_matched_l2_random"]) > 0.0
            and float(sd["final_reflow1_minus_rewired_deg"]) > 0.0
        )
        wins_2b_by_u[u] = bool(win_r4_mid or win_r4_fin or win_r1_mid or win_r1_fin)

    n_2b_wins = sum(int(v) for v in wins_2b_by_u.values())
    mod_gain = max(
        float(t2b["modular"]["summary_deltas"]["reflow4_gain_step0_to_final"]),
        float(t2b["modular"]["summary_deltas"]["reflow1_gain_step0_to_final"]),
    )
    dyck_gain = max(
        float(t2b["dyck"]["summary_deltas"]["reflow4_gain_step0_to_final"]),
        float(t2b["dyck"]["summary_deltas"]["reflow1_gain_step0_to_final"]),
    )
    g5_checks = {
        "wins_both_controls_ge_3_of_4": bool(n_2b_wins >= 3),
        "includes_modular_or_dyck_win": bool(wins_2b_by_u["modular"] or wins_2b_by_u["dyck"]),
        "positive_gain_modular": bool(mod_gain > 0.0),
        "positive_gain_dyck": bool(dyck_gain > 0.0),
        "n_universes_beating_both_controls": int(n_2b_wins),
        "wins_by_universe": wins_2b_by_u,
    }
    g5_pass = bool(
        g5_checks["wins_both_controls_ge_3_of_4"]
        and g5_checks["includes_modular_or_dyck_win"]
        and g5_checks["positive_gain_modular"]
        and g5_checks["positive_gain_dyck"]
    )

    gates = {
        "U35A-G1": "PASS" if g1_pass else "FAIL",
        "U35A-G2": "PASS" if g2_pass else "FAIL",
        "U35A-G3": "PASS" if g3_pass else "FAIL",
        "U35A-G4": "PASS" if g4_pass else "FAIL",
        "U35A-G5": "PASS" if g5_pass else "FAIL",
    }
    n_passed = sum(1 for v in gates.values() if v == "PASS")
    overall = "PASS" if n_passed == 5 else ("PARTIAL" if n_passed > 0 else "FAIL")
    return {
        "gates": gates,
        "details": {
            "U35A-G1": g1_checks,
            "U35A-G2": g2_per_u,
            "U35A-G3": g3_checks,
            "U35A-G4": g4_checks,
            "U35A-G5": g5_checks,
        },
        "n_passed": int(n_passed),
        "n_total": 5,
        "overall_status": overall,
    }


# ---------------------------------------------------------------------------
# 8. Main Orchestration & CLI
# ---------------------------------------------------------------------------


def _select_anchored_scale(
    sweep_by_scale: Mapping[float, Mapping[str, Mapping[str, Any]]],
    scales: Sequence[float],
) -> tuple[float, dict[str, Any]]:
    """Mechanically select anchored_scale (prefer 1.0 unless another scale beats it by > 0.02)."""
    mean_direct: dict[float, float] = {}
    valid_scales: list[float] = []
    for sc in scales:
        recs = [sweep_by_scale[sc][u] for u in DIAGNOSTIC_UNIVERSES]
        mean_d = float(np.mean([float(r["direct_metric"]) for r in recs]))
        mean_direct[sc] = mean_d
        if all(bool(r["all_finite"]) and not bool(r["is_collapsed"]) for r in recs):
            valid_scales.append(sc)

    pool = valid_scales if valid_scales else list(scales)
    best_sc = max(pool, key=lambda s: mean_direct[s])
    if 1.0 in pool and (mean_direct[best_sc] - mean_direct[1.0]) <= 0.02:
        selected = 1.0
        reason = "default_1.0_within_0.02_of_best"
    else:
        selected = float(best_sc)
        reason = f"best_non_collapsed_mean_direct_beats_1.0_by_{mean_direct[best_sc] - mean_direct.get(1.0, 0.0):.4f}"

    return selected, {
        "selected_scale": float(selected),
        "selection_reason": reason,
        "mean_direct_by_scale": {f"{s:.2f}": float(mean_direct[s]) for s in scales},
    }


def run_experiment(
    *,
    output_dir: str | Path,
    quick: bool = False,
    device: str = "auto",
    allow_artifacts_output: bool = False,
    workers: int = 0,
) -> dict[str, Any]:
    """Execute the Phase U-3.5 Batch U3.5-A Anchored OutputHead & 2-Stage Rocket pilot."""
    out_dir = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    runtime_cfg = RuntimePrecisionConfig(device=device, use_bf16=False)
    runtime = resolve_runtime(runtime_cfg)

    if workers < 0:
        raise ValueError(f"--workers must be >= 0 (got {workers}).")
    if workers == 0:
        if runtime.device.type != "cpu":
            resolved_workers = 1
        elif quick:
            resolved_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
        else:
            resolved_workers = min(6, max(1, (os.cpu_count() or 2) // 2))
    else:
        resolved_workers = int(workers)

    lora_cfg = make_canonical_lora_config()
    lora_cfg_dict = lora_cfg.to_dict()
    ref_trunk = FixedBasisLoRATrunk(lora_cfg)
    canonical_backbone_fp = ref_trunk.backbone_fingerprint_sha256()
    trainable_params = int(ref_trunk.build_manifest().total_params)
    layer_groups = ref_trunk.layer_group_slices()
    if trainable_params != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Unexpected trainable param count: {trainable_params} != {EXPECTED_TRAINABLE_PARAMS}."
        )

    diagnostic_scales = DIAGNOSTIC_SCALES_QUICK if quick else DIAGNOSTIC_SCALES_FULL
    corpus_seeds = CORPUS_SEEDS_QUICK if quick else CORPUS_SEEDS_FULL
    test_seeds = TEST_SEEDS_QUICK if quick else TEST_SEEDS_FULL
    n_eval_samples = 1 if quick else 4

    recipes = {u: build_training_recipe(u, quick=quick) for u in PILOT_UNIVERSES}
    canonical_stats = compute_canonical_train_stats(PILOT_UNIVERSES, ref_seed=0)
    ast_check = _run_ast_self_check()

    print(
        f"[exp13_u35a_pilot] mode={'quick' if quick else 'full'} device={runtime.device} "
        f"workers={resolved_workers} corpus_seeds={list(corpus_seeds)} test_seeds={list(test_seeds)}",
        flush=True,
    )

    shared_executor = (
        ProcessPoolExecutor(max_workers=resolved_workers) if resolved_workers > 1 else None
    )
    try:
        # ------------------------------------------------------------------
        # Part 0: Anchored Head `scale` Diagnostic (seed=0 on pendulum, modular, dyck)
        # ------------------------------------------------------------------
        print(f"[Part 0] Sweeping anchored OutputHead scales {list(diagnostic_scales)}...", flush=True)
        t_p0 = time.perf_counter()
        part0_jobs: list[dict[str, Any]] = []
        for sc in diagnostic_scales:
            for u in DIAGNOSTIC_UNIVERSES:
                part0_jobs.append(
                    {
                        "key": ("part0", float(sc), u),
                        "universe": u,
                        "seed": 0,
                        "role": "part0_diag",
                        "head_mode": "anchored_head",
                        "anchored_scale": float(sc),
                        "canonical_stats": canonical_stats[u],
                        "recipe": recipes[u],
                        "lora_cfg_dict": lora_cfg_dict,
                        "device": str(runtime.device),
                        "single_thread": 1 if resolved_workers > 1 else 0,
                    }
                )
        part0_raw = _run_training_jobs(
            part0_jobs, workers=resolved_workers, executor=shared_executor
        )

        sweep_by_scale: dict[float, dict[str, dict[str, Any]]] = {sc: {} for sc in diagnostic_scales}
        for sc in diagnostic_scales:
            for u in DIAGNOSTIC_UNIVERSES:
                rec = part0_raw[("part0", float(sc), u)]["record"]
                sweep_by_scale[sc][u] = rec
                print(
                    f"  [Part0 scale={sc:.1f}] {u:8s} direct={rec['direct_metric']:.4f} "
                    f"probe={rec['probe_metric']:.4f} l2={rec['final_lora_l2']:.2f} "
                    f"rank={rec['effective_rank']:.1f} collapsed={rec['is_collapsed']}",
                    flush=True,
                )

        selected_scale, scale_selection_info = _select_anchored_scale(
            sweep_by_scale, diagnostic_scales
        )
        part0_elapsed = float(time.perf_counter() - t_p0)
        print(
            f"[Part 0] Selected anchored_scale={selected_scale:.2f} "
            f"({scale_selection_info['selection_reason']}) in {part0_elapsed:.1f}s",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Part 1: Free Head vs Anchored Head Comparison (Corpus + Held-Out Test)
        # ------------------------------------------------------------------
        print(
            f"[Part 1] Training free_head & anchored_head (scale={selected_scale:.2f}) corpora & tests...",
            flush=True,
        )
        t_p1 = time.perf_counter()
        part1_jobs: list[dict[str, Any]] = []
        reused_part0: dict[tuple[str, str, str, int], dict[str, Any]] = {}

        for head_mode in ("free_head", "anchored_head"):
            for role, seeds in (("corpus", corpus_seeds), ("test_target", test_seeds)):
                for u in PILOT_UNIVERSES:
                    for s in seeds:
                        key = (head_mode, role, u, int(s))
                        if (
                            head_mode == "anchored_head"
                            and role == "corpus"
                            and int(s) == 0
                            and u in DIAGNOSTIC_UNIVERSES
                        ):
                            reused = dict(part0_raw[("part0", float(selected_scale), u)])
                            reused["record"] = dict(reused["record"])
                            reused["record"]["role"] = "corpus"
                            reused_part0[key] = reused
                            continue
                        part1_jobs.append(
                            {
                                "key": key,
                                "universe": u,
                                "seed": int(s),
                                "role": role,
                                "head_mode": head_mode,
                                "anchored_scale": float(selected_scale),
                                "canonical_stats": (
                                    canonical_stats[u] if head_mode == "anchored_head" else None
                                ),
                                "recipe": recipes[u],
                                "lora_cfg_dict": lora_cfg_dict,
                                "device": str(runtime.device),
                                "single_thread": 1 if resolved_workers > 1 else 0,
                            }
                        )

        part1_raw = _run_training_jobs(
            part1_jobs, workers=resolved_workers, executor=shared_executor
        )
        part1_raw.update(reused_part0)

        items_by_mode: dict[str, dict[str, Any]] = {}
        corpus_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in PILOT_UNIVERSES}
        test_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in PILOT_UNIVERSES}

        for head_mode in ("free_head", "anchored_head"):
            corpus_items: list[dict[str, Any]] = []
            corpus_by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in PILOT_UNIVERSES}
            test_items: list[dict[str, Any]] = []
            test_by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in PILOT_UNIVERSES}

            for u in PILOT_UNIVERSES:
                for s in corpus_seeds:
                    wout = part1_raw[(head_mode, "corpus", u, int(s))]
                    item = _reconstruct_trained_item(
                        wout,
                        universe=u,
                        seed=int(s),
                        head_mode=head_mode,
                        anchored_scale=selected_scale,
                        canonical_stats=(
                            canonical_stats[u] if head_mode == "anchored_head" else None
                        ),
                        lora_cfg=lora_cfg,
                        runtime=runtime,
                    )
                    corpus_items.append(item)
                    corpus_by_u[u].append(item)
                    if head_mode == "anchored_head":
                        corpus_ghost_anchors_by_u[u].append(item["splits"].ghost_anchors)

                for s in test_seeds:
                    wout = part1_raw[(head_mode, "test_target", u, int(s))]
                    item = _reconstruct_trained_item(
                        wout,
                        universe=u,
                        seed=int(s),
                        head_mode=head_mode,
                        anchored_scale=selected_scale,
                        canonical_stats=(
                            canonical_stats[u] if head_mode == "anchored_head" else None
                        ),
                        lora_cfg=lora_cfg,
                        runtime=runtime,
                    )
                    test_items.append(item)
                    test_by_u[u].append(item)
                    if head_mode == "anchored_head":
                        test_ghost_anchors_by_u[u].append(item["splits"].ghost_anchors)

            items_by_mode[head_mode] = {
                "corpus_items": corpus_items,
                "corpus_by_u": corpus_by_u,
                "test_items": test_items,
                "test_by_u": test_by_u,
            }

        anchor_overlap = compute_anchor_overlap_audit(
            test_ghost_anchors_by_u, corpus_ghost_anchors_by_u
        )

        part1_results: dict[str, Any] = {}
        wd_students_by_mode: dict[str, ConditionalWeightDiffusion] = {}
        rewired_deg_by_mode: dict[str, dict[str, list[GhostGraph]]] = {}

        for head_mode in ("free_head", "anchored_head"):
            m_data = items_by_mode[head_mode]
            all_recs = [i["record"] for i in m_data["corpus_items"]] + [
                i["record"] for i in m_data["test_items"]
            ]
            solo_summary = _aggregate_solo_records(
                all_recs, canonical_backbone_fp=canonical_backbone_fp, head_mode=head_mode
            )
            interp = _evaluate_seed_pair_interpolation(
                m_data["corpus_by_u"], m_data["test_by_u"], runtime
            )

            rew_deg: dict[str, list[GhostGraph]] = {}
            rew_er: dict[str, list[GhostGraph]] = {}
            for u_idx, u in enumerate(PILOT_UNIVERSES):
                rew_deg[u] = [
                    make_rewired_null_ghost(
                        item["ghost_graph"],
                        seed=610_000 + u_idx * 100 + t_idx,
                        mode="degree_preserving",
                    )
                    for t_idx, item in enumerate(m_data["test_by_u"][u])
                ]
                rew_er[u] = [
                    make_rewired_null_ghost(
                        item["ghost_graph"],
                        seed=620_000 + u_idx * 100 + t_idx,
                        mode="erdos_renyi",
                    )
                    for t_idx, item in enumerate(m_data["test_by_u"][u])
                ]
            rewired_deg_by_mode[head_mode] = rew_deg

            _, wd_student, wd_bundle = _fit_wd_and_reflow_for_head_mode(
                head_mode=head_mode,
                corpus_items=m_data["corpus_items"],
                test_items_by_u=m_data["test_by_u"],
                rewired_deg_by_u=rew_deg,
                rewired_er_by_u=rew_er,
                layer_groups=layer_groups,
                models_dir=models_dir,
                quick=quick,
                n_eval_samples=n_eval_samples,
                runtime=runtime,
                runtime_cfg=runtime_cfg,
            )
            wd_students_by_mode[head_mode] = wd_student

            part1_results[head_mode] = {
                "solo_summary": solo_summary,
                "interpolation": interp,
                "wd_reflow": wd_bundle,
            }

            cm = wd_bundle["causal_evaluation"]["four_universe_means"]
            dw = wd_bundle["causal_evaluation"]["direct_win_counts"]
            pw = wd_bundle["causal_evaluation"]["probe_win_counts"]
            print(
                f"  [Part1 {head_mode:13s}] interp_direct={interp['four_universe_mean_interp_direct_metric']:.4f} "
                f"wd_matched_direct={cm['matched_direct']:.4f} wd_matched_probe={cm['matched_probe']:.4f} "
                f"direct_wins={dw['total_wins']}/16 probe_wins={pw['total_wins']}/16",
                flush=True,
            )

        part1_elapsed = float(time.perf_counter() - t_p1)

        # ------------------------------------------------------------------
        # Part 2: 2-Stage Rocket PoC (Track 2A Labelless & Track 2B Supervised TTT)
        # ------------------------------------------------------------------
        print(
            "[Part 2] Running 2-Stage Rocket PoC (Track 2A & Track 2B) on anchored_head...",
            flush=True,
        )
        t_p2 = time.perf_counter()
        part2_rocket = _run_part2_rocket_poc(
            wd_student_anchored=wd_students_by_mode["anchored_head"],
            test_items_by_u=items_by_mode["anchored_head"]["test_by_u"],
            rewired_deg_by_u=rewired_deg_by_mode["anchored_head"],
            layer_groups=layer_groups,
            lora_cfg_dict=lora_cfg_dict,
            anchored_scale=selected_scale,
            canonical_stats=canonical_stats,
            quick=quick,
            runtime=runtime,
            workers=resolved_workers,
            executor=shared_executor,
        )
        part2_elapsed = float(time.perf_counter() - t_p2)
    finally:
        if shared_executor is not None:
            shared_executor.shutdown(wait=True)

    for u in PILOT_UNIVERSES:
        sd = part2_rocket["track2b_supervised_ttt"][u]["summary_deltas"]
        print(
            f"  [Part2 2B {u:8s}] r4_gain={sd['reflow4_gain_step0_to_final']:+.4f} "
            f"mid_vs_ml={sd['mid_reflow4_minus_matched_l2_random']:+.4f} "
            f"mid_vs_rw={sd['mid_reflow4_minus_rewired_deg']:+.4f} "
            f"fin_vs_ml={sd['final_reflow4_minus_matched_l2_random']:+.4f}",
            flush=True,
        )

    gate_eval = evaluate_u35a_gates(
        ast_check=ast_check,
        part1_free=part1_results["free_head"],
        part1_anchored=part1_results["anchored_head"],
        part2_rocket=part2_rocket,
    )

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp13_u35a_pilot",
        "mode": "quick" if quick else "full",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": float(time.perf_counter() - t_total),
        "phase_elapsed_seconds": {
            "part0": part0_elapsed,
            "part1": part1_elapsed,
            "part2": part2_elapsed,
        },
        "runtime": runtime.to_dict(),
        "workers": int(resolved_workers),
        "pilot_universes": list(PILOT_UNIVERSES),
        "lora_config": lora_cfg_dict,
        "canonical_backbone_fingerprint_sha256": canonical_backbone_fp,
        "trainable_param_count": trainable_params,
        "n_layer_groups": len(layer_groups),
        "seeds": {
            "corpus_seeds": list(corpus_seeds),
            "test_seeds": list(test_seeds),
        },
        "training_recipes": recipes,
        "ast_self_check": ast_check,
        "test_vs_corpus_anchor_overlap": anchor_overlap,
        "part0_scale_diagnostic": {
            "diagnostic_universes": list(DIAGNOSTIC_UNIVERSES),
            "scales_tested": [float(s) for s in diagnostic_scales],
            "selection": scale_selection_info,
            "selected_scale": float(selected_scale),
            "sweep_by_scale": {f"{s:.2f}": sweep_by_scale[s] for s in diagnostic_scales},
        },
        "part1_free_vs_anchored": part1_results,
        "part2_rocket_poc": part2_rocket,
        "gate_evaluation": gate_eval,
    }

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary)
    print(
        f"[exp13_u35a_pilot] Done in {summary['elapsed_seconds']:.1f}s -> {summary_path}",
        flush=True,
    )
    print(
        f"[exp13_u35a_pilot] Gates: {gate_eval['gates']} -> {gate_eval['overall_status']}",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Ghost Phase U-3.5 Batch U3.5-A: Anchored OutputHead & 2-Stage Rocket Pilot"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp13_u35a_pilot",
        help="Output directory for models/ and summary.json.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing under an 'artifacts' path segment (blocked by default).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast <=30s smoke mode (2 corpus seeds, 1 test seed, 20 TTT steps).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device spec (auto/cpu/cuda/cuda:<idx>/mps).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel worker processes for trunk training (0 = auto).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_experiment(
        output_dir=args.output_dir,
        quick=bool(args.quick),
        device=str(args.device),
        allow_artifacts_output=bool(args.allow_artifacts_output),
        workers=int(args.workers),
    )


if __name__ == "__main__":
    main()

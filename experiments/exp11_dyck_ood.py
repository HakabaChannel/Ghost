"""Batch R2W5-B Main Experiment: World #5 Dyck-k 20-World Corpus, Depth Phase Transition,
4W -> 5W Incremental OOD Fault Closure, Zero-Drift Verification, and Atomic Resume.

Demonstrates the World #5 (Dyck-k stack vs Regular DFA) milestone:
  1. 20 unique worlds (12 Deep Dyck corpus + 2 Shallow Depth-Ladder + 3 Unseen Deep Dyck
     holdouts + 1 Unseen Shallow Dyck holdout + 2 Cross-Automaton DFA contrasts; 5-step
     Depth Ladder D=4..8 shares D=6,7,8 from corpus with zero duplicate training).
  2. 3 heterogeneous non-leaking neural bodies (DyckTransformerBody, DyckGRUBody,
     DyckPairCNNBody) trained with unified AdamW hyperparams and optional bf16 GPU
     autocast (automatic fp32 fallback on CPU/T4), plus unsupervised 3-body Consensus
     Ghost extraction at min_agreement=0.60 (plus non-blocking 0.66 sensitivity audit
     on the 5-step Depth Ladder).
  3. Per-world atomic safetensors + JSON checkpointing and exact-reproducibility --resume.
  4. Frozen 4W Atlas reconstruction (<= 1e-10 threshold match against phase_u25_ood_audit),
     3W Known Holdout 6-graph zero-drift check (Delta == 0.0, 6/6 maintained),
     incremental 4W -> 5W expansion via TwoAxisOODDetector.add_cluster("dyck", ...)
     with zero existing-cluster threshold drift (Delta == 0.0), 5W JSON roundtrip
     verification (max_abs_diff == 0.0), Fault Closure on unseen deep Dyck holdouts,
     cross-automaton DFA contrast evaluation, and 100% Broken Noise rejection.

Zero bare ``assert`` statements, zero ``pickle`` imports, zero ``torch.save``/``torch.load``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from ghost.bodies.dyck import DyckGRUBody, DyckPairCNNBody, DyckTransformerBody
from ghost.bodies.dyck.common import (
    compute_multi_slot_loss,
    compute_multi_slot_metrics,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import (
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    assert_disjoint_anchor_sets,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    check_representation_health,
    make_rewired_null_ghost,
)
from ghost.genesis.conditioning import GhostConditionConfig
from ghost.runtime import (
    RuntimePrecisionConfig,
    resolve_runtime,
    seed_runtime,
)
from ghost.worlds.dyck import DyckParams, DyckWorld
from ghost.worlds.dyck.automaton import compute_state_distance_matrix

SCHEMA_VERSION = "exp11_dyck_ood_v1"
WORLD_CKPT_SCHEMA_VERSION = "exp11_dyck_world_ckpt_v1"

DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp11_dyck_ood"
DEFAULT_ATLAS_4W_JSON = _REPO_ROOT / "artifacts" / "exp10_maze_ood" / "ood_detector_4world.json"
DEFAULT_U25_SUMMARY_JSON = _REPO_ROOT / "artifacts" / "phase_u25_ood_audit" / "summary.json"
DEFAULT_EXP09_CORPUS_DIR = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd" / "corpus"
EXP10_SCRIPT_PATH = _REPO_ROOT / "experiments" / "exp10_maze_ood_and_4world.py"

SUMMARY_FILENAME = "summary.json"
OOD_5W_FILENAME = "ood_detector_5world.json"

SEQ_LEN = 20
KNN_K = 10
METRIC = "cosine"
MIN_AGREEMENT_PRIMARY = 0.60
MIN_AGREEMENT_SENSITIVITY = 0.66
MUTUAL_CONSENSUS = True

CORPUS_SEEDS: tuple[int, ...] = (42, 142, 242)
EXISTING_4W_CLUSTERS: tuple[str, ...] = ("pendulum", "lorenz", "modular", "maze")

BODY_FIT_COMMON: dict[str, Any] = {
    "batch_size": 64,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 1e-4,
    "grad_clip": 5.0,
}
BODY_FIT_SPECIFIC: dict[str, dict[str, Any]] = {
    "transformer": {"lr": 3e-3, "warmup_epochs": 3},
    "gru": {"lr": 4e-3},
    "pair_cnn": {"lr": 3e-3, "warmup_epochs": 2},
}

_EPS = 1e-12


@dataclass(frozen=True)
class WorldSpec:
    """Immutable specification of one unique World #5 / DFA contrast instance."""

    key: str
    params: DyckParams
    role: str  # "corpus" | "ladder_shallow" | "holdout_deep" | "holdout_shallow" | "dfa_contrast"
    is_depth_ladder: bool
    spec_index: int  # Deterministic seed slot index across full 20-world schedule

    @property
    def is_dyck(self) -> bool:
        return self.params.mode == "dyck_stack"


def build_world_specs(*, quick: bool = False) -> list[WorldSpec]:
    """Return the full 20 unique World #5 specs (or the 7-world --quick subset).

    The 5-step Depth Ladder (D = 4, 5, 6, 7, 8 at world_seed=42) shares D = 6, 7, 8
    directly from the 12-world Deep Dyck corpus with zero duplicate training.
    """
    full_specs: list[WorldSpec] = []
    idx = 0

    # 1. 12 Deep Dyck Corpus worlds (4 regimes x 3 seeds)
    corpus_regimes: tuple[tuple[str, int, int, bool], ...] = (
        ("dyck_k2_d7", 2, 7, True),
        ("dyck_k2_d8", 2, 8, True),
        ("dyck_k3_d6", 3, 6, True),
        ("dyck_k3_d7", 3, 7, False),
    )
    for base_name, n_types, max_depth, ladder_on_s42 in corpus_regimes:
        for seed in CORPUS_SEEDS:
            full_specs.append(
                WorldSpec(
                    key=f"{base_name}_s{seed}",
                    params=DyckParams(
                        mode="dyck_stack",
                        n_types=n_types,
                        max_depth=max_depth,
                        seq_len=SEQ_LEN,
                        world_seed=seed,
                    ),
                    role="corpus",
                    is_depth_ladder=bool(ladder_on_s42 and seed == 42),
                    spec_index=idx,
                )
            )
            idx += 1

    # 2. 2 Shallow Depth-Ladder worlds (D=4, D=5 at world_seed=42)
    for base_name, n_types, max_depth in (
        ("dyck_k4_d4", 4, 4),
        ("dyck_k3_d5", 3, 5),
    ):
        full_specs.append(
            WorldSpec(
                key=f"{base_name}_s42",
                params=DyckParams(
                    mode="dyck_stack",
                    n_types=n_types,
                    max_depth=max_depth,
                    seq_len=SEQ_LEN,
                    world_seed=42,
                ),
                role="ladder_shallow",
                is_depth_ladder=True,
                spec_index=idx,
            )
        )
        idx += 1

    # 3. 3 Unseen Deep Dyck Holdouts
    for key, n_types, max_depth, seed in (
        ("holdout_dyck_k2_d7", 2, 7, 901),
        ("holdout_dyck_k2_d8", 2, 8, 902),
        ("holdout_dyck_k3_d6", 3, 6, 903),
    ):
        full_specs.append(
            WorldSpec(
                key=key,
                params=DyckParams(
                    mode="dyck_stack",
                    n_types=n_types,
                    max_depth=max_depth,
                    seq_len=SEQ_LEN,
                    world_seed=seed,
                ),
                role="holdout_deep",
                is_depth_ladder=False,
                spec_index=idx,
            )
        )
        idx += 1

    # 4. 1 Unseen Shallow Boundary Holdout (diagnostic)
    full_specs.append(
        WorldSpec(
            key="holdout_dyck_k4_d4",
            params=DyckParams(
                mode="dyck_stack",
                n_types=4,
                max_depth=4,
                seq_len=SEQ_LEN,
                world_seed=904,
            ),
            role="holdout_shallow",
            is_depth_ladder=False,
            spec_index=idx,
        )
    )
    idx += 1

    # 5. 2 Cross-Automaton DFA Contrasts
    full_specs.append(
        WorldSpec(
            key="dfa_ring_counter",
            params=DyckParams(
                mode="dfa_ring_counter",
                n_types=4,
                max_depth=4,
                counter_mod=4,
                seq_len=SEQ_LEN,
                world_seed=42,
            ),
            role="dfa_contrast",
            is_depth_ladder=False,
            spec_index=idx,
        )
    )
    idx += 1
    full_specs.append(
        WorldSpec(
            key="dfa_stack_parity",
            params=DyckParams(
                mode="dfa_stack_parity",
                n_types=2,
                max_depth=6,
                parity_mod=2,
                seq_len=SEQ_LEN,
                world_seed=42,
            ),
            role="dfa_contrast",
            is_depth_ladder=False,
            spec_index=idx,
        )
    )

    if not quick:
        return full_specs

    quick_keys = frozenset(
        {
            "dyck_k2_d7_s42",
            "dyck_k2_d8_s42",
            "dyck_k3_d6_s42",
            "dyck_k3_d7_s42",
            "dyck_k4_d4_s42",
            "holdout_dyck_k2_d7",
            "dfa_ring_counter",
        }
    )
    return [sp for sp in full_specs if sp.key in quick_keys]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    _atomic_write_text(path, text)


def _atomic_save_body_safetensors(body: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}.safetensors"
    try:
        body.export_weights(tmp_path)
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def compute_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Pure-NumPy Spearman rank correlation coefficient."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.shape[0] < 2:
        raise ValueError(
            f"Spearman requires 1D equal-length arrays of len >= 2, got {xa.shape}, {ya.shape}."
        )
    rx = _rankdata_average(xa)
    ry = _rankdata_average(ya)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= _EPS:
        return 0.0
    return float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))


def _serialize_ghost_graph(ghost: GhostGraph) -> dict[str, Any]:
    return {
        "world_id": str(ghost.world_id),
        "anchor_ids": [int(x) for x in ghost.anchor_ids.tolist()],
        "source_ids": [str(s) for s in ghost.source_ids],
        "adjacency_indices": [[int(u), int(v)] for u, v in ghost.adjacency_indices.tolist()],
        "edge_weights": [float(w) for w in ghost.edge_weights.tolist()],
        "null_baseline_mean": float(ghost.null_baseline_mean),
        "null_baseline_std": float(ghost.null_baseline_std),
        "calibrated_alignment_score": float(ghost.calibrated_alignment_score),
    }


def _deserialize_ghost_graph(payload: Mapping[str, Any]) -> GhostGraph:
    adj_raw = payload["adjacency_indices"]
    adj_arr = (
        np.asarray(adj_raw, dtype=np.int64).reshape(-1, 2)
        if len(adj_raw) > 0
        else np.empty((0, 2), dtype=np.int64)
    )
    return GhostGraph(
        world_id=str(payload["world_id"]),
        anchor_ids=np.asarray(payload["anchor_ids"], dtype=np.int64),
        source_ids=tuple(str(s) for s in payload["source_ids"]),
        adjacency_indices=adj_arr,
        edge_weights=np.asarray(payload["edge_weights"], dtype=np.float64),
        null_baseline_mean=float(payload["null_baseline_mean"]),
        null_baseline_std=float(payload["null_baseline_std"]),
        calibrated_alignment_score=float(payload["calibrated_alignment_score"]),
    )


def _chart_to_ghost_graph(chart: LocalChart, world_id: str) -> GhostGraph:
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for i in range(chart.n_anchors):
        for j_idx in range(chart.k):
            w = float(chart.weights[i, j_idx])
            if w > 0.0:
                edges.append((i, int(chart.neighbors[i, j_idx])))
                weights.append(w)
    return GhostGraph(
        world_id=world_id,
        anchor_ids=chart.anchor_ids,
        source_ids=(chart.source_id,),
        adjacency_indices=np.asarray(edges, dtype=np.int64),
        edge_weights=np.asarray(weights, dtype=np.float64),
        null_baseline_mean=0.0,
        null_baseline_std=0.0,
        calibrated_alignment_score=0.0,
    )


def _ghost_to_local_chart(ghost: GhostGraph, source_id: str) -> LocalChart:
    n = ghost.n_anchors
    adj_lists: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for (u_raw, v_raw), w_raw in zip(ghost.adjacency_indices, ghost.edge_weights):
        u, v = int(u_raw), int(v_raw)
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        adj_lists[u].append((v, float(w_raw)))

    max_deg = max(1, max((len(lst) for lst in adj_lists), default=1))
    k_val = min(max_deg, n - 1)
    neighbors = np.empty((n, k_val), dtype=np.int64)
    weights = np.zeros((n, k_val), dtype=np.float64)
    for i in range(n):
        used = {i}
        col = 0
        for dst, w in adj_lists[i][:k_val]:
            neighbors[i, col] = dst
            weights[i, col] = w
            used.add(dst)
            col += 1
        cand = 0
        while col < k_val:
            if cand not in used:
                neighbors[i, col] = cand
                weights[i, col] = 0.0
                used.add(cand)
                col += 1
            cand += 1
    return LocalChart(
        source_id=source_id,
        layer_name="consensus_ghost",
        anchor_ids=ghost.anchor_ids,
        k=k_val,
        neighbors=neighbors,
        weights=weights,
    )


def _compute_undirected_graph_stats(
    ghost: GhostGraph,
    state_dist_matrix: np.ndarray,
) -> dict[str, Any]:
    fp = compute_ghost_fingerprint(ghost)
    n = ghost.n_anchors
    undirected_edges: set[tuple[int, int]] = set()
    deg = np.zeros(n, dtype=np.int64)
    for u_raw, v_raw in ghost.adjacency_indices:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        ek = (u, v) if u < v else (v, u)
        if ek not in undirected_edges:
            undirected_edges.add(ek)
            deg[u] += 1
            deg[v] += 1

    n_edges = len(undirected_edges)
    d0 = 0
    d1 = 0
    d2p = 0
    for u, v in undirected_edges:
        d = int(state_dist_matrix[u, v])
        if d == 0:
            d0 += 1
        elif d == 1:
            d1 += 1
        else:
            d2p += 1
    denom = float(max(n_edges, 1))
    return {
        "n_nodes": int(n),
        "n_undirected_edges": int(n_edges),
        "mean_degree": float(np.mean(deg)),
        "n_cc": int(fp.n_connected_components),
        "lcc_ratio": float(fp.largest_component_ratio),
        "isolated_ratio": float(np.mean(deg == 0)),
        "d0_share": float(d0 / denom),
        "d1_share": float(d1 / denom),
        "d2p_share": float(d2p / denom),
    }


def _fit_frozen_linear_slot_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    num_slot_classes: int = 5,
    seed: int = 900,
    steps: int = 250,
    lr: float = 5e-2,
) -> dict[str, float]:
    """Fit a frozen linear multi-slot classifier on latent embeddings (no grad through body)."""
    seed_runtime(seed)
    n_slots = int(y_train.shape[1])
    in_dim = int(z_train.shape[1])

    mu = np.mean(z_train, axis=0, keepdims=True)
    sd = np.std(z_train, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    xt = torch.from_numpy(((z_train - mu) / sd).astype(np.float32))
    xe = torch.from_numpy(((z_eval - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.int64))

    probe = nn.Linear(in_dim, n_slots * num_slot_classes)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-3)
    probe.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = probe(xt).reshape(xt.shape[0], n_slots, num_slot_classes)
        loss = compute_multi_slot_loss(logits, yt)
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        eval_logits = probe(xe).reshape(xe.shape[0], n_slots, num_slot_classes)
        preds = torch.argmax(eval_logits, dim=-1).numpy().astype(np.int64)
    return compute_multi_slot_metrics(y_eval, preds)


def _compute_world_config_signature(
    spec: WorldSpec,
    *,
    quick: bool,
    use_bf16: bool,
    split_sizes: Mapping[str, int],
    body_epochs: int,
    n_perm_cal: int,
    probe_steps: int,
) -> str:
    payload = {
        "ckpt_schema_version": WORLD_CKPT_SCHEMA_VERSION,
        "world_key": spec.key,
        "role": spec.role,
        "is_depth_ladder": spec.is_depth_ladder,
        "spec_index": spec.spec_index,
        "params": spec.params.to_dict(),
        "quick": bool(quick),
        "use_bf16": bool(use_bf16),
        "split_sizes": {str(k): int(v) for k, v in sorted(split_sizes.items())},
        "body_epochs": int(body_epochs),
        "n_perm_cal": int(n_perm_cal),
        "probe_steps": int(probe_steps),
        "k": KNN_K,
        "metric": METRIC,
        "min_agreement_primary": MIN_AGREEMENT_PRIMARY,
        "min_agreement_sensitivity": MIN_AGREEMENT_SENSITIVITY,
        "mutual": MUTUAL_CONSENSUS,
        "body_fit_common": {
            "batch_size": int(BODY_FIT_COMMON["batch_size"]),
            "betas": list(BODY_FIT_COMMON["betas"]),
            "eps": float(BODY_FIT_COMMON["eps"]),
            "weight_decay": float(BODY_FIT_COMMON["weight_decay"]),
            "grad_clip": float(BODY_FIT_COMMON["grad_clip"]),
        },
        "body_fit_specific": BODY_FIT_SPECIFIC,
    }
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _try_load_world_checkpoint(
    ckpt_world_dir: Path,
    expected_signature: str,
    world_key: str,
) -> dict[str, Any] | None:
    result_path = ckpt_world_dir / "world_result.json"
    weight_paths = [
        ckpt_world_dir / "transformer.safetensors",
        ckpt_world_dir / "gru.safetensors",
        ckpt_world_dir / "pair_cnn.safetensors",
    ]
    if not result_path.exists():
        return None
    missing_weights = [p.name for p in weight_paths if not p.exists()]
    if missing_weights:
        raise ValueError(
            f"Incomplete checkpoint for {world_key} at {ckpt_world_dir}: "
            f"world_result.json exists but missing safetensors {missing_weights}."
        )
    raw_text = result_path.read_text(encoding="utf-8")
    saved = json.loads(raw_text, parse_constant=_reject_json_constant)
    if not isinstance(saved, dict):
        raise ValueError(f"Corrupted checkpoint JSON for {world_key} at {result_path}.")
    if saved.get("ckpt_schema_version") != WORLD_CKPT_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema mismatch for {world_key}: expected {WORLD_CKPT_SCHEMA_VERSION!r}, "
            f"got {saved.get('ckpt_schema_version')!r}."
        )
    saved_sig = saved.get("config_signature")
    if saved_sig != expected_signature:
        raise ValueError(
            f"Checkpoint config_signature mismatch for {world_key}: "
            f"saved={saved_sig!r} vs current={expected_signature!r}. "
            "Use a clean --checkpoint-dir or match the original run flags."
        )
    return saved


def _train_or_resume_world(
    spec: WorldSpec,
    *,
    quick: bool,
    split_sizes: Mapping[str, int],
    body_epochs: int,
    n_perm_cal: int,
    probe_steps: int,
    runtime_cfg: RuntimePrecisionConfig,
    checkpoint_dir: Path,
    resume: bool,
) -> tuple[dict[str, Any], bool]:
    """Train 3 heterogeneous Dyck bodies + extract Consensus Ghost, or restore from atomic checkpoint."""
    ckpt_world_dir = checkpoint_dir / spec.key
    expected_sig = _compute_world_config_signature(
        spec,
        quick=quick,
        use_bf16=runtime_cfg.use_bf16,
        split_sizes=split_sizes,
        body_epochs=body_epochs,
        n_perm_cal=n_perm_cal,
        probe_steps=probe_steps,
    )

    if resume:
        loaded = _try_load_world_checkpoint(ckpt_world_dir, expected_sig, spec.key)
        if loaded is not None:
            print(f"[exp11] [RESUME] Restored {spec.key} from {ckpt_world_dir}", flush=True)
            return loaded, True

    t0_world = time.perf_counter()
    w_idx = spec.spec_index
    w_label = spec.key
    w_params = spec.params

    print(
        f"[exp11] Training world {w_label} (role={spec.role}, mode={w_params.mode}, "
        f"k={w_params.n_types}, D={w_params.max_depth}, seed={w_params.world_seed})...",
        flush=True,
    )
    world = DyckWorld(w_params)
    splits = world.sample_disjoint_splits(split_sizes, seed=42 + 100 * w_idx)
    assert_disjoint_anchor_sets(splits)
    overlap_rate = world.compute_string_overlap_rate(splits)

    ghost_anchors = splits["ghost"]
    state_idxs = world._pool.state_indices[ghost_anchors.anchor_ids]
    state_dist = compute_state_distance_matrix(
        world.params, list(world._pool.states), state_idxs
    )
    gt_chart = world.ground_truth_chart(ghost_anchors, k=KNN_K)
    gt_ghost = _chart_to_ghost_graph(gt_chart, world.world_id)
    gt_stats = _compute_undirected_graph_stats(gt_ghost, state_dist)

    ham_chart = world.surface_hamming_baseline_chart(ghost_anchors, k=KNN_K)
    ham_cal = calibrate_pair(ham_chart, gt_chart, n_permutations=n_perm_cal, seed=500 + w_idx)
    ham_prf = evaluate_chart_against_ground_truth(ham_chart, gt_chart)

    train_views = world.render_views(splits["train"])
    probe_views = world.render_views(splits["probe_train"])
    eval_views = world.render_views(splits["eval"])
    ghost_views = world.render_views(ghost_anchors)

    train_y = world.render_targets(splits["train"])["stack_slots"]
    probe_y = world.render_targets(splits["probe_train"])["stack_slots"]
    eval_y = world.render_targets(splits["eval"])["stack_slots"]

    raw_view_scores: dict[str, Any] = {
        "tokens_hamming": {
            "calibrated_alignment": float(ham_cal.calibrated_score),
            "f1": float(ham_prf["f1"]),
        }
    }
    for rv_offset, (rv_name, rv_data) in enumerate(
        [
            ("onehot_seq", ghost_views["onehot_seq"].data.reshape(ghost_anchors.n_anchors, -1)),
            ("pair_grid", ghost_views["pair_grid"].data.reshape(ghost_anchors.n_anchors, -1)),
        ]
    ):
        rv_bundle = EmbeddingBundle(
            body_id=f"raw_{rv_name}",
            layer_name="raw",
            anchor_ids=ghost_anchors.anchor_ids,
            embeddings=np.asarray(rv_data, dtype=np.float32),
        )
        rv_chart = build_local_chart(rv_bundle, k=KNN_K, metric=METRIC)
        rv_cal = calibrate_pair(
            rv_chart, gt_chart, n_permutations=n_perm_cal, seed=600 + w_idx * 10 + rv_offset
        )
        rv_prf = evaluate_chart_against_ground_truth(rv_chart, gt_chart)
        raw_view_scores[rv_name] = {
            "calibrated_alignment": float(rv_cal.calibrated_score),
            "f1": float(rv_prf["f1"]),
        }
    max_raw_cal = max(float(v["calibrated_alignment"]) for v in raw_view_scores.values())
    max_raw_f1 = max(float(v["f1"]) for v in raw_view_scores.values())

    body_defs = [
        (
            "transformer",
            "tokens",
            DyckTransformerBody(
                body_id=f"{w_label}_transformer",
                vocab_size=w_params.vocab_size,
                seq_len=w_params.seq_len,
                init_seed=1000 + w_idx,
            ),
            DyckTransformerBody(
                body_id=f"{w_label}_transformer_rand",
                vocab_size=w_params.vocab_size,
                seq_len=w_params.seq_len,
                init_seed=1000 + w_idx,
            ),
            BODY_FIT_SPECIFIC["transformer"],
        ),
        (
            "gru",
            "onehot_seq",
            DyckGRUBody(
                body_id=f"{w_label}_gru",
                input_dim=w_params.vocab_size,
                seq_len=w_params.seq_len,
                init_seed=2000 + w_idx,
            ),
            DyckGRUBody(
                body_id=f"{w_label}_gru_rand",
                input_dim=w_params.vocab_size,
                seq_len=w_params.seq_len,
                init_seed=2000 + w_idx,
            ),
            BODY_FIT_SPECIFIC["gru"],
        ),
        (
            "pair_cnn",
            "pair_grid",
            DyckPairCNNBody(
                body_id=f"{w_label}_pair_cnn",
                in_channels=2 * w_params.max_k + 2,
                seq_len=w_params.seq_len,
                init_seed=3000 + w_idx,
            ),
            DyckPairCNNBody(
                body_id=f"{w_label}_pair_cnn_rand",
                in_channels=2 * w_params.max_k + 2,
                seq_len=w_params.seq_len,
                init_seed=3000 + w_idx,
            ),
            BODY_FIT_SPECIFIC["pair_cnn"],
        ),
    ]

    trained_bodies: dict[str, Any] = {}
    body_reports: dict[str, Any] = {}
    body_layer_charts: dict[str, dict[str, LocalChart]] = {}

    for b_idx, (b_name, v_name, body, rand_body, fit_extra) in enumerate(body_defs):
        t0_b = time.perf_counter()
        train_rep = body.fit(
            train_views[v_name],
            train_y,
            seed=1100 + w_idx * 10 + b_idx,
            epochs=body_epochs,
            batch_size=int(BODY_FIT_COMMON["batch_size"]),
            betas=tuple(BODY_FIT_COMMON["betas"]),
            eps=float(BODY_FIT_COMMON["eps"]),
            weight_decay=float(BODY_FIT_COMMON["weight_decay"]),
            grad_clip=float(BODY_FIT_COMMON["grad_clip"]),
            runtime_config=runtime_cfg,
            **fit_extra,
        )
        elapsed_b = float(time.perf_counter() - t0_b)
        trained_bodies[b_name] = body

        eval_preds = body.predict(eval_views[v_name], runtime_config=runtime_cfg)
        eval_metrics = compute_multi_slot_metrics(eval_y, eval_preds)

        z_probe_tr = body.extract_embeddings(
            probe_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        z_eval_tr = body.extract_embeddings(
            eval_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        probe_trained = _fit_frozen_linear_slot_probe(
            z_probe_tr,
            probe_y,
            z_eval_tr,
            eval_y,
            seed=4000 + w_idx * 10 + b_idx,
            steps=probe_steps,
        )

        z_probe_rd = rand_body.extract_embeddings(
            probe_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        z_eval_rd = rand_body.extract_embeddings(
            eval_views[v_name], ["latent"], runtime_config=runtime_cfg
        )["latent"].embeddings
        probe_rand = _fit_frozen_linear_slot_probe(
            z_probe_rd,
            probe_y,
            z_eval_rd,
            eval_y,
            seed=4000 + w_idx * 10 + b_idx,
            steps=probe_steps,
        )

        ghost_bundles = body.extract_embeddings(
            ghost_views[v_name], body.available_layers, runtime_config=runtime_cfg
        )
        health = check_representation_health(ghost_bundles["latent"])
        l_charts: dict[str, LocalChart] = {}
        l_scan: dict[str, Any] = {}
        for l_idx, lname in enumerate(body.available_layers):
            ch = build_local_chart(ghost_bundles[lname], k=KNN_K, metric=METRIC)
            l_charts[lname] = ch
            cal_l = calibrate_pair(
                ch,
                gt_chart,
                n_permutations=n_perm_cal,
                seed=800 + w_idx * 100 + b_idx * 10 + l_idx,
            )
            prf_l = evaluate_chart_against_ground_truth(ch, gt_chart)
            l_scan[lname] = {
                "calibrated_alignment": float(cal_l.calibrated_score),
                "f1": float(prf_l["f1"]),
            }
        body_layer_charts[body.body_id] = l_charts

        body_spec = body.spec()
        body_reports[b_name] = {
            "body_id": body.body_id,
            "architecture": body_spec.architecture,
            "view_name": v_name,
            "available_layers": list(body.available_layers),
            "layer_dims": dict(body_spec.layer_dims),
            "parameter_count": int(body_spec.hyperparams["parameter_count"]),
            "elapsed_sec": elapsed_b,
            "hyperparams": train_rep["hyperparams"],
            "init_weight_l2_norm": float(train_rep["init_weight_l2_norm"]),
            "final_weight_l2_norm": float(train_rep["final_weight_l2_norm"]),
            "train_metrics": train_rep["train_metrics"],
            "eval_metrics": eval_metrics,
            "oracle_vs_random_probe": {
                "trained": probe_trained,
                "random_init": probe_rand,
                "oracle_gt_random_exact": bool(
                    probe_trained["exact_match_acc"] > probe_rand["exact_match_acc"]
                ),
                "oracle_gt_random_slot": bool(
                    probe_trained["slot_acc"] > probe_rand["slot_acc"]
                ),
            },
            "latent_health": {
                "effective_rank": float(health.effective_rank),
                "is_collapsed": bool(health.is_collapsed),
            },
            "layer_gt_scan": l_scan,
        }
        print(
            f"  [{w_label}/{b_name}] exact={eval_metrics['exact_match_acc']:.3f} "
            f"slot={eval_metrics['slot_acc']:.4f} top={eval_metrics['top_of_stack_acc']:.3f} "
            f"erank={health.effective_rank:.2f} ({elapsed_b:.1f}s)",
            flush=True,
        )

    # Unsupervised layer selection + primary 3-body Consensus Ghost (min_agreement=0.60)
    selection = select_best_ghost_layers(
        body_layer_charts, n_permutations=n_perm_cal, seed=900 + w_idx
    )
    selected_charts_list = [
        body_layer_charts[bid][lname] for bid, lname in selection.selected_layers.items()
    ]
    consensus_res = extract_consensus_ghost(
        world_id=world.world_id,
        charts=selected_charts_list,
        min_agreement=MIN_AGREEMENT_PRIMARY,
        mutual=MUTUAL_CONSENSUS,
        n_permutations=n_perm_cal,
        seed=920 + w_idx,
        body_reliability_weights=selection.body_reliability_weights,
    )
    consensus_ghost = consensus_res.ghost
    if consensus_ghost is None:
        raise RuntimeError(
            f"Consensus ghost extraction returned None for {w_label} "
            f"(min_agreement={MIN_AGREEMENT_PRIMARY})."
        )
    cg_stats = _compute_undirected_graph_stats(consensus_ghost, state_dist)
    cg_gt_eval = evaluate_ghost_against_ground_truth(consensus_ghost, gt_chart)
    cg_chart = _ghost_to_local_chart(consensus_ghost, f"{w_label}_consensus")
    cg_gt_cal = calibrate_pair(cg_chart, gt_chart, n_permutations=n_perm_cal, seed=950 + w_idx)

    null_dp = make_rewired_null_ghost(
        consensus_ghost, seed=5000 + w_idx * 10, mode="degree_preserving", n_swaps_factor=10
    )
    null_er = make_rewired_null_ghost(
        consensus_ghost, seed=5001 + w_idx * 10, mode="erdos_renyi", n_swaps_factor=10
    )
    null_dp_cal = calibrate_pair(
        _ghost_to_local_chart(null_dp, "null_dp"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=960 + w_idx,
    )
    null_er_cal = calibrate_pair(
        _ghost_to_local_chart(null_er, "null_er"),
        gt_chart,
        n_permutations=n_perm_cal,
        seed=970 + w_idx,
    )
    null_dp_f1 = float(evaluate_ghost_against_ground_truth(null_dp, gt_chart)["f1"])
    null_er_f1 = float(evaluate_ghost_against_ground_truth(null_er, gt_chart)["f1"])
    max_null_cal = max(float(null_dp_cal.calibrated_score), float(null_er_cal.calibrated_score))
    max_null_f1 = max(null_dp_f1, null_er_f1)

    # Non-blocking 0.66 sensitivity audit for Depth Ladder worlds (zero additional training)
    sensitivity_066: dict[str, Any] | None = None
    if spec.is_depth_ladder:
        sens_res = extract_consensus_ghost(
            world_id=world.world_id,
            charts=selected_charts_list,
            min_agreement=MIN_AGREEMENT_SENSITIVITY,
            mutual=MUTUAL_CONSENSUS,
            n_permutations=n_perm_cal,
            seed=930 + w_idx,
            body_reliability_weights=selection.body_reliability_weights,
        )
        if sens_res.ghost is not None:
            sens_ghost = sens_res.ghost
            sens_stats = _compute_undirected_graph_stats(sens_ghost, state_dist)
            sens_gt_eval = evaluate_ghost_against_ground_truth(sens_ghost, gt_chart)
            sens_gt_cal = calibrate_pair(
                _ghost_to_local_chart(sens_ghost, f"{w_label}_consensus_066"),
                gt_chart,
                n_permutations=n_perm_cal,
                seed=955 + w_idx,
            )
            sensitivity_066 = {
                "min_agreement": MIN_AGREEMENT_SENSITIVITY,
                "ghost_extracted": True,
                "calibrated_alignment": float(sens_gt_cal.calibrated_score),
                "f1": float(sens_gt_eval["f1"]),
                "precision": float(sens_gt_eval["precision"]),
                "recall": float(sens_gt_eval["recall"]),
                "stats": sens_stats,
                "ghost_graph": _serialize_ghost_graph(sens_ghost),
            }
        else:
            sensitivity_066 = {
                "min_agreement": MIN_AGREEMENT_SENSITIVITY,
                "ghost_extracted": False,
                "calibrated_alignment": None,
                "f1": None,
                "precision": None,
                "recall": None,
                "stats": None,
                "ghost_graph": None,
            }

    elapsed_world = float(time.perf_counter() - t0_world)
    print(
        f"  [{w_label}/consensus@0.60] layers={selection.selected_layers} "
        f"LCC={cg_stats['lcc_ratio']:.3f} iso={cg_stats['isolated_ratio']:.3f} "
        f"deg={cg_stats['mean_degree']:.2f} cal={cg_gt_cal.calibrated_score:.3f} "
        f"F1={cg_gt_eval['f1']:.3f} ({elapsed_world:.1f}s)",
        flush=True,
    )

    world_ckpt_payload: dict[str, Any] = {
        "ckpt_schema_version": WORLD_CKPT_SCHEMA_VERSION,
        "config_signature": expected_sig,
        "world_key": w_label,
        "world_id": world.world_id,
        "role": spec.role,
        "is_dyck": bool(spec.is_dyck),
        "is_depth_ladder": bool(spec.is_depth_ladder),
        "spec_index": int(w_idx),
        "params": w_params.to_dict(),
        "elapsed_sec": elapsed_world,
        "string_overlap_rate": float(overlap_rate),
        "gt_graph_stats": gt_stats,
        "surface_hamming_vs_gt": {
            "calibrated_alignment": float(ham_cal.calibrated_score),
            "raw_score": float(ham_cal.raw_score),
            "f1": float(ham_prf["f1"]),
        },
        "bodies": body_reports,
        "selected_layers": dict(selection.selected_layers),
        "selection_mean_pairwise_alignment": float(selection.mean_calibrated_alignment),
        "reliability_weights": {k: float(v) for k, v in selection.body_reliability_weights.items()},
        "consensus_ghost": {
            "min_agreement": MIN_AGREEMENT_PRIMARY,
            "mutual": MUTUAL_CONSENSUS,
            "k": KNN_K,
            "metric": METRIC,
            "calibrated_alignment": float(cg_gt_cal.calibrated_score),
            "f1": float(cg_gt_eval["f1"]),
            "precision": float(cg_gt_eval["precision"]),
            "recall": float(cg_gt_eval["recall"]),
            "stats": cg_stats,
        },
        "raw_3_views": raw_view_scores,
        "max_raw_view_calibrated_alignment": float(max_raw_cal),
        "max_raw_view_f1": float(max_raw_f1),
        "rewired_nulls": {
            "degree_preserving": {
                "calibrated_alignment": float(null_dp_cal.calibrated_score),
                "f1": null_dp_f1,
            },
            "erdos_renyi": {
                "calibrated_alignment": float(null_er_cal.calibrated_score),
                "f1": null_er_f1,
            },
            "max_null_calibrated_alignment": float(max_null_cal),
            "max_null_f1": float(max_null_f1),
        },
        "beats_max_rewired_null_cal": bool(float(cg_gt_cal.calibrated_score) > max_null_cal),
        "beats_max_raw_views_cal": bool(float(cg_gt_cal.calibrated_score) > max_raw_cal),
        "beats_max_rewired_null_f1": bool(float(cg_gt_eval["f1"]) > max_null_f1),
        "beats_max_raw_views_f1": bool(float(cg_gt_eval["f1"]) > max_raw_f1),
        "sensitivity_066": sensitivity_066,
        "consensus_ghost_graph": _serialize_ghost_graph(consensus_ghost),
        "gt_ghost_graph": _serialize_ghost_graph(gt_ghost),
    }

    # Atomic save: weights FIRST, then world_result.json commit marker LAST
    ckpt_world_dir.mkdir(parents=True, exist_ok=True)
    for b_name in ("transformer", "gru", "pair_cnn"):
        _atomic_save_body_safetensors(trained_bodies[b_name], ckpt_world_dir / f"{b_name}.safetensors")
    _atomic_write_json(ckpt_world_dir / "world_result.json", world_ckpt_payload)

    return world_ckpt_payload, False


def _reconstruct_frozen_4w_detector(
    *,
    atlas_4w_json: Path,
    u25_summary_json: Path,
    n_null_rewires: int,
) -> tuple[TwoAxisOODDetector, dict[str, Any]]:
    """Zero-retrain reconstruction of frozen 4W Atlas (cluster_independent 0.15 / 0.05)."""
    if not atlas_4w_json.exists():
        raise FileNotFoundError(f"4W Atlas JSON not found: {atlas_4w_json}")
    if not u25_summary_json.exists():
        raise FileNotFoundError(f"Phase U-2.5 summary JSON not found: {u25_summary_json}")

    raw_4w = json.loads(
        atlas_4w_json.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    u25_summary = json.loads(
        u25_summary_json.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )

    u25_s2 = u25_summary["section2_exp10_3w_to_4w_reverification"]
    cond_dict = u25_s2["config"]["condition_config"]
    labels = tuple(str(x) for x in raw_4w["cluster_labels"])

    x_local = (
        np.asarray(raw_4w["z_atlas"], dtype=np.float64)
        * np.asarray(raw_4w["std"], dtype=np.float64)[None, :]
        + np.asarray(raw_4w["mean"], dtype=np.float64)[None, :]
    )
    x_geo = (
        np.asarray(raw_4w["geo_z_atlas"], dtype=np.float64)
        * np.asarray(raw_4w["geo_std"], dtype=np.float64)[None, :]
        + np.asarray(raw_4w["geo_mean"], dtype=np.float64)[None, :]
    )

    cfg = TwoAxisOODConfig(
        condition_config=GhostConditionConfig(**cond_dict),
        k_neighbors=2,
        n_null_rewires=n_null_rewires,
        cluster_scale_rel_floor=0.15,
        cluster_scale_abs_floor=0.05,
        block_aggregation="max_block",
        include_edge_weights=False,
        include_geodesic_block=True,
        scaling_mode="cluster_independent",
        threshold_mode="cluster_robust",
    )
    helper = TwoAxisOODDetector(cfg)
    b1 = helper._fit_single_block(x_local, labels)
    b2 = helper._fit_single_block(x_geo, labels)

    def _serialize_scalers(scalers: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        return {
            cname: {
                "mean": st["mean"].tolist(),
                "std": st["std"].tolist(),
                "z_atlas": st["z_atlas"].tolist(),
                "threshold": float(st["threshold"]),
            }
            for cname, st in scalers.items()
        }

    payload = {
        "config": cfg.to_dict(),
        "is_fitted": True,
        "feature_names": list(raw_4w["feature_names"]),
        "geo_feature_names": list(raw_4w["geo_feature_names"]),
        "cluster_labels": list(labels),
        "mean": b1["mean"].tolist(),
        "std": b1["std"].tolist(),
        "z_atlas": b1["z_atlas"].tolist(),
        "loo_mean": b1["loo_mean"],
        "loo_std": b1["loo_std"],
        "loo_max": b1["loo_max"],
        "loo_median": b1["loo_median"],
        "loo_mad_std": b1["loo_mad_std"],
        "atlas_threshold": b1["atlas_threshold"],
        "per_cluster_thresholds": b1["per_cluster_thresholds"],
        "cluster_scalers": _serialize_scalers(b1["cluster_scalers"]),
        "geo_mean": b2["mean"].tolist(),
        "geo_std": b2["std"].tolist(),
        "geo_z_atlas": b2["z_atlas"].tolist(),
        "geo_loo_mean": b2["loo_mean"],
        "geo_loo_std": b2["loo_std"],
        "geo_loo_max": b2["loo_max"],
        "geo_loo_median": b2["loo_median"],
        "geo_loo_mad_std": b2["loo_mad_std"],
        "geo_atlas_threshold": b2["atlas_threshold"],
        "geo_per_cluster_thresholds": b2["per_cluster_thresholds"],
        "geo_cluster_scalers": _serialize_scalers(b2["cluster_scalers"]),
    }

    detector = TwoAxisOODDetector.from_dict(payload)
    ref_local = u25_s2["thresholds_4w_local"]
    ref_geo = u25_s2["thresholds_4w_geo"]

    diffs_local: dict[str, float] = {}
    diffs_geo: dict[str, float] = {}
    for cname in sorted(ref_local.keys()):
        dl = abs(float(detector.per_cluster_thresholds[cname]) - float(ref_local[cname]))
        dg = abs(float(detector.geo_per_cluster_thresholds[cname]) - float(ref_geo[cname]))
        diffs_local[cname] = dl
        diffs_geo[cname] = dg

    max_diff = max(max(diffs_local.values()), max(diffs_geo.values()))
    if not math.isfinite(max_diff) or max_diff > 1e-10:
        raise ValueError(
            "Reconstructed 4W Atlas thresholds drifted from phase_u25_ood_audit "
            f"(max_abs_diff={max_diff:.3e} > 1e-10)."
        )

    audit = {
        "source_detector_json": str(atlas_4w_json),
        "reference_u25_summary": str(u25_summary_json),
        "atlas_size": int(detector.atlas_size),
        "n_null_rewires": int(n_null_rewires),
        "thresholds_local": {k: float(v) for k, v in detector.per_cluster_thresholds.items()},
        "thresholds_geo": {k: float(v) for k, v in detector.geo_per_cluster_thresholds.items()},
        "abs_diffs_local": diffs_local,
        "abs_diffs_geo": diffs_geo,
        "max_abs_diff": float(max_diff),
        "verified_within_1e10": True,
    }
    return detector, audit


def _resolve_exp09_corpus_dir(
    explicit_dir: Path | None,
    atlas_4w_json: Path,
) -> Path:
    """Locate the read-only exp09 3W safetensors corpus directory (local or Drive layout)."""
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.append(DEFAULT_EXP09_CORPUS_DIR)
    # Colab Drive sibling discovery relative to --atlas-4w-json
    atlas_resolved = atlas_4w_json.resolve()
    candidates.append(atlas_resolved.parent.parent / "exp09_unified_3world_wd" / "corpus")
    candidates.append(atlas_resolved.parent / "exp09_unified_3world_wd" / "corpus")
    for cand in candidates:
        if (cand / "corpus_manifest.json").exists():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Could not locate exp09_unified_3world_wd/corpus/corpus_manifest.json required for "
        f"deterministic 3W Known Holdout 6-graph zero-drift verification. Searched: [{searched}]. "
        "Pass --exp09-corpus-dir or place exp09_unified_3world_wd/corpus under Drive artifacts/."
    )


def _load_3w_known_holdouts_readonly(
    *,
    quick: bool,
    exp09_corpus_dir: Path,
) -> tuple[list[GhostGraph], list[str]]:
    """Read-only import of exp10's _build_3world_atlas_and_holdout_ghosts (no neural retrain)."""
    if not EXP10_SCRIPT_PATH.exists():
        raise FileNotFoundError(f"Expected exp10 script not found: {EXP10_SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("_ghost_exp10_readonly", str(EXP10_SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {EXP10_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Point module-level read-only paths to resolved exp09 corpus dir (supports Colab Drive)
    mod.EXP09_CORPUS_DIR = exp09_corpus_dir
    mod.EXP09_MANIFEST_PATH = exp09_corpus_dir / "corpus_manifest.json"

    _, _, holdout_graphs, holdout_labels = mod._build_3world_atlas_and_holdout_ghosts(quick=quick)
    if len(holdout_graphs) != 6 or len(holdout_labels) != 6:
        raise ValueError(
            f"Expected 6 deterministic 3W Known Holdout graphs, got {len(holdout_graphs)}."
        )
    return list(holdout_graphs), list(holdout_labels)


def _classify_quadrant(*, is_ood_atlas: bool, is_structured: bool) -> str:
    if not is_ood_atlas and is_structured:
        return "known_in_atlas"
    if is_ood_atlas and is_structured:
        return "unknown_frontier"
    if is_ood_atlas and not is_structured:
        return "broken_noise"
    return "degenerate_in_range"


def _score_graph_two_axis(
    detector: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> dict[str, Any]:
    """Run TwoAxisOODDetector.score() (internally timing Axis 1 and Axis 2) and format report."""
    full = detector.score(graph, seed=seed)
    speedup = float(full.total_latency_ms / max(full.axis1_latency_ms, 1e-9))
    return {
        "atlas_ood_ratio": float(full.atlas_ood_ratio),
        "local_block_ood_ratio": float(full.local_block_ood_ratio),
        "geodesic_block_ood_ratio": float(full.geodesic_block_ood_ratio)
        if full.geodesic_block_ood_ratio is not None
        else None,
        "dominant_atlas_block": str(full.dominant_atlas_block),
        "closest_cluster": full.closest_cluster,
        "per_cluster_ood_ratio": {
            str(k): float(v) for k, v in full.per_cluster_ood_ratio.items()
        },
        "is_ood_atlas": bool(full.is_ood_atlas),
        "struct_z_score": float(full.struct_z_score),
        "struct_empirical_p": float(full.struct_empirical_p),
        "is_structured": bool(full.is_structured),
        "quadrant": str(full.quadrant),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in full.top_atlas_drivers],
        "axis1_latency_ms": float(full.axis1_latency_ms),
        "axis2_latency_ms": float(full.axis2_latency_ms),
        "total_latency_ms": float(full.total_latency_ms),
        "speedup_ratio": speedup,
    }


def _score_graph_4w_and_5w(
    detector_4w: TwoAxisOODDetector,
    detector_5w: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score graph on 4W and 5W Atlases without redundant Axis 2 rewirings.

    Axis 2 (Rewired Null structural significance) is strictly independent of the Atlas;
    combining ``detector_4w.score()`` with ``detector_5w.score_axis1()`` is mathematically
    bit-identical to running ``detector_5w.score()`` separately.
    """
    res_4w = _score_graph_two_axis(detector_4w, graph, seed=seed)
    a1_5w = detector_5w.score_axis1(graph)
    total_5w_ms = float(a1_5w.axis1_latency_ms + res_4w["axis2_latency_ms"])
    speedup_5w = float(total_5w_ms / max(a1_5w.axis1_latency_ms, 1e-9))
    res_5w = {
        "atlas_ood_ratio": float(a1_5w.atlas_ood_ratio),
        "local_block_ood_ratio": float(a1_5w.local_block_ood_ratio),
        "geodesic_block_ood_ratio": float(a1_5w.geodesic_block_ood_ratio)
        if a1_5w.geodesic_block_ood_ratio is not None
        else None,
        "dominant_atlas_block": str(a1_5w.dominant_atlas_block),
        "closest_cluster": a1_5w.closest_cluster,
        "per_cluster_ood_ratio": {
            str(k): float(v) for k, v in a1_5w.per_cluster_ood_ratio.items()
        },
        "is_ood_atlas": bool(a1_5w.is_ood_atlas),
        "struct_z_score": float(res_4w["struct_z_score"]),
        "struct_empirical_p": float(res_4w["struct_empirical_p"]),
        "is_structured": bool(res_4w["is_structured"]),
        "quadrant": _classify_quadrant(
            is_ood_atlas=bool(a1_5w.is_ood_atlas),
            is_structured=bool(res_4w["is_structured"]),
        ),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in a1_5w.top_atlas_drivers],
        "axis1_latency_ms": float(a1_5w.axis1_latency_ms),
        "axis2_latency_ms": float(res_4w["axis2_latency_ms"]),
        "total_latency_ms": total_5w_ms,
        "speedup_ratio": speedup_5w,
    }
    return res_4w, res_5w


def _nested_max_abs_diff(a: Any, b: Any) -> float:
    """Recursively compute max absolute difference between two JSON-like structures."""
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(
            a, bool
        ) and not isinstance(b, bool):
            return abs(float(a) - float(b))
        raise ValueError(f"Structure type mismatch during roundtrip check: {type(a)} vs {type(b)}")
    if isinstance(a, bool) or a is None or isinstance(a, str):
        if a != b:
            raise ValueError(f"Non-numeric value mismatch during roundtrip check: {a!r} vs {b!r}")
        return 0.0
    if isinstance(a, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"List length mismatch: {len(a)} vs {len(b)}")
        return max((_nested_max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, Mapping):
        if set(a.keys()) != set(b.keys()):
            raise ValueError(f"Dict keys mismatch: {set(a.keys())} vs {set(b.keys())}")
        return max((_nested_max_abs_diff(a[k], b[k]) for k in a.keys()), default=0.0)
    raise ValueError(f"Unsupported type in roundtrip comparison: {type(a)}")


def _strip_graphs_for_summary(ckpt_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep summary.json lean by removing raw serialized GhostGraphs stored in checkpoints."""
    out = {
        k: v
        for k, v in ckpt_payload.items()
        if k not in ("consensus_ghost_graph", "gt_ghost_graph", "sensitivity_066")
    }
    sens = ckpt_payload.get("sensitivity_066")
    if isinstance(sens, Mapping):
        out["sensitivity_066"] = {k: v for k, v in sens.items() if k != "ghost_graph"}
    else:
        out["sensitivity_066"] = None
    return out


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    quick = bool(args.quick)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = (
        Path(args.checkpoint_dir) if args.checkpoint_dir is not None else out_dir / "checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    atlas_4w_json = Path(args.atlas_4w_json)
    u25_summary_json = Path(args.u25_summary_json)
    exp09_corpus_dir = _resolve_exp09_corpus_dir(
        Path(args.exp09_corpus_dir) if args.exp09_corpus_dir is not None else None,
        atlas_4w_json,
    )

    runtime_cfg = RuntimePrecisionConfig(
        device=args.device,
        use_bf16=bool(args.bf16),
        require_bf16_support=False,
        deterministic=False,
        seed=42,
    )
    resolved_rt = resolve_runtime(runtime_cfg)

    if quick:
        split_sizes = {"train": 600, "probe_train": 160, "eval": 160, "ghost": 160}
        body_epochs = 4
        n_perm_cal = 20
        n_null_rewires = 8
        probe_steps = 100
    else:
        split_sizes = {"train": 2400, "probe_train": 320, "eval": 400, "ghost": 160}
        body_epochs = 45
        n_perm_cal = 100
        n_null_rewires = 25
        probe_steps = 250

    specs = build_world_specs(quick=quick)
    print(
        f"[exp11] Starting World #5 Dyck-k experiment: quick={quick} n_worlds={len(specs)} "
        f"device={resolved_rt.device} amp={resolved_rt.amp_enabled} "
        f"fallback={resolved_rt.fallback_reason} resume={bool(args.resume)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 1: Reconstruct frozen 4W Atlas & verify <= 1e-10 vs U-2.5
    # ------------------------------------------------------------------
    detector_4w, atlas_4w_audit = _reconstruct_frozen_4w_detector(
        atlas_4w_json=atlas_4w_json,
        u25_summary_json=u25_summary_json,
        n_null_rewires=n_null_rewires,
    )
    print(
        f"[exp11] Frozen 4W Atlas verified (atlas_size={detector_4w.atlas_size}, "
        f"max_abs_diff={atlas_4w_audit['max_abs_diff']:.3e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 2: Train or Resume all unique worlds (20 full / 7 quick)
    # ------------------------------------------------------------------
    world_records: dict[str, dict[str, Any]] = {}
    consensus_ghosts: dict[str, GhostGraph] = {}
    gt_ghosts: dict[str, GhostGraph] = {}
    sens066_ghosts: dict[str, GhostGraph] = {}
    resumed_keys: list[str] = []
    trained_keys: list[str] = []

    for spec in specs:
        rec, was_resumed = _train_or_resume_world(
            spec,
            quick=quick,
            split_sizes=split_sizes,
            body_epochs=body_epochs,
            n_perm_cal=n_perm_cal,
            probe_steps=probe_steps,
            runtime_cfg=runtime_cfg,
            checkpoint_dir=checkpoint_dir,
            resume=bool(args.resume),
        )
        world_records[spec.key] = rec
        consensus_ghosts[spec.key] = _deserialize_ghost_graph(rec["consensus_ghost_graph"])
        gt_ghosts[spec.key] = _deserialize_ghost_graph(rec["gt_ghost_graph"])
        sens = rec.get("sensitivity_066")
        if isinstance(sens, Mapping) and sens.get("ghost_graph") is not None:
            sens066_ghosts[spec.key] = _deserialize_ghost_graph(sens["ghost_graph"])
        if was_resumed:
            resumed_keys.append(spec.key)
        else:
            trained_keys.append(spec.key)

    # ------------------------------------------------------------------
    # Phase 3: Incremental 4W -> 5W Atlas Expansion & Zero-Drift Verification
    # ------------------------------------------------------------------
    corpus_specs = [sp for sp in specs if sp.role == "corpus"]
    dyck_corpus_ghosts = [consensus_ghosts[sp.key] for sp in corpus_specs]

    detector_5w = TwoAxisOODDetector.from_dict(detector_4w.to_dict())
    detector_5w.add_cluster("dyck", dyck_corpus_ghosts)

    # Verify zero threshold drift on all 4 existing clusters
    existing_thresh_drift_local: dict[str, float] = {}
    existing_thresh_drift_geo: dict[str, float] = {}
    for cname in EXISTING_4W_CLUSTERS:
        existing_thresh_drift_local[cname] = abs(
            float(detector_5w.per_cluster_thresholds[cname])
            - float(detector_4w.per_cluster_thresholds[cname])
        )
        existing_thresh_drift_geo[cname] = abs(
            float(detector_5w.geo_per_cluster_thresholds[cname])
            - float(detector_4w.geo_per_cluster_thresholds[cname])
        )
    max_existing_threshold_drift = max(
        max(existing_thresh_drift_local.values()),
        max(existing_thresh_drift_geo.values()),
    )
    if max_existing_threshold_drift != 0.0:
        raise RuntimeError(
            f"Non-zero threshold drift on existing 4 clusters after add_cluster('dyck'): "
            f"{max_existing_threshold_drift:.3e}"
        )

    # Save ood_detector_5world.json atomically and verify exact roundtrip
    ood_5w_path = out_dir / OOD_5W_FILENAME
    ood_5w_json_str = detector_5w.to_json()
    _atomic_write_text(ood_5w_path, ood_5w_json_str)
    reloaded_5w = TwoAxisOODDetector.from_json(ood_5w_path.read_text(encoding="utf-8"))
    roundtrip_dict_max_abs_diff = _nested_max_abs_diff(
        detector_5w.to_dict(), reloaded_5w.to_dict()
    )
    probe_graph_rt = dyck_corpus_ghosts[0]
    a1_orig = detector_5w.score_axis1(probe_graph_rt)
    a1_reloaded = reloaded_5w.score_axis1(probe_graph_rt)
    roundtrip_score_diff = max(
        abs(float(a1_orig.atlas_ood_ratio) - float(a1_reloaded.atlas_ood_ratio)),
        abs(float(a1_orig.local_block_ood_ratio) - float(a1_reloaded.local_block_ood_ratio)),
        abs(
            float(a1_orig.geodesic_block_ood_ratio or 0.0)
            - float(a1_reloaded.geodesic_block_ood_ratio or 0.0)
        ),
    )
    roundtrip_max_abs_diff = max(roundtrip_dict_max_abs_diff, roundtrip_score_diff)
    if roundtrip_max_abs_diff != 0.0:
        raise RuntimeError(
            f"ood_detector_5world.json roundtrip mismatch: max_abs_diff={roundtrip_max_abs_diff:.3e}"
        )

    # 3W Known Holdout 6-graph deterministic reconstruction & 4W vs 5W zero-drift verification
    holdout_3w_graphs, holdout_3w_labels = _load_3w_known_holdouts_readonly(
        quick=quick, exp09_corpus_dir=exp09_corpus_dir
    )
    known_3w_items: list[dict[str, Any]] = []
    known_3w_max_ratio_drift = 0.0
    known_3w_max_existing4_drift = 0.0
    known_3w_split_vs_full_max_diff = 0.0
    for idx_3w, (g_3w, lbl_3w) in enumerate(zip(holdout_3w_graphs, holdout_3w_labels)):
        seed_3w = 11000 + idx_3w * 100
        a1_4w = detector_4w.score_axis1(g_3w)
        a1_5w = detector_5w.score_axis1(g_3w)
        s4w, s5w = _score_graph_4w_and_5w(detector_4w, detector_5w, g_3w, seed=seed_3w)

        split_diff = max(
            abs(float(a1_4w.atlas_ood_ratio) - float(s4w["atlas_ood_ratio"])),
            abs(float(a1_5w.atlas_ood_ratio) - float(s5w["atlas_ood_ratio"])),
        )
        if idx_3w == 0:
            a2_5w = detector_5w.score_axis2(g_3w, seed=seed_3w)
            split_diff = max(
                split_diff,
                abs(float(a2_5w.struct_z_score) - float(s5w["struct_z_score"])),
            )
        known_3w_split_vs_full_max_diff = max(known_3w_split_vs_full_max_diff, split_diff)

        ratio_drift = max(
            abs(float(s5w["atlas_ood_ratio"]) - float(s4w["atlas_ood_ratio"])),
            abs(float(s5w["local_block_ood_ratio"]) - float(s4w["local_block_ood_ratio"])),
            abs(
                float(s5w["geodesic_block_ood_ratio"] or 0.0)
                - float(s4w["geodesic_block_ood_ratio"] or 0.0)
            ),
        )
        existing4_drift = max(
            abs(
                float(s5w["per_cluster_ood_ratio"][c])
                - float(s4w["per_cluster_ood_ratio"][c])
            )
            for c in EXISTING_4W_CLUSTERS
        )
        known_3w_max_ratio_drift = max(known_3w_max_ratio_drift, ratio_drift)
        known_3w_max_existing4_drift = max(known_3w_max_existing4_drift, existing4_drift)
        known_3w_items.append(
            {
                "index": idx_3w,
                "label": str(lbl_3w),
                "world_id": str(g_3w.world_id),
                "score_4w": s4w,
                "score_5w": s5w,
                "atlas_ood_ratio_drift": float(ratio_drift),
                "existing_4_cluster_ratio_drift": float(existing4_drift),
            }
        )

    known_3w_in_atlas_4w = sum(
        1 for it in known_3w_items if it["score_4w"]["quadrant"] == "known_in_atlas"
    )
    known_3w_in_atlas_5w = sum(
        1 for it in known_3w_items if it["score_5w"]["quadrant"] == "known_in_atlas"
    )
    print(
        f"[exp11] 4W->5W expansion verified: existing4_thresh_drift={max_existing_threshold_drift:.1e}, "
        f"3W_HO_drift={known_3w_max_ratio_drift:.1e}, 3W_HO_known={known_3w_in_atlas_5w}/6, "
        f"5W_json_rt_diff={roundtrip_max_abs_diff:.1e}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 4: 4W vs 5W 2-Axis OOD Evaluation Across All Target Groups
    # ------------------------------------------------------------------
    all_speedups: list[float] = []
    for it in known_3w_items:
        all_speedups.append(float(it["score_4w"]["speedup_ratio"]))
        all_speedups.append(float(it["score_5w"]["speedup_ratio"]))

    # 4A. Score GT and Consensus for all worlds on 4W and 5W
    ood_gt_4w: dict[str, dict[str, Any]] = {}
    ood_gt_5w: dict[str, dict[str, Any]] = {}
    ood_cons_4w: dict[str, dict[str, Any]] = {}
    ood_cons_5w: dict[str, dict[str, Any]] = {}

    for spec in specs:
        w_key = spec.key
        w_idx = spec.spec_index
        # Score GT for depth ladder + DFA contrasts (and holdouts for complete record)
        if spec.is_depth_ladder or spec.role in ("dfa_contrast", "holdout_deep", "holdout_shallow"):
            s_gt_4, s_gt_5 = _score_graph_4w_and_5w(
                detector_4w, detector_5w, gt_ghosts[w_key], seed=12000 + w_idx * 100
            )
            ood_gt_4w[w_key] = s_gt_4
            ood_gt_5w[w_key] = s_gt_5
            all_speedups.extend([float(s_gt_4["speedup_ratio"]), float(s_gt_5["speedup_ratio"])])

        s_cg_4, s_cg_5 = _score_graph_4w_and_5w(
            detector_4w, detector_5w, consensus_ghosts[w_key], seed=15000 + w_idx * 100
        )
        ood_cons_4w[w_key] = s_cg_4
        ood_cons_5w[w_key] = s_cg_5
        all_speedups.extend([float(s_cg_4["speedup_ratio"]), float(s_cg_5["speedup_ratio"])])

    # 4B. Depth Phase-Transition Ladder (D = 4, 5, 6, 7, 8) + 0.60 vs 0.66 sensitivity table
    ladder_specs = sorted(
        [sp for sp in specs if sp.is_depth_ladder],
        key=lambda sp: sp.params.max_depth,
    )
    ladder_depths = [float(sp.params.max_depth) for sp in ladder_specs]
    ladder_gt_atlas_4w = [float(ood_gt_4w[sp.key]["atlas_ood_ratio"]) for sp in ladder_specs]
    ladder_gt_geo_4w = [
        float(ood_gt_4w[sp.key]["geodesic_block_ood_ratio"]) for sp in ladder_specs
    ]
    ladder_cons_atlas_4w = [float(ood_cons_4w[sp.key]["atlas_ood_ratio"]) for sp in ladder_specs]
    ladder_cons_geo_4w = [
        float(ood_cons_4w[sp.key]["geodesic_block_ood_ratio"]) for sp in ladder_specs
    ]

    spearman_gt_atlas = compute_spearman_rho(ladder_depths, ladder_gt_atlas_4w)
    spearman_gt_geo = compute_spearman_rho(ladder_depths, ladder_gt_geo_4w)
    spearman_cons_atlas = compute_spearman_rho(ladder_depths, ladder_cons_atlas_4w)
    spearman_cons_geo = compute_spearman_rho(ladder_depths, ladder_cons_geo_4w)

    depth_ladder_rows: list[dict[str, Any]] = []
    sensitivity_060_vs_066_table: list[dict[str, Any]] = []
    for sp in ladder_specs:
        rec = world_records[sp.key]
        cg_060 = rec["consensus_ghost"]
        ood4_060 = ood_cons_4w[sp.key]
        ood5_060 = ood_cons_5w[sp.key]

        sens_066_meta = rec.get("sensitivity_066")
        sens_066_ood4_ratio: float | None = None
        sens_066_ood4_geo: float | None = None
        sens_066_ood4_quadrant: str | None = None
        if sp.key in sens066_ghosts:
            sens_a1 = detector_4w.score_axis1(sens066_ghosts[sp.key])
            sens_066_ood4_ratio = float(sens_a1.atlas_ood_ratio)
            sens_066_ood4_geo = (
                float(sens_a1.geodesic_block_ood_ratio)
                if sens_a1.geodesic_block_ood_ratio is not None
                else None
            )
            sens_066_ood4_quadrant = (
                "ood_axis1" if bool(sens_a1.is_ood_atlas) else "in_atlas_axis1"
            )

        depth_ladder_rows.append(
            {
                "world_key": sp.key,
                "n_types": int(sp.params.n_types),
                "max_depth": int(sp.params.max_depth),
                "n_states": int(sp.params.n_total_states),
                "shared_from_corpus": bool(sp.role == "corpus"),
                "gt_4w": ood_gt_4w[sp.key],
                "gt_5w": ood_gt_5w[sp.key],
                "consensus_4w": ood4_060,
                "consensus_5w": ood5_060,
            }
        )
        sensitivity_060_vs_066_table.append(
            {
                "world_key": sp.key,
                "max_depth": int(sp.params.max_depth),
                "min_agreement_060": {
                    "lcc_ratio": float(cg_060["stats"]["lcc_ratio"]),
                    "isolated_ratio": float(cg_060["stats"]["isolated_ratio"]),
                    "mean_degree": float(cg_060["stats"]["mean_degree"]),
                    "gt_calibrated_alignment": float(cg_060["calibrated_alignment"]),
                    "gt_f1": float(cg_060["f1"]),
                    "atlas_4w_ood_ratio": float(ood4_060["atlas_ood_ratio"]),
                    "atlas_4w_geodesic_ood_ratio": ood4_060["geodesic_block_ood_ratio"],
                    "atlas_4w_quadrant": str(ood4_060["quadrant"]),
                },
                "min_agreement_066": {
                    "ghost_extracted": bool(
                        isinstance(sens_066_meta, Mapping)
                        and sens_066_meta.get("ghost_extracted", False)
                    ),
                    "lcc_ratio": (
                        float(sens_066_meta["stats"]["lcc_ratio"])
                        if isinstance(sens_066_meta, Mapping)
                        and isinstance(sens_066_meta.get("stats"), Mapping)
                        else None
                    ),
                    "isolated_ratio": (
                        float(sens_066_meta["stats"]["isolated_ratio"])
                        if isinstance(sens_066_meta, Mapping)
                        and isinstance(sens_066_meta.get("stats"), Mapping)
                        else None
                    ),
                    "mean_degree": (
                        float(sens_066_meta["stats"]["mean_degree"])
                        if isinstance(sens_066_meta, Mapping)
                        and isinstance(sens_066_meta.get("stats"), Mapping)
                        else None
                    ),
                    "gt_calibrated_alignment": (
                        sens_066_meta.get("calibrated_alignment")
                        if isinstance(sens_066_meta, Mapping)
                        else None
                    ),
                    "gt_f1": (
                        sens_066_meta.get("f1") if isinstance(sens_066_meta, Mapping) else None
                    ),
                    "atlas_4w_ood_ratio": sens_066_ood4_ratio,
                    "atlas_4w_geodesic_ood_ratio": sens_066_ood4_geo,
                    "atlas_4w_quadrant": sens_066_ood4_quadrant,
                },
            }
        )

    # 4C. Corpus, Holdouts (Deep & Shallow), and Cross-Automaton DFA Contrasts
    corpus_ood_summary: dict[str, Any] = {
        sp.key: {
            "n_types": int(sp.params.n_types),
            "max_depth": int(sp.params.max_depth),
            "world_seed": int(sp.params.world_seed),
            "score_4w": ood_cons_4w[sp.key],
            "score_5w": ood_cons_5w[sp.key],
        }
        for sp in corpus_specs
    }
    corpus_4w_frontier_count = sum(
        1 for sp in corpus_specs if ood_cons_4w[sp.key]["quadrant"] == "unknown_frontier"
    )

    holdout_deep_specs = [sp for sp in specs if sp.role == "holdout_deep"]
    holdout_deep_closure: dict[str, Any] = {}
    for sp in holdout_deep_specs:
        s4 = ood_cons_4w[sp.key]
        s5 = ood_cons_5w[sp.key]
        holdout_deep_closure[sp.key] = {
            "n_types": int(sp.params.n_types),
            "max_depth": int(sp.params.max_depth),
            "world_seed": int(sp.params.world_seed),
            "score_4w": s4,
            "score_5w": s5,
            "detected_unknown_frontier_4w": bool(s4["quadrant"] == "unknown_frontier"),
            "closed_to_dyck_5w": bool(
                s5["quadrant"] == "known_in_atlas" and s5["closest_cluster"] == "dyck"
            ),
        }

    holdout_shallow_specs = [sp for sp in specs if sp.role == "holdout_shallow"]
    holdout_shallow_diag: dict[str, Any] = {
        sp.key: {
            "n_types": int(sp.params.n_types),
            "max_depth": int(sp.params.max_depth),
            "world_seed": int(sp.params.world_seed),
            "score_4w": ood_cons_4w[sp.key],
            "score_5w": ood_cons_5w[sp.key],
        }
        for sp in holdout_shallow_specs
    }

    dfa_specs = [sp for sp in specs if sp.role == "dfa_contrast"]
    dfa_contrast_summary: dict[str, Any] = {}
    for sp in dfa_specs:
        dfa_contrast_summary[sp.key] = {
            "mode": str(sp.params.mode),
            "params": sp.params.to_dict(),
            "gt_4w": ood_gt_4w[sp.key],
            "gt_5w": ood_gt_5w[sp.key],
            "consensus_4w": ood_cons_4w[sp.key],
            "consensus_5w": ood_cons_5w[sp.key],
            "stays_unknown_frontier_5w_consensus": bool(
                ood_cons_5w[sp.key]["quadrant"] == "unknown_frontier"
            ),
            "stays_unknown_frontier_5w_gt": bool(
                ood_gt_5w[sp.key]["quadrant"] == "unknown_frontier"
            ),
        }

    # 4D. Broken Noise (Rewired Null DP & ER) on 5W Atlas
    # Targets: depth ladder + all holdouts + DFA contrasts + 3W Known HO 6 graphs
    bn_targets: list[tuple[str, GhostGraph]] = []
    seen_bn_keys: set[str] = set()
    for sp in ladder_specs + holdout_deep_specs + holdout_shallow_specs + dfa_specs:
        if sp.key not in seen_bn_keys:
            seen_bn_keys.add(sp.key)
            bn_targets.append((sp.key, consensus_ghosts[sp.key]))
    for idx_3w, (g_3w, lbl_3w) in enumerate(zip(holdout_3w_graphs, holdout_3w_labels)):
        bn_targets.append((f"known_3w_{lbl_3w}_{idx_3w}", g_3w))

    broken_noise_items: list[dict[str, Any]] = []
    bn_n_not_structured = 0
    bn_n_quadrant_broken_noise = 0
    for bn_idx, (tag, base_graph) in enumerate(bn_targets):
        for mode_idx, rw_mode in enumerate(("degree_preserving", "erdos_renyi")):
            rw_graph = make_rewired_null_ghost(
                base_graph,
                seed=25000 + bn_idx * 20 + mode_idx,
                mode=rw_mode,
                n_swaps_factor=10,
            )
            s5 = _score_graph_two_axis(
                detector_5w, rw_graph, seed=30000 + bn_idx * 20 + mode_idx
            )
            all_speedups.append(float(s5["speedup_ratio"]))
            if not s5["is_structured"]:
                bn_n_not_structured += 1
            if s5["quadrant"] == "broken_noise":
                bn_n_quadrant_broken_noise += 1
            broken_noise_items.append(
                {
                    "tag": f"{tag}__{rw_mode}",
                    "source_tag": tag,
                    "rewire_mode": rw_mode,
                    "score_5w": s5,
                }
            )
    bn_total = len(broken_noise_items)
    bn_unstructured_rate = float(bn_n_not_structured / bn_total) if bn_total > 0 else 0.0
    bn_quadrant_rate = float(bn_n_quadrant_broken_noise / bn_total) if bn_total > 0 else 0.0

    # ------------------------------------------------------------------
    # Phase 5: Honest Pre-Registered Gate Evaluation (R2W5B-G1..G5)
    # ------------------------------------------------------------------
    dyck_specs = [sp for sp in specs if sp.is_dyck]
    all_overlap_zero = all(world_records[sp.key]["string_overlap_rate"] == 0.0 for sp in specs)
    all_gt_healthy = all(
        world_records[sp.key]["gt_graph_stats"]["lcc_ratio"] == 1.0
        and world_records[sp.key]["gt_graph_stats"]["isolated_ratio"] == 0.0
        and world_records[sp.key]["gt_graph_stats"]["d0_share"] == 0.0
        for sp in specs
    )

    dyck_body_checks: list[bool] = []
    dyck_oracle_checks: list[bool] = []
    dyck_exact_vals: list[float] = []
    dyck_slot_vals: list[float] = []
    for sp in dyck_specs:
        bodies = world_records[sp.key]["bodies"]
        for bn in ("transformer", "gru", "pair_cnn"):
            em = bodies[bn]["eval_metrics"]
            ex = float(em["exact_match_acc"])
            sl = float(em["slot_acc"])
            dyck_exact_vals.append(ex)
            dyck_slot_vals.append(sl)
            dyck_body_checks.append(ex >= 0.85 and sl >= 0.95)
            pr = bodies[bn]["oracle_vs_random_probe"]
            dyck_oracle_checks.append(
                bool(pr["oracle_gt_random_exact"] and pr["oracle_gt_random_slot"])
            )
    n_dyck_bodies = len(dyck_body_checks)
    n_dyck_bodies_pass_acc = sum(1 for ok in dyck_body_checks if ok)
    dyck_body_acc_rate = float(n_dyck_bodies_pass_acc / max(n_dyck_bodies, 1))
    all_dyck_oracle_ok = all(dyck_oracle_checks)

    dyck_cons_healthy_flags = [
        (
            world_records[sp.key]["consensus_ghost"]["stats"]["lcc_ratio"] >= 0.95
            and world_records[sp.key]["consensus_ghost"]["stats"]["isolated_ratio"] <= 0.05
            and world_records[sp.key]["consensus_ghost"]["stats"]["mean_degree"] >= 7.0
        )
        for sp in dyck_specs
    ]
    dyck_cons_beat_null_flags = [
        bool(world_records[sp.key]["beats_max_rewired_null_cal"]) for sp in dyck_specs
    ]
    dyck_cons_beat_raw_flags = [
        bool(world_records[sp.key]["beats_max_raw_views_cal"]) for sp in dyck_specs
    ]
    g1_pass = bool(
        all_overlap_zero
        and all_gt_healthy
        and dyck_body_acc_rate >= 0.95
        and all_dyck_oracle_ok
        and all(dyck_cons_healthy_flags)
        and all(dyck_cons_beat_null_flags)
        and all(dyck_cons_beat_raw_flags)
    )

    # R2W5B-G2: Depth D Phase Transition
    ladder_gt_q2_count = sum(
        1 for sp in ladder_specs if ood_gt_4w[sp.key]["quadrant"] == "unknown_frontier"
    )
    deep2_keys = ("dyck_k2_d7_s42", "dyck_k2_d8_s42")
    deep2_present_q2 = all(
        ood_cons_4w.get(k, {}).get("quadrant") == "unknown_frontier"
        for k in deep2_keys
        if k in ood_cons_4w
    )
    g2_pass = bool(
        ladder_gt_q2_count == len(ladder_specs)
        and spearman_cons_atlas >= 0.80
        and spearman_cons_geo >= 0.80
        and deep2_present_q2
        and len(sensitivity_060_vs_066_table) == len(ladder_specs)
    )

    # R2W5B-G3: 4W -> 5W Zero Drift & Fault Closure
    deep_ho_4w_frontier = [
        k for k, v in holdout_deep_closure.items() if v["detected_unknown_frontier_4w"]
    ]
    deep_ho_4w_frontier_closed_5w = [
        k for k in deep_ho_4w_frontier if holdout_deep_closure[k]["closed_to_dyck_5w"]
    ]
    min_required_4w_frontier = 1 if quick else 2
    g3_pass = bool(
        atlas_4w_audit["verified_within_1e10"]
        and max_existing_threshold_drift == 0.0
        and known_3w_max_ratio_drift == 0.0
        and known_3w_in_atlas_4w == 6
        and known_3w_in_atlas_5w == 6
        and roundtrip_max_abs_diff <= 1e-12
        and len(deep_ho_4w_frontier) >= min_required_4w_frontier
        and len(deep_ho_4w_frontier_closed_5w) == len(deep_ho_4w_frontier)
    )

    # R2W5B-G4: Cross-Automaton DFA, Broken Noise, Speedup
    mean_speedup = float(statistics.mean(all_speedups)) if all_speedups else 0.0
    min_speedup = float(min(all_speedups)) if all_speedups else 0.0
    g4_pass = bool(
        bn_unstructured_rate == 1.0
        and bn_quadrant_rate == 1.0
        and mean_speedup >= 10.0
    )

    # R2W5B-G5: Runtime Contract & Checkpoint Integrity (pytest + protected hashes checked externally)
    g5_runtime_ok = bool(
        all_overlap_zero
        and roundtrip_max_abs_diff == 0.0
        and max_existing_threshold_drift == 0.0
        and known_3w_split_vs_full_max_diff == 0.0
    )

    gates: dict[str, Any] = {
        "R2W5B-G1": {
            "status": "PASS" if g1_pass else "FAIL",
            "quick_mode": quick,
            "all_worlds_zero_string_overlap": all_overlap_zero,
            "all_worlds_gt_lcc1_iso0_d0_0": all_gt_healthy,
            "n_dyck_bodies_total": n_dyck_bodies,
            "n_dyck_bodies_pass_exact085_slot095": n_dyck_bodies_pass_acc,
            "dyck_body_pass_rate": dyck_body_acc_rate,
            "min_dyck_exact_match_acc": float(min(dyck_exact_vals)) if dyck_exact_vals else 0.0,
            "min_dyck_slot_acc": float(min(dyck_slot_vals)) if dyck_slot_vals else 0.0,
            "all_dyck_oracle_gt_random": all_dyck_oracle_ok,
            "n_dyck_consensus_healthy": int(sum(1 for ok in dyck_cons_healthy_flags if ok)),
            "n_dyck_consensus_beat_max_null_cal": int(
                sum(1 for ok in dyck_cons_beat_null_flags if ok)
            ),
            "n_dyck_consensus_beat_max_raw_cal": int(
                sum(1 for ok in dyck_cons_beat_raw_flags if ok)
            ),
            "n_dyck_worlds": len(dyck_specs),
        },
        "R2W5B-G2": {
            "status": "PASS" if g2_pass else "FAIL",
            "quick_mode": quick,
            "n_ladder_points": len(ladder_specs),
            "gt_quadrant_ii_count": int(ladder_gt_q2_count),
            "spearman_rho_gt_atlas_4w": float(spearman_gt_atlas),
            "spearman_rho_gt_geo_4w": float(spearman_gt_geo),
            "spearman_rho_consensus_atlas_4w": float(spearman_cons_atlas),
            "spearman_rho_consensus_geo_4w": float(spearman_cons_geo),
            "deep_k2_d7_and_k2_d8_quadrant_ii_4w": deep2_present_q2,
            "sensitivity_060_vs_066_recorded": len(sensitivity_060_vs_066_table)
            == len(ladder_specs),
        },
        "R2W5B-G3": {
            "status": "PASS" if g3_pass else "FAIL",
            "quick_mode": quick,
            "atlas_4w_threshold_max_abs_diff": float(atlas_4w_audit["max_abs_diff"]),
            "atlas_4w_threshold_within_1e10": bool(atlas_4w_audit["verified_within_1e10"]),
            "existing_4_cluster_max_threshold_drift": float(max_existing_threshold_drift),
            "known_3w_holdout_max_ratio_drift": float(known_3w_max_ratio_drift),
            "known_3w_holdout_existing4_cluster_max_drift": float(known_3w_max_existing4_drift),
            "known_3w_holdout_in_atlas_4w": f"{known_3w_in_atlas_4w}/6",
            "known_3w_holdout_in_atlas_5w": f"{known_3w_in_atlas_5w}/6",
            "detector_5w_json_roundtrip_max_abs_diff": float(roundtrip_max_abs_diff),
            "deep_holdouts_total": len(holdout_deep_specs),
            "deep_holdouts_4w_unknown_frontier": len(deep_ho_4w_frontier),
            "deep_holdouts_closed_to_dyck_5w": len(deep_ho_4w_frontier_closed_5w),
            "all_4w_frontier_deep_holdouts_closed_5w": bool(
                len(deep_ho_4w_frontier_closed_5w) == len(deep_ho_4w_frontier)
            ),
        },
        "R2W5B-G4": {
            "status": "PASS" if g4_pass else "FAIL",
            "quick_mode": quick,
            "broken_noise_n_total": int(bn_total),
            "broken_noise_n_unstructured": int(bn_n_not_structured),
            "broken_noise_n_quadrant_broken_noise": int(bn_n_quadrant_broken_noise),
            "broken_noise_unstructured_rejection_rate": float(bn_unstructured_rate),
            "broken_noise_quadrant_rejection_rate": float(bn_quadrant_rate),
            "mean_axis1_speedup_ratio": float(mean_speedup),
            "min_axis1_speedup_ratio": float(min_speedup),
            "dfa_ring_counter_5w_consensus_quadrant": (
                dfa_contrast_summary["dfa_ring_counter"]["consensus_5w"]["quadrant"]
                if "dfa_ring_counter" in dfa_contrast_summary
                else None
            ),
            "dfa_stack_parity_5w_consensus_quadrant": (
                dfa_contrast_summary["dfa_stack_parity"]["consensus_5w"]["quadrant"]
                if "dfa_stack_parity" in dfa_contrast_summary
                else None
            ),
            "holdout_dyck_k4_d4_4w_to_5w_quadrant": (
                [
                    holdout_shallow_diag["holdout_dyck_k4_d4"]["score_4w"]["quadrant"],
                    holdout_shallow_diag["holdout_dyck_k4_d4"]["score_5w"]["quadrant"],
                ]
                if "holdout_dyck_k4_d4" in holdout_shallow_diag
                else None
            ),
        },
        "R2W5B-G5": {
            "status": "PASS" if g5_runtime_ok else "FAIL",
            "quick_mode": quick,
            "runtime_contract_checks_pass": g5_runtime_ok,
            "weights_format": "safetensors",
            "data_format": "json_allow_nan_false",
            "split_vs_full_axis1_max_abs_diff": float(known_3w_split_vs_full_max_diff),
            "n_worlds_resumed": len(resumed_keys),
            "n_worlds_trained": len(trained_keys),
        },
    }

    total_elapsed = float(time.perf_counter() - t_start)
    summary_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _utc_now_iso(),
        "quick_mode": quick,
        "total_elapsed_sec": total_elapsed,
        "runtime": resolved_rt.to_dict(),
        "config": {
            "device_arg": str(args.device),
            "use_bf16_arg": bool(args.bf16),
            "resume_arg": bool(args.resume),
            "n_unique_worlds": len(specs),
            "split_sizes": split_sizes,
            "body_epochs": body_epochs,
            "n_perm_cal": n_perm_cal,
            "n_null_rewires": n_null_rewires,
            "probe_steps": probe_steps,
            "seq_len": SEQ_LEN,
            "k": KNN_K,
            "metric": METRIC,
            "min_agreement_primary": MIN_AGREEMENT_PRIMARY,
            "min_agreement_sensitivity": MIN_AGREEMENT_SENSITIVITY,
            "mutual": MUTUAL_CONSENSUS,
            "body_fit_common": {
                "batch_size": int(BODY_FIT_COMMON["batch_size"]),
                "betas": list(BODY_FIT_COMMON["betas"]),
                "eps": float(BODY_FIT_COMMON["eps"]),
                "weight_decay": float(BODY_FIT_COMMON["weight_decay"]),
                "grad_clip": float(BODY_FIT_COMMON["grad_clip"]),
            },
            "body_fit_specific": BODY_FIT_SPECIFIC,
            "atlas_4w_json": str(atlas_4w_json),
            "u25_summary_json": str(u25_summary_json),
            "exp09_corpus_dir": str(exp09_corpus_dir),
            "output_dir": str(out_dir),
            "checkpoint_dir": str(checkpoint_dir),
        },
        "resume_audit": {
            "resume_enabled": bool(args.resume),
            "n_resumed": len(resumed_keys),
            "n_trained": len(trained_keys),
            "resumed_worlds": resumed_keys,
            "trained_worlds": trained_keys,
        },
        "gates": gates,
        "section1_worlds_and_bodies": {
            sp.key: _strip_graphs_for_summary(world_records[sp.key]) for sp in specs
        },
        "section2_depth_phase_transition": {
            "ladder_world_keys": [sp.key for sp in ladder_specs],
            "spearman_rho_gt_atlas_4w": float(spearman_gt_atlas),
            "spearman_rho_gt_geo_4w": float(spearman_gt_geo),
            "spearman_rho_consensus_atlas_4w": float(spearman_cons_atlas),
            "spearman_rho_consensus_geo_4w": float(spearman_cons_geo),
            "rows": depth_ladder_rows,
            "sensitivity_060_vs_066": sensitivity_060_vs_066_table,
        },
        "section3_4w_to_5w_closure": {
            "atlas_4w_reconstruction_audit": atlas_4w_audit,
            "atlas_5w_expansion_audit": {
                "method": "TwoAxisOODDetector.add_cluster('dyck', dyck_corpus_ghosts)",
                "corpus_world_keys": [sp.key for sp in corpus_specs],
                "atlas_4w_size": int(detector_4w.atlas_size),
                "atlas_5w_size": int(detector_5w.atlas_size),
                "existing_4_cluster_threshold_drift_local": existing_thresh_drift_local,
                "existing_4_cluster_threshold_drift_geo": existing_thresh_drift_geo,
                "max_existing_4_cluster_threshold_drift": float(max_existing_threshold_drift),
                "thresholds_5w_local": {
                    k: float(v) for k, v in detector_5w.per_cluster_thresholds.items()
                },
                "thresholds_5w_geo": {
                    k: float(v) for k, v in detector_5w.geo_per_cluster_thresholds.items()
                },
                "ood_detector_5world_path": str(ood_5w_path),
                "roundtrip_dict_max_abs_diff": float(roundtrip_dict_max_abs_diff),
                "roundtrip_score_max_abs_diff": float(roundtrip_score_diff),
                "roundtrip_max_abs_diff": float(roundtrip_max_abs_diff),
            },
            "known_3w_holdout_zero_drift": {
                "n_graphs": len(known_3w_items),
                "known_in_atlas_4w": int(known_3w_in_atlas_4w),
                "known_in_atlas_5w": int(known_3w_in_atlas_5w),
                "max_atlas_ood_ratio_drift": float(known_3w_max_ratio_drift),
                "max_existing_4_cluster_ratio_drift": float(known_3w_max_existing4_drift),
                "split_vs_full_axis1_max_abs_diff": float(known_3w_split_vs_full_max_diff),
                "items": known_3w_items,
            },
            "dyck_corpus_4w_detection": {
                "n_total": len(corpus_specs),
                "n_unknown_frontier_4w": int(corpus_4w_frontier_count),
                "detection_rate_4w": float(corpus_4w_frontier_count / max(len(corpus_specs), 1)),
                "worlds": corpus_ood_summary,
            },
            "unseen_deep_dyck_holdouts": holdout_deep_closure,
            "unseen_shallow_dyck_holdout": holdout_shallow_diag,
            "dfa_contrasts": dfa_contrast_summary,
            "broken_noise_5w": {
                "n_total": int(bn_total),
                "n_unstructured": int(bn_n_not_structured),
                "n_quadrant_broken_noise": int(bn_n_quadrant_broken_noise),
                "unstructured_rejection_rate": float(bn_unstructured_rate),
                "quadrant_rejection_rate": float(bn_quadrant_rate),
                "items": broken_noise_items,
            },
            "latency_summary": {
                "n_evaluations": len(all_speedups),
                "mean_axis1_speedup_ratio": float(mean_speedup),
                "min_axis1_speedup_ratio": float(min_speedup),
            },
        },
    }

    summary_path = out_dir / SUMMARY_FILENAME
    _atomic_write_json(summary_path, summary_payload)
    print(
        f"[exp11] Completed in {total_elapsed:.1f}s -> {summary_path} & {ood_5w_path}",
        flush=True,
    )
    print(
        "[exp11] Gate summary: "
        + " | ".join(f"{gk}={gv['status']}" for gk, gv in gates.items()),
        flush=True,
    )
    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Ghost R2W5-B: World #5 Dyck-k 20-World Main Experiment, "
            "4W->5W OOD Fault Closure, and Atomic Resume"
        )
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Target device for neural body training (auto/cpu/cuda).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 autocast during training when supported (auto-fallback to fp32 on CPU/T4).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run lightweight 7-world CPU smoke test (~40-70s).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for summary.json and ood_detector_5world.json.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory for per-world atomic safetensors/JSON checkpoints (default: <output-dir>/checkpoints).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-world checkpoints from --checkpoint-dir matching config_signature.",
    )
    parser.add_argument(
        "--atlas-4w-json",
        type=str,
        default=str(DEFAULT_ATLAS_4W_JSON),
        help="Read-only path to frozen 4W Atlas detector JSON.",
    )
    parser.add_argument(
        "--u25-summary-json",
        type=str,
        default=str(DEFAULT_U25_SUMMARY_JSON),
        help="Read-only path to Phase U-2.5 OOD audit summary JSON for <=1e-10 threshold verification.",
    )
    parser.add_argument(
        "--exp09-corpus-dir",
        type=str,
        default=None,
        help="Optional read-only path to exp09_unified_3world_wd/corpus (auto-discovered by default).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    run_experiment(parse_args(argv))


if __name__ == "__main__":
    main()

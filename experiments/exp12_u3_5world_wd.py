"""Phase U-3B: 5-Universe Unified Fixed-Basis LoRA Weight Diffusion & Reflow Distillation.

Trains a strictly seed-separated 5-universe Fixed-Basis LoRA corpus (Pendulum, Lorenz,
Maze, Modular Z_59, Dyck-2) on a single shared frozen canonical Transformer backbone
(``d_model=64, nhead=4, dim_feedforward=192, n_blocks=3, latent_dim=32, base_init_scale=0.1``,
``rank=32, alpha=64.0``, ``50,176`` trainable LoRA parameters across 13 layer groups),
with per-trunk atomic safetensors checkpointing and ``--resume`` support.

Evaluates:
1. 6-condition 0-grad causal generation across held-out test targets (``random_init``,
   ``matched``, ``swapped``, ``rewired_deg``, ``rewired_er``, ``supervised_oracle``)
   recording both frozen-latent ``probe_metric`` (primary) and reference-head
   ``direct_metric`` (secondary).
2. Mandatory OFAT ablations:
   - Normalization mode: ``coord_zscore`` vs ``layer_group_rms`` vs ``norm_decoupled_group``
   - ``cond_ood_decay_scale``: ``1.5`` (ON) vs ``None`` (OFF) on identical weights/seeds
     verifying in-domain bit-invariance (``max_abs_diff == 0.0``) and OOD attenuation
   - Clamped CFG: ``guidance_scale in (1.0, 1.2, 1.5)`` with ``cfg_delta_norm_clip=3.0``
     vs ``None``
3. 1/2/4-step Rectified Flow (Reflow) distillation with separated End-to-End vs pure-ODE
   latency & NFE measurements and ``v3 safetensors`` exact roundtrip verification.
4. Mechanical evaluation of pre-registered gates ``U3B-G1..G5`` without threshold relaxation.

Usage:
    python experiments/exp12_u3_5world_wd.py --quick --output-dir /tmp/exp12_u3_5world_wd_quick
    python experiments/exp12_u3_5world_wd.py --device auto --bf16 --resume --output-dir /tmp/exp12_u3_5world_wd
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
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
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
from ghost.genesis.canonical_corpus import build_frozen_orthogonal_input_adapter
from ghost.genesis.lora_trunk import (
    CanonicalBackboneConfig,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
    SequenceInputAdapter,
    load_lora_trunk_safetensors,
    save_lora_trunk_safetensors,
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
    LorenzWorld,
    MazeWorld,
    ModularArithWorld,
    PendulumWorld,
)

SCHEMA_VERSION: str = "exp12_u3_5world_wd.v1"
UNIVERSE_ORDER: tuple[str, ...] = ("pendulum", "lorenz", "maze", "modular", "dyck")
SWAPPED_SOURCE_MAP: dict[str, str] = {
    "pendulum": "lorenz",
    "lorenz": "maze",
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
WD_CONDITIONS_ORDER: tuple[str, ...] = ("matched", "swapped", "rewired_deg", "rewired_er")

EXPECTED_TRAINABLE_PARAMS: int = 50_176
MAX_TRAINABLE_PARAMS: int = 55_000
EXPECTED_LAYER_GROUPS: int = 13

CORPUS_SEEDS_FULL: tuple[int, ...] = tuple(range(12))
CORPUS_SEEDS_QUICK: tuple[int, ...] = (0, 1)
TEST_SEEDS_FULL: tuple[int, ...] = (100, 101, 102)
TEST_SEEDS_QUICK: tuple[int, ...] = (100,)

_EPS: float = 1e-12
_HEAD_CKPT_FORMAT: str = "exp12_u3b_output_head_safetensors_v1"
_META_CKPT_SCHEMA: str = "exp12_u3b_trunk_meta_v1"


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
            "--allow-artifacts-output. Use /tmp/exp12_u3_5world_wd or pass "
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


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp_path.write_text(text, encoding="utf-8")
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return _fsync_and_replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return _atomic_write_text(path, serialized)


def _atomic_save_lora_trunk(
    path: Path,
    trunk: FixedBasisLoRATrunk,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        save_lora_trunk_safetensors(tmp_path, trunk, metadata=metadata)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return _fsync_and_replace(tmp_path, path)


def _atomic_save_output_head(
    path: Path,
    head: OutputHead,
    *,
    universe: str,
    seed: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in head.state_dict().items():
        t = v.detach().cpu().contiguous().clone()
        if t.is_floating_point() or t.is_complex():
            if not bool(torch.all(torch.isfinite(t)).item()):
                raise ValueError(f"OutputHead tensor {k!r} contains non-finite values.")
        tensors[k] = t
    sf_meta = {
        "format": _HEAD_CKPT_FORMAT,
        "universe": str(universe),
        "seed": str(int(seed)),
    }
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        safetensors_save_file(tensors, str(tmp_path), metadata=sf_meta)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return _fsync_and_replace(tmp_path, path)


def _load_output_head_safetensors(path: Path, head: OutputHead) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"OutputHead checkpoint not found: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata()
        if not isinstance(meta, Mapping) or meta.get("format") != _HEAD_CKPT_FORMAT:
            raise ValueError(f"Invalid OutputHead checkpoint format in {path}.")
        ref_sd = head.state_dict()
        actual_keys = set(handle.keys())
        expected_keys = set(ref_sd.keys())
        if actual_keys != expected_keys:
            raise ValueError(
                f"OutputHead state_dict key mismatch: missing={sorted(expected_keys - actual_keys)}, "
                f"extra={sorted(actual_keys - expected_keys)}."
            )
        loaded: dict[str, torch.Tensor] = {}
        for k, ref_t in ref_sd.items():
            t = handle.get_tensor(k)
            if tuple(int(d) for d in t.shape) != tuple(int(d) for d in ref_t.shape):
                raise ValueError(
                    f"OutputHead shape mismatch for {k!r}: {tuple(t.shape)} != {tuple(ref_t.shape)}."
                )
            if t.is_floating_point() and not bool(torch.all(torch.isfinite(t)).item()):
                raise ValueError(f"Non-finite value in OutputHead tensor {k!r}.")
            loaded[k] = t.to(device=ref_t.device, dtype=ref_t.dtype).contiguous().clone()
    head.load_state_dict(loaded, strict=True)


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
    """Serialize a ``GhostGraph`` losslessly into a strict JSON-compatible dict."""
    return {
        "world_id": str(graph.world_id),
        "anchor_ids": [int(x) for x in graph.anchor_ids.tolist()],
        "source_ids": [str(s) for s in graph.source_ids],
        "adjacency_indices": [
            [int(u), int(v)] for u, v in graph.adjacency_indices.tolist()
        ],
        "edge_weights": [float(w) for w in graph.edge_weights.tolist()],
        "null_baseline_mean": float(graph.null_baseline_mean),
        "null_baseline_std": float(graph.null_baseline_std),
        "calibrated_alignment_score": float(graph.calibrated_alignment_score),
    }


def deserialize_ghost_graph(payload: Mapping[str, Any]) -> GhostGraph:
    """Reconstruct a ``GhostGraph`` from a JSON dict produced by ``serialize_ghost_graph``."""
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
# 2. 5-Universe Strictly Disjoint Splits & Anchor Overlap Audit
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


def _get_cached_world(universe: str) -> Any:
    if universe in _WORLD_CACHE:
        return _WORLD_CACHE[universe]
    if universe == "pendulum":
        world: Any = PendulumWorld()
    elif universe == "lorenz":
        world = LorenzWorld()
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
        raise ValueError(f"Unknown universe: {universe!r}")
    _WORLD_CACHE[universe] = world
    return world


def _build_pendulum_splits(seed: int) -> UniverseSplits:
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


def _build_lorenz_splits(seed: int) -> UniverseSplits:
    world = _get_cached_world("lorenz")
    pool = world.sample_anchors(2000, seed=seed + 20)
    splits = _partition_anchor_set(
        pool,
        {"train": 1200, "probe_train": 300, "eval": 300, "ghost_pool": 160},
        seed=seed + 21,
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


def _build_maze_splits(seed: int) -> UniverseSplits:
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
        y_probe=world.render_targets(splits["probe_train"])["landmark_distances"].astype(np.float32),
        x_eval=world.render_views(splits["eval"])["symbolic"].data.astype(np.float32),
        y_eval=world.render_targets(splits["eval"])["landmark_distances"].astype(np.float32),
        x_ghost=world.render_views(splits["ghost_pool"])["symbolic"].data.astype(np.float32),
        gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
        extra={"input_dim": 60, "output_dim": 8, "task_type": "regression"},
    )


def _build_modular_splits(seed: int) -> UniverseSplits:
    p = 59
    world = _get_cached_world("modular")
    all_anchors = AnchorSet(
        world_id=world.world_id,
        anchor_ids=np.arange(world.n_total_pairs, dtype=np.int64),
    )
    splits: dict[str, AnchorSet] | None = None
    y_pr: np.ndarray | None = None
    for attempt in range(50):
        cand_splits = _partition_anchor_set(
            all_anchors,
            {"train": 2000, "probe_train": 500, "eval": 500, "ghost_pool": 200},
            seed=seed + 40 + 10_000 * attempt,
        )
        cand_y_pr = world.targets_for_anchors(cand_splits["probe_train"]).astype(np.int64)
        if int(np.unique(cand_y_pr).shape[0]) == p:
            splits = cand_splits
            y_pr = cand_y_pr
            break
    if splits is None or y_pr is None:
        raise RuntimeError(
            f"Failed to sample Modular probe_train covering all {p} residue classes for seed={seed}."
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
            "probe_train_unique_classes": int(np.unique(y_pr).shape[0]),
        },
    )


def _build_dyck_splits(seed: int) -> UniverseSplits:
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


def build_splits_for_universe(universe: str, seed: int) -> UniverseSplits:
    """Build strictly 4-way disjoint splits for one universe and seed."""
    if universe == "pendulum":
        return _build_pendulum_splits(seed)
    if universe == "lorenz":
        return _build_lorenz_splits(seed)
    if universe == "maze":
        return _build_maze_splits(seed)
    if universe == "modular":
        return _build_modular_splits(seed)
    if universe == "dyck":
        return _build_dyck_splits(seed)
    raise ValueError(f"Unknown universe: {universe!r}")


def compute_anchor_overlap_audit(
    test_ghost_anchors_by_universe: Mapping[str, Sequence[AnchorSet]],
    corpus_ghost_anchors_by_universe: Mapping[str, Sequence[AnchorSet]],
) -> dict[str, Any]:
    """Audit Ghost anchor ID overlap between held-out test targets and corpus trunks (P-2)."""
    per_universe: dict[str, Any] = {}
    all_ratios: list[float] = []
    for u in UNIVERSE_ORDER:
        test_list = test_ghost_anchors_by_universe.get(u, ())
        corpus_list = corpus_ghost_anchors_by_universe.get(u, ())
        ratios: list[float] = []
        for t_anc in test_list:
            t_set = set(int(x) for x in t_anc.anchor_ids.tolist())
            denom = max(len(t_set), 1)
            for c_anc in corpus_list:
                c_set = set(int(x) for x in c_anc.anchor_ids.tolist())
                ratios.append(float(len(t_set.intersection(c_set)) / denom))
        all_ratios.extend(ratios)
        per_universe[u] = {
            "n_test_targets": len(test_list),
            "n_corpus_trunks": len(corpus_list),
            "n_pairs": len(ratios),
            "mean_overlap_ratio": float(np.mean(ratios)) if ratios else 0.0,
            "max_overlap_ratio": float(np.max(ratios)) if ratios else 0.0,
            "min_overlap_ratio": float(np.min(ratios)) if ratios else 0.0,
        }
    return {
        "per_universe": per_universe,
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
    diag_pair_energies = np.array(
        [float(power[k, k] + power[p - k, p - k]) for k in range(1, half + 1)],
        dtype=np.float64,
    )
    top5 = float(np.sum(np.sort(diag_pair_energies)[-5:]))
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
) -> tuple[float, float]:
    adapter_max = 0.0
    backbone_max = 0.0
    cur_params = dict(model.named_parameters())
    for k, old_t in frozen_before.items():
        diff = float(torch.max(torch.abs(cur_params[k].detach().cpu() - old_t)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    cur_bufs = dict(model.named_buffers())
    for k, old_b in buffers_before.items():
        diff = float(torch.max(torch.abs(cur_bufs[k].detach().cpu() - old_b)).item())
        if k.startswith("input_adapter."):
            adapter_max = max(adapter_max, diff)
        else:
            backbone_max = max(backbone_max, diff)
    return adapter_max, backbone_max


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


def _predict_all(
    model: LoRATrunkModel,
    x_np: np.ndarray,
    runtime: ResolvedRuntime,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad(), autocast_context(runtime, phase="eval"):
        for start in range(0, x_np.shape[0], batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size]).to(device=runtime.device)
            out = model(xb)
            chunks.append(to_fp32_cpu_numpy(out, name="pred"))
    return np.concatenate(chunks, axis=0)


# ---------------------------------------------------------------------------
# 4. Model Construction, Recipes & Training
# ---------------------------------------------------------------------------


def build_training_recipe(
    universe: str,
    *,
    quick: bool,
    modular_hold_steps: int | None = None,
    modular_cool_steps: int | None = None,
    modular_wd: float | None = None,
) -> dict[str, Any]:
    """Return explicit, fully serialized optimization hyperparameters for ``universe``."""
    betas = (0.9, 0.98)
    eps = 1e-8
    eta_min = 2e-4
    if universe in ("pendulum", "lorenz"):
        return {
            "optimizer": "AdamW",
            "lr": 4e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 1e-2,
            "grad_clip_norm": 2.0,
            "batch_size": 128,
            "epochs": 15 if quick else 120,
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
            "epochs": 20 if quick else 260,
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": eta_min,
            "scheduler": "CosineAnnealingLR",
        }
    if universe == "modular":
        hold = int(modular_hold_steps) if modular_hold_steps is not None else (30 if quick else 6500)
        cool = int(modular_cool_steps) if modular_cool_steps is not None else (15 if quick else 2500)
        wd = float(modular_wd) if modular_wd is not None else 2.0
        if hold < 1 or cool < 0:
            raise ValueError(f"Invalid modular steps: hold={hold}, cool={cool}.")
        if not math.isfinite(wd) or wd < 0.0:
            raise ValueError(f"Invalid modular weight_decay: {wd!r}.")
        return {
            "optimizer": "AdamW",
            "lr": 5e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": wd,
            "grad_clip_norm": None,
            "batch_size": 512,
            "epochs": None,
            "hold_steps": hold,
            "cool_steps": cool,
            "total_steps_target": hold + cool,
            "eta_min": eta_min,
            "scheduler": "HoldThenCosineCooldownSteps",
            "eval_step_interval": 15 if quick else 100,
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
            "epochs": 12 if quick else 120,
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
    seed: int,
) -> tuple[LoRATrunkModel, dict[str, Any]]:
    """Construct ``LoRATrunkModel`` and return its frozen adapter metadata dict."""
    d_model = lora_cfg.backbone_config.d_model
    latent_dim = lora_cfg.backbone_config.latent_dim
    trunk = FixedBasisLoRATrunk(lora_cfg)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 97 + UNIVERSE_ORDER.index(universe) * 13 + 7)
        if universe in ("pendulum", "lorenz", "maze"):
            in_dim = int(splits.extra["input_dim"])
            out_dim = int(splits.extra["output_dim"])
            adapter_seed = 200 + UNIVERSE_ORDER.index(universe)
            adapter = build_frozen_orthogonal_input_adapter(
                in_dim,
                d_model,
                seed=adapter_seed,
                use_input_norm=True,
            )
            x_mean = np.mean(splits.x_train, axis=0)
            x_std = np.std(splits.x_train, axis=0, ddof=0)
            x_std = np.where(x_std < 1e-6, 1.0, x_std)
            adapter.set_input_stats(x_mean, x_std)

            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=out_dim,
                task_type="regression",
                use_target_norm=True,
            )
            y_mean = np.mean(splits.y_train, axis=0)
            y_std = np.std(splits.y_train, axis=0, ddof=0)
            y_std = np.where(y_std < 1e-6, 1.0, y_std)
            head.set_target_stats(y_mean, y_std)
            adapter_cfg = {
                "adapter_type": "frozen_orthogonal_input_adapter",
                "input_dim": in_dim,
                "d_model": d_model,
                "seed": adapter_seed,
                "use_input_norm": True,
                "pos_scale": None,
                "output_dim": out_dim,
                "task_type": "regression",
                "use_target_norm": True,
            }
            return LoRATrunkModel(adapter, trunk, head), adapter_cfg

        if universe == "modular":
            adapter_seed = 203
            pos_scale = 0.0
            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=adapter_seed,
                pos_scale=pos_scale,
            )
            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=int(splits.extra["output_dim"]),
                task_type="classification",
                use_target_norm=False,
            )
            adapter_cfg = {
                "adapter_type": "sequence_input_adapter",
                "vocab_size": int(splits.extra["vocab_size"]),
                "d_model": d_model,
                "max_seq_len": int(splits.extra["seq_len"]),
                "seed": adapter_seed,
                "use_input_norm": False,
                "pos_scale": pos_scale,
                "output_dim": int(splits.extra["output_dim"]),
                "task_type": "classification",
                "use_target_norm": False,
            }
            return LoRATrunkModel(adapter, trunk, head), adapter_cfg

        if universe == "dyck":
            adapter_seed = 204
            pos_scale = 0.25
            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=adapter_seed,
                pos_scale=pos_scale,
            )
            head = OutputHead(
                latent_dim=latent_dim,
                output_dim=int(splits.extra["output_dim"]),
                task_type="classification",
                use_target_norm=False,
            )
            adapter_cfg = {
                "adapter_type": "sequence_input_adapter",
                "vocab_size": int(splits.extra["vocab_size"]),
                "d_model": d_model,
                "max_seq_len": int(splits.extra["seq_len"]),
                "seed": adapter_seed,
                "use_input_norm": False,
                "pos_scale": pos_scale,
                "output_dim": int(splits.extra["output_dim"]),
                "task_type": "classification",
                "use_target_norm": False,
            }
            return LoRATrunkModel(adapter, trunk, head), adapter_cfg

    raise ValueError(f"Unknown universe: {universe!r}")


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
    if universe in ("pendulum", "lorenz", "maze"):
        return {"val_r2": _compute_r2(splits.y_eval, preds)}
    if universe == "modular":
        acc = float(np.mean(np.argmax(preds, axis=1) == splits.y_eval))
        return {"val_acc": acc}
    if universe == "dyck":
        em, sa = _compute_dyck_metrics(
            preds,
            splits.y_eval,
            int(splits.extra["n_slots"]),
            int(splits.extra["n_slot_classes"]),
        )
        return {"exact_match": em, "slot_acc": sa}
    raise ValueError(f"Unknown universe: {universe!r}")


def _evaluate_model_direct_metric(
    universe: str,
    model: LoRATrunkModel,
    splits: UniverseSplits,
    runtime: ResolvedRuntime,
) -> dict[str, float]:
    preds = _predict_all(model, splits.x_eval, runtime)
    return _compute_direct_metric_from_preds(universe, preds, splits)


def _primary_probe_metric_name(universe: str) -> str:
    if universe in ("pendulum", "lorenz", "maze"):
        return "probe_r2"
    if universe == "modular":
        return "probe_acc"
    if universe == "dyck":
        return "probe_exact_match"
    raise ValueError(f"Unknown universe: {universe!r}")


def _primary_direct_metric_name(universe: str) -> str:
    if universe in ("pendulum", "lorenz", "maze"):
        return "val_r2"
    if universe == "modular":
        return "val_acc"
    if universe == "dyck":
        return "exact_match"
    raise ValueError(f"Unknown universe: {universe!r}")


def _evaluate_trunk_zero_grad(
    universe: str,
    model: LoRATrunkModel,
    splits: UniverseSplits,
    runtime: ResolvedRuntime,
    *,
    body_id: str,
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

    if universe in ("pendulum", "lorenz", "maze"):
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


def _train_single_trunk(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    *,
    seed: int,
    role: str,
    recipe: Mapping[str, Any],
    runtime: ResolvedRuntime,
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]]:
    t_start = time.perf_counter()
    torch_gen, _ = seed_runtime(
        seed * 1000 + UNIVERSE_ORDER.index(universe) * 31 + lora_cfg.rank
    )

    model, adapter_cfg = build_model_for_universe(universe, splits, lora_cfg, seed=seed)
    model = model.to(device=runtime.device)
    init_lora_vec = model.pack_trunk_weights()
    init_lora_l2 = float(np.linalg.norm(init_lora_vec))
    ref_fp = model.trunk.backbone_fingerprint_sha256()
    frozen_before, buffers_before = _snapshot_frozen_state(model)

    rand_metrics = _evaluate_model_direct_metric(universe, model, splits, runtime)

    lr = float(recipe["lr"])
    betas = (float(recipe["betas"][0]), float(recipe["betas"][1]))
    eps = float(recipe["eps"])
    weight_decay = float(recipe["weight_decay"])
    grad_clip_norm = (
        None if recipe["grad_clip_norm"] is None else float(recipe["grad_clip_norm"])
    )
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
    if universe in ("pendulum", "lorenz", "maze"):
        y_mean_t = model.output_head.target_mean.to(device=runtime.device)
        y_std_t = model.output_head.target_std.to(device=runtime.device)
        y_tr_norm_t = (y_tr_t - y_mean_t) / y_std_t
    else:
        y_tr_norm_t = y_tr_t

    eval_step_interval = int(recipe.get("eval_step_interval", 100))
    t90_step: int | None = None
    peak_val_acc = 0.0
    min_post_t90_val_acc: float | None = None
    val_acc_curve: list[tuple[int, float]] = []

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

            with autocast_context(runtime, phase="train"):
                if universe in ("pendulum", "lorenz", "maze"):
                    out = model.forward_normalized(xb)
                else:
                    out = model(xb)

            with autocast_context(runtime, phase="loss"):
                if universe in ("pendulum", "lorenz", "maze"):
                    loss = F.mse_loss(out.float(), yb.float())
                elif universe == "modular":
                    loss = F.cross_entropy(out.float(), yb.long())
                else:
                    n_cls = int(splits.extra["n_slot_classes"])
                    loss = F.cross_entropy(
                        out.float().reshape(-1, n_cls),
                        yb.long().reshape(-1),
                    )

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
                    ev_acc = _evaluate_model_direct_metric(
                        "modular", model, splits, runtime
                    )["val_acc"]
                    val_acc_curve.append((global_step, ev_acc))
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
    adapter_diff, backbone_diff = _verify_frozen_invariance(model, frozen_before, buffers_before)
    post_fp = model.trunk.backbone_fingerprint_sha256()

    body_id = f"{role}_{universe}_seed{seed:03d}"
    eval_res = _evaluate_trunk_zero_grad(universe, model, splits, runtime, body_id=body_id)

    z_ghost = _extract_latent(model, splits.x_ghost, runtime)
    ghost_graph = _build_ghost_graph_from_latent(
        splits.world_id,
        body_id,
        splits.ghost_anchors,
        z_ghost,
        splits.gt_ghost_chart,
        seed=seed * 100 + UNIVERSE_ORDER.index(universe),
    )

    final_lora_vec = model.pack_trunk_weights()
    final_lora_l2 = float(np.linalg.norm(final_lora_vec))
    layer_group_l2 = [
        float(np.linalg.norm(final_lora_vec[s:e])) for s, e in model.layer_group_slices()
    ]

    record: dict[str, Any] = {
        "role": role,
        "universe": universe,
        "seed": int(seed),
        "body_id": body_id,
        "trainable_param_count": int(model.trunk.build_manifest().total_params),
        "n_layer_groups": len(model.layer_group_slices()),
        "train_seconds": float(time.perf_counter() - t_start),
        "backbone_fingerprint_sha256": post_fp,
        "backbone_fingerprint_matched": bool(post_fp == ref_fp),
        "adapter_frozen_max_abs_diff": float(adapter_diff),
        "backbone_frozen_max_abs_diff": float(backbone_diff),
        "init_lora_l2": float(init_lora_l2),
        "final_lora_l2": float(final_lora_l2),
        "layer_group_l2": layer_group_l2,
        "effective_rank": float(eval_res["effective_rank"]),
        "participation_ratio": float(eval_res["participation_ratio"]),
        "is_collapsed": bool(eval_res["is_collapsed"]),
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

    if universe in ("pendulum", "lorenz", "maze"):
        record.update(
            {
                "val_r2": float(eval_res["val_r2"]),
                "probe_r2": float(eval_res["probe_r2"]),
                "random_val_r2": float(rand_metrics["val_r2"]),
                "oracle_gt_random": bool(eval_res["val_r2"] > rand_metrics["val_r2"]),
                "primary_metric_name": "val_r2",
                "primary_metric": float(eval_res["val_r2"]),
                "probe_metric_name": "probe_r2",
                "probe_metric": float(eval_res["probe_r2"]),
            }
        )
    elif universe == "modular":
        f_top5 = _compute_modular_f_top5(
            model, splits.extra["full_grid"], int(splits.extra["p"]), runtime
        )
        record.update(
            {
                "val_acc": float(eval_res["val_acc"]),
                "t90": t90_step,
                "t90_step": t90_step,
                "peak_val_acc": float(peak_val_acc),
                "min_post_t90_val_acc": min_post_t90_val_acc,
                "probe_acc": float(eval_res["probe_acc"]),
                "f_top5": float(f_top5),
                "random_val_acc": float(rand_metrics["val_acc"]),
                "oracle_gt_random": bool(eval_res["val_acc"] > rand_metrics["val_acc"]),
                "primary_metric_name": "val_acc",
                "primary_metric": float(eval_res["val_acc"]),
                "probe_metric_name": "probe_acc",
                "probe_metric": float(eval_res["probe_acc"]),
                "eval_step_interval": int(eval_step_interval),
                "val_acc_curve_tail": [
                    {"step": int(st), "val_acc": float(va)} for st, va in val_acc_curve[-8:]
                ],
            }
        )
    else:  # dyck
        record.update(
            {
                "exact_match": float(eval_res["exact_match"]),
                "slot_acc": float(eval_res["slot_acc"]),
                "probe_exact_match": float(eval_res["probe_exact_match"]),
                "probe_slot_acc": float(eval_res["probe_slot_acc"]),
                "random_exact_match": float(rand_metrics["exact_match"]),
                "random_slot_acc": float(rand_metrics["slot_acc"]),
                "oracle_gt_random": bool(
                    eval_res["exact_match"] > rand_metrics["exact_match"]
                    or eval_res["slot_acc"] > rand_metrics["slot_acc"]
                ),
                "primary_metric_name": "exact_match",
                "primary_metric": float(eval_res["exact_match"]),
                "probe_metric_name": "probe_exact_match",
                "probe_metric": float(eval_res["probe_exact_match"]),
                "dyck_max_depth": int(splits.extra["max_depth"]),
            }
        )

    return model, ghost_graph, record


# ---------------------------------------------------------------------------
# 5. Per-Trunk Atomic Checkpoint Save & Resume
# ---------------------------------------------------------------------------


def _ckpt_paths(ckpt_dir: Path, stem: str) -> tuple[Path, Path, Path]:
    return (
        ckpt_dir / f"{stem}_trunk.safetensors",
        ckpt_dir / f"{stem}_head.safetensors",
        ckpt_dir / f"{stem}_meta.json",
    )


def _save_trunk_checkpoint(
    ckpt_dir: Path,
    stem: str,
    model: LoRATrunkModel,
    ghost_graph: GhostGraph,
    record: Mapping[str, Any],
    mode_signature: Mapping[str, Any],
) -> None:
    trunk_path, head_path, meta_path = _ckpt_paths(ckpt_dir, stem)
    _atomic_save_lora_trunk(
        trunk_path,
        model.trunk,
        metadata={
            "stem": stem,
            "role": str(record["role"]),
            "universe": str(record["universe"]),
            "seed": int(record["seed"]),
        },
    )
    _atomic_save_output_head(
        head_path,
        model.output_head,
        universe=str(record["universe"]),
        seed=int(record["seed"]),
    )
    meta_payload = {
        "schema_version": _META_CKPT_SCHEMA,
        "stem": stem,
        "mode_signature": dict(mode_signature),
        "record": dict(record),
        "ghost_graph": serialize_ghost_graph(ghost_graph),
    }
    _atomic_write_json(meta_path, meta_payload)


def _try_load_trunk_checkpoint(
    ckpt_dir: Path,
    stem: str,
    *,
    universe: str,
    seed: int,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    canonical_fp: str,
    runtime: ResolvedRuntime,
    expected_mode_signature: Mapping[str, Any],
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]] | None:
    trunk_path, head_path, meta_path = _ckpt_paths(ckpt_dir, stem)
    if not (trunk_path.is_file() and head_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta_payload, Mapping):
            return None
        if meta_payload.get("schema_version") != _META_CKPT_SCHEMA:
            return None
        if dict(meta_payload.get("mode_signature", {})) != dict(expected_mode_signature):
            return None

        record = dict(meta_payload["record"])
        if record.get("backbone_fingerprint_sha256") != canonical_fp:
            return None
        if record.get("universe") != universe or int(record.get("seed", -1)) != int(seed):
            return None

        loaded_trunk, _ = load_lora_trunk_safetensors(trunk_path)
        if loaded_trunk.backbone_fingerprint_sha256() != canonical_fp:
            return None
        if loaded_trunk.config != lora_cfg:
            return None

        model, _ = build_model_for_universe(universe, splits, lora_cfg, seed=seed)
        model.unpack_trunk_weights(loaded_trunk.pack_weights())
        _load_output_head_safetensors(head_path, model.output_head)
        model = model.to(device=runtime.device)
        model.eval()

        ghost_graph = deserialize_ghost_graph(meta_payload["ghost_graph"])
        if ghost_graph.world_id != splits.world_id:
            return None
        if not np.array_equal(ghost_graph.anchor_ids, splits.ghost_anchors.anchor_ids):
            return None
        return model, ghost_graph, record
    except (ValueError, KeyError, TypeError, OSError, SafetensorError):
        return None


# ---------------------------------------------------------------------------
# 6. Weight Diffusion Cloning, Causal Evaluation, OFAT & Reflow Helpers
# ---------------------------------------------------------------------------


def _clone_wd_with_config_overrides(
    base_wd: ConditionalWeightDiffusion,
    **cfg_overrides: Any,
) -> ConditionalWeightDiffusion:
    """Clone a fitted ``ConditionalWeightDiffusion`` with identical weights/stats and new config flags."""
    if not base_wd.is_fitted or base_wd._net is None:
        raise RuntimeError("Cannot clone an unfitted ConditionalWeightDiffusion.")
    new_cfg = replace(base_wd.config, **cfg_overrides)
    cloned = ConditionalWeightDiffusion(config=new_cfg)
    cloned._conditioner = type(base_wd._conditioner).from_dict(base_wd._conditioner.to_dict())
    cloned._raw_weight_dim = base_wd._raw_weight_dim
    cloned._dir_latent_dim = base_wd._dir_latent_dim
    cloned._effective_latent_dim = base_wd._effective_latent_dim
    cloned._layer_groups = base_wd._layer_groups
    cloned._reflow_generation = base_wd._reflow_generation
    if (
        base_wd._weight_mean is None
        or base_wd._weight_std is None
        or base_wd._svd_components is None
        or base_wd._latent_mean is None
        or base_wd._latent_std is None
    ):
        raise RuntimeError("Base WD subspace statistics are missing.")
    cloned._weight_mean = base_wd._weight_mean.copy()
    cloned._weight_std = base_wd._weight_std.copy()
    cloned._svd_components = base_wd._svd_components.copy()
    cloned._latent_mean = base_wd._latent_mean.copy()
    cloned._latent_std = base_wd._latent_std.copy()
    if base_wd._log_scale_mean is not None:
        cloned._log_scale_mean = base_wd._log_scale_mean.copy()
    if base_wd._log_scale_std is not None:
        cloned._log_scale_std = base_wd._log_scale_std.copy()
    if base_wd._log_scale_min is not None:
        cloned._log_scale_min = base_wd._log_scale_min.copy()
    if base_wd._log_scale_max is not None:
        cloned._log_scale_max = base_wd._log_scale_max.copy()

    net = cloned._build_velocity_net(cloned._conditioner.feature_dim)
    net.load_state_dict(
        {k: v.detach().cpu().clone() for k, v in base_wd._net.state_dict().items()},
        strict=True,
    )
    net.eval()
    cloned._net = net
    return cloned


def _verify_wd_safetensors_v3_roundtrip(
    wd: ConditionalWeightDiffusion,
    ckpt_path: Path,
    probe_graphs: Mapping[str, GhostGraph],
    *,
    steps: int | None = None,
    seed: int = 95_000,
) -> dict[str, Any]:
    """Save WD atomically, verify ``v3`` format header, reload, and confirm ``max_abs_diff == 0.0``."""
    _atomic_save_wd(ckpt_path, wd)
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
        fmt = handle.metadata().get("format")
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)

    per_universe: dict[str, float] = {}
    max_diff = 0.0
    for u in UNIVERSE_ORDER:
        g = probe_graphs[u]
        w_orig = wd.sample_weights(g, seed=seed, steps=steps)
        w_rel = reloaded.sample_weights(g, seed=seed, steps=steps)
        diff = float(np.max(np.abs(w_orig - w_rel)))
        per_universe[u] = diff
        max_diff = max(max_diff, diff)

    return {
        "path": str(ckpt_path),
        "format": str(fmt),
        "is_v3_format": bool(fmt == "ghost_conditional_weight_diffusion_safetensors_v3"),
        "config_matched": bool(reloaded.config == wd.config),
        "max_abs_diff": float(max_diff),
        "per_universe_max_abs_diff": per_universe,
        "exact_roundtrip": bool(
            fmt == "ghost_conditional_weight_diffusion_safetensors_v3"
            and reloaded.config == wd.config
            and max_diff == 0.0
        ),
    }


def _evaluate_wd_on_test_targets(
    wd: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    *,
    condition_ghosts_by_u: Mapping[str, list[GhostGraph]],
    condition_name: str,
    n_eval_samples: int,
    sample_seed_base: int,
    runtime: ResolvedRuntime,
    guidance_scale: float | None = None,
    steps: int | None = None,
    precomputed_ood_by_graph_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a fitted WD model across all 5 universes' held-out test targets under 0-grad."""
    if wd._net is None:
        raise RuntimeError("WD velocity network is None.")
    for p in wd._net.parameters():
        p.grad = None

    per_universe: dict[str, Any] = {}
    all_probe_means: list[float] = []
    all_direct_means: list[float] = []
    global_all_finite = True
    global_zero_grad = True

    for u_idx, u in enumerate(UNIVERSE_ORDER):
        targets = test_items_by_u[u]
        cond_graphs = condition_ghosts_by_u[u]
        if len(targets) != len(cond_graphs):
            raise ValueError(
                f"Mismatch between test targets ({len(targets)}) and condition graphs "
                f"({len(cond_graphs)}) for universe {u!r}."
            )

        target_records: list[dict[str, Any]] = []
        probe_vals: list[float] = []
        direct_vals: list[float] = []
        slot_probe_vals: list[float] = []
        slot_direct_vals: list[float] = []
        eff_ranks: list[float] = []
        l2_norms: list[float] = []
        ood_gates: list[float] = []
        raw_rms_norms: list[float] = []
        any_collapsed = False
        u_finite = True
        u_zero_grad = True

        for t_idx, (t_item, c_graph) in enumerate(zip(targets, cond_graphs)):
            model: LoRATrunkModel = t_item["model"]
            splits: UniverseSplits = t_item["splits"]
            orig_w = model.pack_trunk_weights()
            if precomputed_ood_by_graph_id is not None and id(c_graph) in precomputed_ood_by_graph_id:
                ood_diag = dict(precomputed_ood_by_graph_id[id(c_graph)])
            else:
                ood_diag = wd.compute_condition_ood_diagnostics(c_graph)
            ood_gates.append(float(ood_diag["ood_gate"]))
            raw_rms_norms.append(float(ood_diag["raw_rms_norm"]))

            sample_seed = sample_seed_base + u_idx * 1000 + t_idx * 100
            sampled = wd.sample_weights(
                c_graph,
                seed=sample_seed,
                n_samples=n_eval_samples,
                guidance_scale=guidance_scale,
                steps=steps,
            )
            if sampled.ndim == 1:
                sampled = sampled[None, :]

            if not bool(all(p.grad is None for p in wd._net.parameters())):
                u_zero_grad = False

            t_probes: list[float] = []
            t_directs: list[float] = []
            t_l2s: list[float] = []
            t_ranks: list[float] = []
            try:
                for s_idx in range(int(sampled.shape[0])):
                    w_vec = sampled[s_idx]
                    w_finite = bool(np.all(np.isfinite(w_vec)))
                    l2_val = float(np.linalg.norm(w_vec.astype(np.float64)))
                    if not (w_finite and math.isfinite(l2_val)):
                        u_finite = False
                        continue
                    model.unpack_trunk_weights(w_vec)
                    ev = _evaluate_trunk_zero_grad(
                        u,
                        model,
                        splits,
                        runtime,
                        body_id=f"{condition_name}_{u}_t{t_idx}_s{s_idx}",
                    )
                    if not ev["all_finite"]:
                        u_finite = False
                    if not ev["zero_grad_verified"]:
                        u_zero_grad = False
                    if ev["is_collapsed"]:
                        any_collapsed = True
                    t_probes.append(float(ev["probe_metric"]))
                    t_directs.append(float(ev["direct_metric"]))
                    t_l2s.append(l2_val)
                    t_ranks.append(float(ev["effective_rank"]))
                    if u == "dyck":
                        slot_probe_vals.append(float(ev["probe_slot_acc"]))
                        slot_direct_vals.append(float(ev["slot_acc"]))
            finally:
                model.unpack_trunk_weights(orig_w)

            mean_p = float(np.mean(t_probes)) if t_probes else 0.0
            mean_d = float(np.mean(t_directs)) if t_directs else 0.0
            probe_vals.extend(t_probes)
            direct_vals.extend(t_directs)
            l2_norms.extend(t_l2s)
            eff_ranks.extend(t_ranks)
            target_records.append(
                {
                    "test_seed": int(t_item["seed"]),
                    "n_samples": int(len(t_probes)),
                    "probe_metric_mean": mean_p,
                    "direct_metric_mean": mean_d,
                    "generated_lora_l2_mean": float(np.mean(t_l2s)) if t_l2s else 0.0,
                    "effective_rank_mean": float(np.mean(t_ranks)) if t_ranks else 0.0,
                    "ood_diagnostics": ood_diag,
                }
            )

        u_probe_mean = float(np.mean(probe_vals)) if probe_vals else 0.0
        u_direct_mean = float(np.mean(direct_vals)) if direct_vals else 0.0
        all_probe_means.append(u_probe_mean)
        all_direct_means.append(u_direct_mean)
        global_all_finite = global_all_finite and u_finite
        global_zero_grad = global_zero_grad and u_zero_grad

        u_entry: dict[str, Any] = {
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric": _scalar_summary(probe_vals),
            "direct_metric": _scalar_summary(direct_vals),
            "effective_rank": _scalar_summary(eff_ranks),
            "generated_lora_l2": _scalar_summary(l2_norms),
            "ood_gate_mean": float(np.mean(ood_gates)) if ood_gates else 1.0,
            "raw_rms_norm_mean": float(np.mean(raw_rms_norms)) if raw_rms_norms else 0.0,
            "is_collapsed": bool(any_collapsed),
            "all_finite": bool(u_finite),
            "zero_grad_verified": bool(u_zero_grad),
            "per_target": target_records,
        }
        if u == "dyck":
            u_entry["probe_slot_acc"] = _scalar_summary(slot_probe_vals)
            u_entry["direct_slot_acc"] = _scalar_summary(slot_direct_vals)
        per_universe[u] = u_entry

    return {
        "condition": condition_name,
        "per_universe": per_universe,
        "five_universe_mean_probe_metric": float(np.mean(all_probe_means)),
        "five_universe_mean_direct_metric": float(np.mean(all_direct_means)),
        "all_finite": bool(global_all_finite),
        "zero_grad_verified": bool(global_zero_grad),
    }


def _evaluate_6_conditions(
    wd_teacher: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, list[GhostGraph]],
    rewired_er_by_u: Mapping[str, list[GhostGraph]],
    *,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Run the full 6-condition 0-grad causal evaluation across all 5 universes."""
    matched_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }
    swapped_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[SWAPPED_SOURCE_MAP[u]]]
        for u in UNIVERSE_ORDER
    }

    # 1. random_init (lora_B == 0) & 6. supervised_oracle (trained test targets)
    random_init_per_u: dict[str, Any] = {}
    oracle_per_u: dict[str, Any] = {}
    all_rand_probes: list[float] = []
    all_oracle_probes: list[float] = []
    non_wd_finite = True
    non_wd_zero_grad = True

    for u in UNIVERSE_ORDER:
        r_probes, r_directs, r_ranks, r_l2s = [], [], [], []
        r_slot_p, r_slot_d = [], []
        r_collapsed = False
        r_finite = True
        r_zg = True

        o_probes, o_directs, o_ranks, o_l2s = [], [], [], []
        o_slot_p, o_slot_d = [], []
        o_collapsed = False
        o_finite = True
        o_zg = True

        for t_idx, t_item in enumerate(test_items_by_u[u]):
            model: LoRATrunkModel = t_item["model"]
            splits: UniverseSplits = t_item["splits"]
            oracle_w = model.pack_trunk_weights()

            # Supervised oracle evaluation
            ev_o = _evaluate_trunk_zero_grad(
                u, model, splits, runtime, body_id=f"oracle_{u}_t{t_idx}"
            )
            o_probes.append(float(ev_o["probe_metric"]))
            o_directs.append(float(ev_o["direct_metric"]))
            o_ranks.append(float(ev_o["effective_rank"]))
            o_l2s.append(float(np.linalg.norm(oracle_w.astype(np.float64))))
            o_collapsed = o_collapsed or bool(ev_o["is_collapsed"])
            o_finite = o_finite and bool(ev_o["all_finite"])
            o_zg = o_zg and bool(ev_o["zero_grad_verified"])
            if u == "dyck":
                o_slot_p.append(float(ev_o["probe_slot_acc"]))
                o_slot_d.append(float(ev_o["slot_acc"]))

            # Random init (exact lora_B == 0) evaluation
            try:
                model.trunk.reset_lora_weights()
                zero_w = model.pack_trunk_weights()
                ev_r = _evaluate_trunk_zero_grad(
                    u, model, splits, runtime, body_id=f"random_init_{u}_t{t_idx}"
                )
                r_probes.append(float(ev_r["probe_metric"]))
                r_directs.append(float(ev_r["direct_metric"]))
                r_ranks.append(float(ev_r["effective_rank"]))
                r_l2s.append(float(np.linalg.norm(zero_w.astype(np.float64))))
                r_collapsed = r_collapsed or bool(ev_r["is_collapsed"])
                r_finite = r_finite and bool(ev_r["all_finite"])
                r_zg = r_zg and bool(ev_r["zero_grad_verified"])
                if u == "dyck":
                    r_slot_p.append(float(ev_r["probe_slot_acc"]))
                    r_slot_d.append(float(ev_r["slot_acc"]))
            finally:
                model.unpack_trunk_weights(oracle_w)

        all_rand_probes.append(float(np.mean(r_probes)))
        all_oracle_probes.append(float(np.mean(o_probes)))
        non_wd_finite = non_wd_finite and r_finite and o_finite
        non_wd_zero_grad = non_wd_zero_grad and r_zg and o_zg

        r_entry: dict[str, Any] = {
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric": _scalar_summary(r_probes),
            "direct_metric": _scalar_summary(r_directs),
            "effective_rank": _scalar_summary(r_ranks),
            "generated_lora_l2": _scalar_summary(r_l2s),
            "is_collapsed": bool(r_collapsed),
            "all_finite": bool(r_finite),
            "zero_grad_verified": bool(r_zg),
        }
        o_entry: dict[str, Any] = {
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric": _scalar_summary(o_probes),
            "direct_metric": _scalar_summary(o_directs),
            "effective_rank": _scalar_summary(o_ranks),
            "generated_lora_l2": _scalar_summary(o_l2s),
            "is_collapsed": bool(o_collapsed),
            "all_finite": bool(o_finite),
            "zero_grad_verified": bool(o_zg),
        }
        if u == "dyck":
            r_entry["probe_slot_acc"] = _scalar_summary(r_slot_p)
            r_entry["direct_slot_acc"] = _scalar_summary(r_slot_d)
            o_entry["probe_slot_acc"] = _scalar_summary(o_slot_p)
            o_entry["direct_slot_acc"] = _scalar_summary(o_slot_d)
        random_init_per_u[u] = r_entry
        oracle_per_u[u] = o_entry

    # 2..5 WD conditions
    wd_matched = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=matched_ghosts_by_u,
        condition_name="matched",
        n_eval_samples=n_eval_samples,
        sample_seed_base=50_000,
        runtime=runtime,
    )
    wd_swapped = _evaluate_wd_on_test_targets(
        wd_teacher,
        test_items_by_u,
        condition_ghosts_by_u=swapped_ghosts_by_u,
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

    by_universe: dict[str, Any] = {}
    n_beats_random = 0
    n_beats_swapped = 0
    n_beats_rew_deg = 0
    n_beats_rew_er = 0

    for u in UNIVERSE_ORDER:
        conds = {
            "random_init": random_init_per_u[u],
            "matched": wd_matched["per_universe"][u],
            "swapped": wd_swapped["per_universe"][u],
            "rewired_deg": wd_rew_deg["per_universe"][u],
            "rewired_er": wd_rew_er["per_universe"][u],
            "supervised_oracle": oracle_per_u[u],
        }
        pm_m = float(conds["matched"]["probe_metric"]["mean"])
        pm_r = float(conds["random_init"]["probe_metric"]["mean"])
        pm_s = float(conds["swapped"]["probe_metric"]["mean"])
        pm_d = float(conds["rewired_deg"]["probe_metric"]["mean"])
        pm_e = float(conds["rewired_er"]["probe_metric"]["mean"])

        dm_m = float(conds["matched"]["direct_metric"]["mean"])
        dm_r = float(conds["random_init"]["direct_metric"]["mean"])
        dm_s = float(conds["swapped"]["direct_metric"]["mean"])
        dm_d = float(conds["rewired_deg"]["direct_metric"]["mean"])
        dm_e = float(conds["rewired_er"]["direct_metric"]["mean"])

        beats_r = bool(pm_m > pm_r)
        beats_s = bool(pm_m > pm_s)
        beats_d = bool(pm_m > pm_d)
        beats_e = bool(pm_m > pm_e)
        n_beats_random += int(beats_r)
        n_beats_swapped += int(beats_s)
        n_beats_rew_deg += int(beats_d)
        n_beats_rew_er += int(beats_e)

        by_universe[u] = {
            "swapped_source_universe": SWAPPED_SOURCE_MAP[u],
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric_name": _primary_direct_metric_name(u),
            "conditions": conds,
            "probe_deltas": {
                "matched_minus_random_init": float(pm_m - pm_r),
                "matched_minus_swapped": float(pm_m - pm_s),
                "matched_minus_rewired_deg": float(pm_m - pm_d),
                "matched_minus_rewired_er": float(pm_m - pm_e),
            },
            "direct_deltas": {
                "matched_minus_random_init": float(dm_m - dm_r),
                "matched_minus_swapped": float(dm_m - dm_s),
                "matched_minus_rewired_deg": float(dm_m - dm_d),
                "matched_minus_rewired_er": float(dm_m - dm_e),
            },
            "causal_wins": {
                "matched_gt_random_init": beats_r,
                "matched_gt_swapped": beats_s,
                "matched_gt_rewired_deg": beats_d,
                "matched_gt_rewired_er": beats_e,
            },
        }

    all_wd_finite = bool(
        non_wd_finite
        and wd_matched["all_finite"]
        and wd_swapped["all_finite"]
        and wd_rew_deg["all_finite"]
        and wd_rew_er["all_finite"]
    )
    all_wd_zero_grad = bool(
        non_wd_zero_grad
        and wd_matched["zero_grad_verified"]
        and wd_swapped["zero_grad_verified"]
        and wd_rew_deg["zero_grad_verified"]
        and wd_rew_er["zero_grad_verified"]
    )

    return {
        "n_eval_samples_per_target": int(n_eval_samples),
        "per_universe": by_universe,
        "five_universe_means": {
            "random_init_probe": float(np.mean(all_rand_probes)),
            "matched_probe": float(wd_matched["five_universe_mean_probe_metric"]),
            "swapped_probe": float(wd_swapped["five_universe_mean_probe_metric"]),
            "rewired_deg_probe": float(wd_rew_deg["five_universe_mean_probe_metric"]),
            "rewired_er_probe": float(wd_rew_er["five_universe_mean_probe_metric"]),
            "supervised_oracle_probe": float(np.mean(all_oracle_probes)),
            "matched_direct": float(wd_matched["five_universe_mean_direct_metric"]),
        },
        "win_counts": {
            "matched_gt_random_init": int(n_beats_random),
            "matched_gt_swapped": int(n_beats_swapped),
            "matched_gt_rewired_deg": int(n_beats_rew_deg),
            "matched_gt_rewired_er": int(n_beats_rew_er),
        },
        "all_finite": all_wd_finite,
        "zero_grad_verified": all_wd_zero_grad,
    }


def _compute_normalized_l2_ratio(
    w_all: np.ndarray,
    universes: Sequence[str],
    layer_groups: Sequence[tuple[int, int]],
    normalization_mode: str,
    eps: float = 1e-6,
) -> tuple[dict[str, float], float]:
    w = np.asarray(w_all, dtype=np.float64)
    if normalization_mode == "coord_zscore":
        w_mean = np.mean(w, axis=0)
        w_std_raw = np.std(w, axis=0, ddof=0)
        w_std = np.where(w_std_raw < eps, 1.0, w_std_raw)
        w_norm = (w - w_mean[None, :]) / w_std[None, :]
    elif normalization_mode == "layer_group_rms":
        w_mean = np.mean(w, axis=0)
        w_centered = w - w_mean[None, :]
        w_std = np.ones(w.shape[1], dtype=np.float64)
        for start, stop in layer_groups:
            g_rms = float(np.sqrt(np.mean(w_centered[:, start:stop] ** 2)))
            w_std[start:stop] = g_rms if g_rms >= eps else 1.0
        w_norm = w_centered / w_std[None, :]
    elif normalization_mode == "norm_decoupled_group":
        w_norm = np.empty_like(w)
        eps_sq = eps * eps
        for start, stop in layer_groups:
            blk = w[:, start:stop]
            s_g = np.sqrt(np.mean(blk * blk, axis=1, keepdims=True) + eps_sq)
            w_norm[:, start:stop] = blk / s_g
    else:
        raise ValueError(f"Unsupported normalization_mode={normalization_mode!r}.")

    by_u: dict[str, list[float]] = {u: [] for u in UNIVERSE_ORDER}
    for idx, u in enumerate(universes):
        by_u[str(u)].append(float(np.linalg.norm(w_norm[idx])))
    means = {u: float(np.mean(vals)) for u, vals in by_u.items()}
    ratio = float(max(means.values()) / max(min(means.values()), _EPS))
    return means, ratio


def _evaluate_svd_retention_on_corpus(
    wd: ConditionalWeightDiffusion,
    w_all: np.ndarray,
    corpus_items: Sequence[dict[str, Any]],
    runtime: ResolvedRuntime,
) -> tuple[dict[str, float], dict[str, float], float]:
    w_rec = wd.reconstruct_weights(w_all)
    ret_by_u: dict[str, list[float]] = {u: [] for u in UNIVERSE_ORDER}
    metric_by_u: dict[str, list[float]] = {u: [] for u in UNIVERSE_ORDER}
    for idx, item in enumerate(corpus_items):
        u = str(item["universe"])
        model: LoRATrunkModel = item["model"]
        splits: UniverseSplits = item["splits"]
        rec = item["record"]
        orig_w = model.pack_trunk_weights()
        try:
            model.unpack_trunk_weights(w_rec[idx])
            m_rec = _evaluate_model_direct_metric(u, model, splits, runtime)
            pname = str(rec["primary_metric_name"])
            oracle_val = float(rec["primary_metric"])
            rec_val = float(m_rec[pname])
            ratio = float(rec_val / oracle_val) if abs(oracle_val) > 1e-8 else 0.0
            metric_by_u[u].append(rec_val)
            ret_by_u[u].append(ratio)
        finally:
            model.unpack_trunk_weights(orig_w)
    mean_ret = {u: float(np.mean(vals)) for u, vals in ret_by_u.items()}
    mean_rec = {u: float(np.mean(vals)) for u, vals in metric_by_u.items()}
    return mean_rec, mean_ret, float(min(mean_ret.values()))


def _run_ofat_normalization(
    wd_teacher: ConditionalWeightDiffusion,
    wd_teacher_train_res: Any,
    main_causal: Mapping[str, Any],
    w_all: np.ndarray,
    corpus_graphs: Sequence[GhostGraph],
    corpus_items: Sequence[dict[str, Any]],
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    layer_groups: Sequence[tuple[int, int]],
    *,
    main_wd_cfg: WeightDiffusionConfig,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    universes = [str(item["universe"]) for item in corpus_items]
    raw_by_u: dict[str, list[float]] = {u: [] for u in UNIVERSE_ORDER}
    for idx, u in enumerate(universes):
        raw_by_u[u].append(float(np.linalg.norm(w_all[idx].astype(np.float64))))
    raw_means = {u: float(np.mean(v)) for u, v in raw_by_u.items()}
    raw_l2_ratio = float(max(raw_means.values()) / max(min(raw_means.values()), _EPS))

    matched_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }

    modes_out: dict[str, Any] = {}
    all_finite = True

    for norm_mode in ("coord_zscore", "layer_group_rms", "norm_decoupled_group"):
        norm_means, norm_ratio = _compute_normalized_l2_ratio(
            w_all, universes, layer_groups, norm_mode, eps=main_wd_cfg.norm_eps
        )
        if norm_mode == "norm_decoupled_group":
            wd = wd_teacher
            train_res = wd_teacher_train_res
            matched_by_u = {
                u: float(main_causal["per_universe"][u]["conditions"]["matched"]["probe_metric"]["mean"])
                for u in UNIVERSE_ORDER
            }
            matched_direct_by_u = {
                u: float(main_causal["per_universe"][u]["conditions"]["matched"]["direct_metric"]["mean"])
                for u in UNIVERSE_ORDER
            }
            mode_finite = bool(main_causal["all_finite"])
        else:
            cfg = replace(main_wd_cfg, normalization_mode=norm_mode)
            wd = ConditionalWeightDiffusion(cfg)
            train_res = wd.fit(
                w_all,
                corpus_graphs,
                layer_groups=layer_groups,
                runtime_config=runtime_cfg,
            )
            ev = _evaluate_wd_on_test_targets(
                wd,
                test_items_by_u,
                condition_ghosts_by_u=matched_ghosts_by_u,
                condition_name=f"ofat_norm_{norm_mode}",
                n_eval_samples=n_eval_samples,
                sample_seed_base=50_000,
                runtime=runtime,
            )
            matched_by_u = {
                u: float(ev["per_universe"][u]["probe_metric"]["mean"]) for u in UNIVERSE_ORDER
            }
            matched_direct_by_u = {
                u: float(ev["per_universe"][u]["direct_metric"]["mean"]) for u in UNIVERSE_ORDER
            }
            mode_finite = bool(ev["all_finite"])

        rec_metric_by_u, ret_by_u, min_ret = _evaluate_svd_retention_on_corpus(
            wd, w_all, corpus_items, runtime
        )
        all_finite = all_finite and mode_finite
        modes_out[norm_mode] = {
            "normalized_l2_by_universe": norm_means,
            "direction_l2_ratio": float(norm_ratio),
            "dir_latent_dim": int(wd.dir_latent_dim),
            "total_latent_dim": int(wd.latent_dim),
            "explained_variance_ratio": float(train_res.explained_variance_ratio),
            "initial_loss": float(train_res.initial_loss),
            "final_loss": float(train_res.final_loss),
            "svd_reconstructed_metric_by_universe": rec_metric_by_u,
            "svd_retention_ratio_by_universe": ret_by_u,
            "min_retention_ratio": float(min_ret),
            "matched_probe_by_universe": matched_by_u,
            "matched_direct_by_universe": matched_direct_by_u,
            "five_universe_mean_matched_probe": float(np.mean(list(matched_by_u.values()))),
            "all_finite": bool(mode_finite),
        }

    return {
        "raw_lora_l2_by_universe": raw_means,
        "raw_cross_domain_l2_ratio": raw_l2_ratio,
        "modes": modes_out,
        "all_finite": bool(all_finite),
        "completed": bool(len(modes_out) == 3 and all_finite),
    }


def _make_extreme_ood_ghost(base_g: GhostGraph, universe: str) -> GhostGraph:
    return GhostGraph(
        world_id=f"extreme_ood_{universe}",
        anchor_ids=base_g.anchor_ids,
        source_ids=base_g.source_ids,
        adjacency_indices=base_g.adjacency_indices,
        edge_weights=np.full_like(base_g.edge_weights, 1e3, dtype=np.float32),
        null_baseline_mean=1e3,
        null_baseline_std=1e3,
        calibrated_alignment_score=-1e3,
    )


def _run_ofat_cond_ood_decay(
    wd_teacher: ConditionalWeightDiffusion,
    corpus_items: Sequence[dict[str, Any]],
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, list[GhostGraph]],
    rewired_er_by_u: Mapping[str, list[GhostGraph]],
    main_causal: Mapping[str, Any],
    *,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Identical-weight, identical-seed OFAT comparing ``cond_ood_decay_scale=1.5`` vs ``None``."""
    wd_off = _clone_wd_with_config_overrides(wd_teacher, cond_ood_decay_scale=None)
    threshold = float(wd_teacher.config.cond_ood_decay_threshold)

    # 1. Strict in-domain bit-invariance across representative corpus graphs (1 per universe)
    #    and ALL held-out test matched graphs satisfying raw_rms_norm <= threshold.
    corpus_in_domain_diffs: list[float] = []
    seen_corpus_u: set[str] = set()
    for idx, item in enumerate(corpus_items):
        u = str(item["universe"])
        if u in seen_corpus_u:
            continue
        g = item["ghost_graph"]
        diag = wd_teacher.compute_condition_ood_diagnostics(g)
        if float(diag["raw_rms_norm"]) <= threshold:
            w_on = wd_teacher.sample_weights(g, seed=77_000 + idx)
            w_off = wd_off.sample_weights(g, seed=77_000 + idx)
            corpus_in_domain_diffs.append(float(np.max(np.abs(w_on - w_off))))
            seen_corpus_u.add(u)

    test_in_domain_diffs: list[float] = []
    test_all_matched_diffs: list[float] = []
    matched_ood_by_id: dict[int, dict[str, Any]] = {}
    for u_idx, u in enumerate(UNIVERSE_ORDER):
        per_t_causal = main_causal["per_universe"][u]["conditions"]["matched"]["per_target"]
        for t_idx, item in enumerate(test_items_by_u[u]):
            g = item["ghost_graph"]
            diag = dict(per_t_causal[t_idx]["ood_diagnostics"])
            matched_ood_by_id[id(g)] = diag
            s_val = 78_000 + u_idx * 100 + t_idx
            w_on = wd_teacher.sample_weights(g, seed=s_val)
            w_off = wd_off.sample_weights(g, seed=s_val)
            diff = float(np.max(np.abs(w_on - w_off)))
            test_all_matched_diffs.append(diff)
            if float(diag["raw_rms_norm"]) <= threshold:
                test_in_domain_diffs.append(diff)

    all_in_domain_diffs = corpus_in_domain_diffs + test_in_domain_diffs
    if not all_in_domain_diffs:
        raise RuntimeError(
            "No in-domain GhostGraphs satisfied raw_rms_norm <= cond_ood_decay_threshold."
        )
    in_domain_max_abs_diff = float(max(all_in_domain_diffs))

    # Build precomputed OFF OOD diagnostics (same raw_rms_norm as ON, ood_gate=1.0).
    off_rew_ood_by_id: dict[int, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        for cname, g_list in (("rewired_deg", rewired_deg_by_u[u]), ("rewired_er", rewired_er_by_u[u])):
            per_t = main_causal["per_universe"][u]["conditions"][cname]["per_target"]
            for t_idx, g in enumerate(g_list):
                d_off = dict(per_t[t_idx]["ood_diagnostics"])
                d_off["ood_gate"] = 1.0
                d_off["is_ood_attenuated"] = False
                off_rew_ood_by_id[id(g)] = d_off

    # 2. Rewired controls (rewired_deg, rewired_er) ON vs OFF
    off_rew_deg = _evaluate_wd_on_test_targets(
        wd_off,
        test_items_by_u,
        condition_ghosts_by_u=rewired_deg_by_u,
        condition_name="ofat_ood_off_rewired_deg",
        n_eval_samples=n_eval_samples,
        sample_seed_base=70_000,
        runtime=runtime,
        precomputed_ood_by_graph_id=off_rew_ood_by_id,
    )
    off_rew_er = _evaluate_wd_on_test_targets(
        wd_off,
        test_items_by_u,
        condition_ghosts_by_u=rewired_er_by_u,
        condition_name="ofat_ood_off_rewired_er",
        n_eval_samples=n_eval_samples,
        sample_seed_base=80_000,
        runtime=runtime,
        precomputed_ood_by_graph_id=off_rew_ood_by_id,
    )

    rewired_comparison: dict[str, Any] = {}
    for u in UNIVERSE_ORDER:
        rewired_comparison[u] = {}
        for cname, off_res in (("rewired_deg", off_rew_deg), ("rewired_er", off_rew_er)):
            on_c = main_causal["per_universe"][u]["conditions"][cname]
            off_c = off_res["per_universe"][u]
            rewired_comparison[u][cname] = {
                "raw_rms_norm_mean": float(on_c["raw_rms_norm_mean"]),
                "ood_gate_on_mean": float(on_c["ood_gate_mean"]),
                "ood_gate_off_mean": float(off_c["ood_gate_mean"]),
                "probe_on": float(on_c["probe_metric"]["mean"]),
                "probe_off": float(off_c["probe_metric"]["mean"]),
                "probe_delta_on_minus_off": float(
                    on_c["probe_metric"]["mean"] - off_c["probe_metric"]["mean"]
                ),
                "lora_l2_on": float(on_c["generated_lora_l2"]["mean"]),
                "lora_l2_off": float(off_c["generated_lora_l2"]["mean"]),
                "lora_l2_delta_on_minus_off": float(
                    on_c["generated_lora_l2"]["mean"] - off_c["generated_lora_l2"]["mean"]
                ),
            }

    # 3. Extreme OOD synthetic stress test ON vs OFF (same weights, same seed)
    extreme_ood_by_u: dict[str, Any] = {}
    extreme_all_finite = True
    for u_idx, u in enumerate(UNIVERSE_ORDER):
        ext_g = _make_extreme_ood_ghost(test_items_by_u[u][0]["ghost_graph"], u)
        diag_on = wd_teacher.compute_condition_ood_diagnostics(ext_g)
        w_on = wd_teacher.sample_weights(ext_g, seed=79_000 + u_idx)
        w_off = wd_off.sample_weights(ext_g, seed=79_000 + u_idx)
        fin_on = bool(np.all(np.isfinite(w_on)))
        fin_off = bool(np.all(np.isfinite(w_off)))
        extreme_all_finite = extreme_all_finite and fin_on and fin_off
        l2_on = float(np.linalg.norm(w_on.astype(np.float64)))
        l2_off = float(np.linalg.norm(w_off.astype(np.float64)))
        extreme_ood_by_u[u] = {
            "raw_rms_norm": float(diag_on["raw_rms_norm"]),
            "ood_gate_on": float(diag_on["ood_gate"]),
            "ood_gate_off": 1.0,
            "lora_l2_on": l2_on,
            "lora_l2_off": l2_off,
            "weight_max_abs_diff_on_vs_off": float(np.max(np.abs(w_on - w_off))),
            "all_finite_on": fin_on,
            "all_finite_off": fin_off,
        }

    return {
        "threshold": threshold,
        "decay_scale_on": float(wd_teacher.config.cond_ood_decay_scale or 0.0),
        "n_in_domain_corpus_checked": len(corpus_in_domain_diffs),
        "n_in_domain_test_checked": len(test_in_domain_diffs),
        "n_total_test_matched": len(test_all_matched_diffs),
        "corpus_in_domain_max_abs_diff": (
            float(max(corpus_in_domain_diffs)) if corpus_in_domain_diffs else 0.0
        ),
        "test_in_domain_max_abs_diff": (
            float(max(test_in_domain_diffs)) if test_in_domain_diffs else None
        ),
        "test_all_matched_max_abs_diff": (
            float(max(test_all_matched_diffs)) if test_all_matched_diffs else 0.0
        ),
        "in_domain_max_abs_diff": in_domain_max_abs_diff,
        "in_domain_bit_invariant": bool(in_domain_max_abs_diff == 0.0),
        "rewired_comparison": rewired_comparison,
        "extreme_ood_comparison": extreme_ood_by_u,
        "all_finite": bool(
            off_rew_deg["all_finite"] and off_rew_er["all_finite"] and extreme_all_finite
        ),
    }


def _run_ofat_clamped_cfg(
    wd_teacher: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    main_causal: Mapping[str, Any],
    *,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Evaluate ``guidance_scale in (1.0, 1.2, 1.5)`` with ``cfg_delta_norm_clip=3.0`` vs ``None``."""
    wd_unclamped = _clone_wd_with_config_overrides(wd_teacher, cfg_delta_norm_clip=None)
    matched_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }
    matched_ood_by_id: dict[int, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        per_t = main_causal["per_universe"][u]["conditions"]["matched"]["per_target"]
        for t_idx, item in enumerate(test_items_by_u[u]):
            matched_ood_by_id[id(item["ghost_graph"])] = dict(per_t[t_idx]["ood_diagnostics"])

    grid_results: dict[str, Any] = {}
    all_finite = True
    for clip_label, wd_obj in (("clip_3p0", wd_teacher), ("clip_none", wd_unclamped)):
        clip_entry: dict[str, Any] = {}
        for g_scale in (1.0, 1.2, 1.5):
            if clip_label == "clip_3p0" and g_scale == 1.2:
                # Reuse identical main_causal matched evaluation (same weights, seeds, clip=3.0, w=1.2).
                per_u_m = {
                    u: main_causal["per_universe"][u]["conditions"]["matched"]
                    for u in UNIVERSE_ORDER
                }
                entry_finite = bool(all(per_u_m[u]["all_finite"] for u in UNIVERSE_ORDER))
                all_finite = all_finite and entry_finite
                clip_entry["w_1.2"] = {
                    "guidance_scale": 1.2,
                    "cfg_delta_norm_clip": wd_obj.config.cfg_delta_norm_clip,
                    "five_universe_mean_probe_metric": float(
                        main_causal["five_universe_means"]["matched_probe"]
                    ),
                    "five_universe_mean_direct_metric": float(
                        main_causal["five_universe_means"]["matched_direct"]
                    ),
                    "per_universe_probe_metric": {
                        u: float(per_u_m[u]["probe_metric"]["mean"]) for u in UNIVERSE_ORDER
                    },
                    "per_universe_lora_l2": {
                        u: float(per_u_m[u]["generated_lora_l2"]["mean"]) for u in UNIVERSE_ORDER
                    },
                    "all_finite": entry_finite,
                    "zero_grad_verified": bool(
                        all(per_u_m[u]["zero_grad_verified"] for u in UNIVERSE_ORDER)
                    ),
                }
                continue

            ev = _evaluate_wd_on_test_targets(
                wd_obj,
                test_items_by_u,
                condition_ghosts_by_u=matched_ghosts_by_u,
                condition_name=f"cfg_{clip_label}_w{g_scale:.1f}",
                n_eval_samples=n_eval_samples,
                sample_seed_base=50_000,
                runtime=runtime,
                guidance_scale=g_scale,
                precomputed_ood_by_graph_id=matched_ood_by_id,
            )
            all_finite = all_finite and bool(ev["all_finite"])
            clip_entry[f"w_{g_scale:.1f}"] = {
                "guidance_scale": float(g_scale),
                "cfg_delta_norm_clip": wd_obj.config.cfg_delta_norm_clip,
                "five_universe_mean_probe_metric": float(ev["five_universe_mean_probe_metric"]),
                "five_universe_mean_direct_metric": float(ev["five_universe_mean_direct_metric"]),
                "per_universe_probe_metric": {
                    u: float(ev["per_universe"][u]["probe_metric"]["mean"])
                    for u in UNIVERSE_ORDER
                },
                "per_universe_lora_l2": {
                    u: float(ev["per_universe"][u]["generated_lora_l2"]["mean"])
                    for u in UNIVERSE_ORDER
                },
                "all_finite": bool(ev["all_finite"]),
                "zero_grad_verified": bool(ev["zero_grad_verified"]),
            }
        grid_results[clip_label] = clip_entry

    return {
        "guidance_scales": [1.0, 1.2, 1.5],
        "clip_modes": ["clip_3p0", "clip_none"],
        "results": grid_results,
        "all_finite": bool(all_finite),
        "completed": bool(all_finite and len(grid_results) == 2),
    }


def _benchmark_latency_separated(
    wd: ConditionalWeightDiffusion,
    probe_graph: GhostGraph,
    *,
    steps: int,
    guidance_scale: float,
    n_samples: int = 16,
    repeats: int = 5,
    ode_repeats: int = 10,
) -> dict[str, Any]:
    """Measure separated End-to-End and pure-ODE sampling latency + exact NFE counts."""
    # Precompute condition tensor & z0 outside pure-ODE timer.
    cond_vec = wd._conditioner.transform(probe_graph)
    cond_t = (
        torch.from_numpy(np.array(cond_vec, dtype=np.float32, copy=True))
        .unsqueeze(0)
        .expand(n_samples, -1)
        .contiguous()
    )
    gen = torch.Generator(device="cpu").manual_seed(12345)
    z0 = torch.randn((n_samples, wd.latent_dim), dtype=torch.float32, generator=gen)

    # Warmup
    _ = wd.sample_weights(
        probe_graph, seed=12345, n_samples=n_samples, steps=steps, guidance_scale=guidance_scale
    )
    _ = wd._integrate_ode(z0, cond_t, steps=steps, guidance_scale=guidance_scale)

    e2e_times: list[float] = []
    for r in range(repeats):
        t0 = time.perf_counter()
        _ = wd.sample_weights(
            probe_graph,
            seed=12345 + r,
            n_samples=n_samples,
            steps=steps,
            guidance_scale=guidance_scale,
        )
        e2e_times.append((time.perf_counter() - t0) * 1000.0)

    ode_times: list[float] = []
    for _ in range(ode_repeats):
        t0 = time.perf_counter()
        _ = wd._integrate_ode(z0, cond_t, steps=steps, guidance_scale=guidance_scale)
        ode_times.append((time.perf_counter() - t0) * 1000.0)

    uses_cfg = bool(guidance_scale != 1.0 and wd.config.cfg_dropout > 0.0)
    ode_velocity_evals = int(2 * steps - 1)
    net_forward_nfe = int(ode_velocity_evals * (2 if uses_cfg else 1))

    return {
        "steps": int(steps),
        "n_samples": int(n_samples),
        "repeats": int(repeats),
        "ode_repeats": int(ode_repeats),
        "uses_cfg": uses_cfg,
        "ode_velocity_evals": ode_velocity_evals,
        "net_forward_nfe": net_forward_nfe,
        "e2e_mean_ms": float(np.mean(e2e_times)),
        "e2e_min_ms": float(np.min(e2e_times)),
        "pure_ode_mean_ms": float(np.mean(ode_times)),
        "pure_ode_min_ms": float(np.min(ode_times)),
    }


def _run_reflow_distillation(
    wd_teacher: ConditionalWeightDiffusion,
    main_causal: Mapping[str, Any],
    corpus_graphs: Sequence[GhostGraph],
    test_items_by_u: Mapping[str, list[dict[str, Any]]],
    models_dir: Path,
    *,
    quick: bool,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    """Run Rectified Flow distillation (Teacher -> 4/2/1-step Student) with latency & roundtrip checks."""
    n_pairs_per_graph = 2 if quick else 8
    distill_epochs = 20 if quick else 200
    t_gen = time.perf_counter()
    pairs = wd_teacher.generate_reflow_pairs(
        corpus_graphs,
        n_pairs_per_graph=n_pairs_per_graph,
        seed=4201,
    )
    gen_elapsed = float(time.perf_counter() - t_gen)

    t_dist = time.perf_counter()
    wd_student, distill_res = wd_teacher.distill_reflow(
        pairs,
        epochs=distill_epochs,
        student_steps=4,
        seed=4202,
        runtime_config=runtime_cfg,
    )
    distill_elapsed = float(time.perf_counter() - t_dist)

    probe_graphs = {u: test_items_by_u[u][0]["ghost_graph"] for u in UNIVERSE_ORDER}
    student_ckpt_path = models_dir / "wd_student_4step.safetensors"
    student_roundtrip = _verify_wd_safetensors_v3_roundtrip(
        wd_student, student_ckpt_path, probe_graphs, steps=4, seed=96_000
    )

    matched_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }

    teacher_steps = int(wd_teacher.config.diffusion_steps)
    teacher_mean_probe = float(main_causal["five_universe_means"]["matched_probe"])
    teacher_probe_by_u = {
        u: float(main_causal["per_universe"][u]["conditions"]["matched"]["probe_metric"]["mean"])
        for u in UNIVERSE_ORDER
    }

    bench_repeats = 2 if quick else 5
    bench_graph = probe_graphs["pendulum"]
    teacher_latency = _benchmark_latency_separated(
        wd_teacher,
        bench_graph,
        steps=teacher_steps,
        guidance_scale=float(wd_teacher.config.guidance_scale),
        n_samples=16,
        repeats=bench_repeats,
    )

    if wd_student._net is None:
        raise RuntimeError("Student velocity network is None.")

    matched_ood_by_id: dict[int, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        per_t = main_causal["per_universe"][u]["conditions"]["matched"]["per_target"]
        for t_idx, item in enumerate(test_items_by_u[u]):
            matched_ood_by_id[id(item["ghost_graph"])] = dict(per_t[t_idx]["ood_diagnostics"])

    steps_eval: dict[str, Any] = {}
    all_steps_finite = True
    all_steps_zero_grad = True
    all_steps_repro_exact = True

    for s_steps in (4, 2, 1):
        ev = _evaluate_wd_on_test_targets(
            wd_student,
            test_items_by_u,
            condition_ghosts_by_u=matched_ghosts_by_u,
            condition_name=f"reflow_student_{s_steps}step",
            n_eval_samples=n_eval_samples,
            sample_seed_base=50_000,
            runtime=runtime,
            steps=s_steps,
            precomputed_ood_by_graph_id=matched_ood_by_id,
        )
        # Same-seed reproducibility check
        for p in wd_student._net.parameters():
            p.grad = None
        w_a = wd_student.sample_weights(bench_graph, seed=99_100 + s_steps, n_samples=2, steps=s_steps)
        w_b = wd_student.sample_weights(bench_graph, seed=99_100 + s_steps, n_samples=2, steps=s_steps)
        repro_diff = float(np.max(np.abs(w_a - w_b)))
        zg_repro = bool(all(p.grad is None for p in wd_student._net.parameters()))

        lat = _benchmark_latency_separated(
            wd_student,
            bench_graph,
            steps=s_steps,
            guidance_scale=float(wd_student.config.guidance_scale),
            n_samples=16,
            repeats=bench_repeats,
        )

        student_mean_probe = float(ev["five_universe_mean_probe_metric"])
        mean_retention = (
            float(student_mean_probe / teacher_mean_probe)
            if teacher_mean_probe > 1e-8
            else 0.0
        )
        ret_by_u = {
            u: (
                float(ev["per_universe"][u]["probe_metric"]["mean"] / teacher_probe_by_u[u])
                if abs(teacher_probe_by_u[u]) > 1e-8
                else 0.0
            )
            for u in UNIVERSE_ORDER
        }
        e2e_speedup = float(teacher_latency["e2e_mean_ms"] / max(lat["e2e_mean_ms"], 1e-6))
        ode_speedup = float(
            teacher_latency["pure_ode_mean_ms"] / max(lat["pure_ode_mean_ms"], 1e-6)
        )
        nfe_speedup = float(
            teacher_latency["net_forward_nfe"] / max(lat["net_forward_nfe"], 1)
        )
        vel_eval_speedup = float(
            teacher_latency["ode_velocity_evals"] / max(lat["ode_velocity_evals"], 1)
        )

        step_finite = bool(ev["all_finite"] and np.all(np.isfinite(w_a)))
        step_zg = bool(ev["zero_grad_verified"] and zg_repro)
        step_repro = bool(repro_diff == 0.0)
        all_steps_finite = all_steps_finite and step_finite
        all_steps_zero_grad = all_steps_zero_grad and step_zg
        all_steps_repro_exact = all_steps_repro_exact and step_repro

        steps_eval[f"step_{s_steps}"] = {
            "steps": int(s_steps),
            "five_universe_mean_probe_metric": student_mean_probe,
            "five_universe_mean_direct_metric": float(ev["five_universe_mean_direct_metric"]),
            "retention_vs_teacher_mean": mean_retention,
            "per_universe_probe_metric": {
                u: float(ev["per_universe"][u]["probe_metric"]["mean"])
                for u in UNIVERSE_ORDER
            },
            "per_universe_direct_metric": {
                u: float(ev["per_universe"][u]["direct_metric"]["mean"])
                for u in UNIVERSE_ORDER
            },
            "per_universe_retention_vs_teacher": ret_by_u,
            "latency": lat,
            "e2e_speedup_ratio": e2e_speedup,
            "pure_ode_speedup_ratio": ode_speedup,
            "net_forward_nfe_speedup_ratio": nfe_speedup,
            "ode_velocity_eval_speedup_ratio": vel_eval_speedup,
            "all_finite": step_finite,
            "zero_grad_verified": step_zg,
            "same_seed_repro_max_abs_diff": repro_diff,
        }

    return {
        "n_pairs_per_graph": int(n_pairs_per_graph),
        "n_pairs": int(pairs.n_pairs),
        "distill_epochs": int(distill_epochs),
        "pair_gen_seconds": gen_elapsed,
        "distill_seconds": distill_elapsed,
        "distill_result": distill_res.to_dict(),
        "student_checkpoint_roundtrip": student_roundtrip,
        "teacher_steps": teacher_steps,
        "teacher_five_universe_mean_probe_metric": teacher_mean_probe,
        "teacher_latency": teacher_latency,
        "student_steps_eval": steps_eval,
        "all_steps_finite": bool(all_steps_finite),
        "all_steps_zero_grad_verified": bool(all_steps_zero_grad),
        "all_steps_repro_exact": bool(all_steps_repro_exact),
    }


# ---------------------------------------------------------------------------
# 7. AST Self-Check, Corpus Aggregation & Pre-Registered Gates U3B-G1..G5
# ---------------------------------------------------------------------------


def _run_ast_self_check() -> dict[str, Any]:
    genesis_dir = _REPO_ROOT / "src" / "ghost" / "genesis"
    genesis_files = ("lora_trunk.py", "weight_diffusion.py", "weight_codec.py", "conditioning.py")
    forbidden_prefixes = ("ghost.worlds", "scipy", "pickle")
    total_asserts = 0
    inv1_violations: list[str] = []

    for fname in genesis_files:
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

    # Also inspect this experiment script for bare assert statements.
    self_path = Path(__file__).resolve()
    self_tree = ast.parse(self_path.read_text(encoding="utf-8"), filename=str(self_path))
    script_asserts = sum(1 for n in ast.walk(self_tree) if isinstance(n, ast.Assert))
    total_asserts += script_asserts

    return {
        "genesis_files_checked": list(genesis_files),
        "script_checked": self_path.name,
        "script_bare_assert_count": int(script_asserts),
        "bare_assert_count": int(total_asserts),
        "inv1_violations": inv1_violations,
        "inv1_pass": bool(len(inv1_violations) == 0),
        "pass": bool(total_asserts == 0 and len(inv1_violations) == 0),
    }


def _aggregate_trunk_records(
    records: Sequence[Mapping[str, Any]],
    canonical_fp: str,
) -> dict[str, Any]:
    by_u: dict[str, list[Mapping[str, Any]]] = {u: [] for u in UNIVERSE_ORDER}
    for rec in records:
        by_u[str(rec["universe"])].append(rec)

    per_universe: dict[str, Any] = {}
    for u, recs in by_u.items():
        base: dict[str, Any] = {
            "n_seeds": len(recs),
            "seeds": [int(r["seed"]) for r in recs],
            "mean_final_lora_l2": float(np.mean([r["final_lora_l2"] for r in recs])),
            "std_final_lora_l2": float(np.std([r["final_lora_l2"] for r in recs], ddof=0)),
            "mean_effective_rank": float(np.mean([r["effective_rank"] for r in recs])),
            "any_collapsed": bool(any(r["is_collapsed"] for r in recs)),
            "all_oracle_gt_random": bool(all(r["oracle_gt_random"] for r in recs)),
            "all_frozen_exact": bool(
                all(
                    r["backbone_fingerprint_sha256"] == canonical_fp
                    and r["backbone_fingerprint_matched"]
                    and float(r["adapter_frozen_max_abs_diff"]) == 0.0
                    and float(r["backbone_frozen_max_abs_diff"]) == 0.0
                    and float(r["init_lora_l2"]) == 0.0
                    for r in recs
                )
            ),
        }
        if u in ("pendulum", "lorenz", "maze"):
            base["mean_val_r2"] = float(np.mean([r["val_r2"] for r in recs]))
            base["std_val_r2"] = float(np.std([r["val_r2"] for r in recs], ddof=0))
            base["mean_probe_r2"] = float(np.mean([r["probe_r2"] for r in recs]))
            base["std_probe_r2"] = float(np.std([r["probe_r2"] for r in recs], ddof=0))
            base["mean_random_val_r2"] = float(np.mean([r["random_val_r2"] for r in recs]))
            base["per_seed_val_r2"] = [float(r["val_r2"]) for r in recs]
            base["per_seed_probe_r2"] = [float(r["probe_r2"]) for r in recs]
        elif u == "modular":
            t90_vals = [r["t90_step"] for r in recs if r["t90_step"] is not None]
            post_vals = [
                r["min_post_t90_val_acc"]
                for r in recs
                if r["min_post_t90_val_acc"] is not None
            ]
            base["mean_val_acc"] = float(np.mean([r["val_acc"] for r in recs]))
            base["std_val_acc"] = float(np.std([r["val_acc"] for r in recs], ddof=0))
            base["mean_peak_val_acc"] = float(np.mean([r["peak_val_acc"] for r in recs]))
            base["mean_probe_acc"] = float(np.mean([r["probe_acc"] for r in recs]))
            base["std_probe_acc"] = float(np.std([r["probe_acc"] for r in recs], ddof=0))
            base["mean_f_top5"] = float(np.mean([r["f_top5"] for r in recs]))
            base["std_f_top5"] = float(np.std([r["f_top5"] for r in recs], ddof=0))
            base["mean_random_val_acc"] = float(np.mean([r["random_val_acc"] for r in recs]))
            base["per_seed_val_acc"] = [float(r["val_acc"]) for r in recs]
            base["per_seed_f_top5"] = [float(r["f_top5"]) for r in recs]
            base["per_seed_probe_acc"] = [float(r["probe_acc"]) for r in recs]
            base["t90_per_seed"] = [r["t90_step"] for r in recs]
            base["mean_t90"] = float(np.mean(t90_vals)) if t90_vals else None
            base["min_post_t90_val_acc"] = float(min(post_vals)) if post_vals else None
        else:  # dyck
            base["mean_exact_match"] = float(np.mean([r["exact_match"] for r in recs]))
            base["std_exact_match"] = float(np.std([r["exact_match"] for r in recs], ddof=0))
            base["mean_slot_acc"] = float(np.mean([r["slot_acc"] for r in recs]))
            base["mean_probe_exact_match"] = float(
                np.mean([r["probe_exact_match"] for r in recs])
            )
            base["mean_probe_slot_acc"] = float(np.mean([r["probe_slot_acc"] for r in recs]))
            base["mean_random_exact_match"] = float(
                np.mean([r["random_exact_match"] for r in recs])
            )
            base["mean_random_slot_acc"] = float(np.mean([r["random_slot_acc"] for r in recs]))
            base["per_seed_exact_match"] = [float(r["exact_match"]) for r in recs]
            base["per_seed_slot_acc"] = [float(r["slot_acc"]) for r in recs]
        per_universe[u] = base

    all_frozen_exact = bool(all(per_universe[u]["all_frozen_exact"] for u in UNIVERSE_ORDER))
    return {
        "n_total_trunks": len(records),
        "all_frozen_exact": all_frozen_exact,
        "per_universe": per_universe,
        "runs": list(records),
    }


def _evaluate_preregistered_gates(
    *,
    ast_check: Mapping[str, Any],
    trainable_param_count: int,
    corpus_summary: Mapping[str, Any],
    test_summary: Mapping[str, Any],
    teacher_roundtrip: Mapping[str, Any],
    causal_eval: Mapping[str, Any],
    ofat_norm: Mapping[str, Any],
    ofat_ood_decay: Mapping[str, Any],
    ofat_cfg: Mapping[str, Any],
    reflow: Mapping[str, Any],
) -> dict[str, Any]:
    """Mechanically evaluate pre-registered gates ``U3B-G1..G5`` without threshold relaxation."""
    # U3B-G1: Contracts, invariance, finiteness, 0-grad, reproducibility, v3 safetensors roundtrip
    student_rt = reflow["student_checkpoint_roundtrip"]
    g1_checks = {
        "ast_pass": bool(ast_check["pass"]),
        "trainable_params_exact_and_within_budget": bool(
            int(trainable_param_count) == EXPECTED_TRAINABLE_PARAMS
            and int(trainable_param_count) <= MAX_TRAINABLE_PARAMS
        ),
        "all_corpus_trunks_frozen_exact": bool(corpus_summary["all_frozen_exact"]),
        "all_test_trunks_frozen_exact": bool(test_summary["all_frozen_exact"]),
        "causal_all_finite_and_zero_grad": bool(
            causal_eval["all_finite"] and causal_eval["zero_grad_verified"]
        ),
        "reflow_all_finite_zero_grad_repro": bool(
            reflow["all_steps_finite"]
            and reflow["all_steps_zero_grad_verified"]
            and reflow["all_steps_repro_exact"]
        ),
        "teacher_v3_roundtrip_exact": bool(
            teacher_roundtrip["is_v3_format"]
            and teacher_roundtrip["config_matched"]
            and float(teacher_roundtrip["max_abs_diff"]) == 0.0
        ),
        "student_v3_roundtrip_exact": bool(
            student_rt["is_v3_format"]
            and student_rt["config_matched"]
            and float(student_rt["max_abs_diff"]) == 0.0
        ),
    }
    g1_pass = bool(all(g1_checks.values()))

    # U3B-G2: 5-universe corpus quality
    cu = corpus_summary["per_universe"]
    g2_checks = {
        "pendulum_quality": bool(
            cu["pendulum"]["mean_val_r2"] >= 0.90 and cu["pendulum"]["mean_probe_r2"] >= 0.85
        ),
        "lorenz_quality": bool(
            cu["lorenz"]["mean_val_r2"] >= 0.90 and cu["lorenz"]["mean_probe_r2"] >= 0.85
        ),
        "maze_quality": bool(
            cu["maze"]["mean_val_r2"] >= 0.90 and cu["maze"]["mean_probe_r2"] >= 0.85
        ),
        "modular_quality": bool(
            cu["modular"]["mean_val_acc"] >= 0.90
            and cu["modular"]["mean_f_top5"] >= 0.65
            and cu["modular"]["mean_probe_acc"] >= 0.50
        ),
        "dyck_quality": bool(
            cu["dyck"]["mean_exact_match"] >= 0.80 and cu["dyck"]["mean_slot_acc"] >= 0.95
        ),
        "no_universe_collapsed": bool(
            all(not cu[u]["any_collapsed"] for u in UNIVERSE_ORDER)
        ),
        "all_oracle_gt_random": bool(
            all(cu[u]["all_oracle_gt_random"] for u in UNIVERSE_ORDER)
        ),
    }
    g2_pass = bool(all(g2_checks.values()))

    # U3B-G3: norm_decoupled_group direction L2 symmetry & auto-rank SVD retention
    ndg = ofat_norm["modes"]["norm_decoupled_group"]
    g3_checks = {
        "dir_l2_ratio_le_1p05": bool(float(ndg["direction_l2_ratio"]) <= 1.05),
        "svd_explained_var_ge_0p95": bool(float(ndg["explained_variance_ratio"]) >= 0.95),
        "min_svd_retention_ge_0p90": bool(float(ndg["min_retention_ratio"]) >= 0.90),
    }
    g3_pass = bool(all(g3_checks.values()))

    # U3B-G4: 5-universe 0-grad causal generation (probe_metric)
    wins = causal_eval["win_counts"]
    g4_checks = {
        "matched_gt_random_5_of_5": bool(int(wins["matched_gt_random_init"]) == 5),
        "matched_gt_swapped_ge_4_of_5": bool(int(wins["matched_gt_swapped"]) >= 4),
        "matched_gt_rewired_deg_ge_4_of_5": bool(int(wins["matched_gt_rewired_deg"]) >= 4),
        "matched_gt_rewired_er_ge_4_of_5": bool(int(wins["matched_gt_rewired_er"]) >= 4),
    }
    g4_pass = bool(all(g4_checks.values()))

    # U3B-G5: OFAT ablations & Reflow 4-step retention + pure-ODE speedup
    step4 = reflow["student_steps_eval"]["step_4"]
    g5_checks = {
        "ood_decay_in_domain_bit_invariant": bool(
            float(ofat_ood_decay["in_domain_max_abs_diff"]) == 0.0
        ),
        "ofat_norm_completed": bool(ofat_norm["completed"]),
        "ofat_cfg_completed": bool(ofat_cfg["completed"]),
        "reflow_4step_retention_ge_0p90": bool(
            float(reflow["teacher_five_universe_mean_probe_metric"]) > 0.0
            and float(step4["retention_vs_teacher_mean"]) >= 0.90
        ),
        "reflow_4step_finite_and_zero_grad": bool(
            step4["all_finite"] and step4["zero_grad_verified"]
        ),
        "reflow_4step_pure_ode_speedup_gt_1p5": bool(
            float(step4["pure_ode_speedup_ratio"]) > 1.5
        ),
    }
    g5_pass = bool(all(g5_checks.values()))

    gates = {
        "U3B-G1": "PASS" if g1_pass else "FAIL",
        "U3B-G2": "PASS" if g2_pass else "FAIL",
        "U3B-G3": "PASS" if g3_pass else "FAIL",
        "U3B-G4": "PASS" if g4_pass else "FAIL",
        "U3B-G5": "PASS" if g5_pass else "FAIL",
    }
    n_passed = sum(1 for v in gates.values() if v == "PASS")
    overall = "PASS" if n_passed == 5 else ("PARTIAL" if n_passed > 0 else "FAIL")
    return {
        "gates": gates,
        "details": {
            "U3B-G1": g1_checks,
            "U3B-G2": g2_checks,
            "U3B-G3": g3_checks,
            "U3B-G4": g4_checks,
            "U3B-G5": g5_checks,
        },
        "n_passed": int(n_passed),
        "n_total": 5,
        "overall_status": overall,
    }


# ---------------------------------------------------------------------------
# 8. Main Experiment Orchestration & CLI
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    output_dir: str | Path,
    quick: bool = False,
    device: str = "auto",
    bf16: bool = False,
    resume: bool = False,
    allow_artifacts_output: bool = False,
    stop_after_corpus_trunks: int | None = None,
    modular_hold_steps: int | None = None,
    modular_cool_steps: int | None = None,
    modular_wd: float | None = None,
) -> dict[str, Any]:
    """Execute the Phase U-3B 5-universe Fixed-Basis LoRA Weight Diffusion pipeline."""
    out_dir = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    models_dir = out_dir / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    if stop_after_corpus_trunks is not None and int(stop_after_corpus_trunks) <= 0:
        raise ValueError(
            f"--stop-after-corpus-trunks must be > 0 (got {stop_after_corpus_trunks})."
        )

    t_total = time.perf_counter()
    runtime_cfg = RuntimePrecisionConfig(device=device, use_bf16=bool(bf16))
    runtime = resolve_runtime(runtime_cfg)

    lora_cfg = make_canonical_lora_config()
    ref_trunk = FixedBasisLoRATrunk(lora_cfg)
    canonical_fp = ref_trunk.backbone_fingerprint_sha256()
    trainable_params = int(ref_trunk.build_manifest().total_params)
    layer_groups = ref_trunk.layer_group_slices()
    if trainable_params != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Unexpected trainable param count: {trainable_params} != {EXPECTED_TRAINABLE_PARAMS}."
        )

    corpus_seeds = CORPUS_SEEDS_QUICK if quick else CORPUS_SEEDS_FULL
    test_seeds = TEST_SEEDS_QUICK if quick else TEST_SEEDS_FULL
    n_eval_samples = 2 if quick else 4

    recipes = {
        u: build_training_recipe(
            u,
            quick=quick,
            modular_hold_steps=modular_hold_steps,
            modular_cool_steps=modular_cool_steps,
            modular_wd=modular_wd,
        )
        for u in UNIVERSE_ORDER
    }

    mode_signature = {
        "mode": "quick" if quick else "full",
        "backbone_fingerprint_sha256": canonical_fp,
        "modular_hold_steps": recipes["modular"]["hold_steps"],
        "modular_cool_steps": recipes["modular"]["cool_steps"],
        "modular_wd": recipes["modular"]["weight_decay"],
    }

    print(
        f"[exp12_u3_5world_wd] mode={'quick' if quick else 'full'} "
        f"device={runtime.device} amp={runtime.amp_enabled} resume={resume} "
        f"corpus={len(UNIVERSE_ORDER) * len(corpus_seeds)} trunks "
        f"test={len(UNIVERSE_ORDER) * len(test_seeds)} targets "
        f"params={trainable_params} groups={len(layer_groups)}",
        flush=True,
    )

    ast_check = _run_ast_self_check()

    # ------------------------------------------------------------------
    # [1/5] Corpus Trunks (60 full / 10 quick) with Atomic Checkpoint & Resume
    # ------------------------------------------------------------------
    corpus_items: list[dict[str, Any]] = []
    corpus_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in UNIVERSE_ORDER}
    resumed_corpus_stems: list[str] = []
    trained_corpus_stems: list[str] = []

    corpus_plan = [(u, s) for s in corpus_seeds for u in UNIVERSE_ORDER]
    for idx, (u, seed) in enumerate(corpus_plan, start=1):
        stem = f"corpus_{u}_seed{seed:03d}"
        splits = build_splits_for_universe(u, seed)
        corpus_ghost_anchors_by_u[u].append(splits.ghost_anchors)

        loaded = (
            _try_load_trunk_checkpoint(
                ckpt_dir,
                stem,
                universe=u,
                seed=seed,
                splits=splits,
                lora_cfg=lora_cfg,
                canonical_fp=canonical_fp,
                runtime=runtime,
                expected_mode_signature=mode_signature,
            )
            if resume
            else None
        )
        if loaded is not None:
            model, ghost_graph, rec = loaded
            resumed_corpus_stems.append(stem)
            status_tag = "RESUMED"
        else:
            model, ghost_graph, rec = _train_single_trunk(
                u,
                splits,
                lora_cfg,
                seed=seed,
                role="corpus",
                recipe=recipes[u],
                runtime=runtime,
            )
            _save_trunk_checkpoint(ckpt_dir, stem, model, ghost_graph, rec, mode_signature)
            trained_corpus_stems.append(stem)
            status_tag = "TRAINED"

        corpus_items.append(
            {
                "stem": stem,
                "universe": u,
                "seed": int(seed),
                "model": model,
                "splits": splits,
                "ghost_graph": ghost_graph,
                "record": rec,
            }
        )
        print(
            f"  [Corpus {idx:2d}/{len(corpus_plan)} {status_tag:7s}] {u:8s} seed={seed:3d} "
            f"{rec['primary_metric_name']}={rec['primary_metric']:.4f} "
            f"{rec['probe_metric_name']}={rec['probe_metric']:.4f} "
            f"l2={rec['final_lora_l2']:.2f} rank={rec['effective_rank']:.1f} "
            f"({rec['train_seconds']:.1f}s)",
            flush=True,
        )

        if stop_after_corpus_trunks is not None and len(corpus_items) >= int(
            stop_after_corpus_trunks
        ):
            partial_info = {
                "schema_version": SCHEMA_VERSION,
                "status": "stopped_early",
                "stop_after_corpus_trunks": int(stop_after_corpus_trunks),
                "completed_corpus_trunks": len(corpus_items),
                "total_corpus_trunks": len(corpus_plan),
                "resumed_corpus_stems": resumed_corpus_stems,
                "trained_corpus_stems": trained_corpus_stems,
                "elapsed_seconds": float(time.perf_counter() - t_total),
            }
            _atomic_write_json(ckpt_dir / "partial_progress.json", partial_info)
            print(
                f"[exp12_u3_5world_wd] Stopped early after {len(corpus_items)}/{len(corpus_plan)} "
                f"corpus trunks as requested (--stop-after-corpus-trunks).",
                flush=True,
            )
            return partial_info

    # ------------------------------------------------------------------
    # [2/5] Held-Out Test Targets (15 full / 5 quick) — ZERO LEAK into WD
    # ------------------------------------------------------------------
    test_items: list[dict[str, Any]] = []
    test_items_by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in UNIVERSE_ORDER}
    test_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in UNIVERSE_ORDER}
    resumed_test_stems: list[str] = []
    trained_test_stems: list[str] = []

    test_plan = [(u, s) for s in test_seeds for u in UNIVERSE_ORDER]
    for idx, (u, seed) in enumerate(test_plan, start=1):
        stem = f"test_{u}_seed{seed:03d}"
        splits = build_splits_for_universe(u, seed)
        test_ghost_anchors_by_u[u].append(splits.ghost_anchors)

        loaded = (
            _try_load_trunk_checkpoint(
                ckpt_dir,
                stem,
                universe=u,
                seed=seed,
                splits=splits,
                lora_cfg=lora_cfg,
                canonical_fp=canonical_fp,
                runtime=runtime,
                expected_mode_signature=mode_signature,
            )
            if resume
            else None
        )
        if loaded is not None:
            model, ghost_graph, rec = loaded
            resumed_test_stems.append(stem)
            status_tag = "RESUMED"
        else:
            model, ghost_graph, rec = _train_single_trunk(
                u,
                splits,
                lora_cfg,
                seed=seed,
                role="test_target",
                recipe=recipes[u],
                runtime=runtime,
            )
            _save_trunk_checkpoint(ckpt_dir, stem, model, ghost_graph, rec, mode_signature)
            trained_test_stems.append(stem)
            status_tag = "TRAINED"

        item = {
            "stem": stem,
            "universe": u,
            "seed": int(seed),
            "model": model,
            "splits": splits,
            "ghost_graph": ghost_graph,
            "record": rec,
        }
        test_items.append(item)
        test_items_by_u[u].append(item)
        print(
            f"  [Test   {idx:2d}/{len(test_plan)} {status_tag:7s}] {u:8s} seed={seed:3d} "
            f"{rec['primary_metric_name']}={rec['primary_metric']:.4f} "
            f"{rec['probe_metric_name']}={rec['probe_metric']:.4f} "
            f"l2={rec['final_lora_l2']:.2f} ({rec['train_seconds']:.1f}s)",
            flush=True,
        )

    anchor_overlap = compute_anchor_overlap_audit(
        test_ghost_anchors_by_u, corpus_ghost_anchors_by_u
    )
    corpus_summary = _aggregate_trunk_records(
        [item["record"] for item in corpus_items], canonical_fp
    )
    test_summary = _aggregate_trunk_records(
        [item["record"] for item in test_items], canonical_fp
    )
    adapter_configs = {
        u: next(item["record"]["adapter_config"] for item in corpus_items if item["universe"] == u)
        for u in UNIVERSE_ORDER
    }

    # ------------------------------------------------------------------
    # [3/5] Fit Main 5-Universe Weight Diffusion (norm_decoupled_group)
    # ------------------------------------------------------------------
    w_corpus = np.stack(
        [item["model"].pack_trunk_weights() for item in corpus_items], axis=0
    ).astype(np.float32)
    corpus_graphs = [item["ghost_graph"] for item in corpus_items]

    main_wd_cfg = WeightDiffusionConfig.u3_preset(
        normalization_mode="norm_decoupled_group",
        svd_variance_threshold=0.95,
        max_latent_dim=64,
        hidden_dim=64 if quick else 128,
        n_blocks=2 if quick else 3,
        diffusion_steps=16 if quick else 40,
        epochs=25 if quick else 300,
        guidance_scale=1.2,
        cfg_delta_norm_clip=3.0,
        cond_ood_decay_scale=1.5,
        cond_ood_decay_threshold=2.5,
        cond_norm_mode="block",
        seed=42,
    )
    print(
        f"[exp12_u3_5world_wd] Fitting main 5-universe WeightDiffusion "
        f"(corpus={w_corpus.shape}, steps={main_wd_cfg.diffusion_steps}, "
        f"epochs={main_wd_cfg.epochs})...",
        flush=True,
    )
    t_wd = time.perf_counter()
    wd_teacher = ConditionalWeightDiffusion(main_wd_cfg)
    wd_train_res = wd_teacher.fit(
        w_corpus,
        corpus_graphs,
        layer_groups=layer_groups,
        runtime_config=runtime_cfg,
    )
    wd_train_seconds = float(time.perf_counter() - t_wd)

    probe_graphs = {u: test_items_by_u[u][0]["ghost_graph"] for u in UNIVERSE_ORDER}
    teacher_ckpt_path = models_dir / "wd_teacher.safetensors"
    teacher_roundtrip = _verify_wd_safetensors_v3_roundtrip(
        wd_teacher, teacher_ckpt_path, probe_graphs, seed=95_000
    )
    print(
        f"  Main WD fitted ({wd_train_seconds:.1f}s): dir_d={wd_teacher.dir_latent_dim}, "
        f"total_d={wd_teacher.latent_dim}, exp_var={wd_train_res.explained_variance_ratio:.4f}, "
        f"loss={wd_train_res.initial_loss:.4f}->{wd_train_res.final_loss:.4f}, "
        f"v3_roundtrip_diff={teacher_roundtrip['max_abs_diff']:.1e}",
        flush=True,
    )

    # Build Rewired Null GhostGraphs for held-out test targets (degree-preserving & ER)
    rewired_deg_by_u: dict[str, list[GhostGraph]] = {}
    rewired_er_by_u: dict[str, list[GhostGraph]] = {}
    for u_idx, u in enumerate(UNIVERSE_ORDER):
        rewired_deg_by_u[u] = [
            make_rewired_null_ghost(
                item["ghost_graph"],
                seed=610_000 + u_idx * 100 + t_idx,
                mode="degree_preserving",
            )
            for t_idx, item in enumerate(test_items_by_u[u])
        ]
        rewired_er_by_u[u] = [
            make_rewired_null_ghost(
                item["ghost_graph"],
                seed=620_000 + u_idx * 100 + t_idx,
                mode="erdos_renyi",
            )
            for t_idx, item in enumerate(test_items_by_u[u])
        ]

    # ------------------------------------------------------------------
    # [4/5] 6-Condition 0-Grad Causal Evaluation + Mandatory OFAT Ablations
    # ------------------------------------------------------------------
    print("[exp12_u3_5world_wd] Running 6-condition 0-grad causal evaluation...", flush=True)
    causal_eval = _evaluate_6_conditions(
        wd_teacher,
        test_items_by_u,
        rewired_deg_by_u,
        rewired_er_by_u,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
    )
    for u in UNIVERSE_ORDER:
        uc = causal_eval["per_universe"][u]["conditions"]
        print(
            f"  [Causal {u:8s}] rand={uc['random_init']['probe_metric']['mean']:.4f} | "
            f"match={uc['matched']['probe_metric']['mean']:.4f} "
            f"(direct={uc['matched']['direct_metric']['mean']:.4f}) | "
            f"swap={uc['swapped']['probe_metric']['mean']:.4f} | "
            f"rew_deg={uc['rewired_deg']['probe_metric']['mean']:.4f} | "
            f"rew_er={uc['rewired_er']['probe_metric']['mean']:.4f} | "
            f"oracle={uc['supervised_oracle']['probe_metric']['mean']:.4f}",
            flush=True,
        )

    print("[exp12_u3_5world_wd] Running OFAT ablations (norm / ood_decay / cfg)...", flush=True)
    ofat_norm = _run_ofat_normalization(
        wd_teacher,
        wd_train_res,
        causal_eval,
        w_corpus,
        corpus_graphs,
        corpus_items,
        test_items_by_u,
        layer_groups,
        main_wd_cfg=main_wd_cfg,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
        runtime_cfg=runtime_cfg,
    )
    ofat_ood_decay = _run_ofat_cond_ood_decay(
        wd_teacher,
        corpus_items,
        test_items_by_u,
        rewired_deg_by_u,
        rewired_er_by_u,
        causal_eval,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
    )
    ofat_cfg = _run_ofat_clamped_cfg(
        wd_teacher,
        test_items_by_u,
        causal_eval,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
    )

    # ------------------------------------------------------------------
    # [5/5] Reflow Distillation (Teacher -> 4/2/1-step Student) & Gates
    # ------------------------------------------------------------------
    print("[exp12_u3_5world_wd] Running 1/2/4-step Reflow distillation...", flush=True)
    reflow = _run_reflow_distillation(
        wd_teacher,
        causal_eval,
        corpus_graphs,
        test_items_by_u,
        models_dir,
        quick=quick,
        n_eval_samples=n_eval_samples,
        runtime=runtime,
        runtime_cfg=runtime_cfg,
    )
    s4 = reflow["student_steps_eval"]["step_4"]
    print(
        f"  [Reflow 4-step] retention={s4['retention_vs_teacher_mean']:.4f} "
        f"pure_ode_speedup={s4['pure_ode_speedup_ratio']:.2f}x "
        f"e2e_speedup={s4['e2e_speedup_ratio']:.2f}x "
        f"nfe_speedup={s4['net_forward_nfe_speedup_ratio']:.2f}x "
        f"v3_rt={reflow['student_checkpoint_roundtrip']['max_abs_diff']:.1e}",
        flush=True,
    )

    gate_eval = _evaluate_preregistered_gates(
        ast_check=ast_check,
        trainable_param_count=trainable_params,
        corpus_summary=corpus_summary,
        test_summary=test_summary,
        teacher_roundtrip=teacher_roundtrip,
        causal_eval=causal_eval,
        ofat_norm=ofat_norm,
        ofat_ood_decay=ofat_ood_decay,
        ofat_cfg=ofat_cfg,
        reflow=reflow,
    )

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp12_u3_5world_wd",
        "mode": "quick" if quick else "full",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": float(time.perf_counter() - t_total),
        "runtime": runtime.to_dict(),
        "lora_config": lora_cfg.to_dict(),
        "canonical_backbone_fingerprint_sha256": canonical_fp,
        "trainable_param_count": trainable_params,
        "n_layer_groups": len(layer_groups),
        "seeds": {
            "corpus_seeds": list(corpus_seeds),
            "test_seeds": list(test_seeds),
        },
        "training_recipes": recipes,
        "adapter_configs": adapter_configs,
        "resume_telemetry": {
            "resume_enabled": bool(resume),
            "resumed_corpus_count": len(resumed_corpus_stems),
            "trained_corpus_count": len(trained_corpus_stems),
            "resumed_test_count": len(resumed_test_stems),
            "trained_test_count": len(trained_test_stems),
            "resumed_corpus_stems": resumed_corpus_stems,
            "trained_corpus_stems": trained_corpus_stems,
            "resumed_test_stems": resumed_test_stems,
            "trained_test_stems": trained_test_stems,
        },
        "ast_self_check": ast_check,
        "test_vs_corpus_anchor_overlap": anchor_overlap,
        "corpus_summary": corpus_summary,
        "test_targets_summary": test_summary,
        "weight_diffusion": {
            "config": main_wd_cfg.to_dict(),
            "train_seconds": wd_train_seconds,
            "train_result": wd_train_res.to_dict(),
            "teacher_checkpoint_roundtrip": teacher_roundtrip,
            "conditioner_feature_dim": int(wd_teacher._conditioner.feature_dim),
        },
        "causal_evaluation": causal_eval,
        "ofat_normalization": ofat_norm,
        "ofat_cond_ood_decay": ofat_ood_decay,
        "ofat_clamped_cfg": ofat_cfg,
        "reflow_distillation": reflow,
        "gate_evaluation": gate_eval,
    }

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary)
    print(
        f"[exp12_u3_5world_wd] Done in {summary['elapsed_seconds']:.1f}s -> {summary_path}",
        flush=True,
    )
    print(
        f"[exp12_u3_5world_wd] Gates: {gate_eval['gates']} -> {gate_eval['overall_status']}",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Ghost Phase U-3B: 5-Universe Unified Fixed-Basis LoRA Weight Diffusion"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp12_u3_5world_wd",
        help="Output directory for checkpoints/, models/, and summary.json.",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing under an 'artifacts' path segment (blocked by default).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast <60s smoke mode (2 corpus seeds + 1 test seed per universe).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device spec (auto/cpu/cuda/cuda:<idx>/mps).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 autocast for training forward where supported.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed atomic trunk checkpoints in <output-dir>/checkpoints/.",
    )
    parser.add_argument(
        "--stop-after-corpus-trunks",
        type=int,
        default=None,
        help="Stop cleanly after completing N corpus trunks (for atomic --resume testing).",
    )
    parser.add_argument(
        "--modular-hold-steps",
        type=int,
        default=None,
        help="Override Modular HoldThenCosineCooldown hold_steps (default: 6500 full / 30 quick).",
    )
    parser.add_argument(
        "--modular-cool-steps",
        type=int,
        default=None,
        help="Override Modular HoldThenCosineCooldown cool_steps (default: 2500 full / 15 quick).",
    )
    parser.add_argument(
        "--modular-wd",
        type=float,
        default=None,
        help="Override Modular AdamW weight_decay (default: 2.0).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_experiment(
        output_dir=args.output_dir,
        quick=bool(args.quick),
        device=str(args.device),
        bf16=bool(args.bf16),
        resume=bool(args.resume),
        allow_artifacts_output=bool(args.allow_artifacts_output),
        stop_after_corpus_trunks=args.stop_after_corpus_trunks,
        modular_hold_steps=args.modular_hold_steps,
        modular_cool_steps=args.modular_cool_steps,
        modular_wd=args.modular_wd,
    )


if __name__ == "__main__":
    main()

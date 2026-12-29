"""Batch 3B-B: 6-World Harmonic Anchored LoRA-WD, 1-4 Step Reflow, OOD Gate & 2-Stage Rocket.

Extends Phase U-3.5 (``exp13_u35_anchored_rocket.py``) to all 6 knowledge universes:
``("pendulum", "lorenz", "maze", "modular", "dyck", "group")``, incorporating the
Batch 3B-A pilot-calibrated World #6 (``FiniteGroupWorld``, ``d80_j3_scaled``:
``D_80``, ``extra_rot_step=3``, ``seq_len=16``, ``160`` classes, ``alpha=64.0``,
``epochs=120``, ``pool_size=9000``, ``train=6400``, ``probe_train=1600``,
``eval=400``, ``ghost_pool=160``):

- Stage 1: 72-trunk corpus (12 seeds x 6 worlds) + 18 held-out targets (3 seeds x 6
  worlds) on the frozen canonical U3-A.2 Fixed-Basis LoRA trunk (``50,176`` trainable
  params, ``13`` layer groups) with domain-agnostic shape-ratio ``anchored_harmonic``
  OutputHeads (``scale = 2.0 if output_dim > latent_dim else 1.0``), per-trunk atomic
  ``.safetensors`` + ``allow_nan=False`` JSON checkpoints with ``config_signature``
  validation & ``--resume``, DP word capacity + 0.0% string overlap + 4-way disjoint
  audits, and seed-pair linear interpolation.
- Stage 2: Joint 6-world SVD & direction L2 balance audit (``norm_decoupled_group`` vs
  ``coord_zscore``), unified 6-world ``norm_decoupled_group`` Weight Diffusion teacher
  (``v3 safetensors`` checkpoint + exact roundtrip check), 6-condition 0-grad causal
  evaluation across all 6 worlds (24 causal controls), ``cond_ood_decay_scale`` OFAT
  (``1.5`` vs ``None`` verifying bit-exact in-domain invariance across all 6 worlds
  and Rewired-Null OOD attenuation), and 1/2/4-step Reflow distillation.
- Stage 3: Full 6-world 2-Stage Rocket (Track 2A labelless Ghost sculpting at
  ``latent_anchor_weight=2.0`` + ``0.0 vs 2.0`` OFAT; Track 2B few-step supervised
  LoRA-B-only TTT across 5 shared initializations).
- Stage 4: Honest pre-registered gate evaluator ``evaluate_s3b_gates`` for
  ``S3B-G1..G5`` without threshold relaxation.

Zero bare ``assert`` statements, zero ``pickle`` imports, zero ``torch.save``/``torch.load``.

Usage:
    python experiments/exp16_6world_lora_wd.py --quick --device auto --bf16 --output-dir /tmp/exp16_quick
    python experiments/exp16_6world_lora_wd.py --device auto --bf16 --resume --output-dir /tmp/exp16_6world_lora_wd
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    load_lora_trunk_safetensors,
    save_lora_trunk_safetensors,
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
    FiniteGroupParams,
    FiniteGroupWorld,
    LorenzWorld,
    MazeWorld,
    ModularArithWorld,
    PendulumWorld,
)
from ghost.worlds.group.algebra import GHOST_STATE_SAMPLING_VERSION, _build_group_structure

EXP16_SCHEMA_VERSION: str = "exp16_6world_lora_wd.v1"
WORLD_CKPT_SCHEMA_VERSION: str = "exp16_w6_trunk_ckpt_v1"
WD_CKPT_SCHEMA_VERSION: str = "exp16_w6_wd_ckpt_v1"

UNIVERSE_ORDER: tuple[str, ...] = (
    "pendulum",
    "lorenz",
    "maze",
    "modular",
    "dyck",
    "group",
)
REGRESSION_UNIVERSES: tuple[str, ...] = ("pendulum", "lorenz", "maze")
SWAPPED_SOURCE_MAP: dict[str, str] = {
    "pendulum": "lorenz",
    "lorenz": "maze",
    "maze": "modular",
    "modular": "dyck",
    "dyck": "group",
    "group": "pendulum",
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

CORPUS_SEEDS_FULL: tuple[int, ...] = tuple(range(12))
CORPUS_SEEDS_QUICK: tuple[int, ...] = (0, 1)
TEST_SEEDS_FULL: tuple[int, ...] = (100, 101, 102)
TEST_SEEDS_QUICK: tuple[int, ...] = (100,)

ANCHORED_HEAD_SEED_BASE: int = 500
_EPS: float = 1e-12
_HEAD_CKPT_FORMAT: str = "exp16_w6_output_head_safetensors_v1"

W6_LOCKED_REGIME: dict[str, Any] = {
    "regime_name": "d80_j3_scaled",
    "group_family": "dihedral",
    "order_n": 80,
    "extra_rot_step": 3,
    "seq_len": 16,
    "n_classes": 160,
    "base_world_seed": 42,
    "full_pool_size": 9000,
    "full_train": 6400,
    "full_probe_train": 1600,
    "full_eval": 400,
    "full_ghost_pool": 160,
    "full_epochs": 120,
    "quick_pool_size": 1600,
    "quick_train": 640,
    "quick_probe_train": 160,
    "quick_eval": 160,
    "quick_ghost_pool": 80,
    "quick_epochs": 6,
    "alpha": 64.0,
    "rank": 32,
    "base_init_scale": 0.1,
    "lr": 0.004,
    "batch_size": 128,
    "weight_decay": 1e-4,
    "adapter_seed": 42,
    "pos_scale": 0.25,
    "head_seed": 505,
}

DEFAULT_S3B_GATE_THRESHOLDS: dict[str, dict[str, Any]] = {
    "S3B-G1": {
        "frozen_non_lora_max_abs_diff_eq": 0.0,
        "v3_safetensors_roundtrip_max_abs_diff_eq": 0.0,
        "min_w6_corpus_direct_acc": 0.60,
        "min_w6_corpus_probe_acc": 0.20,
        "min_w6_probe_vs_random_ratio": 5.0,
        "min_direct_wins_of_24": 18,
        "min_probe_wins_of_24": 20,
        "min_6w_matched_direct": 0.45,
        "min_6w_matched_probe": 0.50,
    },
    "S3B-G2": {
        "min_norm_decoupled_domain_retention": 0.85,
        "require_outperforms_coord_zscore": True,
        "max_dir_l2_ratio": 1.05,
    },
    "S3B-G3": {
        "min_1step_direct_retention": 0.85,
        "min_4step_direct_retention": 0.90,
        "min_1step_pure_ode_speedup": 25.0,
        "min_4step_pure_ode_speedup": 8.0,
        "v3_safetensors_roundtrip_max_abs_diff_eq": 0.0,
    },
    "S3B-G4": {
        "in_domain_max_abs_diff_eq": 0.0,
        "min_in_domain_worlds_checked": 6,
        "max_rewired_ood_gate": 0.05,
    },
    "S3B-G5": {
        "min_track2b_worlds_beating_both_controls_of_6": 5,
        "track2a_frozen_max_abs_diff_eq": 0.0,
        "track2b_frozen_max_abs_diff_eq": 0.0,
    },
}


# ---------------------------------------------------------------------------
# 1. Domain-Agnostic Shape-Ratio Scale, Config, Path Guards & Atomic IO
# ---------------------------------------------------------------------------


def anchored_scale(output_dim: int, latent_dim: int) -> float:
    """Domain-agnostic anchored OutputHead scale derived strictly from head shape."""
    if isinstance(output_dim, bool) or not isinstance(output_dim, (int, np.integer)):
        raise ValueError(f"output_dim must be a positive integer (got {output_dim!r}).")
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, (int, np.integer)):
        raise ValueError(f"latent_dim must be a positive integer (got {latent_dim!r}).")
    out_i = int(output_dim)
    lat_i = int(latent_dim)
    if out_i < 1:
        raise ValueError(f"output_dim must be >= 1 (got {out_i}).")
    if lat_i < 1:
        raise ValueError(f"latent_dim must be >= 1 (got {lat_i}).")
    return 2.0 if out_i > lat_i else 1.0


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
            "--allow-artifacts-output. Use /tmp/exp16_6world_lora_wd or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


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
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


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
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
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
    head_mode: str,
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
        "head_mode": str(head_mode),
        "universe": str(universe),
        "seed": str(int(seed)),
    }
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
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
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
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
        "adjacency_indices": [[int(u), int(v)] for u, v in graph.adjacency_indices.tolist()],
        "edge_weights": [float(w) for w in graph.edge_weights.tolist()],
        "null_baseline_mean": float(graph.null_baseline_mean),
        "null_baseline_std": float(graph.null_baseline_std),
        "calibrated_alignment_score": float(graph.calibrated_alignment_score),
    }


def deserialize_ghost_graph(payload: Mapping[str, Any]) -> GhostGraph:
    """Reconstruct a ``GhostGraph`` from ``serialize_ghost_graph`` output."""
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
# 2. World #6 Locked Spec, DP Capacity & 6-Universe Strictly Disjoint Splits
# ---------------------------------------------------------------------------


def build_w6_params(*, seed: int, quick: bool) -> FiniteGroupParams:
    """Build locked World #6 (``d80_j3_scaled``) ``FiniteGroupParams`` for ``seed``."""
    pool_size = (
        int(W6_LOCKED_REGIME["quick_pool_size"])
        if quick
        else int(W6_LOCKED_REGIME["full_pool_size"])
    )
    return FiniteGroupParams(
        group_family=str(W6_LOCKED_REGIME["group_family"]),
        order_n=int(W6_LOCKED_REGIME["order_n"]),
        extra_rot_step=int(W6_LOCKED_REGIME["extra_rot_step"]),
        seq_len=int(W6_LOCKED_REGIME["seq_len"]),
        world_seed=int(W6_LOCKED_REGIME["base_world_seed"]) + int(seed),
        pool_size=pool_size,
    )


def check_dp_word_capacity(params: FiniteGroupParams, label: str = "group") -> dict[str, int]:
    """Verify exact DP word count >= ceil(pool_size / |G|) for every group state."""
    _, _, mul, _, _, _ = _build_group_structure(params)
    n_states, n_gens = mul.shape
    dp = [0] * n_states
    dp[0] = 1
    totals = list(dp)
    for _ in range(params.seq_len):
        ndp = [0] * n_states
        for u in range(n_states):
            c = dp[u]
            if c:
                for a in range(n_gens):
                    ndp[int(mul[u, a])] += c
        dp = ndp
        for u in range(n_states):
            totals[u] += dp[u]
    min_words = min(totals)
    need_per_state = (params.pool_size + n_states - 1) // n_states
    if min_words < need_per_state:
        raise ValueError(
            f"{label}: rarest state has only {min_words} distinct words at "
            f"seq_len={params.seq_len}, below required {need_per_state} for "
            f"pool_size={params.pool_size}."
        )
    return {"min_words_per_state": int(min_words), "required_per_state": int(need_per_state)}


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


_WORLD_CACHE: dict[tuple[Any, ...], Any] = {}
_SPLITS_CACHE: dict[tuple[str, int, bool], UniverseSplits] = {}


def _get_cached_world(universe: str, *, seed: int = 0, quick: bool = False) -> Any:
    if universe == "group":
        key: tuple[Any, ...] = ("group", int(seed), bool(quick))
        if key in _WORLD_CACHE:
            return _WORLD_CACHE[key]
        params = build_w6_params(seed=seed, quick=quick)
        check_dp_word_capacity(params, f"group_seed{seed}")
        world: Any = FiniteGroupWorld(params)
        _WORLD_CACHE[key] = world
        return world

    key = (universe,)
    if key in _WORLD_CACHE:
        return _WORLD_CACHE[key]
    if universe == "pendulum":
        world = PendulumWorld()
    elif universe == "lorenz":
        world = LorenzWorld()
    elif universe == "maze":
        world = MazeWorld()
    elif universe == "modular":
        world = ModularArithWorld(p=59, operation="add")
    elif universe == "dyck":
        params_d = DyckParams(
            mode="dyck_stack",
            n_types=2,
            max_depth=7,
            seq_len=20,
            world_seed=42,
            pool_size=3280,
            max_k=4,
            max_depth_slots=8,
        )
        world = DyckWorld(params_d)
    else:
        raise ValueError(f"Unknown universe: {universe!r}")
    _WORLD_CACHE[key] = world
    return world


def build_splits_for_universe(
    universe: str,
    seed: int,
    *,
    quick: bool = False,
) -> UniverseSplits:
    """Build strictly 4-way disjoint splits for one universe and seed."""
    cache_key = (str(universe), int(seed), bool(quick) if universe == "group" else False)
    if cache_key in _SPLITS_CACHE:
        return _SPLITS_CACHE[cache_key]
    res = _build_splits_for_universe_uncached(universe, seed, quick=quick)
    _SPLITS_CACHE[cache_key] = res
    return res


def _build_splits_for_universe_uncached(
    universe: str,
    seed: int,
    *,
    quick: bool = False,
) -> UniverseSplits:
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

    if universe == "lorenz":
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

    if universe == "group":
        world = _get_cached_world("group", seed=seed, quick=quick)
        n_train = (
            int(W6_LOCKED_REGIME["quick_train"]) if quick else int(W6_LOCKED_REGIME["full_train"])
        )
        n_probe = (
            int(W6_LOCKED_REGIME["quick_probe_train"])
            if quick
            else int(W6_LOCKED_REGIME["full_probe_train"])
        )
        n_eval = (
            int(W6_LOCKED_REGIME["quick_eval"]) if quick else int(W6_LOCKED_REGIME["full_eval"])
        )
        n_ghost = (
            int(W6_LOCKED_REGIME["quick_ghost_pool"])
            if quick
            else int(W6_LOCKED_REGIME["full_ghost_pool"])
        )
        if n_ghost <= 10 or n_ghost > world.n_ghost_reserve:
            raise ValueError(
                f"group seed={seed}: ghost_pool={n_ghost} violates "
                f"10 < ghost_pool <= n_ghost_reserve ({world.n_ghost_reserve})."
            )
        split_cfg = {
            "ghost_pool": n_ghost,
            "train": n_train,
            "probe_train": n_probe,
            "eval": n_eval,
        }
        splits = world.sample_disjoint_splits(
            split_cfg, seed=int(W6_LOCKED_REGIME["base_world_seed"]) + int(seed) + 900
        )
        assert_disjoint_anchor_sets(splits)
        overlap = float(world.compute_string_overlap_rate(splits))
        if overlap != 0.0:
            raise RuntimeError(f"group seed={seed}: non-zero string_overlap_rate={overlap:.6f}.")
        y_tr = world.render_targets(splits["train"])["group_element"].astype(np.int64)
        y_pr = world.render_targets(splits["probe_train"])["group_element"].astype(np.int64)
        y_ev = world.render_targets(splits["eval"])["group_element"].astype(np.int64)
        n_classes = int(world.n_total_states)
        return UniverseSplits(
            world_id=world.world_id,
            train_anchors=splits["train"],
            probe_anchors=splits["probe_train"],
            eval_anchors=splits["eval"],
            ghost_anchors=splits["ghost_pool"],
            x_train=world.get_tokens(splits["train"]).astype(np.int64),
            y_train=y_tr,
            x_probe=world.get_tokens(splits["probe_train"]).astype(np.int64),
            y_probe=y_pr,
            x_eval=world.get_tokens(splits["eval"]).astype(np.int64),
            y_eval=y_ev,
            x_ghost=world.get_tokens(splits["ghost_pool"]).astype(np.int64),
            gt_ghost_chart=world.ground_truth_chart(splits["ghost_pool"], k=10),
            extra={
                "group_family": world.params.group_family,
                "order_n": int(world.params.order_n),
                "extra_rot_step": int(world.params.extra_rot_step or 0),
                "vocab_size": int(world.params.vocab_size),
                "seq_len": int(world.params.seq_len),
                "n_classes": n_classes,
                "output_dim": n_classes,
                "diameter": int(world.diameter),
                "n_ghost_reserve": int(world.n_ghost_reserve),
                "ghost_state_sampling_version": GHOST_STATE_SAMPLING_VERSION,
                "string_overlap_rate": overlap,
                "ghost_unique_states": int(np.unique(world.get_state_indices(splits["ghost_pool"])).shape[0]),
                "probe_unique_classes": int(np.unique(y_pr).shape[0]),
                "train_unique_classes": int(np.unique(y_tr).shape[0]),
                "task_type": "classification",
            },
        )

    raise ValueError(f"Unknown universe: {universe!r}")


def compute_canonical_train_stats(
    universes: Sequence[str] = UNIVERSE_ORDER,
    ref_seed: int = 0,
    *,
    quick: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute canonical train-only normalization stats from ``ref_seed`` (zero eval/probe leak)."""
    stats: dict[str, dict[str, Any]] = {}
    for u in universes:
        sp = build_splits_for_universe(u, ref_seed, quick=quick)
        if u in REGRESSION_UNIVERSES:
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
    for u in UNIVERSE_ORDER:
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
    eff_k = min(10, max(1, int(ghost_anchors.n_anchors) - 1))
    chart = build_local_chart(bundle, k=eff_k, metric="cosine")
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
    if universe in REGRESSION_UNIVERSES:
        return "probe_r2"
    if universe in ("modular", "group"):
        return "probe_acc"
    if universe == "dyck":
        return "probe_exact_match"
    raise ValueError(f"Unknown universe: {universe!r}")


def _primary_direct_metric_name(universe: str) -> str:
    if universe in REGRESSION_UNIVERSES:
        return "val_r2"
    if universe in ("modular", "group"):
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
    with torch.no_grad(), autocast_context(runtime, phase="eval"):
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
    if universe in REGRESSION_UNIVERSES:
        return {"val_r2": _compute_r2(splits.y_eval, preds)}
    if universe in ("modular", "group"):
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
    return_z_eval: bool = False,
) -> dict[str, Any]:
    """Evaluate a frozen trunk under strict 0-grad (direct_metric + probe_metric + health)."""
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

    if universe in REGRESSION_UNIVERSES:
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
    elif universe == "group":
        probe_res = evaluate_frozen_classification_probe(
            z_probe,
            splits.y_probe,
            z_eval,
            splits.y_eval,
            num_classes=int(splits.extra["n_classes"]),
            ridge_alpha=1e-2,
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
    if return_z_eval:
        out["z_eval"] = z_eval
    return out


# ---------------------------------------------------------------------------
# 4. Recipes, Model Construction, Training & Atomic Config-Signature Checkpoints
# ---------------------------------------------------------------------------


def build_training_recipe(universe: str, *, quick: bool) -> dict[str, Any]:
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
            "epochs": 12 if quick else 120,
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
            "epochs": 16 if quick else 260,
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": eta_min,
            "scheduler": "CosineAnnealingLR",
        }
    if universe == "modular":
        hold = 25 if quick else 3500
        cool = 10 if quick else 1000
        return {
            "optimizer": "AdamW",
            "lr": 4e-3,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": 3.0,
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
    if universe == "group":
        lr = float(W6_LOCKED_REGIME["lr"])
        return {
            "optimizer": "AdamW",
            "lr": lr,
            "betas": [0.9, 0.999],
            "eps": eps,
            "weight_decay": float(W6_LOCKED_REGIME["weight_decay"]),
            "grad_clip_norm": 5.0,
            "batch_size": int(W6_LOCKED_REGIME["batch_size"]),
            "epochs": (
                int(W6_LOCKED_REGIME["quick_epochs"])
                if quick
                else int(W6_LOCKED_REGIME["full_epochs"])
            ),
            "hold_steps": 0,
            "cool_steps": 0,
            "total_steps_target": None,
            "eta_min": lr * 0.05,
            "scheduler": "CosineAnnealingLR",
        }
    raise ValueError(f"Unknown universe: {universe!r}")


def build_model_for_universe(
    universe: str,
    splits: UniverseSplits,
    lora_cfg: FixedBasisLoRAConfig,
    *,
    seed: int,
    canonical_stats: Mapping[str, Any] | None = None,
) -> tuple[LoRATrunkModel, dict[str, Any]]:
    """Construct ``LoRATrunkModel`` in ``anchored_harmonic`` mode across all 6 universes."""
    d_model = lora_cfg.backbone_config.d_model
    latent_dim = lora_cfg.backbone_config.latent_dim
    out_dim = int(splits.extra["output_dim"])
    scale_val = anchored_scale(out_dim, latent_dim)
    trunk = FixedBasisLoRATrunk(lora_cfg)
    u_idx = UNIVERSE_ORDER.index(universe)
    head_seed = ANCHORED_HEAD_SEED_BASE + u_idx

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 97 + u_idx * 13 + 7)
        if universe in REGRESSION_UNIVERSES:
            in_dim = int(splits.extra["input_dim"])
            adapter_seed = 200 + u_idx
            adapter = build_frozen_orthogonal_input_adapter(
                in_dim,
                d_model,
                seed=adapter_seed,
                use_input_norm=True,
            )
            if canonical_stats is not None:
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

            head = build_frozen_anchored_output_head(
                latent_dim=latent_dim,
                output_dim=out_dim,
                seed=head_seed,
                task_type="regression",
                use_target_norm=True,
                scale=scale_val,
                basis="harmonic",
            )
            head.set_target_stats(y_mean, y_std)
            meta = {
                "adapter_type": "frozen_orthogonal_input_adapter",
                "input_dim": in_dim,
                "d_model": d_model,
                "adapter_seed": adapter_seed,
                "latent_dim": latent_dim,
                "output_dim": out_dim,
                "head_shape_ratio": float(out_dim / latent_dim),
                "task_type": "regression",
                "use_target_norm": True,
                "head_mode": "anchored_harmonic",
                "head_basis": "harmonic",
                "head_seed": head_seed,
                "anchored_scale": float(scale_val),
            }
            return LoRATrunkModel(adapter, trunk, head), meta

        if universe in ("modular", "dyck", "group"):
            if universe == "modular":
                adapter_seed = 203
                pos_scale = 0.0
            elif universe == "dyck":
                adapter_seed = 204
                pos_scale = 0.25
            else:
                adapter_seed = int(W6_LOCKED_REGIME["adapter_seed"])
                pos_scale = float(W6_LOCKED_REGIME["pos_scale"])

            adapter = SequenceInputAdapter(
                vocab_size=int(splits.extra["vocab_size"]),
                d_model=d_model,
                max_seq_len=int(splits.extra["seq_len"]),
                seed=adapter_seed,
                pos_scale=pos_scale,
            )
            head = build_frozen_anchored_output_head(
                latent_dim=latent_dim,
                output_dim=out_dim,
                seed=head_seed,
                task_type="classification",
                use_target_norm=False,
                scale=scale_val,
                basis="harmonic",
            )
            meta = {
                "adapter_type": "sequence_input_adapter",
                "vocab_size": int(splits.extra["vocab_size"]),
                "d_model": d_model,
                "max_seq_len": int(splits.extra["seq_len"]),
                "adapter_seed": adapter_seed,
                "pos_scale": pos_scale,
                "latent_dim": latent_dim,
                "output_dim": out_dim,
                "head_shape_ratio": float(out_dim / latent_dim),
                "task_type": "classification",
                "use_target_norm": False,
                "head_mode": "anchored_harmonic",
                "head_basis": "harmonic",
                "head_seed": head_seed,
                "anchored_scale": float(scale_val),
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
    canonical_stats: Mapping[str, Any] | None,
    recipe: Mapping[str, Any],
    runtime: ResolvedRuntime,
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]]:
    t_start = time.perf_counter()
    u_idx = UNIVERSE_ORDER.index(universe)
    if universe == "group":
        base_seed = int(W6_LOCKED_REGIME["base_world_seed"]) + int(seed)
        torch_gen, _ = seed_runtime(base_seed + 1234)
    else:
        torch_gen, _ = seed_runtime(seed * 1000 + u_idx * 31 + lora_cfg.rank)

    model, adapter_cfg = build_model_for_universe(
        universe,
        splits,
        lora_cfg,
        seed=seed,
        canonical_stats=canonical_stats,
    )
    model = model.to(device=runtime.device)

    init_lora_l2 = float(np.linalg.norm(model.pack_trunk_weights()))
    ref_backbone_fp = model.trunk.backbone_fingerprint_sha256()
    pre_head_fp = output_head_fingerprint_sha256(model.output_head)
    frozen_before, buffers_before = _snapshot_frozen_state(model)

    rand_ev = _evaluate_trunk_zero_grad(
        universe,
        model,
        splits,
        runtime,
        body_id=f"rand_anchored_harmonic_{role}_{universe}_s{seed}",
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
    if universe in REGRESSION_UNIVERSES:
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
                if universe in REGRESSION_UNIVERSES:
                    out = model.forward_normalized(xb)
                else:
                    out = model(xb)

            with autocast_context(runtime, phase="loss"):
                if universe in REGRESSION_UNIVERSES:
                    loss = F.mse_loss(out.float(), yb.float())
                elif universe in ("modular", "group"):
                    loss = F.cross_entropy(out.float(), yb.long())
                else:
                    n_cls = int(splits.extra["n_slot_classes"])
                    loss = F.cross_entropy(out.float().reshape(-1, n_cls), yb.long().reshape(-1))

            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"{universe} seed={seed}: non-finite loss during training.")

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
                    with torch.no_grad(), autocast_context(runtime, phase="eval"):
                        ev_out = to_fp32_cpu_numpy(
                            model(torch.from_numpy(splits.x_eval).to(device=runtime.device)),
                            name="mod_ev",
                        )
                    ev_acc = float(np.mean(np.argmax(ev_out, axis=1) == splits.y_eval))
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
    adapter_diff, backbone_diff, head_diff = _verify_frozen_invariance(
        model, frozen_before, buffers_before
    )
    post_backbone_fp = model.trunk.backbone_fingerprint_sha256()
    post_head_fp = output_head_fingerprint_sha256(model.output_head)

    body_id = f"anchored_harmonic_{role}_{universe}_seed{seed:03d}"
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

    frozen_non_lora_max = max(adapter_diff, backbone_diff, head_diff)

    record: dict[str, Any] = {
        "role": role,
        "head_mode": "anchored_harmonic",
        "head_basis": adapter_cfg["head_basis"],
        "anchored_scale": adapter_cfg["anchored_scale"],
        "head_shape_ratio": adapter_cfg["head_shape_ratio"],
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
        "frozen_non_lora_max_abs_diff": float(frozen_non_lora_max),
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
        record["val_acc_curve_tail"] = [
            {"step": int(st), "val_acc": float(va)} for st, va in val_acc_curve[-8:]
        ]
    elif universe == "dyck":
        record["slot_acc"] = float(eval_res["slot_acc"])
        record["probe_slot_acc"] = float(eval_res["probe_slot_acc"])
        record["random_slot_acc"] = float(rand_ev["slot_acc"])
    elif universe == "group":
        record["w6_string_overlap_rate"] = float(splits.extra["string_overlap_rate"])
        record["w6_ghost_unique_states"] = int(splits.extra["ghost_unique_states"])
        record["w6_probe_unique_classes"] = int(splits.extra["probe_unique_classes"])
        record["w6_train_unique_classes"] = int(splits.extra["train_unique_classes"])
        record["w6_n_ghost_reserve"] = int(splits.extra["n_ghost_reserve"])

    return model, ghost_graph, record


def _ckpt_paths(ckpt_dir: Path, stem: str) -> tuple[Path, Path, Path]:
    return (
        ckpt_dir / f"{stem}_trunk.safetensors",
        ckpt_dir / f"{stem}_head.safetensors",
        ckpt_dir / f"{stem}_meta.json",
    )


def compute_exp16_config_signature(
    *,
    schema_version: str = EXP16_SCHEMA_VERSION,
    ckpt_schema_version: str = WORLD_CKPT_SCHEMA_VERSION,
    ghost_state_sampling_version: str = GHOST_STATE_SAMPLING_VERSION,
    lora_config: Mapping[str, Any] | FixedBasisLoRAConfig | None = None,
    use_bf16: bool = False,
    quick: bool = False,
    universe: str | None = None,
    head_mode: str = "anchored_harmonic",
    canonical_backbone_fp: str | None = None,
    expected_head_fp: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    w6_group_family: str = W6_LOCKED_REGIME["group_family"],
    w6_order_n: int = W6_LOCKED_REGIME["order_n"],
    w6_extra_rot_step: int = W6_LOCKED_REGIME["extra_rot_step"],
    w6_seq_len: int = W6_LOCKED_REGIME["seq_len"],
    w6_pool_size: int | None = None,
    w6_train: int | None = None,
    w6_probe_train: int | None = None,
    w6_eval: int | None = None,
    w6_ghost_pool: int | None = None,
    w6_epochs: int | None = None,
    w6_lr: float = W6_LOCKED_REGIME["lr"],
    w6_batch_size: int = W6_LOCKED_REGIME["batch_size"],
    w6_weight_decay: float = W6_LOCKED_REGIME["weight_decay"],
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 signature for trunk and WD checkpoint compatibility."""
    if lora_config is None:
        lora_dict = make_canonical_lora_config().to_dict()
    elif isinstance(lora_config, FixedBasisLoRAConfig):
        lora_dict = lora_config.to_dict()
    else:
        lora_dict = dict(lora_config)

    resolved_w6_pool = (
        int(w6_pool_size)
        if w6_pool_size is not None
        else int(
            W6_LOCKED_REGIME["quick_pool_size"] if quick else W6_LOCKED_REGIME["full_pool_size"]
        )
    )
    resolved_w6_train = (
        int(w6_train)
        if w6_train is not None
        else int(W6_LOCKED_REGIME["quick_train"] if quick else W6_LOCKED_REGIME["full_train"])
    )
    resolved_w6_probe = (
        int(w6_probe_train)
        if w6_probe_train is not None
        else int(
            W6_LOCKED_REGIME["quick_probe_train"]
            if quick
            else W6_LOCKED_REGIME["full_probe_train"]
        )
    )
    resolved_w6_eval = (
        int(w6_eval)
        if w6_eval is not None
        else int(W6_LOCKED_REGIME["quick_eval"] if quick else W6_LOCKED_REGIME["full_eval"])
    )
    resolved_w6_ghost = (
        int(w6_ghost_pool)
        if w6_ghost_pool is not None
        else int(
            W6_LOCKED_REGIME["quick_ghost_pool"]
            if quick
            else W6_LOCKED_REGIME["full_ghost_pool"]
        )
    )
    resolved_w6_epochs = (
        int(w6_epochs)
        if w6_epochs is not None
        else int(W6_LOCKED_REGIME["quick_epochs"] if quick else W6_LOCKED_REGIME["full_epochs"])
    )

    payload: dict[str, Any] = {
        "schema_version": str(schema_version),
        "ckpt_schema_version": str(ckpt_schema_version),
        "ghost_state_sampling_version": str(ghost_state_sampling_version),
        "lora_config": lora_dict,
        "use_bf16": bool(use_bf16),
        "quick": bool(quick),
        "universe": str(universe) if universe is not None else None,
        "head_mode": str(head_mode),
        "backbone_fingerprint_sha256": canonical_backbone_fp,
        "head_fingerprint_sha256": expected_head_fp,
        "recipe": dict(recipe) if recipe is not None else None,
        "w6_regime": {
            "group_family": str(w6_group_family),
            "order_n": int(w6_order_n),
            "extra_rot_step": int(w6_extra_rot_step),
            "seq_len": int(w6_seq_len),
            "pool_size": resolved_w6_pool,
            "train": resolved_w6_train,
            "probe_train": resolved_w6_probe,
            "eval": resolved_w6_eval,
            "ghost_pool": resolved_w6_ghost,
            "epochs": resolved_w6_epochs,
            "lr": float(w6_lr),
            "batch_size": int(w6_batch_size),
            "weight_decay": float(w6_weight_decay),
        },
        "extra": dict(extra) if extra is not None else None,
    }
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _save_trunk_checkpoint(
    ckpt_dir: Path,
    stem: str,
    model: LoRATrunkModel,
    ghost_graph: GhostGraph,
    record: Mapping[str, Any],
    config_signature: str,
) -> None:
    trunk_path, head_path, meta_path = _ckpt_paths(ckpt_dir, stem)
    _atomic_save_lora_trunk(
        trunk_path,
        model.trunk,
        metadata={
            "stem": stem,
            "head_mode": str(record["head_mode"]),
            "role": str(record["role"]),
            "universe": str(record["universe"]),
            "seed": int(record["seed"]),
        },
    )
    _atomic_save_output_head(
        head_path,
        model.output_head,
        head_mode=str(record["head_mode"]),
        universe=str(record["universe"]),
        seed=int(record["seed"]),
    )
    meta_payload = {
        "schema_version": WORLD_CKPT_SCHEMA_VERSION,
        "stem": stem,
        "config_signature": str(config_signature),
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
    canonical_backbone_fp: str,
    expected_head_fp: str,
    canonical_stats: Mapping[str, Any] | None,
    runtime: ResolvedRuntime,
    expected_config_signature: str,
) -> tuple[LoRATrunkModel, GhostGraph, dict[str, Any]] | None:
    trunk_path, head_path, meta_path = _ckpt_paths(ckpt_dir, stem)
    if not (trunk_path.is_file() and head_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta_payload = json.loads(
            meta_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        if not isinstance(meta_payload, Mapping):
            return None
        if meta_payload.get("schema_version") != WORLD_CKPT_SCHEMA_VERSION:
            return None
        if meta_payload.get("config_signature") != expected_config_signature:
            return None

        record = dict(meta_payload["record"])
        if record.get("backbone_fingerprint_sha256") != canonical_backbone_fp:
            return None
        if record.get("universe") != universe or int(record.get("seed", -1)) != int(seed):
            return None
        if record.get("head_mode") != "anchored_harmonic":
            return None
        if record.get("head_fingerprint_sha256") != expected_head_fp:
            return None

        loaded_trunk, _ = load_lora_trunk_safetensors(trunk_path)
        if loaded_trunk.backbone_fingerprint_sha256() != canonical_backbone_fp:
            return None
        if loaded_trunk.config != lora_cfg:
            return None

        model, _ = build_model_for_universe(
            universe,
            splits,
            lora_cfg,
            seed=seed,
            canonical_stats=canonical_stats,
        )
        model.unpack_trunk_weights(loaded_trunk.pack_weights())
        _load_output_head_safetensors(head_path, model.output_head)
        actual_head_fp = output_head_fingerprint_sha256(model.output_head)
        if actual_head_fp != expected_head_fp:
            return None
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


def _train_trunk_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level multiprocessing worker for CPU parallel trunk training."""
    if int(job.get("single_thread", 1)) == 1:
        torch.set_num_threads(1)
    quick = bool(job["quick"])
    runtime = resolve_runtime(
        RuntimePrecisionConfig(device=str(job["device"]), use_bf16=bool(job.get("use_bf16", False)))
    )
    lora_cfg = FixedBasisLoRAConfig.from_dict(job["lora_cfg_dict"])
    splits = build_splits_for_universe(str(job["universe"]), int(job["seed"]), quick=quick)
    model, ghost_graph, record = _train_single_trunk(
        str(job["universe"]),
        splits,
        lora_cfg,
        seed=int(job["seed"]),
        role=str(job["role"]),
        canonical_stats=job["canonical_stats"],
        recipe=job["recipe"],
        runtime=runtime,
    )
    head_sd_np = {
        k: v.detach().cpu().numpy().copy() for k, v in model.output_head.state_dict().items()
    }
    return {
        "stem": str(job["stem"]),
        "universe": str(job["universe"]),
        "seed": int(job["seed"]),
        "role": str(job["role"]),
        "quick": quick,
        "lora_weights": model.pack_trunk_weights().astype(np.float32).copy(),
        "head_state_dict_np": head_sd_np,
        "ghost_graph_dict": serialize_ghost_graph(ghost_graph),
        "record": record,
    }


def _reconstruct_item_from_worker(
    worker_out: Mapping[str, Any],
    *,
    canonical_stats: Mapping[str, Any] | None,
    lora_cfg: FixedBasisLoRAConfig,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    u = str(worker_out["universe"])
    seed = int(worker_out["seed"])
    quick = bool(worker_out["quick"])
    splits = build_splits_for_universe(u, seed, quick=quick)
    model, _ = build_model_for_universe(
        u,
        splits,
        lora_cfg,
        seed=seed,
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
        "stem": str(worker_out["stem"]),
        "universe": u,
        "seed": seed,
        "role": str(worker_out["role"]),
        "head_mode": "anchored_harmonic",
        "model": model,
        "splits": splits,
        "ghost_graph": deserialize_ghost_graph(worker_out["ghost_graph_dict"]),
        "record": dict(worker_out["record"]),
    }


def _compute_expected_anchored_head_fps(
    lora_cfg: FixedBasisLoRAConfig,
    canonical_stats: Mapping[str, Mapping[str, Any]],
    *,
    quick: bool,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for u in UNIVERSE_ORDER:
        sp0 = build_splits_for_universe(u, 0, quick=quick)
        m, _ = build_model_for_universe(
            u,
            sp0,
            lora_cfg,
            seed=0,
            canonical_stats=canonical_stats[u],
        )
        out[u] = output_head_fingerprint_sha256(m.output_head)
    return out


def _train_or_resume_plan(
    plan: Sequence[tuple[str, str, int]],
    *,
    ckpt_dir: Path,
    quick: bool,
    bf16_flag: bool,
    resume: bool,
    lora_cfg: FixedBasisLoRAConfig,
    canonical_backbone_fp: str,
    canonical_stats: Mapping[str, Mapping[str, Any]],
    recipes: Mapping[str, Mapping[str, Any]],
    runtime: ResolvedRuntime,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
    log_prefix: str = "Trunk",
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Train or atomically resume ``(role, universe, seed)`` entries."""
    lora_cfg_dict = lora_cfg.to_dict()
    head_fps = _compute_expected_anchored_head_fps(lora_cfg, canonical_stats, quick=quick)

    items_by_stem: dict[str, dict[str, Any]] = {}
    resumed_stems: list[str] = []
    trained_stems: list[str] = []
    pending_jobs: list[dict[str, Any]] = []
    sig_by_stem: dict[str, str] = {}

    total_n = len(plan)
    for idx, (role, u, seed) in enumerate(plan, start=1):
        stem = f"anchored_harmonic_{role}_{u}_seed{seed:03d}"
        splits = build_splits_for_universe(u, seed, quick=quick)
        u_stats = canonical_stats[u]
        exp_head_fp = head_fps[u]
        cfg_sig = compute_exp16_config_signature(
            lora_config=lora_cfg_dict,
            use_bf16=bf16_flag,
            quick=quick,
            universe=u,
            head_mode="anchored_harmonic",
            canonical_backbone_fp=canonical_backbone_fp,
            expected_head_fp=exp_head_fp,
            recipe=recipes[u],
            extra={"amp_enabled": bool(runtime.amp_enabled)},
        )
        sig_by_stem[stem] = cfg_sig

        loaded = (
            _try_load_trunk_checkpoint(
                ckpt_dir,
                stem,
                universe=u,
                seed=seed,
                splits=splits,
                lora_cfg=lora_cfg,
                canonical_backbone_fp=canonical_backbone_fp,
                expected_head_fp=exp_head_fp,
                canonical_stats=u_stats,
                runtime=runtime,
                expected_config_signature=cfg_sig,
            )
            if resume
            else None
        )
        if loaded is not None:
            model, ghost_graph, rec = loaded
            items_by_stem[stem] = {
                "stem": stem,
                "universe": u,
                "seed": int(seed),
                "role": role,
                "head_mode": "anchored_harmonic",
                "model": model,
                "splits": splits,
                "ghost_graph": ghost_graph,
                "record": rec,
            }
            resumed_stems.append(stem)
            print(
                f"  [{log_prefix} {idx:2d}/{total_n} RESUMED] {u:8s} "
                f"seed={seed:3d} {rec['direct_metric_name']}={rec['direct_metric']:.4f} "
                f"{rec['probe_metric_name']}={rec['probe_metric']:.4f}",
                flush=True,
            )
        else:
            pending_jobs.append(
                {
                    "stem": stem,
                    "universe": u,
                    "seed": int(seed),
                    "role": role,
                    "quick": bool(quick),
                    "canonical_stats": u_stats,
                    "recipe": recipes[u],
                    "lora_cfg_dict": lora_cfg_dict,
                    "device": str(runtime.device),
                    "use_bf16": bool(bf16_flag),
                    "single_thread": 1 if workers > 1 else 0,
                    "plan_idx": idx,
                }
            )

    if pending_jobs:
        if workers <= 1 or len(pending_jobs) == 1 or runtime.device.type != "cpu":
            for job in pending_jobs:
                stem = str(job["stem"])
                u = str(job["universe"])
                seed = int(job["seed"])
                role = str(job["role"])
                splits = build_splits_for_universe(u, seed, quick=quick)
                model, ghost_graph, rec = _train_single_trunk(
                    u,
                    splits,
                    lora_cfg,
                    seed=seed,
                    role=role,
                    canonical_stats=job["canonical_stats"],
                    recipe=job["recipe"],
                    runtime=runtime,
                )
                _save_trunk_checkpoint(
                    ckpt_dir, stem, model, ghost_graph, rec, sig_by_stem[stem]
                )
                items_by_stem[stem] = {
                    "stem": stem,
                    "universe": u,
                    "seed": seed,
                    "role": role,
                    "head_mode": "anchored_harmonic",
                    "model": model,
                    "splits": splits,
                    "ghost_graph": ghost_graph,
                    "record": rec,
                }
                trained_stems.append(stem)
                extra_s = (
                    f" f5={rec.get('f_top5', 0.0):.3f} t90={rec.get('t90')}"
                    if u == "modular"
                    else ""
                )
                print(
                    f"  [{log_prefix} {int(job['plan_idx']):2d}/{total_n} TRAINED] "
                    f"{u:8s} seed={seed:3d} "
                    f"{rec['direct_metric_name']}={rec['direct_metric']:.4f} "
                    f"{rec['probe_metric_name']}={rec['probe_metric']:.4f} "
                    f"l2={rec['final_lora_l2']:.2f}{extra_s} ({rec['train_seconds']:.1f}s)",
                    flush=True,
                )
        else:
            prio = {"modular": 0, "group": 1, "dyck": 2, "maze": 3, "lorenz": 4, "pendulum": 5}
            ordered = sorted(
                pending_jobs, key=lambda j: (prio.get(str(j["universe"]), 9), str(j["stem"]))
            )
            owned_ex = executor is None
            ex = (
                executor
                if executor is not None
                else ProcessPoolExecutor(max_workers=min(workers, len(ordered)))
            )
            try:
                fut_to_job = {ex.submit(_train_trunk_worker, job): job for job in ordered}
                for fut in as_completed(fut_to_job):
                    job = fut_to_job[fut]
                    wout = fut.result()
                    stem = str(wout["stem"])
                    item = _reconstruct_item_from_worker(
                        wout,
                        canonical_stats=job["canonical_stats"],
                        lora_cfg=lora_cfg,
                        runtime=runtime,
                    )
                    _save_trunk_checkpoint(
                        ckpt_dir,
                        stem,
                        item["model"],
                        item["ghost_graph"],
                        item["record"],
                        sig_by_stem[stem],
                    )
                    items_by_stem[stem] = item
                    trained_stems.append(stem)
                    rec = item["record"]
                    u = item["universe"]
                    extra_s = (
                        f" f5={rec.get('f_top5', 0.0):.3f} t90={rec.get('t90')}"
                        if u == "modular"
                        else ""
                    )
                    print(
                        f"  [{log_prefix} {int(job['plan_idx']):2d}/{total_n} TRAINED] "
                        f"{u:8s} seed={item['seed']:3d} "
                        f"{rec['direct_metric_name']}={rec['direct_metric']:.4f} "
                        f"{rec['probe_metric_name']}={rec['probe_metric']:.4f} "
                        f"l2={rec['final_lora_l2']:.2f}{extra_s} ({rec['train_seconds']:.1f}s)",
                        flush=True,
                    )
            finally:
                if owned_ex:
                    ex.shutdown(wait=True)

    return items_by_stem, sorted(resumed_stems), sorted(trained_stems)


# ---------------------------------------------------------------------------
# 5. Stage 1/2 Helpers: Interpolation, Joint 6W SVD, WD, 24-Control Causal, OOD, Reflow
# ---------------------------------------------------------------------------


def _evaluate_seed_pair_interpolation(
    corpus_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Direct GL(32) alignment probe: average corpus LoRA pairs 0.5*(B_i + B_j) on test targets."""
    per_u: dict[str, Any] = {}
    all_direct_means: list[float] = []
    all_probe_means: list[float] = []
    all_finite = True

    for u in UNIVERSE_ORDER:
        c_vecs = [
            item["model"].pack_trunk_weights().astype(np.float64)
            for item in corpus_items_by_u[u]
        ]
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
        "six_universe_mean_interp_direct_metric": float(np.mean(all_direct_means)),
        "six_universe_mean_interp_probe_metric": float(np.mean(all_probe_means)),
        "all_finite": bool(all_finite),
    }


def _evaluate_joint_6w_svd_comparison(
    wd_norm_decoupled: ConditionalWeightDiffusion,
    w_corpus: np.ndarray,
    corpus_graphs: Sequence[GhostGraph],
    corpus_labels: Sequence[str],
    layer_groups: tuple[tuple[int, int], ...],
    *,
    quick: bool,
    runtime_cfg: RuntimePrecisionConfig,
) -> dict[str, Any]:
    """Compare ``norm_decoupled_group`` vs ``coord_zscore`` SVD retention & L2 balance."""
    raw_l2_by_u: dict[str, float] = {}
    for u in UNIVERSE_ORDER:
        idx = [i for i, lbl in enumerate(corpus_labels) if lbl == u]
        raw_l2_by_u[u] = float(np.mean(np.linalg.norm(w_corpus[idx].astype(np.float64), axis=1)))
    raw_l2_ratio = float(max(raw_l2_by_u.values()) / max(min(raw_l2_by_u.values()), _EPS))

    eps_sq = 1e-12
    w_dir = np.empty_like(w_corpus, dtype=np.float64)
    for start, stop in layer_groups:
        block = w_corpus[:, start:stop].astype(np.float64)
        s_g = np.sqrt(np.mean(block * block, axis=1, keepdims=True) + eps_sq)
        w_dir[:, start:stop] = block / s_g
    dir_l2_by_u: dict[str, float] = {}
    for u in UNIVERSE_ORDER:
        idx = [i for i, lbl in enumerate(corpus_labels) if lbl == u]
        dir_l2_by_u[u] = float(np.mean(np.linalg.norm(w_dir[idx], axis=1)))
    dir_l2_ratio = float(max(dir_l2_by_u.values()) / max(min(dir_l2_by_u.values()), _EPS))

    max_cap = min(64, max(2, int(w_corpus.shape[0]) - 1))
    cz_cfg = WeightDiffusionConfig(
        latent_dim=max_cap,
        hidden_dim=64,
        n_blocks=2,
        diffusion_steps=4,
        epochs=2 if quick else 4,
        batch_size=min(16, int(w_corpus.shape[0])),
        normalization_mode="coord_zscore",
        svd_variance_threshold=0.95,
        min_latent_dim=1,
        max_latent_dim=max_cap,
        cond_norm_mode="none",
        seed=42,
    )
    wd_coord_zscore = ConditionalWeightDiffusion(cz_cfg)
    cz_res = wd_coord_zscore.fit(
        w_corpus,
        corpus_graphs,
        layer_groups=layer_groups,
        runtime_config=runtime_cfg,
    )

    modes_out: dict[str, Any] = {}
    for norm_mode, wd_obj, latent_dim_val, dir_dim_val, exp_var_val in (
        (
            "norm_decoupled_group",
            wd_norm_decoupled,
            int(wd_norm_decoupled.latent_dim),
            int(wd_norm_decoupled.dir_latent_dim),
            float(
                wd_norm_decoupled._svd_explained_variance_ratio()
                if hasattr(wd_norm_decoupled, "_svd_explained_variance_ratio")
                else 0.95
            ),
        ),
        (
            "coord_zscore",
            wd_coord_zscore,
            int(cz_res.latent_dim),
            int(cz_res.dir_latent_dim or cz_res.latent_dim),
            float(cz_res.explained_variance_ratio),
        ),
    ):
        w_hat = wd_obj.reconstruct_weights(w_corpus).astype(np.float64)
        per_u_stats: dict[str, Any] = {}
        retentions: list[float] = []
        cos_sims: list[float] = []
        for u in UNIVERSE_ORDER:
            idx = [i for i, lbl in enumerate(corpus_labels) if lbl == u]
            w_u = w_corpus[idx].astype(np.float64)
            wh_u = w_hat[idx].astype(np.float64)
            norms_u = np.linalg.norm(w_u, axis=1)
            diff_u = np.linalg.norm(w_u - wh_u, axis=1)
            rel_err_u = diff_u / np.maximum(norms_u, _EPS)
            energy_ret_u = np.clip(
                1.0 - (diff_u ** 2) / np.maximum(norms_u ** 2, _EPS), 0.0, 1.0
            )
            cos_u = np.sum(w_u * wh_u, axis=1) / np.maximum(
                norms_u * np.linalg.norm(wh_u, axis=1), _EPS
            )
            mean_ret = float(np.mean(energy_ret_u))
            mean_cos = float(np.mean(cos_u))
            per_u_stats[u] = {
                "n_trunks": len(idx),
                "mean_raw_l2": raw_l2_by_u[u],
                "mean_rel_l2_error": float(np.mean(rel_err_u)),
                "mean_energy_retention": mean_ret,
                "mean_cosine_similarity": mean_cos,
            }
            retentions.append(mean_ret)
            cos_sims.append(mean_cos)

        modes_out[norm_mode] = {
            "effective_latent_dim": latent_dim_val,
            "dir_latent_dim": dir_dim_val,
            "explained_variance_ratio": exp_var_val,
            "min_domain_energy_retention": float(min(retentions)),
            "mean_domain_energy_retention": float(np.mean(retentions)),
            "min_domain_cosine_similarity": float(min(cos_sims)),
            "per_universe": per_u_stats,
        }

    return {
        "n_total_trunks": int(w_corpus.shape[0]),
        "universes": list(UNIVERSE_ORDER),
        "raw_l2_by_universe": raw_l2_by_u,
        "raw_l2_ratio": raw_l2_ratio,
        "dir_l2_by_universe": dir_l2_by_u,
        "dir_l2_ratio": dir_l2_ratio,
        "modes": modes_out,
    }


def _clone_wd_with_config_overrides(
    base_wd: ConditionalWeightDiffusion,
    **cfg_overrides: Any,
) -> ConditionalWeightDiffusion:
    """Clone a fitted ``ConditionalWeightDiffusion`` with identical weights/stats and new config."""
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
    save_file: bool = True,
) -> dict[str, Any]:
    """Save WD atomically (if requested), verify ``v3`` header, reload, confirm ``max_abs_diff == 0.0``."""
    if save_file or not ckpt_path.is_file():
        _atomic_save_wd(ckpt_path, wd)
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
        fmt = handle.metadata().get("format")
    reloaded = ConditionalWeightDiffusion.load(ckpt_path)

    per_u: dict[str, float] = {}
    max_diff = 0.0
    for u in UNIVERSE_ORDER:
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


def _try_load_wd_checkpoint(
    ckpt_path: Path,
    meta_path: Path,
    *,
    expected_config: WeightDiffusionConfig,
    expected_signature: str,
) -> tuple[ConditionalWeightDiffusion, dict[str, Any]] | None:
    if not (ckpt_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(
            meta_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        if not isinstance(meta, Mapping):
            return None
        if meta.get("schema_version") != WD_CKPT_SCHEMA_VERSION:
            return None
        if meta.get("config_signature") != expected_signature:
            return None
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
            fmt = handle.metadata().get("format")
        if fmt != "ghost_conditional_weight_diffusion_safetensors_v3":
            return None
        wd = ConditionalWeightDiffusion.load(ckpt_path)
        if wd.config != expected_config:
            return None
        return wd, dict(meta)
    except (ValueError, KeyError, TypeError, OSError, SafetensorError):
        return None


def _evaluate_wd_on_test_targets(
    wd: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    *,
    condition_ghosts_by_u: Mapping[str, Sequence[GhostGraph]],
    condition_name: str,
    n_eval_samples: int,
    sample_seed_base: int,
    runtime: ResolvedRuntime,
    guidance_scale: float | None = None,
    steps: int | None = None,
    precomputed_ood_by_graph_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a fitted WD model across all 6 universes' held-out test targets under 0-grad."""
    if wd._net is None:
        raise RuntimeError("WD velocity network is None.")
    for p in wd._net.parameters():
        p.grad = None

    per_u: dict[str, Any] = {}
    all_probe_means: list[float] = []
    all_direct_means: list[float] = []
    global_finite = True
    global_zg = True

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
        f_top5_vals: list[float] = []
        eff_ranks: list[float] = []
        l2_norms: list[float] = []
        ood_gates: list[float] = []
        raw_rms_norms: list[float] = []
        any_collapsed = False
        u_finite = True
        u_zg = True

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
                u_zg = False

            t_probes: list[float] = []
            t_directs: list[float] = []
            t_l2s: list[float] = []
            t_ranks: list[float] = []
            try:
                for s_idx in range(int(sampled.shape[0])):
                    w_vec = sampled[s_idx]
                    l2_val = float(np.linalg.norm(w_vec.astype(np.float64)))
                    if not (bool(np.all(np.isfinite(w_vec))) and math.isfinite(l2_val)):
                        u_finite = False
                        continue
                    model.unpack_trunk_weights(w_vec)
                    ev = _evaluate_trunk_zero_grad(
                        u,
                        model,
                        splits,
                        runtime,
                        body_id=f"{condition_name}_{u}_t{t_idx}_s{s_idx}",
                        include_modular_f_top5=(u == "modular"),
                    )
                    if not ev["all_finite"]:
                        u_finite = False
                    if not ev["zero_grad_verified"]:
                        u_zg = False
                    if ev["is_collapsed"]:
                        any_collapsed = True
                    t_probes.append(float(ev["probe_metric"]))
                    t_directs.append(float(ev["direct_metric"]))
                    t_l2s.append(l2_val)
                    t_ranks.append(float(ev["effective_rank"]))
                    if u == "dyck":
                        slot_probe_vals.append(float(ev["probe_slot_acc"]))
                        slot_direct_vals.append(float(ev["slot_acc"]))
                    elif u == "modular":
                        f_top5_vals.append(float(ev.get("f_top5", 0.0)))
            finally:
                model.unpack_trunk_weights(orig_w)

            probe_vals.extend(t_probes)
            direct_vals.extend(t_directs)
            l2_norms.extend(t_l2s)
            eff_ranks.extend(t_ranks)
            target_records.append(
                {
                    "test_seed": int(t_item["seed"]),
                    "n_samples": int(len(t_probes)),
                    "direct_metric_mean": float(np.mean(t_directs)) if t_directs else 0.0,
                    "probe_metric_mean": float(np.mean(t_probes)) if t_probes else 0.0,
                    "generated_lora_l2_mean": float(np.mean(t_l2s)) if t_l2s else 0.0,
                    "effective_rank_mean": float(np.mean(t_ranks)) if t_ranks else 0.0,
                    "ood_diagnostics": ood_diag,
                }
            )

        p_sum = _scalar_summary(probe_vals)
        d_sum = _scalar_summary(direct_vals)
        all_probe_means.append(float(p_sum["mean"]))
        all_direct_means.append(float(d_sum["mean"]))
        global_finite = global_finite and u_finite
        global_zg = global_zg and u_zg

        entry: dict[str, Any] = {
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric_name": _primary_probe_metric_name(u),
            "direct_metric": d_sum,
            "probe_metric": p_sum,
            "effective_rank": _scalar_summary(eff_ranks),
            "generated_lora_l2": _scalar_summary(l2_norms),
            "ood_gate_mean": float(np.mean(ood_gates)) if ood_gates else 1.0,
            "raw_rms_norm_mean": float(np.mean(raw_rms_norms)) if raw_rms_norms else 0.0,
            "is_collapsed": bool(any_collapsed),
            "all_finite": bool(u_finite),
            "zero_grad_verified": bool(u_zg),
            "per_target": target_records,
        }
        if u == "dyck":
            entry["probe_slot_acc"] = _scalar_summary(slot_probe_vals)
            entry["direct_slot_acc"] = _scalar_summary(slot_direct_vals)
        elif u == "modular":
            entry["f_top5"] = _scalar_summary(f_top5_vals)
        per_u[u] = entry

    return {
        "condition": condition_name,
        "per_universe": per_u,
        "six_universe_mean_direct_metric": float(np.mean(all_direct_means)),
        "six_universe_mean_probe_metric": float(np.mean(all_probe_means)),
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
    """Run 6-condition 0-grad causal evaluation across all 6 universes (24 causal controls)."""
    matched_ghosts = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }
    swapped_ghosts = {
        u: [item["ghost_graph"] for item in test_items_by_u[SWAPPED_SOURCE_MAP[u]]]
        for u in UNIVERSE_ORDER
    }

    random_per_u: dict[str, Any] = {}
    oracle_per_u: dict[str, Any] = {}
    rand_probes, rand_directs = [], []
    oracle_probes, oracle_directs = [], []
    non_wd_finite = True
    non_wd_zg = True

    for u in UNIVERSE_ORDER:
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
            "direct_metric": _scalar_summary(r_d),
            "probe_metric": _scalar_summary(r_p),
            "effective_rank": _scalar_summary(r_rk),
            "is_collapsed": bool(r_col),
            "all_finite": bool(u_fin),
            "zero_grad_verified": bool(u_zg),
        }
        oracle_per_u[u] = {
            "direct_metric": _scalar_summary(o_d),
            "probe_metric": _scalar_summary(o_p),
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

    for u in UNIVERSE_ORDER:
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
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric_name": _primary_probe_metric_name(u),
            "conditions": conds,
            "direct_deltas": {
                "matched_minus_random_init": float(dm["matched"] - dm["random_init"]),
                "matched_minus_swapped": float(dm["matched"] - dm["swapped"]),
                "matched_minus_rewired_deg": float(dm["matched"] - dm["rewired_deg"]),
                "matched_minus_rewired_er": float(dm["matched"] - dm["rewired_er"]),
            },
            "probe_deltas": {
                "matched_minus_random_init": float(pm["matched"] - pm["random_init"]),
                "matched_minus_swapped": float(pm["matched"] - pm["swapped"]),
                "matched_minus_rewired_deg": float(pm["matched"] - pm["rewired_deg"]),
                "matched_minus_rewired_er": float(pm["matched"] - pm["rewired_er"]),
            },
            "direct_wins": d_w,
            "probe_wins": p_w,
        }

    total_comparisons = len(UNIVERSE_ORDER) * 4  # 24 causal controls
    probe_wins["total_wins"] = int(sum(probe_wins.values()))
    probe_wins["total_comparisons"] = total_comparisons
    direct_wins["total_wins"] = int(sum(direct_wins.values()))
    direct_wins["total_comparisons"] = total_comparisons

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
        "six_universe_means": {
            "random_init_direct": float(np.mean(rand_directs)),
            "matched_direct": float(wd_matched["six_universe_mean_direct_metric"]),
            "swapped_direct": float(wd_swapped["six_universe_mean_direct_metric"]),
            "rewired_deg_direct": float(wd_rew_deg["six_universe_mean_direct_metric"]),
            "rewired_er_direct": float(wd_rew_er["six_universe_mean_direct_metric"]),
            "supervised_oracle_direct": float(np.mean(oracle_directs)),
            "random_init_probe": float(np.mean(rand_probes)),
            "matched_probe": float(wd_matched["six_universe_mean_probe_metric"]),
            "swapped_probe": float(wd_swapped["six_universe_mean_probe_metric"]),
            "rewired_deg_probe": float(wd_rew_deg["six_universe_mean_probe_metric"]),
            "rewired_er_probe": float(wd_rew_er["six_universe_mean_probe_metric"]),
            "supervised_oracle_probe": float(np.mean(oracle_probes)),
        },
        "direct_win_counts": direct_wins,
        "probe_win_counts": probe_wins,
        "all_finite": all_fin,
        "zero_grad_verified": all_zg,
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
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, Sequence[GhostGraph]],
    rewired_er_by_u: Mapping[str, Sequence[GhostGraph]],
    main_causal: Mapping[str, Any],
    *,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Identical-weight OFAT comparing ``cond_ood_decay_scale=1.5`` vs ``None`` across all 6 worlds."""
    wd_off = _clone_wd_with_config_overrides(wd_teacher, cond_ood_decay_scale=None)
    threshold = float(wd_teacher.config.cond_ood_decay_threshold)

    corpus_in_domain_diffs: list[float] = []
    corpus_checked_universes: set[str] = set()
    for idx, item in enumerate(corpus_items):
        u = str(item["universe"])
        if u in corpus_checked_universes:
            continue
        g = item["ghost_graph"]
        diag = wd_teacher.compute_condition_ood_diagnostics(g)
        if float(diag["raw_rms_norm"]) <= threshold:
            w_on = wd_teacher.sample_weights(g, seed=77_000 + idx)
            w_off = wd_off.sample_weights(g, seed=77_000 + idx)
            corpus_in_domain_diffs.append(float(np.max(np.abs(w_on - w_off))))
            corpus_checked_universes.add(u)

    test_in_domain_diffs: list[float] = []
    test_checked_universes: set[str] = set()
    test_all_matched_diffs: list[float] = []
    per_universe_in_domain_diff: dict[str, float] = {}
    for u_idx, u in enumerate(UNIVERSE_ORDER):
        per_t_causal = main_causal["per_universe"][u]["conditions"]["matched"]["per_target"]
        u_diffs: list[float] = []
        for t_idx, item in enumerate(test_items_by_u[u]):
            g = item["ghost_graph"]
            diag = dict(per_t_causal[t_idx]["ood_diagnostics"])
            s_val = 78_000 + u_idx * 100 + t_idx
            w_on = wd_teacher.sample_weights(g, seed=s_val)
            w_off = wd_off.sample_weights(g, seed=s_val)
            diff = float(np.max(np.abs(w_on - w_off)))
            test_all_matched_diffs.append(diff)
            if float(diag["raw_rms_norm"]) <= threshold:
                test_in_domain_diffs.append(diff)
                test_checked_universes.add(u)
                u_diffs.append(diff)
        if u_diffs:
            per_universe_in_domain_diff[u] = float(max(u_diffs))

    all_in_domain_diffs = corpus_in_domain_diffs + test_in_domain_diffs
    checked_universes = corpus_checked_universes | test_checked_universes
    if not all_in_domain_diffs:
        raise RuntimeError(
            "No in-domain GhostGraphs satisfied raw_rms_norm <= cond_ood_decay_threshold."
        )
    in_domain_max_abs_diff = float(max(all_in_domain_diffs))

    off_rew_ood_by_id: dict[int, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        for cname, g_list in (
            ("rewired_deg", rewired_deg_by_u[u]),
            ("rewired_er", rewired_er_by_u[u]),
        ):
            per_t = main_causal["per_universe"][u]["conditions"][cname]["per_target"]
            for t_idx, g in enumerate(g_list):
                d_off = dict(per_t[t_idx]["ood_diagnostics"])
                d_off["ood_gate"] = 1.0
                d_off["is_ood_attenuated"] = False
                off_rew_ood_by_id[id(g)] = d_off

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
    all_rewired_gates_on: list[float] = []
    for u in UNIVERSE_ORDER:
        rewired_comparison[u] = {}
        for cname, off_res in (("rewired_deg", off_rew_deg), ("rewired_er", off_rew_er)):
            on_c = main_causal["per_universe"][u]["conditions"][cname]
            off_c = off_res["per_universe"][u]
            g_on = float(on_c["ood_gate_mean"])
            all_rewired_gates_on.append(g_on)
            rewired_comparison[u][cname] = {
                "raw_rms_norm_mean": float(on_c["raw_rms_norm_mean"]),
                "ood_gate_on_mean": g_on,
                "ood_gate_off_mean": float(off_c["ood_gate_mean"]),
                "direct_on": float(on_c["direct_metric"]["mean"]),
                "direct_off": float(off_c["direct_metric"]["mean"]),
                "probe_on": float(on_c["probe_metric"]["mean"]),
                "probe_off": float(off_c["probe_metric"]["mean"]),
                "lora_l2_on": float(on_c["generated_lora_l2"]["mean"]),
                "lora_l2_off": float(off_c["generated_lora_l2"]["mean"]),
            }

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
        extreme_ood_by_u[u] = {
            "raw_rms_norm": float(diag_on["raw_rms_norm"]),
            "ood_gate_on": float(diag_on["ood_gate"]),
            "ood_gate_off": 1.0,
            "lora_l2_on": float(np.linalg.norm(w_on.astype(np.float64))),
            "lora_l2_off": float(np.linalg.norm(w_off.astype(np.float64))),
            "weight_max_abs_diff_on_vs_off": float(np.max(np.abs(w_on - w_off))),
            "all_finite_on": fin_on,
            "all_finite_off": fin_off,
        }

    return {
        "threshold": threshold,
        "decay_scale_on": float(wd_teacher.config.cond_ood_decay_scale or 0.0),
        "n_in_domain_corpus_checked": len(corpus_in_domain_diffs),
        "n_in_domain_test_checked": len(test_in_domain_diffs),
        "n_in_domain_worlds_checked": len(checked_universes),
        "in_domain_checked_worlds": sorted(checked_universes),
        "per_universe_in_domain_max_abs_diff": per_universe_in_domain_diff,
        "n_total_test_matched": len(test_all_matched_diffs),
        "in_domain_max_abs_diff": in_domain_max_abs_diff,
        "in_domain_bit_invariant": bool(in_domain_max_abs_diff == 0.0),
        "mean_rewired_ood_gate": float(np.mean(all_rewired_gates_on))
        if all_rewired_gates_on
        else 1.0,
        "max_rewired_ood_gate": float(np.max(all_rewired_gates_on))
        if all_rewired_gates_on
        else 1.0,
        "rewired_comparison": rewired_comparison,
        "extreme_ood_comparison": extreme_ood_by_u,
        "all_finite": bool(
            off_rew_deg["all_finite"] and off_rew_er["all_finite"] and extreme_all_finite
        ),
    }


def _benchmark_latency_separated(
    wd: ConditionalWeightDiffusion,
    probe_graph: GhostGraph,
    *,
    steps: int,
    guidance_scale: float,
    n_samples: int = 16,
    repeats: int = 5,
    ode_repeats: int = 12,
) -> dict[str, Any]:
    """Measure separated End-to-End and pure-ODE sampling latency + exact NFE counts."""
    cond_vec = wd._conditioner.transform(probe_graph)
    cond_t = (
        torch.from_numpy(np.array(cond_vec, dtype=np.float32, copy=True))
        .unsqueeze(0)
        .expand(n_samples, -1)
        .contiguous()
    )
    gen = torch.Generator(device="cpu").manual_seed(12345)
    z0 = torch.randn((n_samples, wd.latent_dim), dtype=torch.float32, generator=gen)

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
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    models_dir: Path,
    *,
    quick: bool,
    resume: bool,
    student_config_signature: str,
    n_eval_samples: int,
    runtime: ResolvedRuntime,
    runtime_cfg: RuntimePrecisionConfig,
) -> tuple[ConditionalWeightDiffusion, dict[str, Any]]:
    """Run (or resume) 1/2/4-step Rectified Flow distillation with direct & probe fidelity + speedups."""
    n_pairs_per_graph = 2 if quick else 8
    distill_epochs = 20 if quick else 200
    student_ckpt_path = models_dir / "wd_student_6w_anchored_harmonic_4step.safetensors"
    student_meta_path = models_dir / "wd_student_6w_anchored_harmonic_4step_meta.json"

    expected_student_cfg = replace(
        wd_teacher.config,
        diffusion_steps=4,
        epochs=distill_epochs,
        cfg_dropout=0.0,
        guidance_scale=1.0,
        seed=4202,
    )
    loaded_student = (
        _try_load_wd_checkpoint(
            student_ckpt_path,
            student_meta_path,
            expected_config=expected_student_cfg,
            expected_signature=student_config_signature,
        )
        if resume
        else None
    )

    if loaded_student is not None:
        wd_student, st_meta = loaded_student
        n_pairs = int(st_meta["n_pairs"])
        gen_elapsed = float(st_meta["pair_gen_seconds"])
        distill_elapsed = float(st_meta["distill_seconds"])
        distill_res_dict = dict(st_meta["distill_result"])
        resumed_student = True
        print("  [Stage 2 Reflow] RESUMED wd_student_6w_anchored_harmonic_4step.", flush=True)
    else:
        t_gen = time.perf_counter()
        pairs = wd_teacher.generate_reflow_pairs(
            corpus_graphs,
            n_pairs_per_graph=n_pairs_per_graph,
            seed=4201,
        )
        gen_elapsed = float(time.perf_counter() - t_gen)
        n_pairs = int(pairs.n_pairs)

        t_dist = time.perf_counter()
        wd_student, distill_res = wd_teacher.distill_reflow(
            pairs,
            epochs=distill_epochs,
            student_steps=4,
            seed=4202,
            runtime_config=runtime_cfg,
        )
        distill_elapsed = float(time.perf_counter() - t_dist)
        distill_res_dict = distill_res.to_dict()
        resumed_student = False

        _atomic_save_wd(student_ckpt_path, wd_student)
        _atomic_write_json(
            student_meta_path,
            {
                "schema_version": WD_CKPT_SCHEMA_VERSION,
                "config_signature": student_config_signature,
                "n_pairs_per_graph": int(n_pairs_per_graph),
                "n_pairs": n_pairs,
                "distill_epochs": int(distill_epochs),
                "pair_gen_seconds": gen_elapsed,
                "distill_seconds": distill_elapsed,
                "distill_result": distill_res_dict,
            },
        )

    probe_graphs = {u: test_items_by_u[u][0]["ghost_graph"] for u in UNIVERSE_ORDER}
    student_roundtrip = _verify_wd_safetensors_v3_roundtrip(
        wd_student,
        student_ckpt_path,
        probe_graphs,
        steps=4,
        seed=96_000,
        save_file=not resumed_student,
    )

    matched_ghosts_by_u = {
        u: [item["ghost_graph"] for item in test_items_by_u[u]] for u in UNIVERSE_ORDER
    }
    matched_ood_by_id: dict[int, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        per_t = main_causal["per_universe"][u]["conditions"]["matched"]["per_target"]
        for t_idx, item in enumerate(test_items_by_u[u]):
            matched_ood_by_id[id(item["ghost_graph"])] = dict(per_t[t_idx]["ood_diagnostics"])

    teacher_steps = int(wd_teacher.config.diffusion_steps)
    teacher_mean_direct = float(main_causal["six_universe_means"]["matched_direct"])
    teacher_mean_probe = float(main_causal["six_universe_means"]["matched_probe"])
    teacher_direct_by_u = {
        u: float(main_causal["per_universe"][u]["conditions"]["matched"]["direct_metric"]["mean"])
        for u in UNIVERSE_ORDER
    }
    teacher_probe_by_u = {
        u: float(main_causal["per_universe"][u]["conditions"]["matched"]["probe_metric"]["mean"])
        for u in UNIVERSE_ORDER
    }

    bench_repeats = 2 if quick else 5
    bench_ode_repeats = 4 if quick else 15
    bench_graph = probe_graphs["pendulum"]
    teacher_latency = _benchmark_latency_separated(
        wd_teacher,
        bench_graph,
        steps=teacher_steps,
        guidance_scale=float(wd_teacher.config.guidance_scale),
        n_samples=16,
        repeats=bench_repeats,
        ode_repeats=bench_ode_repeats,
    )

    if wd_student._net is None:
        raise RuntimeError("Student velocity network is None.")

    steps_eval: dict[str, Any] = {}
    all_steps_finite = True
    all_steps_zg = True
    all_steps_repro = True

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
        for p in wd_student._net.parameters():
            p.grad = None
        w_a = wd_student.sample_weights(
            bench_graph, seed=99_100 + s_steps, n_samples=2, steps=s_steps
        )
        w_b = wd_student.sample_weights(
            bench_graph, seed=99_100 + s_steps, n_samples=2, steps=s_steps
        )
        repro_diff = float(np.max(np.abs(w_a - w_b)))
        zg_repro = bool(all(p.grad is None for p in wd_student._net.parameters()))

        lat = _benchmark_latency_separated(
            wd_student,
            bench_graph,
            steps=s_steps,
            guidance_scale=float(wd_student.config.guidance_scale),
            n_samples=16,
            repeats=bench_repeats,
            ode_repeats=bench_ode_repeats,
        )

        st_mean_direct = float(ev["six_universe_mean_direct_metric"])
        st_mean_probe = float(ev["six_universe_mean_probe_metric"])
        ret_direct = (
            float(st_mean_direct / teacher_mean_direct)
            if teacher_mean_direct > 1e-8
            else 0.0
        )
        ret_probe = (
            float(st_mean_probe / teacher_mean_probe)
            if teacher_mean_probe > 1e-8
            else 0.0
        )
        ret_direct_by_u = {
            u: (
                float(ev["per_universe"][u]["direct_metric"]["mean"] / teacher_direct_by_u[u])
                if abs(teacher_direct_by_u[u]) > 1e-8
                else 0.0
            )
            for u in UNIVERSE_ORDER
        }
        ret_probe_by_u = {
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
        nfe_speedup = float(teacher_latency["net_forward_nfe"] / max(lat["net_forward_nfe"], 1))

        step_finite = bool(ev["all_finite"] and np.all(np.isfinite(w_a)))
        step_zg = bool(ev["zero_grad_verified"] and zg_repro)
        step_repro = bool(repro_diff == 0.0)
        all_steps_finite = all_steps_finite and step_finite
        all_steps_zg = all_steps_zg and step_zg
        all_steps_repro = all_steps_repro and step_repro

        steps_eval[f"step_{s_steps}"] = {
            "steps": int(s_steps),
            "six_universe_mean_direct_metric": st_mean_direct,
            "six_universe_mean_probe_metric": st_mean_probe,
            "retention_vs_teacher_direct_mean": ret_direct,
            "retention_vs_teacher_probe_mean": ret_probe,
            "per_universe_direct_metric": {
                u: float(ev["per_universe"][u]["direct_metric"]["mean"]) for u in UNIVERSE_ORDER
            },
            "per_universe_probe_metric": {
                u: float(ev["per_universe"][u]["probe_metric"]["mean"]) for u in UNIVERSE_ORDER
            },
            "per_universe_retention_direct": ret_direct_by_u,
            "per_universe_retention_probe": ret_probe_by_u,
            "latency": lat,
            "e2e_speedup_ratio": e2e_speedup,
            "pure_ode_speedup_ratio": ode_speedup,
            "net_forward_nfe_speedup_ratio": nfe_speedup,
            "all_finite": step_finite,
            "zero_grad_verified": step_zg,
            "same_seed_repro_max_abs_diff": repro_diff,
        }

    return wd_student, {
        "resumed": bool(resumed_student),
        "n_pairs_per_graph": int(n_pairs_per_graph),
        "n_pairs": int(n_pairs),
        "distill_epochs": int(distill_epochs),
        "pair_gen_seconds": gen_elapsed,
        "distill_seconds": distill_elapsed,
        "distill_result": distill_res_dict,
        "student_checkpoint_roundtrip": student_roundtrip,
        "teacher_steps": teacher_steps,
        "teacher_six_universe_mean_direct_metric": teacher_mean_direct,
        "teacher_six_universe_mean_probe_metric": teacher_mean_probe,
        "teacher_latency": teacher_latency,
        "student_steps_eval": steps_eval,
        "all_steps_finite": bool(all_steps_finite),
        "all_steps_zero_grad_verified": bool(all_steps_zg),
        "all_steps_repro_exact": bool(all_steps_repro),
    }


# ---------------------------------------------------------------------------
# 6. Stage 3: 6-Universe 2-Stage Rocket (Track 2A + Anchor OFAT + Track 2B)
# ---------------------------------------------------------------------------


def _make_supervised_loss_fn(universe: str, splits: UniverseSplits):
    if universe in REGRESSION_UNIVERSES:
        def _loss_reg(model: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            y_mean = model.output_head.target_mean.to(device=yb.device, dtype=torch.float32)
            y_std = model.output_head.target_std.to(device=yb.device, dtype=torch.float32)
            yb_norm = (yb.float() - y_mean) / y_std
            out_norm = model.forward_normalized(xb)
            return F.mse_loss(out_norm.float(), yb_norm)

        return _loss_reg

    if universe in ("modular", "group"):
        def _loss_cls(model: LoRATrunkModel, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(model(xb).float(), yb.long())

        return _loss_cls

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
    include_anchor_fields: bool = False,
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
        if include_anchor_fields:
            agg["anchor_loss"] = float(np.mean([r.get("anchor_loss", 0.0) for r in matched_rows]))
            agg["latent_drift_rms"] = float(
                np.mean([r.get("latent_drift_rms", 0.0) for r in matched_rows])
            )
            agg["latent_drift_rms_ghost"] = float(
                np.mean([r.get("latent_drift_rms_ghost", 0.0) for r in matched_rows])
            )
        if universe == "modular":
            agg["f_top5"] = float(np.mean([r.get("f_top5", 0.0) for r in matched_rows]))
        elif universe == "dyck":
            agg["slot_acc"] = float(np.mean([r.get("slot_acc", 0.0) for r in matched_rows]))
            agg["probe_slot_acc"] = float(
                np.mean([r.get("probe_slot_acc", 0.0) for r in matched_rows])
            )
        step_rows.append(agg)

    out: dict[str, Any] = {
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
    if include_anchor_fields:
        out["mean_initial_anchor_loss"] = (
            float(np.mean([r.get("initial_anchor_loss", 0.0) for r in per_target_runs]))
            if per_target_runs
            else 0.0
        )
        out["mean_final_anchor_loss"] = (
            float(np.mean([r.get("final_anchor_loss", 0.0) for r in per_target_runs]))
            if per_target_runs
            else 0.0
        )
        out["mean_final_latent_drift_rms"] = (
            float(step_rows[-1]["latent_drift_rms"]) if step_rows else 0.0
        )
    return out


def _steps_to_reach_threshold(
    trajectory: Sequence[Mapping[str, Any]],
    threshold: float,
    metric_key: str = "direct_metric",
) -> int | None:
    for row in trajectory:
        if float(row[metric_key]) >= threshold:
            return int(row["step"])
    return None


def _metric_at_step(agg: Mapping[str, Any], step_q: int, key: str) -> float:
    for row in agg["trajectory_mean"]:
        if int(row["step"]) == int(step_q):
            return float(row[key])
    raise RuntimeError(f"Missing step {step_q} in trajectory.")


def _run_track2a_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker for one Track 2A labelless Ghost sculpting job."""
    if int(job.get("single_thread", 1)) == 1:
        torch.set_num_threads(1)
    u = str(job["universe"])
    test_seed = int(job["test_seed"])
    t_idx = int(job["t_idx"])
    init_name = str(job["init_name"])
    quick = bool(job["quick"])
    runtime = resolve_runtime(RuntimePrecisionConfig(device=str(job["device"]), use_bf16=False))
    lora_cfg = FixedBasisLoRAConfig.from_dict(job["lora_cfg_dict"])
    splits = build_splits_for_universe(u, test_seed, quick=quick)
    model, _ = build_model_for_universe(
        u,
        splits,
        lora_cfg,
        seed=test_seed,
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

    model.unpack_trunk_weights(w_init)
    z_init_eval = _extract_latent(model, splits.x_eval, runtime).astype(np.float64)
    z_init_ghost = _extract_latent(model, splits.x_ghost, runtime).astype(np.float64)

    def _cb(step_i: int, m: LoRATrunkModel) -> dict[str, Any]:
        ev = _evaluate_trunk_zero_grad(
            u,
            m,
            splits,
            runtime,
            body_id=f"track2a_{init_name}_{u}_t{t_idx}_st{step_i}",
            include_modular_f_top5=(u == "modular"),
            return_z_eval=True,
        )
        z_cur_eval = ev["z_eval"].astype(np.float64)
        z_cur_ghost = _extract_latent(m, splits.x_ghost, runtime).astype(np.float64)
        drift_eval = float(np.sqrt(np.mean((z_cur_eval - z_init_eval) ** 2)))
        drift_ghost = float(np.sqrt(np.mean((z_cur_ghost - z_init_ghost) ** 2)))
        out_cb: dict[str, Any] = {
            "direct_metric": float(ev["direct_metric"]),
            "probe_metric": float(ev["probe_metric"]),
            "effective_rank": float(ev["effective_rank"]),
            "is_collapsed": bool(ev["is_collapsed"]),
            "eval_all_finite": bool(ev["all_finite"]),
            "latent_drift_rms": drift_eval,
            "latent_drift_rms_ghost": drift_ghost,
        }
        if u == "modular":
            out_cb["f_top5"] = float(ev.get("f_top5", 0.0))
        elif u == "dyck":
            out_cb["slot_acc"] = float(ev["slot_acc"])
            out_cb["probe_slot_acc"] = float(ev["probe_slot_acc"])
        return out_cb

    res = sculpt_lora_from_ghost(
        model,
        splits.x_ghost,
        matched_g,
        sculpt_cfg,
        step_callback=_cb,
    )
    post_fp = output_head_fingerprint_sha256(model.output_head)
    rec = res.to_dict()
    rec["test_seed"] = test_seed
    rec["head_fingerprint_unchanged"] = bool(post_fp == expected_head_fp)
    return {
        "key": job["key"],
        "universe": u,
        "t_idx": t_idx,
        "init_name": init_name,
        "latent_anchor_weight": float(sculpt_cfg.latent_anchor_weight),
        "rec": rec,
    }


def _run_track2b_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level worker for one Track 2B few-step supervised TTT job."""
    if int(job.get("single_thread", 1)) == 1:
        torch.set_num_threads(1)
    u = str(job["universe"])
    test_seed = int(job["test_seed"])
    t_idx = int(job["t_idx"])
    init_name = str(job["init_name"])
    quick = bool(job["quick"])
    runtime = resolve_runtime(RuntimePrecisionConfig(device=str(job["device"]), use_bf16=False))
    lora_cfg = FixedBasisLoRAConfig.from_dict(job["lora_cfg_dict"])
    splits = build_splits_for_universe(u, test_seed, quick=quick)
    model, _ = build_model_for_universe(
        u,
        splits,
        lora_cfg,
        seed=test_seed,
        canonical_stats=job["canonical_stats"],
    )
    model = model.to(device=runtime.device)
    model.eval()
    expected_head_fp = output_head_fingerprint_sha256(model.output_head)
    w_init = np.asarray(job["w_init"], dtype=np.float32)

    sup_dict = dict(job["sup_cfg_dict"])
    sup_dict["betas"] = tuple(sup_dict["betas"])
    sup_dict["eval_steps"] = tuple(sup_dict["eval_steps"])
    sup_cfg = LoRASupervisedTTTConfig(**sup_dict)
    loss_fn = _make_supervised_loss_fn(u, splits)

    def _cb(step_i: int, m: LoRATrunkModel) -> dict[str, Any]:
        ev = _evaluate_trunk_zero_grad(
            u,
            m,
            splits,
            runtime,
            body_id=f"track2b_{init_name}_{u}_t{t_idx}_st{step_i}",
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

    model.unpack_trunk_weights(w_init)
    res = adapt_lora_supervised_ttt(
        model,
        splits.x_train,
        splits.y_train,
        loss_fn,
        sup_cfg,
        step_callback=_cb,
    )
    post_fp = output_head_fingerprint_sha256(model.output_head)
    rec = res.to_dict()
    rec["test_seed"] = test_seed
    rec["head_fingerprint_unchanged"] = bool(post_fp == expected_head_fp)
    return {
        "key": job["key"],
        "universe": u,
        "t_idx": t_idx,
        "init_name": init_name,
        "rec": rec,
    }


def _execute_jobs_parallel(
    worker_fn: Any,
    jobs: Sequence[dict[str, Any]],
    *,
    workers: int,
    runtime: ResolvedRuntime,
    executor: ProcessPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    if len(jobs) == 0:
        return []
    prio = {"group": 0, "dyck": 1, "modular": 2, "maze": 3, "lorenz": 4, "pendulum": 5}
    ordered = sorted(
        jobs, key=lambda j: (prio.get(str(j["universe"]), 9), int(j["t_idx"]), str(j["key"]))
    )
    if workers <= 1 or len(ordered) == 1 or runtime.device.type != "cpu":
        return [worker_fn(j) for j in ordered]
    if executor is not None:
        return list(executor.map(worker_fn, ordered))
    with ProcessPoolExecutor(max_workers=min(workers, len(ordered))) as local_ex:
        return list(local_ex.map(worker_fn, ordered))


def _prepare_rocket_initializations(
    *,
    wd_student: ConditionalWeightDiffusion,
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    rewired_deg_by_u: Mapping[str, Sequence[GhostGraph]],
    layer_groups: Sequence[tuple[int, int]],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Sample deterministic shared 5-init LoRA weights per ``(universe, t_idx)``."""
    inits_by_target: dict[tuple[str, int], dict[str, Any]] = {}
    for u_idx, u in enumerate(UNIVERSE_ORDER):
        for t_idx, (t_item, rew_g) in enumerate(zip(test_items_by_u[u], rewired_deg_by_u[u])):
            matched_g: GhostGraph = t_item["ghost_graph"]
            sample_seed = 710_000 + u_idx * 100 + t_idx
            w_reflow4 = wd_student.sample_weights(
                matched_g, seed=sample_seed, steps=4
            ).astype(np.float32)
            w_reflow1 = wd_student.sample_weights(
                matched_g, seed=sample_seed, steps=1
            ).astype(np.float32)
            w_matched_rand = make_matched_l2_random_lora_weights(
                w_reflow4,
                seed=720_000 + u_idx * 100 + t_idx,
                layer_groups=layer_groups,
            )
            w_rewired = wd_student.sample_weights(
                rew_g, seed=730_000 + u_idx * 100 + t_idx, steps=4
            ).astype(np.float32)
            w_zero = np.zeros_like(w_reflow4, dtype=np.float32)
            inits_by_target[(u, t_idx)] = {
                "test_seed": int(t_item["seed"]),
                "matched_ghost_dict": serialize_ghost_graph(matched_g),
                "weights": {
                    "reflow_4step_matched": w_reflow4,
                    "reflow_1step_matched": w_reflow1,
                    "matched_l2_random": w_matched_rand,
                    "rewired_deg": w_rewired,
                    "zero_init": w_zero,
                },
            }
    return inits_by_target


def _run_stage3_track2a(
    *,
    inits_by_target: Mapping[tuple[str, int], Mapping[str, Any]],
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    lora_cfg_dict: Mapping[str, Any],
    canonical_stats: Mapping[str, Mapping[str, Any]],
    quick: bool,
    runtime: ResolvedRuntime,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    ttt_steps = 20 if quick else 100
    eval_steps = (0, 10, 20) if quick else (0, 25, 50, 100)
    primary_anchor_w = 2.0

    primary_cfg = LoRASculptTTTConfig(
        steps=ttt_steps,
        lr=1e-3,
        weight_decay=0.0,
        temperature=0.15,
        soft_norm_c=0.5,
        var_weight=0.0,
        var_target=0.5,
        cov_weight=0.0,
        prox_weight=0.0,
        latent_anchor_weight=primary_anchor_w,
        betas=(0.9, 0.98),
        eps=1e-8,
        grad_clip_norm=2.0,
        eval_steps=eval_steps,
        seed=0,
    )
    ofat_zero_cfg = LoRASculptTTTConfig(
        steps=ttt_steps,
        lr=1e-3,
        weight_decay=0.0,
        temperature=0.15,
        soft_norm_c=0.5,
        var_weight=0.0,
        var_target=0.5,
        cov_weight=0.0,
        prox_weight=0.0,
        latent_anchor_weight=0.0,
        betas=(0.9, 0.98),
        eps=1e-8,
        grad_clip_norm=2.0,
        eval_steps=eval_steps,
        seed=0,
    )

    jobs: list[dict[str, Any]] = []
    for u in UNIVERSE_ORDER:
        for t_idx in range(len(test_items_by_u[u])):
            tgt = inits_by_target[(u, t_idx)]
            for init_name in ROCKET_INIT_NAMES:
                jobs.append(
                    {
                        "key": ("primary", u, t_idx, init_name),
                        "universe": u,
                        "t_idx": t_idx,
                        "test_seed": tgt["test_seed"],
                        "init_name": init_name,
                        "quick": bool(quick),
                        "w_init": tgt["weights"][init_name],
                        "matched_ghost_dict": tgt["matched_ghost_dict"],
                        "lora_cfg_dict": dict(lora_cfg_dict),
                        "canonical_stats": canonical_stats[u],
                        "sculpt_cfg_dict": primary_cfg.to_dict(),
                        "device": str(runtime.device),
                        "single_thread": 1 if (workers > 1 and runtime.device.type == "cpu") else 0,
                    }
                )

    for u in UNIVERSE_ORDER:
        tgt0 = inits_by_target[(u, 0)]
        jobs.append(
            {
                "key": ("ofat_w0", u, 0, "reflow_4step_matched"),
                "universe": u,
                "t_idx": 0,
                "test_seed": tgt0["test_seed"],
                "init_name": "reflow_4step_matched",
                "quick": bool(quick),
                "w_init": tgt0["weights"]["reflow_4step_matched"],
                "matched_ghost_dict": tgt0["matched_ghost_dict"],
                "lora_cfg_dict": dict(lora_cfg_dict),
                "canonical_stats": canonical_stats[u],
                "sculpt_cfg_dict": ofat_zero_cfg.to_dict(),
                "device": str(runtime.device),
                "single_thread": 1 if (workers > 1 and runtime.device.type == "cpu") else 0,
            }
        )

    outputs = _execute_jobs_parallel(
        _run_track2a_worker, jobs, workers=workers, runtime=runtime, executor=executor
    )

    runs_primary: dict[str, dict[str, list[dict[str, Any]]]] = {
        u: {name: [] for name in ROCKET_INIT_NAMES} for u in UNIVERSE_ORDER
    }
    ofat_w0_by_u: dict[str, dict[str, Any]] = {}
    ofat_w2_by_u: dict[str, dict[str, Any]] = {}

    for out in sorted(outputs, key=lambda o: (str(o["key"]), int(o["t_idx"]))):
        tag = out["key"][0]
        u = str(out["universe"])
        if tag == "primary":
            runs_primary[u][str(out["init_name"])].append(out["rec"])
            if int(out["t_idx"]) == 0 and str(out["init_name"]) == "reflow_4step_matched":
                ofat_w2_by_u[u] = out["rec"]
        elif tag == "ofat_w0":
            ofat_w0_by_u[u] = out["rec"]

    per_u: dict[str, Any] = {}
    for u in UNIVERSE_ORDER:
        agg_inits = {
            name: _aggregate_ttt_trajectories(
                runs_primary[u][name], eval_steps, universe=u, include_anchor_fields=True
            )
            for name in ROCKET_INIT_NAMES
        }
        r4 = agg_inits["reflow_4step_matched"]
        ml = agg_inits["matched_l2_random"]
        rw = agg_inits["rewired_deg"]
        r4_d0 = _metric_at_step(r4, 0, "direct_metric")
        r4_df = _metric_at_step(r4, ttt_steps, "direct_metric")
        r4_p0 = _metric_at_step(r4, 0, "probe_metric")
        r4_pf = _metric_at_step(r4, ttt_steps, "probe_metric")
        ml_df = _metric_at_step(ml, ttt_steps, "direct_metric")
        ml_pf = _metric_at_step(ml, ttt_steps, "probe_metric")
        rw_df = _metric_at_step(rw, ttt_steps, "direct_metric")
        rw_pf = _metric_at_step(rw, ttt_steps, "probe_metric")
        any_col = any(
            any(bool(row["is_collapsed_any"]) for row in agg_inits[nm]["trajectory_mean"])
            for nm in ROCKET_INIT_NAMES
        )
        per_u[u] = {
            "inits": agg_inits,
            "any_collapsed": bool(any_col),
            "all_finite": bool(all(agg_inits[nm]["all_finite"] for nm in ROCKET_INIT_NAMES)),
            "max_frozen_non_lora_diff": float(
                max(agg_inits[nm]["max_frozen_non_lora_diff"] for nm in ROCKET_INIT_NAMES)
            ),
            "all_head_fingerprints_unchanged": bool(
                all(agg_inits[nm]["all_head_fingerprints_unchanged"] for nm in ROCKET_INIT_NAMES)
            ),
            "reflow_4step_step0_direct": r4_d0,
            "reflow_4step_final_direct": r4_df,
            "reflow_4step_direct_delta": float(r4_df - r4_d0),
            "reflow_4step_step0_probe": r4_p0,
            "reflow_4step_final_probe": r4_pf,
            "reflow_4step_probe_delta": float(r4_pf - r4_p0),
            "matched_l2_random_final_direct": ml_df,
            "matched_l2_random_final_probe": ml_pf,
            "rewired_deg_final_direct": rw_df,
            "rewired_deg_final_probe": rw_pf,
        }

    ofat_summary_by_w: dict[str, Any] = {}
    for w_label, w_val, rec_map in (
        ("0.00", 0.0, ofat_w0_by_u),
        ("2.00", 2.0, ofat_w2_by_u),
    ):
        ofat_u: dict[str, Any] = {}
        reg_drops: list[float] = []
        drifts: list[float] = []
        w_fin = True
        w_max_fr = 0.0
        w_fp_ok = True
        w_any_col = False
        for u in UNIVERSE_ORDER:
            agg = _aggregate_ttt_trajectories(
                [rec_map[u]], eval_steps, universe=u, include_anchor_fields=True
            )
            d0 = _metric_at_step(agg, 0, "direct_metric")
            df = _metric_at_step(agg, ttt_steps, "direct_metric")
            p0 = _metric_at_step(agg, 0, "probe_metric")
            pf = _metric_at_step(agg, ttt_steps, "probe_metric")
            col_u = any(bool(row["is_collapsed_any"]) for row in agg["trajectory_mean"])
            drift_f = float(agg["mean_final_latent_drift_rms"])
            if u in REGRESSION_UNIVERSES:
                reg_drops.append(float(d0 - df))
            drifts.append(drift_f)
            w_fin = w_fin and bool(agg["all_finite"])
            w_max_fr = max(w_max_fr, float(agg["max_frozen_non_lora_diff"]))
            w_fp_ok = w_fp_ok and bool(agg["all_head_fingerprints_unchanged"])
            w_any_col = w_any_col or col_u
            ofat_u[u] = {
                "step0_direct": d0,
                "final_direct": df,
                "direct_delta": float(df - d0),
                "step0_probe": p0,
                "final_probe": pf,
                "probe_delta": float(pf - p0),
                "final_latent_drift_rms": drift_f,
                "is_collapsed_any": col_u,
                "all_finite": bool(agg["all_finite"]),
                "max_frozen_non_lora_diff": float(agg["max_frozen_non_lora_diff"]),
                "all_head_fingerprints_unchanged": bool(agg["all_head_fingerprints_unchanged"]),
            }
        ofat_summary_by_w[w_label] = {
            "latent_anchor_weight": float(w_val),
            "test_seed": int(test_items_by_u[UNIVERSE_ORDER[0]][0]["seed"]),
            "regression_universes": list(REGRESSION_UNIVERSES),
            "regression_mean_direct_drop": float(np.mean(reg_drops)),
            "six_universe_mean_latent_drift_rms": float(np.mean(drifts)),
            "all_finite": w_fin,
            "max_frozen_non_lora_diff": w_max_fr,
            "all_head_fingerprints_unchanged": w_fp_ok,
            "any_collapsed": w_any_col,
            "per_universe": ofat_u,
        }

    drop_0 = float(ofat_summary_by_w["0.00"]["regression_mean_direct_drop"])
    drop_2 = float(ofat_summary_by_w["2.00"]["regression_mean_direct_drop"])
    reduction_ratio = float((drop_0 - drop_2) / drop_0) if drop_0 > 1e-12 else 0.0

    return {
        "ttt_steps": int(ttt_steps),
        "eval_steps": list(eval_steps),
        "primary_latent_anchor_weight": float(primary_anchor_w),
        "track2a_config": primary_cfg.to_dict(),
        "per_universe": per_u,
        "anchor_weight_ofat": {
            "test_seed": int(test_items_by_u[UNIVERSE_ORDER[0]][0]["seed"]),
            "by_weight": ofat_summary_by_w,
            "regression_drop_w0": drop_0,
            "regression_drop_w2": drop_2,
            "regression_drop_reduction_ratio": reduction_ratio,
        },
    }


def _run_stage3_track2b(
    *,
    inits_by_target: Mapping[tuple[str, int], Mapping[str, Any]],
    test_items_by_u: Mapping[str, Sequence[dict[str, Any]]],
    lora_cfg_dict: Mapping[str, Any],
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
    for u in UNIVERSE_ORDER:
        for t_idx in range(len(test_items_by_u[u])):
            tgt = inits_by_target[(u, t_idx)]
            for init_name in ROCKET_INIT_NAMES:
                jobs.append(
                    {
                        "key": ("track2b", u, t_idx, init_name),
                        "universe": u,
                        "t_idx": t_idx,
                        "test_seed": tgt["test_seed"],
                        "init_name": init_name,
                        "quick": bool(quick),
                        "w_init": tgt["weights"][init_name],
                        "lora_cfg_dict": dict(lora_cfg_dict),
                        "canonical_stats": canonical_stats[u],
                        "sup_cfg_dict": sup_cfg.to_dict(),
                        "device": str(runtime.device),
                        "single_thread": 1 if (workers > 1 and runtime.device.type == "cpu") else 0,
                    }
                )

    outputs = _execute_jobs_parallel(
        _run_track2b_worker, jobs, workers=workers, runtime=runtime, executor=executor
    )
    runs_2b: dict[str, dict[str, list[dict[str, Any]]]] = {
        u: {name: [] for name in ROCKET_INIT_NAMES} for u in UNIVERSE_ORDER
    }
    for out in sorted(
        outputs, key=lambda o: (str(o["universe"]), int(o["t_idx"]), str(o["init_name"]))
    ):
        runs_2b[str(out["universe"])][str(out["init_name"])].append(out["rec"])

    by_u: dict[str, Any] = {}
    for u in UNIVERSE_ORDER:
        agg_2b = {
            name: _aggregate_ttt_trajectories(
                runs_2b[u][name], eval_steps, universe=u, include_anchor_fields=False
            )
            for name in ROCKET_INIT_NAMES
        }
        r4_0 = _metric_at_step(agg_2b["reflow_4step_matched"], 0, "direct_metric")
        r4_mid = _metric_at_step(agg_2b["reflow_4step_matched"], mid_step, "direct_metric")
        r4_fin = _metric_at_step(agg_2b["reflow_4step_matched"], final_step, "direct_metric")
        r1_0 = _metric_at_step(agg_2b["reflow_1step_matched"], 0, "direct_metric")
        r1_mid = _metric_at_step(agg_2b["reflow_1step_matched"], mid_step, "direct_metric")
        r1_fin = _metric_at_step(agg_2b["reflow_1step_matched"], final_step, "direct_metric")
        ml_mid = _metric_at_step(agg_2b["matched_l2_random"], mid_step, "direct_metric")
        ml_fin = _metric_at_step(agg_2b["matched_l2_random"], final_step, "direct_metric")
        rw_mid = _metric_at_step(agg_2b["rewired_deg"], mid_step, "direct_metric")
        rw_fin = _metric_at_step(agg_2b["rewired_deg"], final_step, "direct_metric")

        ctrl_ml_step = _steps_to_reach_threshold(
            agg_2b["matched_l2_random"]["trajectory_mean"], r4_mid, "direct_metric"
        )
        ctrl_rw_step = _steps_to_reach_threshold(
            agg_2b["rewired_deg"]["trajectory_mean"], r4_mid, "direct_metric"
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

        deltas: dict[str, Any] = {
            "mid_step": int(mid_step),
            "final_step": int(final_step),
            "reflow4_step0_direct": float(r4_0),
            "reflow4_mid_direct": float(r4_mid),
            "reflow4_final_direct": float(r4_fin),
            "reflow1_step0_direct": float(r1_0),
            "reflow1_mid_direct": float(r1_mid),
            "reflow1_final_direct": float(r1_fin),
            "matched_l2_random_mid_direct": float(ml_mid),
            "matched_l2_random_final_direct": float(ml_fin),
            "rewired_deg_mid_direct": float(rw_mid),
            "rewired_deg_final_direct": float(rw_fin),
            "reflow4_gain_step0_to_final": float(r4_fin - r4_0),
            "reflow1_gain_step0_to_final": float(r1_fin - r1_0),
            "mid_reflow4_minus_matched_l2_random": float(r4_mid - ml_mid),
            "mid_reflow4_minus_rewired_deg": float(r4_mid - rw_mid),
            "final_reflow4_minus_matched_l2_random": float(r4_fin - ml_fin),
            "final_reflow4_minus_rewired_deg": float(r4_fin - rw_fin),
            "mid_reflow1_minus_matched_l2_random": float(r1_mid - ml_mid),
            "mid_reflow1_minus_rewired_deg": float(r1_mid - rw_mid),
            "final_reflow1_minus_matched_l2_random": float(r1_fin - ml_fin),
            "final_reflow1_minus_rewired_deg": float(r1_fin - rw_fin),
            "matched_l2_random_step_to_match_reflow4_mid": ctrl_ml_step,
            "rewired_deg_step_to_match_reflow4_mid": ctrl_rw_step,
            "speedup_vs_matched_l2_random": speedup_vs_ml,
            "speedup_vs_rewired": speedup_vs_rw,
        }
        if u == "modular":
            r4_0_f5 = _metric_at_step(agg_2b["reflow_4step_matched"], 0, "f_top5")
            r4_fin_f5 = _metric_at_step(agg_2b["reflow_4step_matched"], final_step, "f_top5")
            ml_fin_f5 = _metric_at_step(agg_2b["matched_l2_random"], final_step, "f_top5")
            rw_fin_f5 = _metric_at_step(agg_2b["rewired_deg"], final_step, "f_top5")
            deltas["reflow4_step0_f_top5"] = float(r4_0_f5)
            deltas["reflow4_final_f_top5"] = float(r4_fin_f5)
            deltas["reflow4_f_top5_gain"] = float(r4_fin_f5 - r4_0_f5)
            deltas["final_reflow4_f_top5_minus_matched_l2_random"] = float(r4_fin_f5 - ml_fin_f5)
            deltas["final_reflow4_f_top5_minus_rewired_deg"] = float(r4_fin_f5 - rw_fin_f5)
        elif u == "dyck":
            deltas["reflow4_step0_slot_acc"] = _metric_at_step(
                agg_2b["reflow_4step_matched"], 0, "slot_acc"
            )
            deltas["reflow4_final_slot_acc"] = _metric_at_step(
                agg_2b["reflow_4step_matched"], final_step, "slot_acc"
            )

        by_u[u] = {
            "inits": agg_2b,
            "summary_deltas": deltas,
        }

    return {
        "ttt_steps": int(ttt_steps),
        "eval_steps": list(eval_steps),
        "mid_step": int(mid_step),
        "final_step": int(final_step),
        "track2b_config": sup_cfg.to_dict(),
        "per_universe": by_u,
    }


# ---------------------------------------------------------------------------
# 7. AST Self-Check, Aggregation & Stage 4 Mechanical Gates (S3B-G1..G5)
# ---------------------------------------------------------------------------


def _run_ast_self_check() -> dict[str, Any]:
    genesis_dir = _REPO_ROOT / "src" / "ghost" / "genesis"
    checked_genesis = ("canonical_corpus.py", "lora_ttt.py", "lora_trunk.py", "weight_diffusion.py")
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
) -> dict[str, Any]:
    by_u: dict[str, list[Mapping[str, Any]]] = {u: [] for u in UNIVERSE_ORDER}
    for r in records:
        by_u[str(r["universe"])].append(r)

    per_u: dict[str, Any] = {}
    for u, recs in by_u.items():
        head_fps = sorted({str(r["head_fingerprint_sha256"]) for r in recs})
        entry: dict[str, Any] = {
            "n_trunks": len(recs),
            "seeds": [int(r["seed"]) for r in recs],
            "anchored_scale": recs[0]["anchored_scale"] if recs else None,
            "head_basis": recs[0]["head_basis"] if recs else None,
            "head_shape_ratio": recs[0]["head_shape_ratio"] if recs else None,
            "direct_metric_name": _primary_direct_metric_name(u),
            "probe_metric_name": _primary_probe_metric_name(u),
            "mean_direct_metric": float(np.mean([r["direct_metric"] for r in recs])),
            "std_direct_metric": float(np.std([r["direct_metric"] for r in recs], ddof=0)),
            "mean_probe_metric": float(np.mean([r["probe_metric"] for r in recs])),
            "std_probe_metric": float(np.std([r["probe_metric"] for r in recs], ddof=0)),
            "mean_random_direct_metric": float(
                np.mean([r["random_direct_metric"] for r in recs])
            ),
            "mean_random_probe_metric": float(
                np.mean([r["random_probe_metric"] for r in recs])
            ),
            "mean_final_lora_l2": float(np.mean([r["final_lora_l2"] for r in recs])),
            "std_final_lora_l2": float(np.std([r["final_lora_l2"] for r in recs], ddof=0)),
            "mean_effective_rank": float(np.mean([r["effective_rank"] for r in recs])),
            "any_collapsed": bool(any(r["is_collapsed"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "all_oracle_gt_random": bool(all(r["oracle_gt_random"] for r in recs)),
            "max_adapter_frozen_diff": float(max(r["adapter_frozen_max_abs_diff"] for r in recs)),
            "max_backbone_frozen_diff": float(max(r["backbone_frozen_max_abs_diff"] for r in recs)),
            "max_head_frozen_diff": float(max(r["head_frozen_max_abs_diff"] for r in recs)),
            "max_frozen_non_lora_diff": float(
                max(r["frozen_non_lora_max_abs_diff"] for r in recs)
            ),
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
            t90_vals = [r.get("t90") for r in recs if r.get("t90") is not None]
            post_vals = [
                r.get("min_post_t90_val_acc")
                for r in recs
                if r.get("min_post_t90_val_acc") is not None
            ]
            entry["mean_f_top5"] = float(np.mean([r.get("f_top5", 0.0) for r in recs]))
            entry["std_f_top5"] = float(np.std([r.get("f_top5", 0.0) for r in recs], ddof=0))
            entry["t90_per_seed"] = [r.get("t90") for r in recs]
            entry["mean_t90"] = float(np.mean(t90_vals)) if t90_vals else None
            entry["mean_peak_val_acc"] = float(np.mean([r.get("peak_val_acc", 0.0) for r in recs]))
            entry["min_post_t90_val_acc"] = float(min(post_vals)) if post_vals else None
        elif u == "dyck":
            entry["mean_slot_acc"] = float(np.mean([r.get("slot_acc", 0.0) for r in recs]))
            entry["mean_probe_slot_acc"] = float(
                np.mean([r.get("probe_slot_acc", 0.0) for r in recs])
            )
        elif u == "group":
            entry["max_string_overlap_rate"] = float(
                max(r.get("w6_string_overlap_rate", 0.0) for r in recs)
            )
        per_u[u] = entry

    all_frozen_ok = bool(
        all(
            per_u[u]["all_backbone_fp_matched"]
            and per_u[u]["max_adapter_frozen_diff"] == 0.0
            and per_u[u]["max_backbone_frozen_diff"] == 0.0
            and per_u[u]["max_head_frozen_diff"] == 0.0
            and per_u[u]["max_frozen_non_lora_diff"] == 0.0
            and per_u[u]["single_shared_head_fingerprint"]
            and per_u[u]["all_head_fp_unchanged"]
            for u in UNIVERSE_ORDER
        )
    )
    return {
        "head_mode": "anchored_harmonic",
        "head_basis": "harmonic",
        "n_total_trunks": len(records),
        "all_frozen_exact": all_frozen_ok,
        "all_finite": bool(all(per_u[u]["all_finite"] for u in UNIVERSE_ORDER)),
        "all_oracle_gt_random": bool(all(per_u[u]["all_oracle_gt_random"] for u in UNIVERSE_ORDER)),
        "max_frozen_non_lora_diff": float(
            max(per_u[u]["max_frozen_non_lora_diff"] for u in UNIVERSE_ORDER)
        ),
        "per_universe": per_u,
        "runs": list(records),
    }


def evaluate_s3b_gates(
    summary: Mapping[str, Any],
    *,
    thresholds: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pure, honest evaluator for pre-registered gates ``S3B-G1..G5`` (never relaxes thresholds)."""
    th = copy.deepcopy(DEFAULT_S3B_GATE_THRESHOLDS)
    if thresholds is not None:
        for gk, gv in thresholds.items():
            if gk in th:
                th[gk].update(dict(gv))

    ast_check = summary["ast_self_check"]
    trainable_param_count = int(summary["trainable_param_count"])
    n_layer_groups = int(summary["n_layer_groups"])

    s1 = summary["stage1_primary"]
    s1_all = s1["all_trunks_summary"]
    s1_corpus = s1["corpus_summary"]
    s1_interp = s1["interpolation"]

    s2 = summary["stage2_wd_reflow"]
    s2_svd = s2["joint_6w_svd_comparison"]
    s2_teacher_rt = s2["teacher_checkpoint_roundtrip"]
    s2_causal = s2["causal_evaluation"]
    s2_ood = s2["ofat_cond_ood_decay"]
    s2_reflow = s2["reflow"]
    s2_student_rt = s2_reflow["student_checkpoint_roundtrip"]

    s3 = summary["stage3_rocket"]
    s3_2a = s3["track2a_labelless_sculpt"]
    s3_2b = s3["track2b_supervised_ttt"]

    # ------------------------------------------------------------------
    # S3B-G1: Contract + Corpus + 24 Causal Controls
    # ------------------------------------------------------------------
    th1 = th["S3B-G1"]
    s1_frozen_max = float(s1_all["max_frozen_non_lora_diff"])
    teacher_rt_diff = float(s2_teacher_rt["max_abs_diff"])
    student_rt_diff = float(s2_student_rt["max_abs_diff"])
    w6_corp = s1_corpus["per_universe"]["group"]
    w6_direct = float(w6_corp["mean_direct_metric"])
    w6_probe = float(w6_corp["mean_probe_metric"])
    w6_rand_probe = float(w6_corp["mean_random_probe_metric"])
    d_wins = s2_causal["direct_win_counts"]
    p_wins = s2_causal["probe_win_counts"]
    matched_6w_direct = float(s2_causal["six_universe_means"]["matched_direct"])
    matched_6w_probe = float(s2_causal["six_universe_means"]["matched_probe"])

    s3_2a_frozen_max = max(
        (float(s3_2a["per_universe"][u]["max_frozen_non_lora_diff"]) for u in UNIVERSE_ORDER),
        default=0.0,
    )
    s3_2b_frozen_max = max(
        (
            float(s3_2b["per_universe"][u]["inits"][nm]["max_frozen_non_lora_diff"])
            for u in UNIVERSE_ORDER
            for nm in ROCKET_INIT_NAMES
        ),
        default=0.0,
    )
    all_finite_global = bool(
        s1_all["all_finite"]
        and s1_interp["all_finite"]
        and s2_causal["all_finite"]
        and s2_ood["all_finite"]
        and s2_reflow["all_steps_finite"]
        and all(bool(s3_2a["per_universe"][u]["all_finite"]) for u in UNIVERSE_ORDER)
        and all(
            bool(s3_2b["per_universe"][u]["inits"][nm]["all_finite"])
            for u in UNIVERSE_ORDER
            for nm in ROCKET_INIT_NAMES
        )
    )

    g1_bools = {
        "ast_zero_bare_asserts_and_inv1": bool(
            int(ast_check["bare_assert_count"]) == 0 and len(ast_check["inv1_violations"]) == 0
        ),
        "canonical_params_and_groups_exact": bool(
            trainable_param_count == EXPECTED_TRAINABLE_PARAMS
            and n_layer_groups == EXPECTED_LAYER_GROUPS
        ),
        "all_finite_everywhere": all_finite_global,
        "frozen_non_lora_max_abs_diff_eq_0": bool(
            s1_frozen_max == float(th1["frozen_non_lora_max_abs_diff_eq"])
            and bool(s1_all["all_frozen_exact"])
            and s3_2a_frozen_max == float(th1["frozen_non_lora_max_abs_diff_eq"])
            and s3_2b_frozen_max == float(th1["frozen_non_lora_max_abs_diff_eq"])
        ),
        "v3_safetensors_roundtrip_max_abs_diff_eq_0": bool(
            bool(s2_teacher_rt["is_v3_format"])
            and bool(s2_teacher_rt["config_matched"])
            and teacher_rt_diff == float(th1["v3_safetensors_roundtrip_max_abs_diff_eq"])
            and bool(s2_student_rt["is_v3_format"])
            and bool(s2_student_rt["config_matched"])
            and student_rt_diff == float(th1["v3_safetensors_roundtrip_max_abs_diff_eq"])
        ),
        "w6_corpus_direct_acc_ge_min": bool(w6_direct >= float(th1["min_w6_corpus_direct_acc"])),
        "w6_corpus_probe_acc_ge_min_and_5x_random": bool(
            w6_probe >= float(th1["min_w6_corpus_probe_acc"])
            and w6_probe >= float(th1["min_w6_probe_vs_random_ratio"]) * w6_rand_probe
        ),
        "direct_wins_of_24_ge_min": bool(
            int(d_wins["total_wins"]) >= int(th1["min_direct_wins_of_24"])
        ),
        "probe_wins_of_24_ge_min": bool(
            int(p_wins["total_wins"]) >= int(th1["min_probe_wins_of_24"])
        ),
        "matched_6w_mean_direct_ge_min": bool(
            matched_6w_direct >= float(th1["min_6w_matched_direct"])
        ),
        "matched_6w_mean_probe_ge_min": bool(
            matched_6w_probe >= float(th1["min_6w_matched_probe"])
        ),
    }
    g1_pass = bool(all(g1_bools.values()))
    g1_details: dict[str, Any] = dict(g1_bools)
    g1_details.update(
        {
            "s1_frozen_non_lora_max_abs_diff": s1_frozen_max,
            "teacher_roundtrip_max_abs_diff": teacher_rt_diff,
            "student_roundtrip_max_abs_diff": student_rt_diff,
            "w6_corpus_direct_acc": w6_direct,
            "w6_corpus_probe_acc": w6_probe,
            "w6_random_probe_acc": w6_rand_probe,
            "direct_total_wins": int(d_wins["total_wins"]),
            "probe_total_wins": int(p_wins["total_wins"]),
            "matched_6w_mean_direct": matched_6w_direct,
            "matched_6w_mean_probe": matched_6w_probe,
        }
    )

    # ------------------------------------------------------------------
    # S3B-G2: norm_decoupled_group SVD Retention & L2 Balance
    # ------------------------------------------------------------------
    th2 = th["S3B-G2"]
    nd_min_ret = float(s2_svd["modes"]["norm_decoupled_group"]["min_domain_energy_retention"])
    cz_min_ret = float(s2_svd["modes"]["coord_zscore"]["min_domain_energy_retention"])
    dir_l2_ratio = float(s2_svd["dir_l2_ratio"])

    g2_bools = {
        "norm_decoupled_min_domain_retention_ge_min": bool(
            nd_min_ret >= float(th2["min_norm_decoupled_domain_retention"])
        ),
        "norm_decoupled_outperforms_coord_zscore": bool(
            (not bool(th2["require_outperforms_coord_zscore"])) or (nd_min_ret > cz_min_ret)
        ),
        "dir_l2_ratio_le_max": bool(dir_l2_ratio <= float(th2["max_dir_l2_ratio"])),
    }
    g2_pass = bool(all(g2_bools.values()))
    g2_details: dict[str, Any] = dict(g2_bools)
    g2_details.update(
        {
            "norm_decoupled_min_domain_energy_retention": nd_min_ret,
            "coord_zscore_min_domain_energy_retention": cz_min_ret,
            "dir_l2_ratio": dir_l2_ratio,
        }
    )

    # ------------------------------------------------------------------
    # S3B-G3: 1-4 Step Reflow & Exact v3 Safetensors Roundtrip
    # ------------------------------------------------------------------
    th3 = th["S3B-G3"]
    step1 = s2_reflow["student_steps_eval"]["step_1"]
    step4 = s2_reflow["student_steps_eval"]["step_4"]
    r1_ret = float(step1["retention_vs_teacher_direct_mean"])
    r4_ret = float(step4["retention_vs_teacher_direct_mean"])
    r1_spd = float(step1["pure_ode_speedup_ratio"])
    r4_spd = float(step4["pure_ode_speedup_ratio"])
    teacher_direct = float(s2_reflow["teacher_six_universe_mean_direct_metric"])

    g3_bools = {
        "teacher_direct_gt_0": bool(teacher_direct > 0.0),
        "reflow_1step_direct_retention_ge_min": bool(
            teacher_direct > 0.0 and r1_ret >= float(th3["min_1step_direct_retention"])
        ),
        "reflow_4step_direct_retention_ge_min": bool(
            teacher_direct > 0.0 and r4_ret >= float(th3["min_4step_direct_retention"])
        ),
        "reflow_1step_pure_ode_speedup_ge_min": bool(
            r1_spd >= float(th3["min_1step_pure_ode_speedup"])
        ),
        "reflow_4step_pure_ode_speedup_ge_min": bool(
            r4_spd >= float(th3["min_4step_pure_ode_speedup"])
        ),
        "v3_safetensors_roundtrip_exact": bool(
            bool(s2_teacher_rt["is_v3_format"])
            and bool(s2_teacher_rt["config_matched"])
            and teacher_rt_diff == float(th3["v3_safetensors_roundtrip_max_abs_diff_eq"])
            and bool(s2_student_rt["is_v3_format"])
            and bool(s2_student_rt["config_matched"])
            and student_rt_diff == float(th3["v3_safetensors_roundtrip_max_abs_diff_eq"])
        ),
        "reflow_all_steps_finite_zg_repro": bool(
            bool(s2_reflow["all_steps_finite"])
            and bool(s2_reflow["all_steps_zero_grad_verified"])
            and bool(s2_reflow["all_steps_repro_exact"])
        ),
    }
    g3_pass = bool(all(g3_bools.values()))
    g3_details: dict[str, Any] = dict(g3_bools)
    g3_details.update(
        {
            "step1_direct_retention": r1_ret,
            "step4_direct_retention": r4_ret,
            "step1_pure_ode_speedup": r1_spd,
            "step4_pure_ode_speedup": r4_spd,
            "teacher_roundtrip_max_abs_diff": teacher_rt_diff,
            "student_roundtrip_max_abs_diff": student_rt_diff,
        }
    )

    # ------------------------------------------------------------------
    # S3B-G4: OOD Gate & In-Domain Bit-Invariance
    # ------------------------------------------------------------------
    th4 = th["S3B-G4"]
    in_dom_diff = float(s2_ood["in_domain_max_abs_diff"])
    n_in_dom_worlds = int(s2_ood["n_in_domain_worlds_checked"])
    mean_rew_ood_gate = float(s2_ood["mean_rewired_ood_gate"])

    g4_bools = {
        "in_domain_max_abs_diff_eq_0": bool(
            in_dom_diff == float(th4["in_domain_max_abs_diff_eq"])
        ),
        "all_6_worlds_in_domain_checked": bool(
            n_in_dom_worlds >= int(th4["min_in_domain_worlds_checked"])
        ),
        "mean_rewired_ood_gate_le_max": bool(
            mean_rew_ood_gate <= float(th4["max_rewired_ood_gate"])
        ),
    }
    g4_pass = bool(all(g4_bools.values()))
    g4_details: dict[str, Any] = dict(g4_bools)
    g4_details.update(
        {
            "in_domain_max_abs_diff": in_dom_diff,
            "n_in_domain_worlds_checked": n_in_dom_worlds,
            "mean_rewired_ood_gate": mean_rew_ood_gate,
        }
    )

    # ------------------------------------------------------------------
    # S3B-G5: Track 2A + Track 2B 2-Stage Rocket
    # ------------------------------------------------------------------
    th5 = th["S3B-G5"]
    wins_2b_by_u: dict[str, bool] = {}
    for u in UNIVERSE_ORDER:
        sd = s3_2b["per_universe"][u]["summary_deltas"]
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
    t2a_all_u_clean = bool(
        all(
            bool(s3_2a["per_universe"][u]["all_finite"])
            and float(s3_2a["per_universe"][u]["max_frozen_non_lora_diff"])
            == float(th5["track2a_frozen_max_abs_diff_eq"])
            and bool(s3_2a["per_universe"][u]["all_head_fingerprints_unchanged"])
            and (not bool(s3_2a["per_universe"][u]["any_collapsed"]))
            for u in UNIVERSE_ORDER
        )
    )
    t2b_all_u_clean = bool(
        all(
            bool(s3_2b["per_universe"][u]["inits"][nm]["all_finite"])
            and float(s3_2b["per_universe"][u]["inits"][nm]["max_frozen_non_lora_diff"])
            == float(th5["track2b_frozen_max_abs_diff_eq"])
            and bool(s3_2b["per_universe"][u]["inits"][nm]["all_head_fingerprints_unchanged"])
            for u in UNIVERSE_ORDER
            for nm in ROCKET_INIT_NAMES
        )
    )

    g5_bools = {
        "track2b_worlds_beating_both_controls_ge_min": bool(
            n_2b_wins >= int(th5["min_track2b_worlds_beating_both_controls_of_6"])
        ),
        "track2a_frozen_exact_finite_no_collapse": t2a_all_u_clean,
        "track2b_frozen_exact_finite": t2b_all_u_clean,
    }
    g5_pass = bool(all(g5_bools.values()))
    g5_details: dict[str, Any] = dict(g5_bools)
    g5_details.update(
        {
            "track2b_worlds_beating_both_controls": int(n_2b_wins),
            "track2b_wins_by_universe": wins_2b_by_u,
            "track2a_frozen_max_abs_diff": s3_2a_frozen_max,
            "track2b_frozen_max_abs_diff": s3_2b_frozen_max,
        }
    )

    gates = {
        "S3B-G1": "PASS" if g1_pass else "FAIL",
        "S3B-G2": "PASS" if g2_pass else "FAIL",
        "S3B-G3": "PASS" if g3_pass else "FAIL",
        "S3B-G4": "PASS" if g4_pass else "FAIL",
        "S3B-G5": "PASS" if g5_pass else "FAIL",
    }
    n_passed = sum(1 for v in gates.values() if v == "PASS")
    overall = "PASS" if n_passed == 5 else ("PARTIAL" if n_passed > 0 else "FAIL")
    return {
        "gates": gates,
        "gate_details": {
            "S3B-G1": g1_details,
            "S3B-G2": g2_details,
            "S3B-G3": g3_details,
            "S3B-G4": g4_details,
            "S3B-G5": g5_details,
        },
        "gate_thresholds": th,
        "n_passed": int(n_passed),
        "n_total": 5,
        "overall_status": overall,
    }


# ---------------------------------------------------------------------------
# 8. Main 4-Stage Orchestration & CLI
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    output_dir: str | Path = "/tmp/exp16_6world_lora_wd",
    quick: bool = False,
    device: str = "auto",
    bf16: bool = False,
    resume: bool = False,
    allow_artifacts_output: bool = False,
    workers: int = 0,
) -> dict[str, Any]:
    """Execute Batch 3B-B 6-world Harmonic Anchored LoRA-WD & 2-Stage Rocket pipeline."""
    out_dir = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    models_dir = out_dir / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    bf16_flag = bool(bf16)
    runtime_cfg = RuntimePrecisionConfig(device=device, use_bf16=bf16_flag)
    runtime = resolve_runtime(runtime_cfg)

    if workers < 0:
        raise ValueError(f"--workers must be >= 0 (got {workers}).")
    if runtime.device.type != "cpu":
        resolved_workers = 1
    elif workers == 0:
        resolved_workers = min(4 if quick else 6, max(1, (os.cpu_count() or 2) // 2))
    else:
        resolved_workers = int(workers)

    lora_cfg = make_canonical_lora_config()
    lora_cfg_dict = lora_cfg.to_dict()
    latent_dim = lora_cfg.backbone_config.latent_dim
    ref_trunk = FixedBasisLoRATrunk(lora_cfg)
    canonical_backbone_fp = ref_trunk.backbone_fingerprint_sha256()
    trainable_params = int(ref_trunk.build_manifest().total_params)
    layer_groups = ref_trunk.layer_group_slices()
    if trainable_params != EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            f"Unexpected trainable param count: {trainable_params} != {EXPECTED_TRAINABLE_PARAMS}."
        )

    corpus_seeds = CORPUS_SEEDS_QUICK if quick else CORPUS_SEEDS_FULL
    test_seeds = TEST_SEEDS_QUICK if quick else TEST_SEEDS_FULL
    n_eval_samples = 2 if quick else 4

    recipes = {u: build_training_recipe(u, quick=quick) for u in UNIVERSE_ORDER}
    canonical_stats = compute_canonical_train_stats(UNIVERSE_ORDER, ref_seed=0, quick=quick)
    ast_check = _run_ast_self_check()

    shape_ratio_table: dict[str, dict[str, Any]] = {}
    for u in UNIVERSE_ORDER:
        sp0 = build_splits_for_universe(u, 0, quick=quick)
        out_dim = int(sp0.extra["output_dim"])
        sc = anchored_scale(out_dim, latent_dim)
        shape_ratio_table[u] = {
            "output_dim": out_dim,
            "latent_dim": int(latent_dim),
            "shape_ratio": float(out_dim / latent_dim),
            "anchored_scale": float(sc),
        }

    # Full production spec metadata (always recorded for 6W x 15 = 90 contract verification)
    full_plan_spec = {
        "universes": list(UNIVERSE_ORDER),
        "n_universes": len(UNIVERSE_ORDER),
        "corpus_seeds_full": list(CORPUS_SEEDS_FULL),
        "test_seeds_full": list(TEST_SEEDS_FULL),
        "n_corpus_trunks_full": len(UNIVERSE_ORDER) * len(CORPUS_SEEDS_FULL),
        "n_target_trunks_full": len(UNIVERSE_ORDER) * len(TEST_SEEDS_FULL),
        "n_total_trunks_full": len(UNIVERSE_ORDER)
        * (len(CORPUS_SEEDS_FULL) + len(TEST_SEEDS_FULL)),
        "w6_locked_regime": dict(W6_LOCKED_REGIME),
    }

    print(
        f"[exp16_6world_lora_wd] mode={'quick' if quick else 'full'} "
        f"device={runtime.device} amp={runtime.amp_enabled} resume={resume} "
        f"workers={resolved_workers} corpus={len(UNIVERSE_ORDER) * len(corpus_seeds)} "
        f"test={len(UNIVERSE_ORDER) * len(test_seeds)} params={trainable_params}",
        flush=True,
    )

    shared_executor = (
        ProcessPoolExecutor(max_workers=resolved_workers)
        if (resolved_workers > 1 and runtime.device.type == "cpu")
        else None
    )

    try:
        # ------------------------------------------------------------------
        # Stage 1: 6-Universe Corpus + Target Training (anchored_harmonic) & Interp
        # ------------------------------------------------------------------
        print(
            "[Stage 1/4] Training/resuming 6-universe anchored_harmonic corpus & held-out targets...",
            flush=True,
        )
        t_s1 = time.perf_counter()
        primary_corpus_plan = [
            ("corpus", u, s) for s in corpus_seeds for u in UNIVERSE_ORDER
        ]
        primary_test_plan = [
            ("test_target", u, s) for s in test_seeds for u in UNIVERSE_ORDER
        ]
        primary_corpus_map, res_p_corp, tr_p_corp = _train_or_resume_plan(
            primary_corpus_plan,
            ckpt_dir=ckpt_dir,
            quick=quick,
            bf16_flag=bf16_flag,
            resume=resume,
            lora_cfg=lora_cfg,
            canonical_backbone_fp=canonical_backbone_fp,
            canonical_stats=canonical_stats,
            recipes=recipes,
            runtime=runtime,
            workers=resolved_workers,
            executor=shared_executor,
            log_prefix="S1-Corp",
        )
        primary_test_map, res_p_test, tr_p_test = _train_or_resume_plan(
            primary_test_plan,
            ckpt_dir=ckpt_dir,
            quick=quick,
            bf16_flag=bf16_flag,
            resume=resume,
            lora_cfg=lora_cfg,
            canonical_backbone_fp=canonical_backbone_fp,
            canonical_stats=canonical_stats,
            recipes=recipes,
            runtime=runtime,
            workers=resolved_workers,
            executor=shared_executor,
            log_prefix="S1-Test",
        )

        primary_corpus_items: list[dict[str, Any]] = []
        primary_corpus_by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in UNIVERSE_ORDER}
        corpus_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in UNIVERSE_ORDER}
        for _, u, s in primary_corpus_plan:
            stem = f"anchored_harmonic_corpus_{u}_seed{s:03d}"
            item = primary_corpus_map[stem]
            primary_corpus_items.append(item)
            primary_corpus_by_u[u].append(item)
            corpus_ghost_anchors_by_u[u].append(item["splits"].ghost_anchors)

        primary_test_items: list[dict[str, Any]] = []
        primary_test_by_u: dict[str, list[dict[str, Any]]] = {u: [] for u in UNIVERSE_ORDER}
        test_ghost_anchors_by_u: dict[str, list[AnchorSet]] = {u: [] for u in UNIVERSE_ORDER}
        for _, u, s in primary_test_plan:
            stem = f"anchored_harmonic_test_target_{u}_seed{s:03d}"
            item = primary_test_map[stem]
            primary_test_items.append(item)
            primary_test_by_u[u].append(item)
            test_ghost_anchors_by_u[u].append(item["splits"].ghost_anchors)

        anchor_overlap = compute_anchor_overlap_audit(
            test_ghost_anchors_by_u, corpus_ghost_anchors_by_u
        )
        s1_corpus_summary = _aggregate_solo_records(
            [it["record"] for it in primary_corpus_items],
            canonical_backbone_fp=canonical_backbone_fp,
        )
        s1_test_summary = _aggregate_solo_records(
            [it["record"] for it in primary_test_items],
            canonical_backbone_fp=canonical_backbone_fp,
        )
        s1_all_summary = _aggregate_solo_records(
            [it["record"] for it in primary_corpus_items]
            + [it["record"] for it in primary_test_items],
            canonical_backbone_fp=canonical_backbone_fp,
        )
        s1_interp = _evaluate_seed_pair_interpolation(
            primary_corpus_by_u, primary_test_by_u, runtime
        )
        stage1_elapsed = float(time.perf_counter() - t_s1)
        stage1_primary = {
            "corpus_summary": s1_corpus_summary,
            "test_targets_summary": s1_test_summary,
            "all_trunks_summary": s1_all_summary,
            "test_vs_corpus_anchor_overlap": anchor_overlap,
            "interpolation": s1_interp,
        }
        print(
            f"  [Stage 1] 6W interp_direct={s1_interp['six_universe_mean_interp_direct_metric']:.4f} "
            f"interp_probe={s1_interp['six_universe_mean_interp_probe_metric']:.4f} "
            f"({stage1_elapsed:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 2: Unified 6W WD + Joint SVD + 24-Control Causal + OOD OFAT + Reflow
        # ------------------------------------------------------------------
        print(
            "[Stage 2/4] Fitting 6-universe norm_decoupled_group WD, joint SVD audit, "
            "24-control causal eval, OOD OFAT & Reflow...",
            flush=True,
        )
        t_s2 = time.perf_counter()
        w_corpus = np.stack(
            [it["model"].pack_trunk_weights() for it in primary_corpus_items], axis=0
        ).astype(np.float32)
        corpus_graphs = [it["ghost_graph"] for it in primary_corpus_items]
        corpus_labels = [str(it["universe"]) for it in primary_corpus_items]

        main_wd_cfg = WeightDiffusionConfig.u3_preset(
            normalization_mode="norm_decoupled_group",
            svd_variance_threshold=0.95,
            max_latent_dim=64,
            hidden_dim=64 if quick else 128,
            n_blocks=2 if quick else 3,
            diffusion_steps=10 if quick else 40,
            epochs=60 if quick else 300,
            guidance_scale=1.2,
            cfg_delta_norm_clip=3.0,
            cond_ood_decay_scale=1.5,
            cond_ood_decay_threshold=2.5,
            cond_norm_mode="block",
            seed=42,
        )
        wd_sig = compute_exp16_config_signature(
            ckpt_schema_version=WD_CKPT_SCHEMA_VERSION,
            lora_config=lora_cfg_dict,
            use_bf16=bf16_flag,
            quick=quick,
            canonical_backbone_fp=canonical_backbone_fp,
            extra={
                "amp_enabled": bool(runtime.amp_enabled),
                "wd_config": main_wd_cfg.to_dict(),
                "n_corpus": int(w_corpus.shape[0]),
            },
        )
        teacher_ckpt_path = models_dir / "wd_teacher_6w_anchored_harmonic.safetensors"
        teacher_meta_path = models_dir / "wd_teacher_6w_anchored_harmonic_meta.json"
        loaded_teacher = (
            _try_load_wd_checkpoint(
                teacher_ckpt_path,
                teacher_meta_path,
                expected_config=main_wd_cfg,
                expected_signature=wd_sig,
            )
            if resume
            else None
        )
        if loaded_teacher is not None:
            wd_teacher, t_meta = loaded_teacher
            wd_train_res_dict = dict(t_meta["wd_train_result"])
            wd_train_seconds = float(t_meta["wd_train_seconds"])
            resumed_teacher = True
            print("  [Stage 2 Teacher] RESUMED wd_teacher_6w_anchored_harmonic.", flush=True)
        else:
            t_wd = time.perf_counter()
            wd_teacher = ConditionalWeightDiffusion(main_wd_cfg)
            wd_train_res = wd_teacher.fit(
                w_corpus,
                corpus_graphs,
                layer_groups=layer_groups,
                runtime_config=runtime_cfg,
            )
            wd_train_seconds = float(time.perf_counter() - t_wd)
            wd_train_res_dict = wd_train_res.to_dict()
            resumed_teacher = False
            _atomic_save_wd(teacher_ckpt_path, wd_teacher)
            _atomic_write_json(
                teacher_meta_path,
                {
                    "schema_version": WD_CKPT_SCHEMA_VERSION,
                    "config_signature": wd_sig,
                    "wd_train_seconds": wd_train_seconds,
                    "wd_train_result": wd_train_res_dict,
                },
            )

        probe_graphs = {u: primary_test_by_u[u][0]["ghost_graph"] for u in UNIVERSE_ORDER}
        teacher_roundtrip = _verify_wd_safetensors_v3_roundtrip(
            wd_teacher,
            teacher_ckpt_path,
            probe_graphs,
            seed=95_000,
            save_file=not resumed_teacher,
        )

        joint_svd = _evaluate_joint_6w_svd_comparison(
            wd_teacher,
            w_corpus,
            corpus_graphs,
            corpus_labels,
            layer_groups,
            quick=quick,
            runtime_cfg=runtime_cfg,
        )

        rewired_deg_by_u: dict[str, list[GhostGraph]] = {}
        rewired_er_by_u: dict[str, list[GhostGraph]] = {}
        for u_idx, u in enumerate(UNIVERSE_ORDER):
            rewired_deg_by_u[u] = [
                make_rewired_null_ghost(
                    it["ghost_graph"],
                    seed=610_000 + u_idx * 100 + t_idx,
                    mode="degree_preserving",
                )
                for t_idx, it in enumerate(primary_test_by_u[u])
            ]
            rewired_er_by_u[u] = [
                make_rewired_null_ghost(
                    it["ghost_graph"],
                    seed=620_000 + u_idx * 100 + t_idx,
                    mode="erdos_renyi",
                )
                for t_idx, it in enumerate(primary_test_by_u[u])
            ]

        causal_eval = _evaluate_6_conditions(
            wd_teacher,
            primary_test_by_u,
            rewired_deg_by_u,
            rewired_er_by_u,
            n_eval_samples=n_eval_samples,
            runtime=runtime,
        )
        ofat_ood_decay = _run_ofat_cond_ood_decay(
            wd_teacher,
            primary_corpus_items,
            primary_test_by_u,
            rewired_deg_by_u,
            rewired_er_by_u,
            causal_eval,
            n_eval_samples=n_eval_samples,
            runtime=runtime,
        )
        student_sig = compute_exp16_config_signature(
            ckpt_schema_version=WD_CKPT_SCHEMA_VERSION,
            lora_config=lora_cfg_dict,
            use_bf16=bf16_flag,
            quick=quick,
            canonical_backbone_fp=canonical_backbone_fp,
            extra={
                "amp_enabled": bool(runtime.amp_enabled),
                "teacher_sig": wd_sig,
                "student_steps": 4,
            },
        )
        wd_student, reflow_res = _run_reflow_distillation(
            wd_teacher,
            causal_eval,
            corpus_graphs,
            primary_test_by_u,
            models_dir,
            quick=quick,
            resume=resume,
            student_config_signature=student_sig,
            n_eval_samples=n_eval_samples,
            runtime=runtime,
            runtime_cfg=runtime_cfg,
        )
        stage2_elapsed = float(time.perf_counter() - t_s2)
        stage2_wd_reflow = {
            "wd_config": main_wd_cfg.to_dict(),
            "teacher_resumed": bool(resumed_teacher),
            "wd_train_seconds": wd_train_seconds,
            "wd_train_result": wd_train_res_dict,
            "teacher_checkpoint_roundtrip": teacher_roundtrip,
            "joint_6w_svd_comparison": joint_svd,
            "causal_evaluation": causal_eval,
            "ofat_cond_ood_decay": ofat_ood_decay,
            "reflow": reflow_res,
        }
        print(
            f"  [Stage 2] 6W matched_direct={causal_eval['six_universe_means']['matched_direct']:.4f} "
            f"(wins={causal_eval['direct_win_counts']['total_wins']}/24) "
            f"matched_probe={causal_eval['six_universe_means']['matched_probe']:.4f} "
            f"(wins={causal_eval['probe_win_counts']['total_wins']}/24) "
            f"nd_ret={joint_svd['modes']['norm_decoupled_group']['min_domain_energy_retention']:.4f} "
            f"ood_in_dom={ofat_ood_decay['in_domain_max_abs_diff']:.1e} ({stage2_elapsed:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 3: 6-Universe 2-Stage Rocket (Track 2A + Track 2B)
        # ------------------------------------------------------------------
        print(
            "[Stage 3/4] Running full 6-universe 2-Stage Rocket (Track 2A + Track 2B)...",
            flush=True,
        )
        t_s3 = time.perf_counter()
        inits_by_target = _prepare_rocket_initializations(
            wd_student=wd_student,
            test_items_by_u=primary_test_by_u,
            rewired_deg_by_u=rewired_deg_by_u,
            layer_groups=layer_groups,
        )
        track2a = _run_stage3_track2a(
            inits_by_target=inits_by_target,
            test_items_by_u=primary_test_by_u,
            lora_cfg_dict=lora_cfg_dict,
            canonical_stats=canonical_stats,
            quick=quick,
            runtime=runtime,
            workers=resolved_workers,
            executor=shared_executor,
        )
        track2b = _run_stage3_track2b(
            inits_by_target=inits_by_target,
            test_items_by_u=primary_test_by_u,
            lora_cfg_dict=lora_cfg_dict,
            canonical_stats=canonical_stats,
            quick=quick,
            runtime=runtime,
            workers=resolved_workers,
            executor=shared_executor,
        )
        stage3_elapsed = float(time.perf_counter() - t_s3)
        stage3_rocket = {
            "track2a_labelless_sculpt": track2a,
            "track2b_supervised_ttt": track2b,
        }
        anc_o = track2a["anchor_weight_ofat"]
        print(
            f"  [Stage 3 Track 2A] reg_drop w0={anc_o['regression_drop_w0']:+.4f} -> "
            f"w2={anc_o['regression_drop_w2']:+.4f} "
            f"(reduction={anc_o['regression_drop_reduction_ratio']*100:.1f}%)",
            flush=True,
        )
        for u in UNIVERSE_ORDER:
            sd = track2b["per_universe"][u]["summary_deltas"]
            print(
                f"  [Stage 3 Track 2B {u:8s}] r4={sd['reflow4_step0_direct']:.4f}->{sd['reflow4_final_direct']:.4f} "
                f"(gain={sd['reflow4_gain_step0_to_final']:+.4f}) "
                f"fin_vs_ml={sd['final_reflow4_minus_matched_l2_random']:+.4f} "
                f"fin_vs_rw={sd['final_reflow4_minus_rewired_deg']:+.4f}",
                flush=True,
            )
    finally:
        if shared_executor is not None:
            shared_executor.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Stage 4: Pre-Registered Gate Evaluation (S3B-G1 .. S3B-G5)
    # ------------------------------------------------------------------
    summary_pre_gates: dict[str, Any] = {
        "schema_version": EXP16_SCHEMA_VERSION,
        "experiment": "exp16_6world_lora_wd",
        "mode": "quick" if quick else "full",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": float(time.perf_counter() - t_total),
        "stage_elapsed_seconds": {
            "stage1_primary": stage1_elapsed,
            "stage2_wd_reflow": stage2_elapsed,
            "stage3_rocket": stage3_elapsed,
        },
        "runtime": runtime.to_dict(),
        "workers": int(resolved_workers),
        "universes": list(UNIVERSE_ORDER),
        "ghost_state_sampling_version": GHOST_STATE_SAMPLING_VERSION,
        "full_plan_spec": full_plan_spec,
        "lora_config": lora_cfg_dict,
        "canonical_backbone_fingerprint_sha256": canonical_backbone_fp,
        "trainable_param_count": trainable_params,
        "n_layer_groups": len(layer_groups),
        "shape_ratio_scale_rule": "2.0 if output_dim > latent_dim else 1.0",
        "shape_ratio_scale_table": shape_ratio_table,
        "primary_head_mode": "anchored_harmonic",
        "seeds": {
            "corpus_seeds": list(corpus_seeds),
            "test_seeds": list(test_seeds),
        },
        "training_recipes": recipes,
        "resume_telemetry": {
            "resume_enabled": bool(resume),
            "resumed_primary_corpus_count": len(res_p_corp),
            "trained_primary_corpus_count": len(tr_p_corp),
            "resumed_primary_test_count": len(res_p_test),
            "trained_primary_test_count": len(tr_p_test),
            "teacher_wd_resumed": bool(resumed_teacher),
            "student_reflow_resumed": bool(reflow_res["resumed"]),
            "resumed_primary_corpus_stems": res_p_corp,
            "trained_primary_corpus_stems": tr_p_corp,
            "resumed_primary_test_stems": res_p_test,
            "trained_primary_test_stems": tr_p_test,
        },
        "ast_self_check": ast_check,
        "stage1_primary": stage1_primary,
        "stage2_wd_reflow": stage2_wd_reflow,
        "stage3_rocket": stage3_rocket,
    }

    gate_eval = evaluate_s3b_gates(summary_pre_gates)
    summary: dict[str, Any] = {
        **summary_pre_gates,
        "gates": gate_eval["gates"],
        "gate_details": gate_eval["gate_details"],
        "gate_thresholds": gate_eval["gate_thresholds"],
        "overall_status": gate_eval["overall_status"],
        "gate_evaluation": gate_eval,
    }

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary)
    print(
        f"[exp16_6world_lora_wd] Done in {summary['elapsed_seconds']:.1f}s -> {summary_path}",
        flush=True,
    )
    print(
        f"[exp16_6world_lora_wd] Gates: {gate_eval['gates']} -> {gate_eval['overall_status']}",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Ghost Batch 3B-B: 6-World Harmonic Anchored LoRA-WD, "
            "1-4 Step Reflow, OOD Gate & 2-Stage Rocket"
        )
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp16_6world_lora_wd",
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
        help="Run fast smoke mode (2 corpus seeds, 1 test seed, short epochs & 20 TTT steps).",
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
        help="Resume from completed atomic trunk and WD checkpoints in <output-dir>/.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel CPU worker processes (0 = auto; forced to 1 when CUDA is active).",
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
        workers=int(args.workers),
    )


if __name__ == "__main__":
    main()

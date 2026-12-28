"""Phase G-0: Direct-on-Ghost Execution & Frozen Substrate Trunk Replacement Pilot.

Evaluates Ghost-native execution across all 5 Project Ghost universes
(``pendulum``, ``lorenz``, ``maze``, ``modular``, ``dyck``) in two modes:

- **Mode 1 (Pure 0-Backprop Direct-on-Ghost Execution)**:
  - Continuous & Graph worlds (``pendulum``, ``lorenz``, ``maze``): lifts a
    multi-view Consensus ``GhostGraph`` on strictly disjoint ``ghost_pool``
    anchors into a Gauge-RoPE ``ActionTypedGhostSheaf`` and executes 0-grad
    ``SheafHopfieldSubstrate`` inference on distorted / partial / multi-hop
    views against a fair Trap-1 ``raw_input_kernel`` baseline, a
    ``scalar_diffusion`` OFAT ablation, and symmetric causal controls
    (``rewired_deg``, ``rewired_er``, ``swapped``).
  - Discrete Algorithmic worlds (``modular`` Z_59, ``dyck`` Dyck-2): builds a
    teacher-free ``ActionTypedGhostSheaf`` via closed-form 0-grad Procrustes +
    Householder orthogonal transport strictly from unlabeled ``ghost_pool``
    transitions and evaluates exact unseen query rollout against
    ``scalar_diffusion``, ``raw_input_kernel``, ``rewired_deg``,
    ``rewired_er``, and ``swapped`` controls.

- **Mode 2 (Frozen Ghost Substrate Trunk Replacement)**:
  - Freezes the Ghost substrate interior completely (``freeze_substrate=True``)
    and trains only thin boundary adapters against a frozen Phase U-3.5
    ``anchored_harmonic`` ``OutputHead``, comparing ``matched_frozen_substrate``
    against ``rewired_deg_substrate``, ``rewired_er_substrate``,
    ``swapped_substrate``, ``random_init``, and a matched-parameter
    ``VanillaTransformer`` supervised oracle (recording wall-clock ms/batch and
    parameter counts for Hardware-Lottery telemetry).

Protocol Governance (``.agents/skills/ghost-experiment-protocol/SKILL.md``)
---------------------------------------------------------------------------
- Zero bare ``assert`` statements (all checks raise explicit exceptions).
- Strict 4-way disjoint splits via ``assert_disjoint_anchor_sets`` (``P-2``).
- Graph connectivity & ``oracle > random`` sanity + separated ``direct_metric``
  and basis-invariant ``probe_metric`` (``P-1``).
- Representation health (``effective_rank``, ``participation_ratio``,
  ``is_collapsed``), boundary norms, and explicit optimizer defaults (``P-4``).
- Exact ``safetensors`` roundtrip verification (``max_abs_diff == 0.0``) and
  strict ``allow_nan=False`` atomic ``summary.json`` output (``P-5``).

Usage:
    python experiments/exp14_g0_direct_ghost_exec.py --quick --output-dir artifacts/exp14_g0_quick_check
    python experiments/exp14_g0_direct_ghost_exec.py --output-dir artifacts/exp14_g0_direct_ghost_exec
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.core import (
    ActionTypedGhostSheaf,
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    assert_disjoint_anchor_sets,
    build_action_typed_transition_sheaf,
    build_local_chart,
    extract_consensus_ghost,
    lift_ghost_graph_to_sheaf,
    make_rewired_null_sheaf,
    make_swapped_null_sheaf,
)
from ghost.genesis.canonical_corpus import build_frozen_anchored_output_head
from ghost.genesis.probe import (
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
)
from ghost.runtime.device import (
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)
from ghost.substrate import (
    ActionTransportConfig,
    ActionTypedSheafExecutor,
    GhostSubstrateTrunkConfig,
    GhostSubstrateTrunkModel,
    SheafHopfieldConfig,
    SheafHopfieldSubstrate,
    load_executor_safetensors,
    load_substrate_safetensors,
    save_executor_safetensors,
    save_substrate_safetensors,
)
from ghost.worlds import (
    DyckParams,
    DyckWorld,
    LorenzWorld,
    MazeWorld,
    ModularArithWorld,
    PendulumWorld,
)

SCHEMA_VERSION: str = "exp14_g0_direct_ghost_exec.v1"
UNIVERSE_ORDER: tuple[str, ...] = ("pendulum", "lorenz", "maze", "modular", "dyck")
CONTINUOUS_GRAPH_UNIVERSES: tuple[str, ...] = ("pendulum", "lorenz", "maze")
DISCRETE_UNIVERSES: tuple[str, ...] = ("modular", "dyck")
SWAPPED_DONOR_MAP: dict[str, str] = {
    "pendulum": "lorenz",
    "lorenz": "maze",
    "maze": "pendulum",
    "modular": "dyck",
    "dyck": "modular",
}

MODULAR_PRIME: int = 59
MODULAR_CAYLEY_GENS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
DYCK_ACTION_LABELS: tuple[str, ...] = ("open_0", "open_1", "close_0", "close_1")
ANCHORED_HEAD_SEED: int = 500
_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# 1. Configuration, Atomic JSON IO & Telemetry Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Exp14Config:
    """Frozen experiment configuration for Phase G-0 pilot."""

    quick: bool = False
    device: str = "auto"
    use_bf16: bool = False
    output_dir: str = "artifacts/exp14_g0_direct_ghost_exec"
    seed: int = 42
    # Continuous / graph split sizes
    cont_ghost_size: int = 200
    cont_train_size: int = 600
    cont_probe_size: int = 250
    cont_eval_size: int = 250
    maze_ghost_size: int = 200
    maze_train_size: int = 450
    maze_probe_size: int = 175
    maze_eval_size: int = 175
    # Discrete split sizes
    mod_train_size: int = 1200
    mod_probe_size: int = 500
    mod_eval_size: int = 500
    dyck_ghost_size: int = 600
    dyck_train_size: int = 1400
    dyck_probe_size: int = 450
    dyck_eval_size: int = 450
    # Sheaf & substrate geometry
    continuous_stalk_dim: int = 32
    modular_stalk_dim: int = 32
    dyck_stalk_dim: int = 160
    sheaf_n_steps: int = 4
    sheaf_dt: float = 0.25
    mode1_ridge_lambda: float = 1e-2
    probe_ridge_alpha: float = 1e-2
    # Distortion parameters (identical for matched & raw_input_kernel)
    distort_noise_std: float = 0.45
    distort_nuisance_std: float = 1.5
    pendulum_nuisance_dims: int = 12
    lorenz_nuisance_dims: int = 12
    maze_nuisance_dims: int = 16
    # Mode 2 training hyperparameters (unified across conditions)
    mode2_epochs_cont: int = 60
    mode2_epochs_disc: int = 80
    mode2_batch_size: int = 64
    mode2_lr_cont: float = 2e-2
    mode2_lr_disc: float = 1e-2
    mode2_weight_decay: float = 1e-3
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    mode2_hidden_dim: int = 64
    mode2_dirichlet_reg_weight: float = 0.05
    mode2_hopfield_readout_beta: float = 10.0
    # Latency measurement config
    latency_batch_size: int = 64
    latency_warmup_iters: int = 5
    latency_timed_iters: int = 20

    def to_dict(self) -> dict[str, Any]:
        return {
            "quick": self.quick,
            "device": self.device,
            "use_bf16": self.use_bf16,
            "output_dir": self.output_dir,
            "seed": self.seed,
            "cont_ghost_size": self.cont_ghost_size,
            "cont_train_size": self.cont_train_size,
            "cont_probe_size": self.cont_probe_size,
            "cont_eval_size": self.cont_eval_size,
            "maze_ghost_size": self.maze_ghost_size,
            "maze_train_size": self.maze_train_size,
            "maze_probe_size": self.maze_probe_size,
            "maze_eval_size": self.maze_eval_size,
            "mod_train_size": self.mod_train_size,
            "mod_probe_size": self.mod_probe_size,
            "mod_eval_size": self.mod_eval_size,
            "dyck_ghost_size": self.dyck_ghost_size,
            "dyck_train_size": self.dyck_train_size,
            "dyck_probe_size": self.dyck_probe_size,
            "dyck_eval_size": self.dyck_eval_size,
            "continuous_stalk_dim": self.continuous_stalk_dim,
            "modular_stalk_dim": self.modular_stalk_dim,
            "dyck_stalk_dim": self.dyck_stalk_dim,
            "sheaf_n_steps": self.sheaf_n_steps,
            "sheaf_dt": self.sheaf_dt,
            "mode1_ridge_lambda": self.mode1_ridge_lambda,
            "probe_ridge_alpha": self.probe_ridge_alpha,
            "distort_noise_std": self.distort_noise_std,
            "distort_nuisance_std": self.distort_nuisance_std,
            "pendulum_nuisance_dims": self.pendulum_nuisance_dims,
            "lorenz_nuisance_dims": self.lorenz_nuisance_dims,
            "maze_nuisance_dims": self.maze_nuisance_dims,
            "mode2_epochs_cont": self.mode2_epochs_cont,
            "mode2_epochs_disc": self.mode2_epochs_disc,
            "mode2_batch_size": self.mode2_batch_size,
            "mode2_lr_cont": self.mode2_lr_cont,
            "mode2_lr_disc": self.mode2_lr_disc,
            "mode2_weight_decay": self.mode2_weight_decay,
            "adam_betas": list(self.adam_betas),
            "adam_eps": self.adam_eps,
            "mode2_hidden_dim": self.mode2_hidden_dim,
            "mode2_dirichlet_reg_weight": self.mode2_dirichlet_reg_weight,
            "mode2_hopfield_readout_beta": self.mode2_hopfield_readout_beta,
            "latency_batch_size": self.latency_batch_size,
            "latency_warmup_iters": self.latency_warmup_iters,
            "latency_timed_iters": self.latency_timed_iters,
        }


def build_config_from_args(args: argparse.Namespace) -> Exp14Config:
    """Resolve ``Exp14Config`` for either ``--quick`` smoke or full CPU pilot."""
    if bool(args.quick):
        return Exp14Config(
            quick=True,
            device=str(args.device),
            use_bf16=bool(args.bf16),
            output_dir=str(args.output_dir),
            seed=int(args.seed),
            cont_ghost_size=120,
            cont_train_size=240,
            cont_probe_size=100,
            cont_eval_size=100,
            maze_ghost_size=120,
            maze_train_size=240,
            maze_probe_size=100,
            maze_eval_size=100,
            mod_train_size=400,
            mod_probe_size=250,
            mod_eval_size=200,
            dyck_ghost_size=500,
            dyck_train_size=400,
            dyck_probe_size=200,
            dyck_eval_size=200,
            continuous_stalk_dim=32,
            modular_stalk_dim=32,
            dyck_stalk_dim=128,
            sheaf_n_steps=4,
            sheaf_dt=0.25,
            mode2_epochs_cont=15,
            mode2_epochs_disc=20,
            mode2_batch_size=64,
            latency_batch_size=64,
            latency_warmup_iters=2,
            latency_timed_iters=5,
        )
    return Exp14Config(
        quick=False,
        device=str(args.device),
        use_bf16=bool(args.bf16),
        output_dir=str(args.output_dir),
        seed=int(args.seed),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``exp14_g0_direct_ghost_exec.py``."""
    parser = argparse.ArgumentParser(
        description="Phase G-0: Direct-on-Ghost Execution & Frozen Substrate Trunk Replacement."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast deterministic CPU smoke benchmark (< 30s).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Compute device (resolved via ghost.runtime.device).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 autocast for Mode 2 training (fp32 forced for geometry/eval).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/exp14_g0_direct_ghost_exec",
        help="Directory to save summary.json and telemetry.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic random seed.",
    )
    return parser


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write strict JSON (``allow_nan=False``) with fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        fd = os.open(str(tmp_path), os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return path


def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    if not math.isfinite(ss_res) or not math.isfinite(ss_tot) or ss_tot <= _EPS:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_graph_connectivity(
    n_nodes: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
) -> dict[str, Any]:
    """Compute P-1 graph connectivity diagnostics (n_cc, lcc_ratio, isolated_ratio, mean_degree)."""
    adj: list[set[int]] = [set() for _ in range(n_nodes)]
    for u, v in zip(edge_src.tolist(), edge_dst.tolist()):
        iu, iv = int(u), int(v)
        if iu != iv:
            adj[iu].add(iv)
            adj[iv].add(iu)

    visited = [False] * n_nodes
    comp_sizes: list[int] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        q: deque[int] = deque([start])
        visited[start] = True
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        comp_sizes.append(size)

    degrees = np.asarray([len(nbrs) for nbrs in adj], dtype=np.float64)
    n_isolated = int(np.sum(degrees == 0))
    lcc = int(max(comp_sizes)) if comp_sizes else 0
    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(edge_src.shape[0]),
        "n_cc": int(len(comp_sizes)),
        "lcc_ratio": float(lcc / max(n_nodes, 1)),
        "isolated_ratio": float(n_isolated / max(n_nodes, 1)),
        "mean_degree": float(np.mean(degrees)) if n_nodes > 0 else 0.0,
    }


def _representation_health_dict(
    world_id: str,
    layer_name: str,
    anchor_ids: np.ndarray,
    embeddings: np.ndarray,
) -> dict[str, Any]:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != int(anchor_ids.shape[0]):
        raise ValueError(
            f"Embeddings shape {arr.shape} must match anchor_ids length {anchor_ids.shape[0]}."
        )
    bundle = EmbeddingBundle(
        body_id=world_id,
        layer_name=layer_name,
        anchor_ids=anchor_ids,
        embeddings=arr,
    )
    return check_representation_health(bundle).to_dict()


def _params_l2_norm(params: Sequence[nn.Parameter]) -> float:
    if not params:
        return 0.0
    sq = sum(float(torch.sum(p.detach().float() ** 2).item()) for p in params)
    return float(math.sqrt(max(sq, 0.0)))


def _evaluate_dyck_multislot_probe(
    z_probe: np.ndarray,
    y_probe: np.ndarray,
    z_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    n_slots: int = 8,
    n_classes: int = 3,
    ridge_alpha: float = 1e-2,
) -> tuple[float, float]:
    """Closed-form Ridge linear probe for Dyck-2 multi-slot stack targets."""
    x_tr = np.asarray(z_probe, dtype=np.float64)
    x_ev = np.asarray(z_eval, dtype=np.float64)
    x_mean = np.mean(x_tr, axis=0, keepdims=True)
    xc_tr = x_tr - x_mean
    xc_ev = x_ev - x_mean
    gram = xc_tr.T @ xc_tr + float(ridge_alpha) * np.eye(xc_tr.shape[1], dtype=np.float64)

    eye_c = np.eye(n_classes, dtype=np.float64)
    pred_slots = np.empty_like(y_eval)
    for slot_idx in range(n_slots):
        y_oh = eye_c[y_probe[:, slot_idx]]
        y_mean = np.mean(y_oh, axis=0, keepdims=True)
        yc = y_oh - y_mean
        rhs = xc_tr.T @ yc
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
        scores = xc_ev @ w + y_mean
        pred_slots[:, slot_idx] = np.argmax(scores, axis=1)

    exact_match = float(np.mean(np.all(pred_slots == y_eval, axis=1)))
    slot_acc = float(np.mean(pred_slots == y_eval))
    return exact_match, slot_acc


def _raw_kernel_ridge_classification(
    x_anc: np.ndarray,
    y_anc: np.ndarray,
    x_qry: np.ndarray,
    *,
    n_classes: int,
    ridge_lambda: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fair Trap-1 RBF Kernel Ridge for discrete classification (returns logits, preds)."""
    xa = np.asarray(x_anc, dtype=np.float64)
    xq = np.asarray(x_qry, dtype=np.float64)
    mean = np.mean(xa, axis=0, keepdims=True)
    std = np.std(xa, axis=0, keepdims=True)
    safe_std = np.where(std > 1e-6, std, 1.0)
    ua = (xa - mean) / safe_std
    uq = (xq - mean) / safe_std

    # Pairwise squared Euclidean distances
    aa_sq = np.sum(ua * ua, axis=1, keepdims=True)
    qq_sq = np.sum(uq * uq, axis=1, keepdims=True)
    d2_aa = np.maximum(aa_sq + aa_sq.T - 2.0 * (ua @ ua.T), 0.0)
    d2_qa = np.maximum(qq_sq + aa_sq.T - 2.0 * (uq @ ua.T), 0.0)

    off_diag = d2_aa[~np.eye(ua.shape[0], dtype=bool)]
    pos = np.sqrt(off_diag[off_diag > 1e-12])
    sigma = float(np.median(pos)) if pos.size > 0 else 1.0
    sigma = max(sigma, 1e-3)
    inv_2s2 = 0.5 / (sigma * sigma)

    k_aa = np.exp(np.clip(-inv_2s2 * d2_aa, -50.0, 0.0))
    k_qa = np.exp(np.clip(-inv_2s2 * d2_qa, -50.0, 0.0))

    y_oh = np.eye(n_classes, dtype=np.float64)[y_anc]
    y_mean = np.mean(y_oh, axis=0, keepdims=True)
    reg = k_aa + float(ridge_lambda) * np.eye(ua.shape[0], dtype=np.float64)
    try:
        alpha = np.linalg.solve(reg, y_oh - y_mean)
    except np.linalg.LinAlgError:
        alpha, _, _, _ = np.linalg.lstsq(reg, y_oh - y_mean, rcond=None)
    scores = k_qa @ alpha + y_mean
    return scores.astype(np.float32), np.argmax(scores, axis=1).astype(np.int64)


def _raw_kernel_ridge_multislot(
    x_anc: np.ndarray,
    y_anc_slots: np.ndarray,
    x_qry: np.ndarray,
    *,
    n_slots: int = 8,
    n_classes: int = 3,
    ridge_lambda: float = 1e-2,
) -> tuple[float, float]:
    """Fair Trap-1 RBF Kernel Ridge for multi-slot Dyck classification."""
    xa = np.asarray(x_anc, dtype=np.float64)
    xq = np.asarray(x_qry, dtype=np.float64)
    mean = np.mean(xa, axis=0, keepdims=True)
    std = np.std(xa, axis=0, keepdims=True)
    safe_std = np.where(std > 1e-6, std, 1.0)
    ua = (xa - mean) / safe_std
    uq = (xq - mean) / safe_std

    aa_sq = np.sum(ua * ua, axis=1, keepdims=True)
    qq_sq = np.sum(uq * uq, axis=1, keepdims=True)
    d2_aa = np.maximum(aa_sq + aa_sq.T - 2.0 * (ua @ ua.T), 0.0)
    d2_qa = np.maximum(qq_sq + aa_sq.T - 2.0 * (uq @ ua.T), 0.0)

    off_diag = d2_aa[~np.eye(ua.shape[0], dtype=bool)]
    pos = np.sqrt(off_diag[off_diag > 1e-12])
    sigma = float(np.median(pos)) if pos.size > 0 else 1.0
    sigma = max(sigma, 1e-3)
    inv_2s2 = 0.5 / (sigma * sigma)

    k_aa = np.exp(np.clip(-inv_2s2 * d2_aa, -50.0, 0.0))
    k_qa = np.exp(np.clip(-inv_2s2 * d2_qa, -50.0, 0.0))
    reg = k_aa + float(ridge_lambda) * np.eye(ua.shape[0], dtype=np.float64)

    # Flatten (M, n_slots, n_classes) one-hot targets into (M, n_slots * n_classes)
    eye_c = np.eye(n_classes, dtype=np.float64)
    y_oh = np.concatenate([eye_c[y_anc_slots[:, s]] for s in range(n_slots)], axis=1)
    y_mean = np.mean(y_oh, axis=0, keepdims=True)
    try:
        alpha = np.linalg.solve(reg, y_oh - y_mean)
    except np.linalg.LinAlgError:
        alpha, _, _, _ = np.linalg.lstsq(reg, y_oh - y_mean, rcond=None)
    scores = (k_qa @ alpha + y_mean).reshape(xq.shape[0], n_slots, n_classes)
    preds = np.argmax(scores, axis=2)
    return preds


def _measure_latency_ms(
    fn: Any,
    runtime: ResolvedRuntime,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    """Measure robust median wall-clock ms/batch on active device (symmetric across models)."""
    is_cuda = runtime.device_type == "cuda"
    samples_ms: list[float] = []
    n_iters = max(int(iters), 1)
    with torch.no_grad():
        for _ in range(max(int(warmup), 1)):
            fn()
        if is_cuda:
            torch.cuda.synchronize(runtime.device)
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            if is_cuda:
                torch.cuda.synchronize(runtime.device)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(np.asarray(samples_ms, dtype=np.float64)))


# ---------------------------------------------------------------------------
# 2. Matched-Parameter Vanilla Transformer References (Mode 2 Benchmark)
# ---------------------------------------------------------------------------


class VanillaTransformerContinuous(nn.Module):
    """Matched-param Vanilla Transformer baseline with frozen harmonic OutputHead."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        output_dim: int,
        *,
        d_model: int = 48,
        nhead: int = 4,
        dim_feedforward: int = 96,
        n_layers: int = 2,
        n_tokens: int = 4,
        output_head_seed: int = ANCHORED_HEAD_SEED,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.output_dim = int(output_dim)
        self.n_tokens = int(n_tokens)

        self.register_buffer("input_mean", torch.zeros(self.input_dim, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(self.input_dim, dtype=torch.float32))

        self.in_proj = nn.Linear(self.input_dim, self.n_tokens * d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_tokens, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.latent_proj = nn.Linear(d_model, self.latent_dim)
        scale = 2.0 if self.output_dim > self.latent_dim else 1.0
        self.output_head = build_frozen_anchored_output_head(
            latent_dim=self.latent_dim,
            output_dim=self.output_dim,
            seed=output_head_seed,
            task_type="regression",
            use_target_norm=False,
            scale=scale,
            basis="harmonic",
        )

    def set_input_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        safe_std = np.where(std > 1e-6, std, 1.0)
        with torch.no_grad():
            self.input_mean.copy_(torch.from_numpy(mean.astype(np.float32)).to(self.input_mean.device))
            self.input_std.copy_(torch.from_numpy(safe_std.astype(np.float32)).to(self.input_std.device))

    def forward_with_latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.input_mean) / self.input_std.clamp_min(1e-6)
        tokens = self.in_proj(xn).view(x.shape[0], self.n_tokens, -1) + self.pos_emb
        h = self.encoder(tokens).mean(dim=1)
        z = self.latent_proj(h)
        out = self.output_head(z)
        return out, z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_latent(x)
        return out


class VanillaTransformerDiscrete(nn.Module):
    """Matched-param Vanilla Sequence Transformer baseline for Modular & Dyck."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        latent_dim: int,
        output_dim: int,
        *,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        n_layers: int = 2,
        output_head_seed: int = ANCHORED_HEAD_SEED,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.latent_dim = int(latent_dim)
        self.output_dim = int(output_dim)

        self.tok_emb = nn.Embedding(self.vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.latent_proj = nn.Linear(d_model, self.latent_dim)
        scale = 2.0 if self.output_dim > self.latent_dim else 1.0
        self.output_head = build_frozen_anchored_output_head(
            latent_dim=self.latent_dim,
            output_dim=self.output_dim,
            seed=output_head_seed,
            task_type="classification",
            use_target_norm=False,
            scale=scale,
            basis="harmonic",
        )

    def forward_with_latent(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.tok_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
        h = self.encoder(h)
        # Pool last token (standard autoregressive/stack readout) + mean
        z = self.latent_proj(0.5 * h[:, -1, :] + 0.5 * h.mean(dim=1))
        out = self.output_head(z)
        return out, z

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_latent(tokens)
        return out


# ---------------------------------------------------------------------------
# 3. 5-Universe Disjoint Data, Distorted Views & Ghost/Sheaf Construction
# ---------------------------------------------------------------------------


def _slice_anchor_set(anchors: AnchorSet, indices: np.ndarray) -> AnchorSet:
    idx = np.sort(np.asarray(indices, dtype=np.int64))
    n_all = anchors.n_anchors
    sliced_meta: dict[str, Any] = {}
    for mk, mv in anchors.metadata.items():
        if isinstance(mv, np.ndarray) and mv.ndim >= 1 and int(mv.shape[0]) == n_all:
            sliced_meta[mk] = mv[idx].copy()
        else:
            sliced_meta[mk] = mv
    return AnchorSet(
        world_id=anchors.world_id,
        anchor_ids=anchors.anchor_ids[idx],
        metadata=sliced_meta,
    )


def _partition_anchor_set(
    anchors: AnchorSet,
    sizes: Mapping[str, int],
    seed: int,
) -> dict[str, AnchorSet]:
    total = sum(int(v) for v in sizes.values())
    if total > anchors.n_anchors:
        raise ValueError(
            f"Requested {total} anchors across splits, but pool only has {anchors.n_anchors}."
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(anchors.n_anchors)
    splits: dict[str, AnchorSet] = {}
    cursor = 0
    for name, count in sizes.items():
        splits[name] = _slice_anchor_set(anchors, perm[cursor : cursor + int(count)])
        cursor += int(count)
    assert_disjoint_anchor_sets(splits)
    return splits


def _apply_sensor_distortion(
    x_clean: np.ndarray,
    *,
    rng: np.random.Generator,
    noise_std: float,
    n_nuisance: int,
    nuisance_std: float,
) -> np.ndarray:
    """Apply realistic sensor noise + uncalibrated nuisance channels (same for all methods)."""
    x = np.asarray(x_clean, dtype=np.float32)
    feat_std = np.std(x, axis=0, keepdims=True)
    feat_std = np.where(feat_std < 1e-6, 1.0, feat_std)
    noisy = x + rng.normal(0.0, float(noise_std), size=x.shape).astype(np.float32) * feat_std
    nuis = rng.normal(0.0, float(nuisance_std), size=(x.shape[0], int(n_nuisance))).astype(np.float32)
    return np.concatenate([noisy, nuis], axis=1).astype(np.float32)


def _build_consensus_ghost_from_two_charts(
    world_id: str,
    chart_a: Any,
    chart_b: Any,
    *,
    seed: int,
) -> GhostGraph:
    """Extract multi-view Consensus GhostGraph; guarantee non-empty connected graph."""
    res = extract_consensus_ghost(
        world_id,
        [chart_a, chart_b],
        min_agreement=0.5,
        mutual=False,
        n_permutations=20,
        seed=seed,
    )
    if res.ghost is None:
        raise RuntimeError(f"Consensus Ghost extraction produced empty graph for {world_id!r}.")
    return res.ghost


@dataclass
class ContinuousWorldBundle:
    universe: str
    world_id: str
    splits: dict[str, AnchorSet]
    ghost: GhostGraph
    sheaf: ActionTypedGhostSheaf
    connectivity: dict[str, Any]
    x_ghost: np.ndarray
    y_ghost: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    x_probe: np.ndarray
    y_probe: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    distortion_desc: str


@dataclass
class DiscreteWorldBundle:
    universe: str
    world_id: str
    splits: dict[str, AnchorSet]
    sheaf: ActionTypedGhostSheaf
    connectivity: dict[str, Any]
    commutator_norm: float
    # Mode 1 & Mode 2 arrays
    raw_x_ghost: np.ndarray
    raw_y_ghost: np.ndarray
    raw_x_probe: np.ndarray
    raw_x_eval: np.ndarray
    # Action rollout arrays
    init_train: np.ndarray | None
    init_probe: np.ndarray | None
    init_eval: np.ndarray | None
    actions_train: np.ndarray
    actions_probe: np.ndarray
    actions_eval: np.ndarray
    # Targets
    y_train: np.ndarray
    y_probe: np.ndarray
    y_eval: np.ndarray
    # Vanilla transformer token inputs
    tf_tokens_train: np.ndarray
    tf_tokens_probe: np.ndarray
    tf_tokens_eval: np.ndarray
    tf_vocab_size: int
    tf_seq_len: int
    # Extra metadata (e.g. Dyck state -> slot lookup)
    extra: dict[str, Any]


def build_continuous_world_bundle(
    universe: str,
    cfg: Exp14Config,
) -> ContinuousWorldBundle:
    """Build strictly 4-way disjoint splits, distorted views, and Gauge-RoPE sheaf."""
    seed = int(cfg.seed)
    if universe == "pendulum":
        world = PendulumWorld()
        n_total = cfg.cont_ghost_size + cfg.cont_train_size + cfg.cont_probe_size + cfg.cont_eval_size
        pool = world.sample_anchors(n_total + 40, seed=seed + 10)
        splits = _partition_anchor_set(
            pool,
            {
                "ghost_pool": cfg.cont_ghost_size,
                "train": cfg.cont_train_size,
                "probe_train": cfg.cont_probe_size,
                "eval": cfg.cont_eval_size,
            },
            seed=seed + 11,
        )
        v_g = world.render_views(splits["ghost_pool"])
        v_tr = world.render_views(splits["train"])
        v_pr = world.render_views(splits["probe_train"])
        v_ev = world.render_views(splits["eval"])

        seq_g = v_g["sequence"].data.reshape(splits["ghost_pool"].n_anchors, -1)
        c_gt = world.ground_truth_chart(splits["ghost_pool"], k=10)
        c_seq = build_local_chart(
            EmbeddingBundle(
                body_id="pendulum_seq_view",
                layer_name="sequence_flat",
                anchor_ids=splits["ghost_pool"].anchor_ids,
                embeddings=seq_g,
            ),
            k=10,
        )
        ghost = _build_consensus_ghost_from_two_charts(world.world_id, c_gt, c_seq, seed=seed + 12)
        sheaf = lift_ghost_graph_to_sheaf(
            ghost,
            stalk_dim=cfg.continuous_stalk_dim,
            transport_kind="gauge_rope",
            anchor_embeddings=v_g["numeric"].data,
        )

        x_g = _apply_sensor_distortion(
            seq_g,
            rng=np.random.default_rng(seed + 101),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.pendulum_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_tr = _apply_sensor_distortion(
            v_tr["sequence"].data.reshape(splits["train"].n_anchors, -1),
            rng=np.random.default_rng(seed + 102),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.pendulum_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_pr = _apply_sensor_distortion(
            v_pr["sequence"].data.reshape(splits["probe_train"].n_anchors, -1),
            rng=np.random.default_rng(seed + 103),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.pendulum_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_ev = _apply_sensor_distortion(
            v_ev["sequence"].data.reshape(splits["eval"].n_anchors, -1),
            rng=np.random.default_rng(seed + 104),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.pendulum_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        y_g = world.render_targets(splits["ghost_pool"], horizon_steps=3)["next_state"].astype(np.float32)
        y_tr = world.render_targets(splits["train"], horizon_steps=3)["next_state"].astype(np.float32)
        y_pr = world.render_targets(splits["probe_train"], horizon_steps=3)["next_state"].astype(np.float32)
        y_ev = world.render_targets(splits["eval"], horizon_steps=3)["next_state"].astype(np.float32)
        desc = (
            f"position-only sequence (omega hidden) + Gaussian noise(std={cfg.distort_noise_std}) "
            f"+ {cfg.pendulum_nuisance_dims} nuisance channels -> 3-step next_state"
        )
    elif universe == "lorenz":
        world = LorenzWorld()
        n_total = cfg.cont_ghost_size + cfg.cont_train_size + cfg.cont_probe_size + cfg.cont_eval_size
        pool = world.sample_anchors(n_total + 40, seed=seed + 20)
        splits = _partition_anchor_set(
            pool,
            {
                "ghost_pool": cfg.cont_ghost_size,
                "train": cfg.cont_train_size,
                "probe_train": cfg.cont_probe_size,
                "eval": cfg.cont_eval_size,
            },
            seed=seed + 21,
        )
        v_g = world.render_views(splits["ghost_pool"])
        v_tr = world.render_views(splits["train"])
        v_pr = world.render_views(splits["probe_train"])
        v_ev = world.render_views(splits["eval"])

        seq_g = v_g["sequence"].data.reshape(splits["ghost_pool"].n_anchors, -1)
        c_gt = world.ground_truth_chart(splits["ghost_pool"], k=10)
        c_seq = build_local_chart(
            EmbeddingBundle(
                body_id="lorenz_takens_view",
                layer_name="sequence_flat",
                anchor_ids=splits["ghost_pool"].anchor_ids,
                embeddings=seq_g,
            ),
            k=10,
        )
        ghost = _build_consensus_ghost_from_two_charts(world.world_id, c_gt, c_seq, seed=seed + 22)
        sheaf = lift_ghost_graph_to_sheaf(
            ghost,
            stalk_dim=cfg.continuous_stalk_dim,
            transport_kind="gauge_rope",
            anchor_embeddings=v_g["numeric"].data,
        )

        x_g = _apply_sensor_distortion(
            seq_g,
            rng=np.random.default_rng(seed + 201),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.lorenz_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_tr = _apply_sensor_distortion(
            v_tr["sequence"].data.reshape(splits["train"].n_anchors, -1),
            rng=np.random.default_rng(seed + 202),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.lorenz_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_pr = _apply_sensor_distortion(
            v_pr["sequence"].data.reshape(splits["probe_train"].n_anchors, -1),
            rng=np.random.default_rng(seed + 203),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.lorenz_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_ev = _apply_sensor_distortion(
            v_ev["sequence"].data.reshape(splits["eval"].n_anchors, -1),
            rng=np.random.default_rng(seed + 204),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.lorenz_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        y_g = world.render_targets(splits["ghost_pool"], horizon_steps=5)["next_state"].astype(np.float32)
        y_tr = world.render_targets(splits["train"], horizon_steps=5)["next_state"].astype(np.float32)
        y_pr = world.render_targets(splits["probe_train"], horizon_steps=5)["next_state"].astype(np.float32)
        y_ev = world.render_targets(splits["eval"], horizon_steps=5)["next_state"].astype(np.float32)
        desc = (
            f"Takens 1D x(t) delay view (y,z hidden) + Gaussian noise(std={cfg.distort_noise_std}) "
            f"+ {cfg.lorenz_nuisance_dims} nuisance channels -> 5-step 3D next_state"
        )
    elif universe == "maze":
        world = MazeWorld()
        splits = world.sample_disjoint_splits(
            {
                "ghost_pool": cfg.maze_ghost_size,
                "train": cfg.maze_train_size,
                "probe_train": cfg.maze_probe_size,
                "eval": cfg.maze_eval_size,
            },
            seed=seed + 30,
        )
        assert_disjoint_anchor_sets(splits)
        v_g = world.render_views(splits["ghost_pool"])
        v_tr = world.render_views(splits["train"])
        v_pr = world.render_views(splits["probe_train"])
        v_ev = world.render_views(splits["eval"])

        walk_g = v_g["sequence"].data.reshape(splits["ghost_pool"].n_anchors, -1)
        c_gt = world.ground_truth_chart(splits["ghost_pool"], k=10)
        c_walk = build_local_chart(
            EmbeddingBundle(
                body_id="maze_walk_view",
                layer_name="sequence_walk",
                anchor_ids=splits["ghost_pool"].anchor_ids,
                embeddings=walk_g,
            ),
            k=10,
        )
        ghost = _build_consensus_ghost_from_two_charts(world.world_id, c_gt, c_walk, seed=seed + 32)
        sheaf = lift_ghost_graph_to_sheaf(
            ghost,
            stalk_dim=cfg.continuous_stalk_dim,
            transport_kind="gauge_rope",
            anchor_embeddings=None,
        )

        x_g = _apply_sensor_distortion(
            v_g["symbolic"].data,
            rng=np.random.default_rng(seed + 301),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.maze_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_tr = _apply_sensor_distortion(
            v_tr["symbolic"].data,
            rng=np.random.default_rng(seed + 302),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.maze_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_pr = _apply_sensor_distortion(
            v_pr["symbolic"].data,
            rng=np.random.default_rng(seed + 303),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.maze_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        x_ev = _apply_sensor_distortion(
            v_ev["symbolic"].data,
            rng=np.random.default_rng(seed + 304),
            noise_std=cfg.distort_noise_std,
            n_nuisance=cfg.maze_nuisance_dims,
            nuisance_std=cfg.distort_nuisance_std,
        )
        y_g = world.render_targets(splits["ghost_pool"])["landmark_distances"].astype(np.float32)
        y_tr = world.render_targets(splits["train"])["landmark_distances"].astype(np.float32)
        y_pr = world.render_targets(splits["probe_train"])["landmark_distances"].astype(np.float32)
        y_ev = world.render_targets(splits["eval"])["landmark_distances"].astype(np.float32)
        desc = (
            f"local 3x3 wall + noisy Fourier coords(std={cfg.distort_noise_std}) "
            f"+ {cfg.maze_nuisance_dims} nuisance channels -> multi-hop BFS landmark_distances"
        )
    else:
        raise ValueError(f"Unsupported continuous/graph universe: {universe!r}.")

    conn = _compute_graph_connectivity(sheaf.n_nodes, sheaf.edge_src, sheaf.edge_dst)
    return ContinuousWorldBundle(
        universe=universe,
        world_id=world.world_id,
        splits=splits,
        ghost=ghost,
        sheaf=sheaf,
        connectivity=conn,
        x_ghost=x_g,
        y_ghost=y_g,
        x_train=x_tr,
        y_train=y_tr,
        x_probe=x_pr,
        y_probe=y_pr,
        x_eval=x_ev,
        y_eval=y_ev,
        distortion_desc=desc,
    )


def _encode_modular_binary_actions(b_vals: np.ndarray) -> np.ndarray:
    """Decompose shift residue b in Z_59 into 6 binary Cayley generator steps (-1 = pad/skip)."""
    n_gens = len(MODULAR_CAYLEY_GENS)
    b_arr = np.asarray(b_vals, dtype=np.int64)
    actions = np.full((b_arr.shape[0], n_gens), -1, dtype=np.int64)
    for bit in range(n_gens):
        mask = ((b_arr >> bit) & 1) == 1
        actions[mask, bit] = bit
    return actions


def build_discrete_world_bundle(
    universe: str,
    cfg: Exp14Config,
) -> DiscreteWorldBundle:
    """Build strictly 4-way disjoint splits and teacher-free action-typed Householder sheaf."""
    seed = int(cfg.seed)
    if universe == "modular":
        p = MODULAR_PRIME
        world = ModularArithWorld(p=p, operation="add")
        gen_set = set(MODULAR_CAYLEY_GENS)

        # Strictly disjoint partition of all p^2 = 3481 pairs:
        # ghost_pool = the 6 binary generator slices (354 pairs)
        # train / probe_train / eval = strictly disjoint non-generator pairs (b not in gens)
        all_ids = np.arange(world.n_total_pairs, dtype=np.int64)
        all_b = all_ids % p
        is_gen = np.isin(all_b, list(MODULAR_CAYLEY_GENS))
        ghost_ids = np.sort(all_ids[is_gen])
        non_gen_ids = np.sort(all_ids[~is_gen])

        # Sample train / probe_train / eval from non-generator pairs ensuring probe_train covers all p classes
        non_gen_anchors = AnchorSet(world_id=world.world_id, anchor_ids=non_gen_ids)
        chosen_splits: dict[str, AnchorSet] | None = None
        for attempt in range(40):
            cand = _partition_anchor_set(
                non_gen_anchors,
                {
                    "train": cfg.mod_train_size,
                    "probe_train": cfg.mod_probe_size,
                    "eval": cfg.mod_eval_size,
                },
                seed=seed + 40 + 1009 * attempt,
            )
            y_pr_cand = world.targets_for_anchors(cand["probe_train"])
            if int(np.unique(y_pr_cand).shape[0]) == p:
                chosen_splits = cand
                break
        if chosen_splits is None:
            raise RuntimeError(
                f"Failed to sample Modular probe_train covering all {p} residue classes."
            )

        splits = {
            "ghost_pool": AnchorSet(world_id=world.world_id, anchor_ids=ghost_ids),
            "train": chosen_splits["train"],
            "probe_train": chosen_splits["probe_train"],
            "eval": chosen_splits["eval"],
        }
        assert_disjoint_anchor_sets(splits)

        # Build teacher-free Cayley transition sheaf strictly from unlabeled ghost_pool transitions
        gen_to_act = {g: idx for idx, g in enumerate(MODULAR_CAYLEY_GENS)}
        ga = ghost_ids // p
        gb = ghost_ids % p
        transitions = np.stack(
            [
                ga,
                np.asarray([gen_to_act[int(bv)] for bv in gb], dtype=np.int64),
                (ga + gb) % p,
            ],
            axis=1,
        ).astype(np.int64)
        action_labels = tuple(f"add_{g}" for g in MODULAR_CAYLEY_GENS)
        d_mod = int(cfg.modular_stalk_dim)
        sheaf = build_action_typed_transition_sheaf(
            world.world_id,
            np.arange(p, dtype=np.int64),
            transitions,
            action_labels,
            stalk_dim=d_mod,
            transport_kind="householder",
            n_householder=d_mod,
            seed=seed,
        )

        # Render fair Trap-1 views & action sequences
        v_g = world.render_views(splits["ghost_pool"])
        v_tr = world.render_views(splits["train"])
        v_pr = world.render_views(splits["probe_train"])
        v_ev = world.render_views(splits["eval"])

        tok_tr = v_tr["tokens"].data.astype(np.int64)
        tok_pr = v_pr["tokens"].data.astype(np.int64)
        tok_ev = v_ev["tokens"].data.astype(np.int64)

        conn = _compute_graph_connectivity(sheaf.n_nodes, sheaf.edge_src, sheaf.edge_dst)
        return DiscreteWorldBundle(
            universe="modular",
            world_id=world.world_id,
            splits=splits,
            sheaf=sheaf,
            connectivity=conn,
            commutator_norm=float(sheaf.commutator_norm()),
            raw_x_ghost=v_g["onehot"].data.astype(np.float32),
            raw_y_ghost=world.targets_for_anchors(splits["ghost_pool"]).astype(np.int64),
            raw_x_probe=v_pr["onehot"].data.astype(np.float32),
            raw_x_eval=v_ev["onehot"].data.astype(np.float32),
            init_train=tok_tr[:, 0].copy(),
            init_probe=tok_pr[:, 0].copy(),
            init_eval=tok_ev[:, 0].copy(),
            actions_train=_encode_modular_binary_actions(tok_tr[:, 1]),
            actions_probe=_encode_modular_binary_actions(tok_pr[:, 1]),
            actions_eval=_encode_modular_binary_actions(tok_ev[:, 1]),
            y_train=world.targets_for_anchors(splits["train"]).astype(np.int64),
            y_probe=world.targets_for_anchors(splits["probe_train"]).astype(np.int64),
            y_eval=world.targets_for_anchors(splits["eval"]).astype(np.int64),
            tf_tokens_train=tok_tr,
            tf_tokens_probe=tok_pr,
            tf_tokens_eval=tok_ev,
            tf_vocab_size=p,
            tf_seq_len=2,
            extra={
                "p": p,
                "n_classes": p,
                "n_generators": len(MODULAR_CAYLEY_GENS),
                "n_ghost_transitions": int(transitions.shape[0]),
                "non_generator_eval_verified": bool(
                    not np.any(np.isin(tok_ev[:, 1], list(gen_set)))
                ),
            },
        )

    if universe == "dyck":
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
        splits = world.sample_disjoint_splits(
            {
                "ghost_pool": cfg.dyck_ghost_size,
                "train": cfg.dyck_train_size,
                "probe_train": cfg.dyck_probe_size,
                "eval": cfg.dyck_eval_size,
            },
            seed=seed + 50,
        )
        assert_disjoint_anchor_sets(splits)
        str_overlap = float(world.compute_string_overlap_rate(splits))
        if str_overlap > 0.0:
            raise RuntimeError(f"Non-zero Dyck string overlap detected across splits: {str_overlap}.")

        # Extract unlabeled state-action transitions STRICTLY from ghost_pool sequences ONLY
        states = list(world._pool.states)
        state_to_idx = {s: idx for idx, s in enumerate(states)}
        trans_set: set[tuple[int, int, int]] = set()
        ghost_tokens = world.get_tokens(splits["ghost_pool"])
        for seq in ghost_tokens:
            stack: list[int] = []
            for raw_tok in seq:
                tok = int(raw_tok)
                if tok == 0:
                    continue
                u = state_to_idx[tuple(stack)]
                if 1 <= tok <= 2:
                    stack.append(tok)
                else:
                    stack.pop()
                v = state_to_idx[tuple(stack)]
                trans_set.add((u, tok - 1, v))

        transitions = np.asarray(sorted(trans_set), dtype=np.int64)
        n_states = len(states)
        d_dyck = int(cfg.dyck_stalk_dim)
        sheaf = build_action_typed_transition_sheaf(
            world.world_id,
            np.arange(n_states, dtype=np.int64),
            transitions,
            DYCK_ACTION_LABELS,
            stalk_dim=d_dyck,
            transport_kind="householder",
            n_householder=d_dyck,
            seed=seed,
        )

        # Deterministic state_idx -> stack_slots lookup for Mode 1 exact-match decoding
        state_to_slots = np.zeros((n_states, params.max_depth_slots), dtype=np.int64)
        for s_idx, stack_tup in enumerate(states):
            for pos, btype in enumerate(stack_tup):
                state_to_slots[s_idx, pos] = int(btype)

        tok_tr = world.get_tokens(splits["train"]).astype(np.int64)
        tok_pr = world.get_tokens(splits["probe_train"]).astype(np.int64)
        tok_ev = world.get_tokens(splits["eval"]).astype(np.int64)

        conn = _compute_graph_connectivity(sheaf.n_nodes, sheaf.edge_src, sheaf.edge_dst)
        return DiscreteWorldBundle(
            universe="dyck",
            world_id=world.world_id,
            splits=splits,
            sheaf=sheaf,
            connectivity=conn,
            commutator_norm=float(sheaf.commutator_norm()),
            raw_x_ghost=world.render_flat_onehot_view(splits["ghost_pool"]).data.astype(np.float32),
            raw_y_ghost=world.render_targets(splits["ghost_pool"])["stack_slots"].astype(np.int64),
            raw_x_probe=world.render_flat_onehot_view(splits["probe_train"]).data.astype(np.float32),
            raw_x_eval=world.render_flat_onehot_view(splits["eval"]).data.astype(np.float32),
            init_train=np.zeros(tok_tr.shape[0], dtype=np.int64),
            init_probe=np.zeros(tok_pr.shape[0], dtype=np.int64),
            init_eval=np.zeros(tok_ev.shape[0], dtype=np.int64),
            actions_train=(tok_tr - 1).astype(np.int64),
            actions_probe=(tok_pr - 1).astype(np.int64),
            actions_eval=(tok_ev - 1).astype(np.int64),
            y_train=world.render_targets(splits["train"])["stack_slots"].astype(np.int64),
            y_probe=world.render_targets(splits["probe_train"])["stack_slots"].astype(np.int64),
            y_eval=world.render_targets(splits["eval"])["stack_slots"].astype(np.int64),
            tf_tokens_train=tok_tr,
            tf_tokens_probe=tok_pr,
            tf_tokens_eval=tok_ev,
            tf_vocab_size=params.vocab_size,
            tf_seq_len=params.seq_len,
            extra={
                "n_states": n_states,
                "n_slots": params.max_depth_slots,
                "n_slot_classes": 3,
                "output_dim": params.max_depth_slots * 3,
                "state_to_slots": state_to_slots,
                "eval_state_indices": world._pool.state_indices[splits["eval"].anchor_ids].copy(),
                "n_ghost_transitions": int(transitions.shape[0]),
                "string_overlap_rate": str_overlap,
            },
        )

    raise ValueError(f"Unsupported discrete universe: {universe!r}.")


# ---------------------------------------------------------------------------
# 4. Mode 1 & Mode 2 Execution Engines (Continuous/Graph & Discrete)
# ---------------------------------------------------------------------------


def _run_continuous_mode1(
    bundle: ContinuousWorldBundle,
    donor_sheaf: ActionTypedGhostSheaf,
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Run Pure 0-Backprop Mode 1 on a continuous/graph world with all causal controls."""
    sheaf_cfg_rope = SheafHopfieldConfig(
        n_steps=cfg.sheaf_n_steps,
        dt=cfg.sheaf_dt,
        transport_mode="gauge_rope",
    )
    sheaf_cfg_scalar = SheafHopfieldConfig(
        n_steps=cfg.sheaf_n_steps,
        dt=cfg.sheaf_dt,
        transport_mode="scalar",
    )

    sh_deg = make_rewired_null_sheaf(bundle.sheaf, mode="degree_preserving", seed=cfg.seed + 1)
    sh_er = make_rewired_null_sheaf(bundle.sheaf, mode="erdos_renyi", seed=cfg.seed + 2)
    sh_swap = make_swapped_null_sheaf(bundle.sheaf, donor_sheaf, seed=cfg.seed + 3)

    substrates: dict[str, SheafHopfieldSubstrate] = {
        "matched_sheaf_hopfield": SheafHopfieldSubstrate(
            bundle.sheaf, config=sheaf_cfg_rope, seed=cfg.seed
        ).to(runtime.device),
        "scalar_diffusion": SheafHopfieldSubstrate(
            bundle.sheaf, config=sheaf_cfg_scalar, seed=cfg.seed
        ).to(runtime.device),
        "rewired_deg": SheafHopfieldSubstrate(
            sh_deg, config=sheaf_cfg_rope, seed=cfg.seed
        ).to(runtime.device),
        "rewired_er": SheafHopfieldSubstrate(
            sh_er, config=sheaf_cfg_rope, seed=cfg.seed
        ).to(runtime.device),
        "swapped": SheafHopfieldSubstrate(
            sh_swap, config=sheaf_cfg_rope, seed=cfg.seed
        ).to(runtime.device),
    }

    conditions: dict[str, Any] = {}
    for cond_name, sub in substrates.items():
        res_ev = sub.execute_mode1_zero_grad(
            bundle.x_ghost,
            bundle.y_ghost,
            bundle.x_eval,
            sigma=None,
            ridge_lambda=cfg.mode1_ridge_lambda,
        )
        res_pr = sub.execute_mode1_zero_grad(
            bundle.x_ghost,
            bundle.y_ghost,
            bundle.x_probe,
            sigma=None,
            ridge_lambda=cfg.mode1_ridge_lambda,
        )
        preds_ev = to_fp32_cpu_numpy(res_ev.predictions, name=f"{bundle.universe}_{cond_name}_pred")
        z_ev = to_fp32_cpu_numpy(res_ev.query_states, name=f"{bundle.universe}_{cond_name}_z_ev")
        z_pr = to_fp32_cpu_numpy(res_pr.query_states, name=f"{bundle.universe}_{cond_name}_z_pr")

        direct_r2 = _compute_r2(bundle.y_eval, preds_ev)
        probe_res = evaluate_frozen_linear_probe(
            z_pr,
            bundle.y_probe,
            z_ev,
            bundle.y_eval,
            ridge_alpha=cfg.probe_ridge_alpha,
        )
        health = _representation_health_dict(
            bundle.world_id,
            f"mode1_{cond_name}",
            bundle.splits["eval"].anchor_ids,
            z_ev,
        )
        conditions[cond_name] = {
            "direct_metric": float(direct_r2),
            "probe_metric": float(probe_res.r2),
            "sigma": float(res_ev.sigma),
            "ridge_lambda": float(res_ev.ridge_lambda),
            "health": health,
        }

    # Fair Trap-1 raw-input kernel Ridge baseline (identical anchors, distorted inputs, ridge_lambda)
    raw_res = substrates["matched_sheaf_hopfield"].evaluate_raw_input_kernel_baseline(
        bundle.x_ghost,
        bundle.y_ghost,
        bundle.x_eval,
        sigma=None,
        ridge_lambda=cfg.mode1_ridge_lambda,
    )
    raw_preds = to_fp32_cpu_numpy(raw_res.predictions, name=f"{bundle.universe}_raw_pred")
    raw_direct_r2 = _compute_r2(bundle.y_eval, raw_preds)
    raw_probe = evaluate_frozen_linear_probe(
        bundle.x_probe,
        bundle.y_probe,
        bundle.x_eval,
        bundle.y_eval,
        ridge_alpha=cfg.probe_ridge_alpha,
    )
    conditions["raw_input_kernel"] = {
        "direct_metric": float(raw_direct_r2),
        "probe_metric": float(raw_probe.r2),
        "sigma": float(raw_res.sigma),
        "ridge_lambda": float(raw_res.ridge_lambda),
        "health": _representation_health_dict(
            bundle.world_id,
            "mode1_raw_input",
            bundle.splits["eval"].anchor_ids,
            bundle.x_eval,
        ),
    }

    matched_m = conditions["matched_sheaf_hopfield"]["direct_metric"]
    delta_vs_raw = float(matched_m - conditions["raw_input_kernel"]["direct_metric"])
    causal_wins = {
        "vs_rewired_deg": bool(matched_m > conditions["rewired_deg"]["direct_metric"]),
        "vs_rewired_er": bool(matched_m > conditions["rewired_er"]["direct_metric"]),
        "vs_swapped": bool(matched_m > conditions["swapped"]["direct_metric"]),
    }

    return {
        "metric_name": "r2",
        "distortion": bundle.distortion_desc,
        "conditions": conditions,
        "delta_vs_raw_input_kernel": delta_vs_raw,
        "delta_vs_scalar_diffusion": float(matched_m - conditions["scalar_diffusion"]["direct_metric"]),
        "causal_wins": causal_wins,
        "n_causal_wins": int(sum(1 for v in causal_wins.values() if v)),
        "_sheaves": {
            "matched": bundle.sheaf,
            "rewired_deg": sh_deg,
            "rewired_er": sh_er,
            "swapped": sh_swap,
        },
    }


def _train_continuous_mode2_model(
    model: nn.Module,
    params: list[nn.Parameter],
    x_train: np.ndarray,
    y_train_norm: np.ndarray,
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
    *,
    seed: int,
) -> dict[str, Any]:
    """Train continuous Mode 2 model under unified AdamW hyperparameters."""
    seed_runtime(seed)
    init_norm = _params_l2_norm(params)
    opt = torch.optim.AdamW(
        params,
        lr=cfg.mode2_lr_cont,
        weight_decay=cfg.mode2_weight_decay,
        betas=cfg.adam_betas,
        eps=cfg.adam_eps,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.mode2_epochs_cont, 1))

    x_t = torch.from_numpy(x_train).to(device=runtime.device, dtype=torch.float32)
    y_t = torch.from_numpy(y_train_norm).to(device=runtime.device, dtype=torch.float32)
    n_samples = int(x_t.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    final_loss = 0.0
    for _ in range(cfg.mode2_epochs_cont):
        model.train()
        perm = torch.randperm(n_samples, generator=gen).to(runtime.device)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, cfg.mode2_batch_size):
            idx = perm[start : start + cfg.mode2_batch_size]
            opt.zero_grad(set_to_none=True)
            with autocast_context(runtime, phase="train"):
                preds = model(x_t[idx])
            with autocast_context(runtime, phase="loss"):
                loss = F.mse_loss(preds.float(), y_t[idx].float())
                if isinstance(model, GhostSubstrateTrunkModel):
                    loss = loss + model.boundary_regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()
            epoch_loss += float(loss.detach().cpu().item())
            n_batches += 1
        sched.step()
        final_loss = epoch_loss / max(n_batches, 1)

    return {
        "init_trainable_l2_norm": float(init_norm),
        "final_trainable_l2_norm": float(_params_l2_norm(params)),
        "final_train_loss": float(final_loss),
    }


def _eval_continuous_mode2_model(
    model: nn.Module,
    is_ghost_model: bool,
    bundle: ContinuousWorldBundle,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
    cond_name: str,
) -> dict[str, Any]:
    """Evaluate continuous Mode 2 model (direct_metric, probe_metric, health) strictly in fp32."""
    model.eval()
    x_pr = torch.from_numpy(bundle.x_probe).to(device=runtime.device, dtype=torch.float32)
    x_ev = torch.from_numpy(bundle.x_eval).to(device=runtime.device, dtype=torch.float32)
    y_pr_n = (bundle.y_probe - y_mean) / y_std
    y_ev_n = (bundle.y_eval - y_mean) / y_std

    with torch.no_grad(), autocast_context(runtime, phase="eval"):
        if is_ghost_model:
            pred_ev_t, feats_ev = model.forward_with_features(x_ev)
            _, feats_pr = model.forward_with_features(x_pr)
            z_ev = to_fp32_cpu_numpy(feats_ev["latent"], name=f"{cond_name}_z_ev")
            z_pr = to_fp32_cpu_numpy(feats_pr["latent"], name=f"{cond_name}_z_pr")
        else:
            pred_ev_t, z_ev_t = model.forward_with_latent(x_ev)
            _, z_pr_t = model.forward_with_latent(x_pr)
            z_ev = to_fp32_cpu_numpy(z_ev_t, name=f"{cond_name}_z_ev")
            z_pr = to_fp32_cpu_numpy(z_pr_t, name=f"{cond_name}_z_pr")
        pred_ev = to_fp32_cpu_numpy(pred_ev_t, name=f"{cond_name}_pred_ev")

    direct_r2 = _compute_r2(y_ev_n, pred_ev)
    probe_res = evaluate_frozen_linear_probe(
        z_pr,
        y_pr_n,
        z_ev,
        y_ev_n,
        ridge_alpha=cfg.probe_ridge_alpha,
    )
    health = _representation_health_dict(
        bundle.world_id,
        f"mode2_{cond_name}",
        bundle.splits["eval"].anchor_ids,
        z_ev,
    )
    return {
        "direct_metric": float(direct_r2),
        "probe_metric": float(probe_res.r2),
        "health": health,
    }


def _run_continuous_mode2(
    bundle: ContinuousWorldBundle,
    sheaves: Mapping[str, ActionTypedGhostSheaf],
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Run Mode 2 Frozen Ghost Substrate Trunk Replacement on a continuous/graph world."""
    # Compute train-only normalization stats (zero probe/eval leak)
    x_mean = np.mean(bundle.x_train, axis=0).astype(np.float32)
    x_std = np.std(bundle.x_train, axis=0, ddof=0).astype(np.float32)
    x_std = np.where(x_std < 1e-6, 1.0, x_std).astype(np.float32)
    y_mean = np.mean(bundle.y_train, axis=0).astype(np.float32)
    y_std = np.std(bundle.y_train, axis=0, ddof=0).astype(np.float32)
    y_std = np.where(y_std < 1e-6, 1.0, y_std).astype(np.float32)
    y_train_norm = ((bundle.y_train - y_mean) / y_std).astype(np.float32)

    sheaf_cfg = SheafHopfieldConfig(
        n_steps=cfg.sheaf_n_steps,
        dt=cfg.sheaf_dt,
        transport_mode="gauge_rope",
        cache_anchor_trajectory=True,
    )
    sheaf_cfg_uncached = SheafHopfieldConfig(
        n_steps=cfg.sheaf_n_steps,
        dt=cfg.sheaf_dt,
        transport_mode="gauge_rope",
        cache_anchor_trajectory=False,
    )
    trunk_cfg = GhostSubstrateTrunkConfig(
        input_dim=int(bundle.x_train.shape[1]),
        stalk_dim=int(cfg.continuous_stalk_dim),
        output_dim=int(bundle.y_train.shape[1]),
        hidden_dim=int(cfg.mode2_hidden_dim),
        task_type="regression",
        use_anchored_harmonic_head=True,
        freeze_substrate=True,
        output_head_seed=ANCHORED_HEAD_SEED,
        use_input_norm=True,
        use_target_norm=False,
        residual_scale=0.0,
        boundary_mode="geometric",
        use_input_boundary=True,
        use_hopfield_readout=False,
        geometric_smooth_steps=2,
        dirichlet_reg_weight=float(cfg.mode2_dirichlet_reg_weight),
    )

    conditions: dict[str, Any] = {}
    matched_model_for_latency: GhostSubstrateTrunkModel | None = None

    # 1. Random init baseline (untrained, P-1 oracle > random check)
    seed_runtime(cfg.seed + 500)
    rand_sub = SheafHopfieldSubstrate(sheaves["matched"], config=sheaf_cfg, seed=cfg.seed)
    rand_model = GhostSubstrateTrunkModel(rand_sub, trunk_cfg).to(runtime.device)
    rand_model.set_input_stats(x_mean, x_std)
    rand_model.set_geometric_anchors(bundle.x_ghost)
    rand_model.verify_frozen_substrate_contract()
    conditions["random_init"] = {
        **_eval_continuous_mode2_model(
            rand_model, True, bundle, y_mean, y_std, cfg, runtime, "random_init"
        ),
        "param_counts": rand_model.parameter_count_summary(),
    }

    # 2. Frozen Ghost substrate conditions (matched + causal nulls, symmetric geometric boundary)
    cond_to_sheaf = (
        ("matched_frozen_substrate", "matched"),
        ("rewired_deg_substrate", "rewired_deg"),
        ("rewired_er_substrate", "rewired_er"),
        ("swapped_substrate", "swapped"),
    )
    for idx_c, (cond_name, sheaf_key) in enumerate(cond_to_sheaf):
        seed_runtime(cfg.seed + 600)
        sub = SheafHopfieldSubstrate(sheaves[sheaf_key], config=sheaf_cfg, seed=cfg.seed)
        model = GhostSubstrateTrunkModel(sub, trunk_cfg).to(runtime.device)
        model.set_input_stats(x_mean, x_std)
        model.set_geometric_anchors(bundle.x_ghost)
        model.verify_frozen_substrate_contract()
        train_stats = _train_continuous_mode2_model(
            model,
            model.trainable_boundary_parameters(),
            bundle.x_train,
            y_train_norm,
            cfg,
            runtime,
            seed=cfg.seed + 700 + idx_c,
        )
        eval_stats = _eval_continuous_mode2_model(
            model, True, bundle, y_mean, y_std, cfg, runtime, cond_name
        )
        conditions[cond_name] = {
            **eval_stats,
            "train_telemetry": train_stats,
            "param_counts": model.parameter_count_summary(),
        }
        if cond_name == "matched_frozen_substrate":
            matched_model_for_latency = model

    # 2b. OFAT: Legacy unconstrained MLP boundary (matched vs rewired_deg) exposing reservoir bypass
    mlp_trunk_cfg = GhostSubstrateTrunkConfig(
        input_dim=int(bundle.x_train.shape[1]),
        stalk_dim=int(cfg.continuous_stalk_dim),
        output_dim=int(bundle.y_train.shape[1]),
        hidden_dim=int(cfg.mode2_hidden_dim),
        task_type="regression",
        use_anchored_harmonic_head=True,
        freeze_substrate=True,
        output_head_seed=ANCHORED_HEAD_SEED,
        use_input_norm=True,
        use_target_norm=False,
        residual_scale=0.0,
        boundary_mode="mlp",
        use_input_boundary=True,
        use_hopfield_readout=False,
    )
    ofat_mlp: dict[str, Any] = {}
    for idx_o, (o_name, sh_key) in enumerate(
        (("matched_mlp", "matched"), ("rewired_deg_mlp", "rewired_deg"))
    ):
        seed_runtime(cfg.seed + 600)
        sub_o = SheafHopfieldSubstrate(sheaves[sh_key], config=sheaf_cfg, seed=cfg.seed)
        mod_o = GhostSubstrateTrunkModel(sub_o, mlp_trunk_cfg).to(runtime.device)
        mod_o.set_input_stats(x_mean, x_std)
        _train_continuous_mode2_model(
            mod_o,
            mod_o.trainable_boundary_parameters(),
            bundle.x_train,
            y_train_norm,
            cfg,
            runtime,
            seed=cfg.seed + 750 + idx_o,
        )
        ev_o = _eval_continuous_mode2_model(
            mod_o, True, bundle, y_mean, y_std, cfg, runtime, f"ofat_{o_name}"
        )
        ofat_mlp[o_name] = {
            "direct_metric": float(ev_o["direct_metric"]),
            "probe_metric": float(ev_o["probe_metric"]),
            "trainable_boundary_params": int(mod_o.parameter_count_summary()["trainable_boundary_params"]),
        }
    ofat_mlp["mlp_causal_margin_vs_deg"] = float(
        ofat_mlp["matched_mlp"]["direct_metric"] - ofat_mlp["rewired_deg_mlp"]["direct_metric"]
    )
    ofat_mlp["geometric_causal_margin_vs_deg"] = float(
        conditions["matched_frozen_substrate"]["direct_metric"]
        - conditions["rewired_deg_substrate"]["direct_metric"]
    )

    # 2c. Exact equivalence check: cached vs uncached anchor trajectory
    if matched_model_for_latency is None:
        raise RuntimeError("matched_frozen_substrate was not constructed.")
    sub_uncached = SheafHopfieldSubstrate(
        sheaves["matched"], config=sheaf_cfg_uncached, seed=cfg.seed
    ).to(runtime.device)
    with torch.no_grad():
        x_chk = torch.from_numpy(bundle.x_eval[:32]).to(device=runtime.device, dtype=torch.float32)
        if matched_model_for_latency.geometric_boundary is None:
            raise RuntimeError("Expected geometric_boundary on continuous Mode 2 model.")
        att_logits = matched_model_for_latency.geometric_boundary(x_chk)
        aff_chk = F.softmax(att_logits, dim=-1)
        q_chk = aff_chk @ matched_model_for_latency.substrate.anchor_states.to(dtype=torch.float32)
        z_cached = matched_model_for_latency.substrate.forward_states(q_chk, aff_chk)
        z_uncached = sub_uncached.forward_states(q_chk, aff_chk)
        cache_equiv_diff = float(torch.max(torch.abs(z_cached - z_uncached)).item())

    # 3. Matched-param Vanilla Transformer reference (also serves as supervised_oracle)
    seed_runtime(cfg.seed + 800)
    tf_model = VanillaTransformerContinuous(
        input_dim=int(bundle.x_train.shape[1]),
        latent_dim=int(cfg.continuous_stalk_dim),
        output_dim=int(bundle.y_train.shape[1]),
        d_model=48,
        nhead=4,
        dim_feedforward=96,
        n_layers=2,
        n_tokens=4,
        output_head_seed=ANCHORED_HEAD_SEED,
    ).to(runtime.device)
    tf_model.set_input_stats(x_mean, x_std)
    tf_trainable = [p for p in tf_model.parameters() if p.requires_grad]
    tf_cfg_for_lr = Exp14Config(
        **{**cfg.to_dict(), "adam_betas": cfg.adam_betas, "mode2_lr_cont": 3e-3}
    )
    tf_train_stats = _train_continuous_mode2_model(
        tf_model,
        tf_trainable,
        bundle.x_train,
        y_train_norm,
        tf_cfg_for_lr,
        runtime,
        seed=cfg.seed + 801,
    )
    tf_eval_stats = _eval_continuous_mode2_model(
        tf_model, False, bundle, y_mean, y_std, cfg, runtime, "vanilla_transformer"
    )
    tf_param_count = int(sum(p.numel() for p in tf_trainable))
    conditions["vanilla_transformer"] = {
        **tf_eval_stats,
        "train_telemetry": tf_train_stats,
        "param_counts": {
            "total_trainable_params": tf_param_count,
            "total_params": int(sum(p.numel() for p in tf_model.parameters())),
        },
    }

    # 4. Measure real wall-clock batched latency (ms/batch) on active device
    if matched_model_for_latency is None:
        raise RuntimeError("matched_frozen_substrate was not constructed.")
    matched_model_for_latency.eval()
    tf_model.eval()
    b_lat = min(int(cfg.latency_batch_size), int(bundle.x_eval.shape[0]))
    x_bench = torch.from_numpy(bundle.x_eval[:b_lat]).to(device=runtime.device, dtype=torch.float32)

    ghost_ms = _measure_latency_ms(
        lambda: matched_model_for_latency(x_bench),
        runtime,
        warmup=cfg.latency_warmup_iters,
        iters=cfg.latency_timed_iters,
    )
    tf_ms = _measure_latency_ms(
        lambda: tf_model(x_bench),
        runtime,
        warmup=cfg.latency_warmup_iters,
        iters=cfg.latency_timed_iters,
    )
    ratio = float(ghost_ms / max(tf_ms, 1e-6))

    matched_m = conditions["matched_frozen_substrate"]["direct_metric"]
    causal_wins = {
        "vs_rewired_deg": bool(matched_m > conditions["rewired_deg_substrate"]["direct_metric"]),
        "vs_rewired_er": bool(matched_m > conditions["rewired_er_substrate"]["direct_metric"]),
        "vs_swapped": bool(matched_m > conditions["swapped_substrate"]["direct_metric"]),
    }
    oracle_gt_random = bool(
        conditions["vanilla_transformer"]["direct_metric"]
        > conditions["random_init"]["direct_metric"]
    )

    return {
        "metric_name": "r2",
        "conditions": conditions,
        "causal_wins": causal_wins,
        "n_causal_wins": int(sum(1 for v in causal_wins.values() if v)),
        "oracle_gt_random": oracle_gt_random,
        "ofat_mlp_boundary": ofat_mlp,
        "cache_vs_uncached_max_abs_diff": float(cache_equiv_diff),
        "latency_telemetry": {
            "batch_size": int(b_lat),
            "ghost_substrate_ms_per_batch": float(ghost_ms),
            "vanilla_transformer_ms_per_batch": float(tf_ms),
            "latency_ratio_vs_transformer": float(ratio),
        },
    }


def _run_discrete_mode1(
    bundle: DiscreteWorldBundle,
    donor_sheaf: ActionTypedGhostSheaf,
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Run Pure 0-Backprop Mode 1 Action Rollout on Modular Z_59 or Dyck-2."""
    d = int(bundle.sheaf.stalk_dim)
    cfg_hh = ActionTransportConfig(stalk_dim=d, transport_mode="householder")
    cfg_sc = ActionTransportConfig(stalk_dim=d, transport_mode="scalar_diffusion")

    sh_deg = make_rewired_null_sheaf(bundle.sheaf, mode="degree_preserving", seed=cfg.seed + 1)
    sh_er = make_rewired_null_sheaf(bundle.sheaf, mode="erdos_renyi", seed=cfg.seed + 2)
    sh_swap = make_swapped_null_sheaf(bundle.sheaf, donor_sheaf, seed=cfg.seed + 3)

    executors: dict[str, ActionTypedSheafExecutor] = {
        "matched_action_householder": ActionTypedSheafExecutor(
            bundle.sheaf, config=cfg_hh, seed=cfg.seed
        ).to(runtime.device),
        "scalar_diffusion": ActionTypedSheafExecutor(
            bundle.sheaf, config=cfg_sc, seed=cfg.seed
        ).to(runtime.device),
        "rewired_deg": ActionTypedSheafExecutor(
            sh_deg, config=cfg_hh, seed=cfg.seed
        ).to(runtime.device),
        "rewired_er": ActionTypedSheafExecutor(
            sh_er, config=cfg_hh, seed=cfg.seed
        ).to(runtime.device),
        "swapped": ActionTypedSheafExecutor(
            sh_swap, config=cfg_hh, seed=cfg.seed
        ).to(runtime.device),
    }

    conditions: dict[str, Any] = {}
    is_dyck = bundle.universe == "dyck"

    for cond_name, executor in executors.items():
        res_ev = executor.predict_mode1_from_actions(bundle.init_eval, bundle.actions_eval)
        res_pr = executor.predict_mode1_from_actions(bundle.init_probe, bundle.actions_probe)
        pred_anchors = res_ev.predicted_anchor_indices.detach().cpu().numpy()
        z_ev = to_fp32_cpu_numpy(res_ev.final_states, name=f"{bundle.universe}_{cond_name}_z_ev")
        z_pr = to_fp32_cpu_numpy(res_pr.final_states, name=f"{bundle.universe}_{cond_name}_z_pr")

        if is_dyck:
            state_to_slots = bundle.extra["state_to_slots"]
            pred_slots = state_to_slots[pred_anchors]
            exact_match = float(np.mean(np.all(pred_slots == bundle.y_eval, axis=1)))
            slot_acc = float(np.mean(pred_slots == bundle.y_eval))
            probe_exact, probe_slot = _evaluate_dyck_multislot_probe(
                z_pr,
                bundle.y_probe,
                z_ev,
                bundle.y_eval,
                n_slots=int(bundle.extra["n_slots"]),
                n_classes=int(bundle.extra["n_slot_classes"]),
                ridge_alpha=cfg.probe_ridge_alpha,
            )
            entry: dict[str, Any] = {
                "direct_metric": float(exact_match),
                "slot_accuracy": float(slot_acc),
                "probe_metric": float(probe_exact),
                "probe_slot_accuracy": float(probe_slot),
            }
        else:
            acc = float(np.mean(pred_anchors == bundle.y_eval))
            probe_res = evaluate_frozen_classification_probe(
                z_pr,
                bundle.y_probe,
                z_ev,
                bundle.y_eval,
                num_classes=int(bundle.extra["n_classes"]),
                ridge_alpha=cfg.probe_ridge_alpha,
            )
            entry = {
                "direct_metric": float(acc),
                "probe_metric": float(probe_res.accuracy),
            }

        entry["commutator_norm"] = float(executor.commutator_norm)
        entry["health"] = _representation_health_dict(
            bundle.world_id,
            f"mode1_{cond_name}",
            bundle.splits["eval"].anchor_ids,
            z_ev,
        )
        conditions[cond_name] = entry

    # Fair Trap-1 raw-input RBF Kernel Ridge baseline (fitted strictly on ghost_pool)
    if is_dyck:
        raw_pred_slots = _raw_kernel_ridge_multislot(
            bundle.raw_x_ghost,
            bundle.raw_y_ghost,
            bundle.raw_x_eval,
            n_slots=int(bundle.extra["n_slots"]),
            n_classes=int(bundle.extra["n_slot_classes"]),
            ridge_lambda=cfg.mode1_ridge_lambda,
        )
        raw_exact = float(np.mean(np.all(raw_pred_slots == bundle.y_eval, axis=1)))
        raw_slot = float(np.mean(raw_pred_slots == bundle.y_eval))
        raw_probe_exact, raw_probe_slot = _evaluate_dyck_multislot_probe(
            bundle.raw_x_probe,
            bundle.y_probe,
            bundle.raw_x_eval,
            bundle.y_eval,
            n_slots=int(bundle.extra["n_slots"]),
            n_classes=int(bundle.extra["n_slot_classes"]),
            ridge_alpha=cfg.probe_ridge_alpha,
        )
        conditions["raw_input_kernel"] = {
            "direct_metric": float(raw_exact),
            "slot_accuracy": float(raw_slot),
            "probe_metric": float(raw_probe_exact),
            "probe_slot_accuracy": float(raw_probe_slot),
            "health": _representation_health_dict(
                bundle.world_id,
                "mode1_raw_input",
                bundle.splits["eval"].anchor_ids,
                bundle.raw_x_eval,
            ),
        }
    else:
        _, raw_preds = _raw_kernel_ridge_classification(
            bundle.raw_x_ghost,
            bundle.raw_y_ghost,
            bundle.raw_x_eval,
            n_classes=int(bundle.extra["n_classes"]),
            ridge_lambda=cfg.mode1_ridge_lambda,
        )
        raw_acc = float(np.mean(raw_preds == bundle.y_eval))
        raw_probe = evaluate_frozen_classification_probe(
            bundle.raw_x_probe,
            bundle.y_probe,
            bundle.raw_x_eval,
            bundle.y_eval,
            num_classes=int(bundle.extra["n_classes"]),
            ridge_alpha=cfg.probe_ridge_alpha,
        )
        conditions["raw_input_kernel"] = {
            "direct_metric": float(raw_acc),
            "probe_metric": float(raw_probe.accuracy),
            "health": _representation_health_dict(
                bundle.world_id,
                "mode1_raw_input",
                bundle.splits["eval"].anchor_ids,
                bundle.raw_x_eval,
            ),
        }

    # Verify exact mathematical equivalence between Householder and fused orthogonal Q_a
    ex_hh = executors["matched_action_householder"]
    ex_orth = ActionTypedSheafExecutor(
        bundle.sheaf,
        config=ActionTransportConfig(stalk_dim=d, transport_mode="orthogonal"),
        seed=cfg.seed,
    ).to(runtime.device)
    with torch.no_grad():
        res_orth = ex_orth.predict_mode1_from_actions(
            bundle.init_eval[:32], bundle.actions_eval[:32]
        )
        res_hh_sub = ex_hh.predict_mode1_from_actions(
            bundle.init_eval[:32], bundle.actions_eval[:32]
        )
        hh_vs_orth_max_diff = float(
            torch.max(torch.abs(res_orth.final_states - res_hh_sub.final_states)).item()
        )

    matched_m = conditions["matched_action_householder"]["direct_metric"]
    causal_wins = {
        "vs_rewired_deg": bool(matched_m > conditions["rewired_deg"]["direct_metric"]),
        "vs_rewired_er": bool(matched_m > conditions["rewired_er"]["direct_metric"]),
        "vs_swapped": bool(matched_m > conditions["swapped"]["direct_metric"]),
    }

    return {
        "metric_name": "exact_match" if is_dyck else "accuracy",
        "commutator_norm": float(bundle.commutator_norm),
        "householder_vs_fused_orthogonal_max_abs_diff": float(hh_vs_orth_max_diff),
        "conditions": conditions,
        "delta_vs_scalar_diffusion": float(matched_m - conditions["scalar_diffusion"]["direct_metric"]),
        "delta_vs_raw_input_kernel": float(matched_m - conditions["raw_input_kernel"]["direct_metric"]),
        "causal_wins": causal_wins,
        "n_causal_wins": int(sum(1 for v in causal_wins.values() if v)),
        "_sheaves": {
            "matched": bundle.sheaf,
            "rewired_deg": sh_deg,
            "rewired_er": sh_er,
            "swapped": sh_swap,
        },
    }


def _run_discrete_mode2(
    bundle: DiscreteWorldBundle,
    sheaves: Mapping[str, ActionTypedGhostSheaf],
    cfg: Exp14Config,
    runtime: ResolvedRuntime,
) -> dict[str, Any]:
    """Run Mode 2 Frozen Action-Typed Ghost Substrate Trunk Replacement on Modular or Dyck."""
    is_dyck = bundle.universe == "dyck"
    d = int(bundle.sheaf.stalk_dim)
    out_dim = int(bundle.extra["output_dim"]) if is_dyck else int(bundle.extra["n_classes"])
    p_mod = int(bundle.extra["p"]) if not is_dyck else 0

    # Prepare inputs for GhostSubstrateTrunkModel
    if is_dyck:
        x_tr_ghost = torch.from_numpy(bundle.init_train).to(device=runtime.device, dtype=torch.long)
        x_pr_ghost = torch.from_numpy(bundle.init_probe).to(device=runtime.device, dtype=torch.long)
        x_ev_ghost = torch.from_numpy(bundle.init_eval).to(device=runtime.device, dtype=torch.long)
        input_dim_cfg = 4
    else:
        eye_p = np.eye(p_mod, dtype=np.float32)
        x_tr_ghost = torch.from_numpy(eye_p[bundle.init_train]).to(device=runtime.device)
        x_pr_ghost = torch.from_numpy(eye_p[bundle.init_probe]).to(device=runtime.device)
        x_ev_ghost = torch.from_numpy(eye_p[bundle.init_eval]).to(device=runtime.device)
        input_dim_cfg = p_mod

    act_tr = torch.from_numpy(bundle.actions_train).to(device=runtime.device, dtype=torch.long)
    act_pr = torch.from_numpy(bundle.actions_probe).to(device=runtime.device, dtype=torch.long)
    act_ev = torch.from_numpy(bundle.actions_eval).to(device=runtime.device, dtype=torch.long)
    y_tr_t = torch.from_numpy(bundle.y_train).to(device=runtime.device, dtype=torch.long)

    # Use auto-dispatched exact orthogonal fast backend (k-gram fusion for d<=64,
    # L2-resident batched SGEMM for d>64), verified mathematically equivalent (< 1e-5)
    # against sequential orthogonal & unfused Householder below.
    exec_cfg_fused = ActionTransportConfig(
        stalk_dim=d,
        transport_mode="orthogonal",
        fusion_block_size=0,
        execution_backend="auto",
    )
    exec_cfg_seq = ActionTransportConfig(
        stalk_dim=d,
        transport_mode="orthogonal",
        fusion_block_size=1,
        execution_backend="sequential",
    )
    exec_cfg_unfused = ActionTransportConfig(stalk_dim=d, transport_mode="householder")

    trunk_cfg = GhostSubstrateTrunkConfig(
        input_dim=input_dim_cfg,
        stalk_dim=d,
        output_dim=out_dim,
        hidden_dim=int(cfg.mode2_hidden_dim),
        task_type="classification",
        use_anchored_harmonic_head=True,
        freeze_substrate=True,
        output_head_seed=ANCHORED_HEAD_SEED,
        use_input_norm=False,
        use_target_norm=False,
        residual_scale=0.0,
        boundary_mode="mlp",
        use_input_boundary=not is_dyck,
        use_hopfield_readout=True,
        hopfield_readout_beta=float(cfg.mode2_hopfield_readout_beta),
    )

    def _compute_discrete_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if is_dyck:
            n_slots = int(bundle.extra["n_slots"])
            n_cls = int(bundle.extra["n_slot_classes"])
            return F.cross_entropy(logits.float().reshape(-1, n_cls), targets.reshape(-1))
        return F.cross_entropy(logits.float(), targets)

    def _eval_discrete_model(
        model: nn.Module,
        is_ghost: bool,
        cond_name: str,
    ) -> dict[str, Any]:
        model.eval()
        with torch.no_grad(), autocast_context(runtime, phase="eval"):
            if is_ghost:
                logits_ev_t, feats_ev = model.forward_with_features(
                    x_ev_ghost, action_sequences=act_ev
                )
                _, feats_pr = model.forward_with_features(x_pr_ghost, action_sequences=act_pr)
                z_ev = to_fp32_cpu_numpy(feats_ev["latent"], name=f"{cond_name}_z_ev")
                z_pr = to_fp32_cpu_numpy(feats_pr["latent"], name=f"{cond_name}_z_pr")
            else:
                tf_ev = torch.from_numpy(bundle.tf_tokens_eval).to(device=runtime.device, dtype=torch.long)
                tf_pr = torch.from_numpy(bundle.tf_tokens_probe).to(device=runtime.device, dtype=torch.long)
                logits_ev_t, z_ev_t = model.forward_with_latent(tf_ev)
                _, z_pr_t = model.forward_with_latent(tf_pr)
                z_ev = to_fp32_cpu_numpy(z_ev_t, name=f"{cond_name}_z_ev")
                z_pr = to_fp32_cpu_numpy(z_pr_t, name=f"{cond_name}_z_pr")
            logits_ev = to_fp32_cpu_numpy(logits_ev_t, name=f"{cond_name}_logits_ev")

        health = _representation_health_dict(
            bundle.world_id,
            f"mode2_{cond_name}",
            bundle.splits["eval"].anchor_ids,
            z_ev,
        )
        if is_dyck:
            n_slots = int(bundle.extra["n_slots"])
            n_cls = int(bundle.extra["n_slot_classes"])
            preds = np.argmax(logits_ev.reshape(-1, n_slots, n_cls), axis=2)
            exact = float(np.mean(np.all(preds == bundle.y_eval, axis=1)))
            slot_acc = float(np.mean(preds == bundle.y_eval))
            p_exact, p_slot = _evaluate_dyck_multislot_probe(
                z_pr,
                bundle.y_probe,
                z_ev,
                bundle.y_eval,
                n_slots=n_slots,
                n_classes=n_cls,
                ridge_alpha=cfg.probe_ridge_alpha,
            )
            return {
                "direct_metric": float(exact),
                "slot_accuracy": float(slot_acc),
                "probe_metric": float(p_exact),
                "probe_slot_accuracy": float(p_slot),
                "health": health,
            }
        preds = np.argmax(logits_ev, axis=1)
        acc = float(np.mean(preds == bundle.y_eval))
        probe_res = evaluate_frozen_classification_probe(
            z_pr,
            bundle.y_probe,
            z_ev,
            bundle.y_eval,
            num_classes=int(bundle.extra["n_classes"]),
            ridge_alpha=cfg.probe_ridge_alpha,
        )
        return {
            "direct_metric": float(acc),
            "probe_metric": float(probe_res.accuracy),
            "health": health,
        }

    def _train_discrete_ghost(
        model: GhostSubstrateTrunkModel,
        train_seed: int,
    ) -> dict[str, Any]:
        seed_runtime(train_seed)
        params = model.trainable_boundary_parameters()
        init_norm = _params_l2_norm(params)
        opt = torch.optim.AdamW(
            params,
            lr=cfg.mode2_lr_disc,
            weight_decay=cfg.mode2_weight_decay,
            betas=cfg.adam_betas,
            eps=cfg.adam_eps,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.mode2_epochs_disc, 1))
        n_samples = int(act_tr.shape[0])
        gen = torch.Generator(device="cpu").manual_seed(train_seed)

        final_loss = 0.0
        for _ in range(cfg.mode2_epochs_disc):
            model.train()
            perm = torch.randperm(n_samples, generator=gen).to(runtime.device)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, n_samples, cfg.mode2_batch_size):
                idx = perm[start : start + cfg.mode2_batch_size]
                opt.zero_grad(set_to_none=True)
                with autocast_context(runtime, phase="train"):
                    logits = model(x_tr_ghost[idx], action_sequences=act_tr[idx])
                with autocast_context(runtime, phase="loss"):
                    loss = _compute_discrete_loss(logits, y_tr_t[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                opt.step()
                ep_loss += float(loss.detach().cpu().item())
                n_b += 1
            sched.step()
            final_loss = ep_loss / max(n_b, 1)
        return {
            "init_trainable_l2_norm": float(init_norm),
            "final_trainable_l2_norm": float(_params_l2_norm(params)),
            "final_train_loss": float(final_loss),
        }

    conditions: dict[str, Any] = {}
    matched_model_fused: GhostSubstrateTrunkModel | None = None

    # 1. Random init baseline (P-1 sanity)
    seed_runtime(cfg.seed + 500)
    rand_exec = ActionTypedSheafExecutor(sheaves["matched"], config=exec_cfg_fused, seed=cfg.seed)
    rand_model = GhostSubstrateTrunkModel(rand_exec, trunk_cfg).to(runtime.device)
    rand_model.verify_frozen_substrate_contract()
    conditions["random_init"] = {
        **_eval_discrete_model(rand_model, True, "random_init"),
        "param_counts": rand_model.parameter_count_summary(),
    }

    # 2. Frozen Ghost substrate conditions (matched + causal nulls)
    cond_to_sheaf = (
        ("matched_frozen_substrate", "matched"),
        ("rewired_deg_substrate", "rewired_deg"),
        ("rewired_er_substrate", "rewired_er"),
        ("swapped_substrate", "swapped"),
    )
    for idx_c, (cond_name, sheaf_key) in enumerate(cond_to_sheaf):
        seed_runtime(cfg.seed + 600)
        ex = ActionTypedSheafExecutor(sheaves[sheaf_key], config=exec_cfg_fused, seed=cfg.seed)
        model = GhostSubstrateTrunkModel(ex, trunk_cfg).to(runtime.device)
        model.verify_frozen_substrate_contract()
        train_stats = _train_discrete_ghost(model, cfg.seed + 700 + idx_c)
        eval_stats = _eval_discrete_model(model, True, cond_name)
        conditions[cond_name] = {
            **eval_stats,
            "train_telemetry": train_stats,
            "param_counts": model.parameter_count_summary(),
        }
        if cond_name == "matched_frozen_substrate":
            matched_model_fused = model

    # 2b. OFAT: Legacy linear readout (use_hopfield_readout=False) vs frozen Hopfield readout
    linear_trunk_cfg = GhostSubstrateTrunkConfig(
        input_dim=input_dim_cfg,
        stalk_dim=d,
        output_dim=out_dim,
        hidden_dim=int(cfg.mode2_hidden_dim),
        task_type="classification",
        use_anchored_harmonic_head=True,
        freeze_substrate=True,
        output_head_seed=ANCHORED_HEAD_SEED,
        use_input_norm=False,
        use_target_norm=False,
        residual_scale=0.0,
        boundary_mode="mlp",
        use_input_boundary=not is_dyck,
        use_hopfield_readout=False,
    )
    seed_runtime(cfg.seed + 600)
    ex_lin = ActionTypedSheafExecutor(sheaves["matched"], config=exec_cfg_fused, seed=cfg.seed)
    mod_lin = GhostSubstrateTrunkModel(ex_lin, linear_trunk_cfg).to(runtime.device)
    _train_discrete_ghost(mod_lin, cfg.seed + 750)
    ev_lin = _eval_discrete_model(mod_lin, True, "ofat_linear_readout")
    ofat_hopfield = {
        "linear_readout_direct_metric": float(ev_lin["direct_metric"]),
        "hopfield_readout_direct_metric": float(
            conditions["matched_frozen_substrate"]["direct_metric"]
        ),
        "delta_hopfield_vs_linear": float(
            conditions["matched_frozen_substrate"]["direct_metric"] - ev_lin["direct_metric"]
        ),
    }
    if is_dyck:
        ofat_hopfield["linear_readout_slot_accuracy"] = float(ev_lin["slot_accuracy"])
        ofat_hopfield["hopfield_readout_slot_accuracy"] = float(
            conditions["matched_frozen_substrate"]["slot_accuracy"]
        )

    # 2c. Exact equivalence check: fast backend (auto k-gram / batched_gemm) vs sequential reference
    if matched_model_fused is None:
        raise RuntimeError("matched_frozen_substrate was not constructed.")
    ex_seq = ActionTypedSheafExecutor(sheaves["matched"], config=exec_cfg_seq, seed=cfg.seed).to(
        runtime.device
    )
    with torch.no_grad():
        x0_chk = matched_model_fused.substrate.anchor_states[
            bundle.init_eval[:32]
        ].to(device=runtime.device, dtype=torch.float32)
        act_chk = act_ev[:32]
        z_fast = matched_model_fused.substrate.rollout_sequence(x0_chk, act_chk)
        z_seq = ex_seq.rollout_sequence(x0_chk, act_chk)
        fast_vs_seq_diff = float(torch.max(torch.abs(z_fast - z_seq)).item())

    # 3. Matched-param Vanilla Sequence Transformer reference
    seed_runtime(cfg.seed + 800)
    tf_model = VanillaTransformerDiscrete(
        vocab_size=bundle.tf_vocab_size,
        seq_len=bundle.tf_seq_len,
        latent_dim=min(d, 64),
        output_dim=out_dim,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        n_layers=2,
        output_head_seed=ANCHORED_HEAD_SEED,
    ).to(runtime.device)
    tf_trainable = [p for p in tf_model.parameters() if p.requires_grad]
    tf_init_norm = _params_l2_norm(tf_trainable)
    tf_opt = torch.optim.AdamW(
        tf_trainable,
        lr=3e-3,
        weight_decay=cfg.mode2_weight_decay,
        betas=cfg.adam_betas,
        eps=cfg.adam_eps,
    )
    tf_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tf_opt, T_max=max(cfg.mode2_epochs_disc, 1))
    tf_x_tr = torch.from_numpy(bundle.tf_tokens_train).to(device=runtime.device, dtype=torch.long)
    gen_tf = torch.Generator(device="cpu").manual_seed(cfg.seed + 801)
    tf_final_loss = 0.0
    n_samples = int(tf_x_tr.shape[0])
    for _ in range(cfg.mode2_epochs_disc):
        tf_model.train()
        perm = torch.randperm(n_samples, generator=gen_tf).to(runtime.device)
        ep_loss = 0.0
        n_b = 0
        for start in range(0, n_samples, cfg.mode2_batch_size):
            idx = perm[start : start + cfg.mode2_batch_size]
            tf_opt.zero_grad(set_to_none=True)
            with autocast_context(runtime, phase="train"):
                logits = tf_model(tf_x_tr[idx])
            with autocast_context(runtime, phase="loss"):
                loss = _compute_discrete_loss(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tf_trainable, max_norm=5.0)
            tf_opt.step()
            ep_loss += float(loss.detach().cpu().item())
            n_b += 1
        tf_sched.step()
        tf_final_loss = ep_loss / max(n_b, 1)

    tf_eval_stats = _eval_discrete_model(tf_model, False, "vanilla_transformer")
    conditions["vanilla_transformer"] = {
        **tf_eval_stats,
        "train_telemetry": {
            "init_trainable_l2_norm": float(tf_init_norm),
            "final_trainable_l2_norm": float(_params_l2_norm(tf_trainable)),
            "final_train_loss": float(tf_final_loss),
        },
        "param_counts": {
            "total_trainable_params": int(sum(p.numel() for p in tf_trainable)),
            "total_params": int(sum(p.numel() for p in tf_model.parameters())),
        },
    }

    # 4. Measure real wall-clock batched latency (ms/batch) for BOTH fused GEMM and unfused Householder
    if matched_model_fused is None:
        raise RuntimeError("matched_frozen_substrate was not constructed.")
    ex_unfused = ActionTypedSheafExecutor(
        sheaves["matched"], config=exec_cfg_unfused, seed=cfg.seed
    )
    matched_model_unfused = GhostSubstrateTrunkModel(ex_unfused, trunk_cfg).to(runtime.device)
    matched_model_fused.eval()
    matched_model_unfused.eval()
    tf_model.eval()

    b_lat = min(int(cfg.latency_batch_size), int(act_ev.shape[0]))
    x_bench_g = x_ev_ghost[:b_lat]
    act_bench = act_ev[:b_lat]
    tf_bench = torch.from_numpy(bundle.tf_tokens_eval[:b_lat]).to(device=runtime.device, dtype=torch.long)

    ghost_fused_ms = _measure_latency_ms(
        lambda: matched_model_fused(x_bench_g, action_sequences=act_bench),
        runtime,
        warmup=cfg.latency_warmup_iters,
        iters=cfg.latency_timed_iters,
    )
    ghost_unfused_ms = _measure_latency_ms(
        lambda: matched_model_unfused(x_bench_g, action_sequences=act_bench),
        runtime,
        warmup=min(cfg.latency_warmup_iters, 2),
        iters=min(cfg.latency_timed_iters, 5),
    )
    tf_ms = _measure_latency_ms(
        lambda: tf_model(tf_bench),
        runtime,
        warmup=cfg.latency_warmup_iters,
        iters=cfg.latency_timed_iters,
    )

    matched_m = conditions["matched_frozen_substrate"]["direct_metric"]
    causal_wins = {
        "vs_rewired_deg": bool(matched_m > conditions["rewired_deg_substrate"]["direct_metric"]),
        "vs_rewired_er": bool(matched_m > conditions["rewired_er_substrate"]["direct_metric"]),
        "vs_swapped": bool(matched_m > conditions["swapped_substrate"]["direct_metric"]),
    }
    # P-1 oracle > random sanity: verify supervised best (max of matched & vanilla_tf) > random_init
    # AND record vanilla_transformer > random_init separately.
    best_supervised = max(
        conditions["matched_frozen_substrate"]["direct_metric"],
        conditions["vanilla_transformer"]["direct_metric"],
    )
    oracle_gt_random = bool(best_supervised > conditions["random_init"]["direct_metric"])

    return {
        "metric_name": "exact_match" if is_dyck else "accuracy",
        "conditions": conditions,
        "causal_wins": causal_wins,
        "n_causal_wins": int(sum(1 for v in causal_wins.values() if v)),
        "oracle_gt_random": oracle_gt_random,
        "vanilla_tf_gt_random": bool(
            conditions["vanilla_transformer"]["direct_metric"]
            > conditions["random_init"]["direct_metric"]
        ),
        "ofat_hopfield_readout": ofat_hopfield,
        "fast_backend_vs_sequential_max_abs_diff": float(fast_vs_seq_diff),
        "resolved_execution_backend": str(matched_model_fused.substrate.resolved_execution_backend),
        "resolved_fusion_block_size": int(matched_model_fused.substrate.resolved_fusion_block_size),
        "latency_telemetry": {
            "batch_size": int(b_lat),
            "ghost_substrate_ms_per_batch": float(ghost_fused_ms),
            "ghost_householder_unfused_ms_per_batch": float(ghost_unfused_ms),
            "vanilla_transformer_ms_per_batch": float(tf_ms),
            "latency_ratio_vs_transformer": float(ghost_fused_ms / max(tf_ms, 1e-6)),
            "unfused_householder_ratio_vs_transformer": float(ghost_unfused_ms / max(tf_ms, 1e-6)),
        },
    }


def _verify_safetensors_roundtrip(
    cont_sheaf: ActionTypedGhostSheaf,
    disc_sheaf: ActionTypedGhostSheaf,
    cfg: Exp14Config,
) -> dict[str, Any]:
    """Verify exact safetensors roundtrip (max_abs_diff == 0.0) for both substrate classes (P-5)."""
    with tempfile.TemporaryDirectory(prefix="exp14_sf_check_") as tmpdir:
        tmp = Path(tmpdir)
        sub = SheafHopfieldSubstrate(
            cont_sheaf,
            config=SheafHopfieldConfig(n_steps=cfg.sheaf_n_steps, dt=cfg.sheaf_dt),
            seed=cfg.seed,
        )
        p_sub = tmp / "sheaf_hopfield.safetensors"
        save_substrate_safetensors(sub, p_sub)
        sub_loaded = load_substrate_safetensors(p_sub)
        sub_max_diff = 0.0
        for k, v in sub.state_dict().items():
            v2 = sub_loaded.state_dict()[k]
            if v.numel() > 0:
                diff = float(torch.max(torch.abs(v.float() - v2.float())).item())
                if diff > sub_max_diff:
                    sub_max_diff = diff

        ex = ActionTypedSheafExecutor(
            disc_sheaf,
            config=ActionTransportConfig(
                stalk_dim=disc_sheaf.stalk_dim, transport_mode="householder"
            ),
            seed=cfg.seed,
        )
        p_ex = tmp / "action_executor.safetensors"
        save_executor_safetensors(ex, p_ex)
        ex_loaded = load_executor_safetensors(p_ex)
        ex_max_diff = 0.0
        for k, v in ex.state_dict().items():
            v2 = ex_loaded.state_dict()[k]
            if v.numel() > 0:
                diff = float(torch.max(torch.abs(v.float() - v2.float())).item())
                if diff > ex_max_diff:
                    ex_max_diff = diff

    return {
        "sheaf_hopfield_max_abs_diff": float(sub_max_diff),
        "action_executor_max_abs_diff": float(ex_max_diff),
        "exact_zero_roundtrip": bool(sub_max_diff == 0.0 and ex_max_diff == 0.0),
    }


# ---------------------------------------------------------------------------
# 5. Pre-Registered Mechanical Go / Pivot Gates (NO threshold relaxation!)
# ---------------------------------------------------------------------------


def evaluate_gates(
    worlds: Mapping[str, Mapping[str, Any]],
    safetensors_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Mechanically evaluate pre-registered Phase G-0 Go/Pivot gates (G0-1 .. G0-4)."""
    # G0-1: Causal Dominance (15/15 wins in Mode 1 AND 15/15 wins in Mode 2 + oracle > random 5/5)
    m1_wins = sum(int(worlds[u]["mode1"]["n_causal_wins"]) for u in UNIVERSE_ORDER)
    m2_wins = sum(int(worlds[u]["mode2"]["n_causal_wins"]) for u in UNIVERSE_ORDER)
    m1_worlds_all3 = sum(
        1 for u in UNIVERSE_ORDER if int(worlds[u]["mode1"]["n_causal_wins"]) == 3
    )
    m2_worlds_all3 = sum(
        1 for u in UNIVERSE_ORDER if int(worlds[u]["mode2"]["n_causal_wins"]) == 3
    )
    oracle_sanity_count = sum(
        1 for u in UNIVERSE_ORDER if bool(worlds[u]["mode2"]["oracle_gt_random"])
    )
    g0_1_pass = bool(m1_wins == 15 and m2_wins == 15 and oracle_sanity_count == 5)
    g0_1_status = "PASS" if g0_1_pass else ("PARTIAL" if (m1_wins == 15 and oracle_sanity_count == 5) else "FAIL")

    # G0-2: Non-Triviality over Raw Input (Trap 1 Gate)
    cont_deltas = [
        float(worlds[u]["mode1"]["delta_vs_raw_input_kernel"])
        for u in CONTINUOUS_GRAPH_UNIVERSES
    ]
    mean_cont_delta = float(np.mean(cont_deltas))
    maze_delta = float(worlds["maze"]["mode1"]["delta_vs_raw_input_kernel"])
    m2_cont_direct = [
        float(worlds[u]["mode2"]["conditions"]["matched_frozen_substrate"]["direct_metric"])
        for u in CONTINUOUS_GRAPH_UNIVERSES
    ]
    mean_m2_cont_direct = float(np.mean(m2_cont_direct))
    g0_2_pass = bool(
        mean_cont_delta >= 0.05
        and maze_delta > 0.0
        and mean_m2_cont_direct >= 0.70
    )

    # G0-3: Discrete Non-Commutative Breakthrough (Trap 3 Gate)
    mod_m1 = worlds["modular"]["mode1"]
    dyck_m1 = worlds["dyck"]["mode1"]
    mod_matched = float(mod_m1["conditions"]["matched_action_householder"]["direct_metric"])
    dyck_matched = float(dyck_m1["conditions"]["matched_action_householder"]["direct_metric"])
    mod_gain = float(mod_m1["delta_vs_scalar_diffusion"])
    dyck_gain = float(dyck_m1["delta_vs_scalar_diffusion"])
    mod_causal_ok = int(mod_m1["n_causal_wins"]) == 3
    dyck_causal_ok = int(dyck_m1["n_causal_wins"]) == 3
    g0_3_pass = bool(
        mod_gain >= 0.40
        and dyck_gain >= 0.40
        and mod_matched >= 0.60
        and dyck_matched >= 0.60
        and mod_causal_ok
        and dyck_causal_ok
    )

    # G0-4: Hardware-Lottery & Numerical Integrity Gate
    ratios_by_world = {
        u: float(worlds[u]["mode2"]["latency_telemetry"]["latency_ratio_vs_transformer"])
        for u in UNIVERSE_ORDER
    }
    max_latency_ratio = float(max(ratios_by_world.values()))
    mean_latency_ratio = float(np.mean(list(ratios_by_world.values())))
    sf_ok = bool(safetensors_audit.get("exact_zero_roundtrip", False))
    g0_4_pass = bool(max_latency_ratio <= 2.0 and sf_ok)

    gates = {
        "G0-1": {
            "name": "Causal Dominance (Mode 1 & Mode 2 15/15 + P-1 oracle>random)",
            "passed": g0_1_pass,
            "status": g0_1_status,
            "mode1_causal_wins": int(m1_wins),
            "mode1_worlds_3of3": int(m1_worlds_all3),
            "mode2_causal_wins": int(m2_wins),
            "mode2_worlds_3of3": int(m2_worlds_all3),
            "oracle_gt_random_worlds": int(oracle_sanity_count),
        },
        "G0-2": {
            "name": "Non-Triviality over Raw Input (Trap 1 Gate)",
            "passed": g0_2_pass,
            "status": "PASS" if g0_2_pass else "FAIL",
            "mean_mode1_delta_r2_vs_raw": float(mean_cont_delta),
            "threshold_mean_delta_r2": 0.05,
            "maze_mode1_delta_r2_vs_raw": float(maze_delta),
            "mean_mode2_continuous_direct_r2": float(mean_m2_cont_direct),
            "threshold_mode2_direct_r2": 0.70,
        },
        "G0-3": {
            "name": "Discrete Non-Commutative Breakthrough (Trap 3 Gate)",
            "passed": g0_3_pass,
            "status": "PASS" if g0_3_pass else "FAIL",
            "modular_householder_acc": float(mod_matched),
            "modular_delta_vs_scalar": float(mod_gain),
            "dyck_householder_exact": float(dyck_matched),
            "dyck_delta_vs_scalar": float(dyck_gain),
            "threshold_abs": 0.60,
            "threshold_delta_vs_scalar": 0.40,
            "modular_causal_3of3": mod_causal_ok,
            "dyck_causal_3of3": dyck_causal_ok,
        },
        "G0-4": {
            "name": "Hardware-Lottery & Numerical Integrity Gate",
            "passed": g0_4_pass,
            "status": "PASS" if g0_4_pass else "FAIL",
            "latency_ratio_by_world": ratios_by_world,
            "max_latency_ratio_vs_transformer": float(max_latency_ratio),
            "mean_latency_ratio_vs_transformer": float(mean_latency_ratio),
            "threshold_max_latency_ratio": 2.0,
            "safetensors_exact_roundtrip": sf_ok,
        },
    }

    n_passed = sum(1 for g in gates.values() if bool(g["passed"]))
    if n_passed == 4:
        overall = "PASS"
    elif n_passed >= 2:
        overall = "PARTIAL"
    else:
        overall = "PIVOT"

    return {
        "gates": gates,
        "n_gates_passed": int(n_passed),
        "n_gates_total": 4,
        "overall_verdict": overall,
    }


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------


def run_experiment(cfg: Exp14Config) -> dict[str, Any]:
    """Execute full Phase G-0 experiment across all 5 universes and write ``summary.json``."""
    t_start = time.perf_counter()
    runtime = resolve_runtime(
        RuntimePrecisionConfig(
            device=cfg.device,
            use_bf16=cfg.use_bf16,
            bf16_eval_fp32=True,
            seed=cfg.seed,
        )
    )
    seed_runtime(cfg.seed)

    # 1. Build all 5 strictly disjoint world bundles & Ghost sheaves first (needed for swapped donors)
    cont_bundles: dict[str, ContinuousWorldBundle] = {
        u: build_continuous_world_bundle(u, cfg) for u in CONTINUOUS_GRAPH_UNIVERSES
    }
    disc_bundles: dict[str, DiscreteWorldBundle] = {
        u: build_discrete_world_bundle(u, cfg) for u in DISCRETE_UNIVERSES
    }
    all_sheaves: dict[str, ActionTypedGhostSheaf] = {
        **{u: b.sheaf for u, b in cont_bundles.items()},
        **{u: b.sheaf for u, b in disc_bundles.items()},
    }

    # 2. Verify P-5 safetensors exact roundtrip (max_abs_diff == 0.0)
    sf_audit = _verify_safetensors_roundtrip(
        cont_bundles["pendulum"].sheaf,
        disc_bundles["modular"].sheaf,
        cfg,
    )

    # 3. Execute Mode 1 and Mode 2 across all 5 universes
    worlds_out: dict[str, Any] = {}
    for u in CONTINUOUS_GRAPH_UNIVERSES:
        bundle = cont_bundles[u]
        donor = all_sheaves[SWAPPED_DONOR_MAP[u]]
        m1 = _run_continuous_mode1(bundle, donor, cfg, runtime)
        sheaves_u = m1.pop("_sheaves")
        m2 = _run_continuous_mode2(bundle, sheaves_u, cfg, runtime)
        worlds_out[u] = {
            "world_id": bundle.world_id,
            "family": "continuous_graph",
            "split_sizes": {k: int(v.n_anchors) for k, v in bundle.splits.items()},
            "anchor_overlap_ratio": 0.0,
            "connectivity": bundle.connectivity,
            "mode1": m1,
            "mode2": m2,
        }

    for u in DISCRETE_UNIVERSES:
        bundle = disc_bundles[u]
        donor = all_sheaves[SWAPPED_DONOR_MAP[u]]
        m1 = _run_discrete_mode1(bundle, donor, cfg, runtime)
        sheaves_u = m1.pop("_sheaves")
        m2 = _run_discrete_mode2(bundle, sheaves_u, cfg, runtime)
        extra_clean = {
            k: v
            for k, v in bundle.extra.items()
            if not isinstance(v, np.ndarray)
        }
        worlds_out[u] = {
            "world_id": bundle.world_id,
            "family": "discrete_algorithmic",
            "split_sizes": {k: int(v.n_anchors) for k, v in bundle.splits.items()},
            "anchor_overlap_ratio": 0.0,
            "connectivity": bundle.connectivity,
            "commutator_norm": float(bundle.commutator_norm),
            "discrete_meta": extra_clean,
            "mode1": m1,
            "mode2": m2,
        }

    # 4. Evaluate pre-registered Go / Pivot gates
    gate_summary = evaluate_gates(worlds_out, sf_audit)

    # 4b. Aggregate Phase G-0.5 exactness, boundary-ratio, and OFAT audits
    equiv_diffs: dict[str, float] = {}
    for u in CONTINUOUS_GRAPH_UNIVERSES:
        equiv_diffs[f"{u}_cache_vs_uncached"] = float(
            worlds_out[u]["mode2"]["cache_vs_uncached_max_abs_diff"]
        )
    for u in DISCRETE_UNIVERSES:
        equiv_diffs[f"{u}_fast_vs_sequential"] = float(
            worlds_out[u]["mode2"]["fast_backend_vs_sequential_max_abs_diff"]
        )
    boundary_param_ratios: dict[str, float] = {}
    for u in UNIVERSE_ORDER:
        m2c = worlds_out[u]["mode2"]["conditions"]
        b_params = float(m2c["matched_frozen_substrate"]["param_counts"]["trainable_boundary_params"])
        tf_params = float(m2c["vanilla_transformer"]["param_counts"]["total_trainable_params"])
        boundary_param_ratios[u] = float(b_params / max(tf_params, 1.0))

    g05_audits: dict[str, Any] = {
        "exact_equivalence_max_abs_diff": equiv_diffs,
        "all_exact_equivalent_lt_1e5": bool(all(v < 1e-5 for v in equiv_diffs.values())),
        "boundary_param_ratio_vs_transformer": boundary_param_ratios,
        "all_boundaries_thinner_than_transformer": bool(
            all(r < 1.0 for r in boundary_param_ratios.values())
        ),
        "ofat_continuous_mlp_vs_geometric": {
            u: worlds_out[u]["mode2"]["ofat_mlp_boundary"] for u in CONTINUOUS_GRAPH_UNIVERSES
        },
        "ofat_discrete_hopfield_vs_linear": {
            u: worlds_out[u]["mode2"]["ofat_hopfield_readout"] for u in DISCRETE_UNIVERSES
        },
    }

    elapsed_sec = float(time.perf_counter() - t_start)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "phase_revision": "G-0.5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "runtime": runtime.to_dict(),
        "config": cfg.to_dict(),
        "universe_order": list(UNIVERSE_ORDER),
        "swapped_donor_map": dict(SWAPPED_DONOR_MAP),
        "safetensors_audit": sf_audit,
        "g05_audits": g05_audits,
        "worlds": worlds_out,
        "gate_evaluation": gate_summary,
    }

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = _atomic_write_json(out_dir / "summary.json", summary)
    summary["summary_path"] = str(summary_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = build_config_from_args(args)
    summary = run_experiment(cfg)

    ge = summary["gate_evaluation"]
    print(f"\n=== Phase G-0 Direct-on-Ghost Execution ({SCHEMA_VERSION}) ===")
    print(
        f"Mode: {'QUICK' if cfg.quick else 'FULL'} | Device: {summary['runtime']['device']} "
        f"| Elapsed: {summary['elapsed_seconds']:.2f}s | Verdict: {ge['overall_verdict']} "
        f"({ge['n_gates_passed']}/{ge['n_gates_total']} gates)"
    )
    print("\nMode 1 (Pure 0-Backprop Direct-on-Ghost):")
    for u in UNIVERSE_ORDER:
        m1 = summary["worlds"][u]["mode1"]
        conds = m1["conditions"]
        if u in CONTINUOUS_GRAPH_UNIVERSES:
            print(
                f"  {u:8s} [R2]   matched={conds['matched_sheaf_hopfield']['direct_metric']:+.4f} "
                f"| raw={conds['raw_input_kernel']['direct_metric']:+.4f} "
                f"(d={m1['delta_vs_raw_input_kernel']:+.4f}) "
                f"| scalar={conds['scalar_diffusion']['direct_metric']:+.4f} "
                f"| deg={conds['rewired_deg']['direct_metric']:+.4f} "
                f"| er={conds['rewired_er']['direct_metric']:+.4f} "
                f"| swap={conds['swapped']['direct_metric']:+.4f} "
                f"| wins={m1['n_causal_wins']}/3"
            )
        else:
            print(
                f"  {u:8s} [Acc]  matched={conds['matched_action_householder']['direct_metric']:.4f} "
                f"| scalar={conds['scalar_diffusion']['direct_metric']:.4f} "
                f"(d={m1['delta_vs_scalar_diffusion']:+.4f}) "
                f"| raw={conds['raw_input_kernel']['direct_metric']:.4f} "
                f"| deg={conds['rewired_deg']['direct_metric']:.4f} "
                f"| er={conds['rewired_er']['direct_metric']:.4f} "
                f"| swap={conds['swapped']['direct_metric']:.4f} "
                f"| comm={m1['commutator_norm']:.3e} | wins={m1['n_causal_wins']}/3"
            )
    print("\nMode 2 (Frozen Ghost Substrate Trunk Replacement):")
    for u in UNIVERSE_ORDER:
        m2 = summary["worlds"][u]["mode2"]
        conds = m2["conditions"]
        lat = m2["latency_telemetry"]
        print(
            f"  {u:8s}        matched={conds['matched_frozen_substrate']['direct_metric']:+.4f} "
            f"| deg={conds['rewired_deg_substrate']['direct_metric']:+.4f} "
            f"| er={conds['rewired_er_substrate']['direct_metric']:+.4f} "
            f"| swap={conds['swapped_substrate']['direct_metric']:+.4f} "
            f"| tf={conds['vanilla_transformer']['direct_metric']:+.4f} "
            f"| rand={conds['random_init']['direct_metric']:+.4f} "
            f"| lat={lat['ghost_substrate_ms_per_batch']:.2f}/{lat['vanilla_transformer_ms_per_batch']:.2f}ms "
            f"({lat['latency_ratio_vs_transformer']:.2f}x) | wins={m2['n_causal_wins']}/3"
        )
    print("\nGates:")
    for gid, gdata in ge["gates"].items():
        print(f"  {gid}: {gdata['status']} (passed={gdata['passed']}) -- {gdata['name']}")
    print(f"\nSaved summary -> {summary['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

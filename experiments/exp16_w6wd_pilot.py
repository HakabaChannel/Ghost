"""Batch 3B-A CPU Pilot (P-1): World #6 LoRA-WD Convergence & 6-World Joint SVD Calibration.

Evaluates 4 candidate World #6 (``FiniteGroupWorld``) Fixed-Basis LoRA regimes on CPU
using the frozen canonical U3-A.2 trunk (``d_model=64, n_blocks=3, latent_dim=32,
base_init_scale=0.1, rank=32``, ``50,176`` trainable params, ``13`` layer groups) and
shape-ratio ``anchored_harmonic`` OutputHeads (``scale = 2.0 if output_dim > 32 else 1.0``):

  1. ``d80_j3_exp15_ref``: ``D_80``, ``j=3``, ``seq_len=16`` (160 classes, ``alpha=32.0``, ``epochs=30``)
  2. ``d80_j3_scaled``:    ``D_80``, ``j=3``, ``seq_len=16`` (160 classes, ``alpha=64.0``, ``epochs=120``)
  3. ``d30_j3_aligned``:   ``D_30``, ``j=3``, ``seq_len=12`` (60 classes, ``alpha=64.0``, ``epochs=120``)
  4. ``d40_j3_aligned``:   ``D_40``, ``j=3``, ``seq_len=14`` (80 classes, ``alpha=64.0``, ``epochs=120``)

Then runs a joint 6-world ``norm_decoupled_group`` vs ``coord_zscore`` SVD subspace
retention test using ONLY real trained trunks (either loaded from ``--exp13-dir`` or
trained as lightweight real 5W pilot trunks on CPU alongside the World #6 candidate
trunks), and emits calibrated ``S3B-G1..G5`` numeric thresholds to ``summary.json``.

Zero bare ``assert`` statements, zero ``pickle`` imports, zero ``torch.save``/``torch.load``.

Usage:
    python experiments/exp16_w6wd_pilot.py --quick
    python experiments/exp16_w6wd_pilot.py --allow-artifacts-output --output-dir artifacts/exp16_w6wd_pilot
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
import torch.nn.functional as F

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
from ghost.genesis import (
    CanonicalBackboneConfig,
    ConditionalWeightDiffusion,
    FixedBasisLoRAConfig,
    FixedBasisLoRATrunk,
    LoRATrunkModel,
    SequenceInputAdapter,
    WeightDiffusionConfig,
    build_frozen_anchored_output_head,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    evaluate_frozen_classification_probe,
    evaluate_frozen_linear_probe,
    evaluate_svd_reconstruction_ceiling,
    load_lora_trunk_safetensors,
)
from ghost.runtime import RuntimePrecisionConfig, resolve_runtime, seed_runtime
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

SCHEMA_VERSION: str = "exp16_w6wd_pilot_v1"
EXPECTED_TRAINABLE_PARAMS: int = 50_176
EXPECTED_LAYER_GROUPS: int = 13
ANCHORED_HEAD_SEED_W6: int = 505

EXP13_5W_REFERENCE_LORA_L2: dict[str, float] = {
    "pendulum": 3.746,
    "modular": 5.488,
    "lorenz": 5.578,
    "dyck": 14.035,
    "maze": 15.050,
}
EXP13_5W_REFERENCE_L2_MIN: float = min(EXP13_5W_REFERENCE_LORA_L2.values())
EXP13_5W_REFERENCE_L2_MAX: float = max(EXP13_5W_REFERENCE_LORA_L2.values())
EXP13_5W_UNIVERSES: tuple[str, ...] = ("pendulum", "lorenz", "maze", "modular", "dyck")
_EPS: float = 1e-12


@dataclass(frozen=True)
class W6RegimeSpec:
    """Immutable specification of one World #6 pilot convergence regime."""

    name: str
    order_n: int
    extra_rot_step: int
    seq_len: int
    full_pool_size: int
    full_train: int
    full_probe_train: int
    full_eval: int
    full_ghost_pool: int
    full_epochs: int
    quick_pool_size: int
    quick_train: int
    quick_probe_train: int
    quick_eval: int
    quick_ghost_pool: int
    quick_epochs: int
    alpha: float
    lr: float
    batch_size: int
    weight_decay: float = 1e-4
    world_seed: int = 42


W6_REGIME_SPECS: tuple[W6RegimeSpec, ...] = (
    W6RegimeSpec(
        name="d80_j3_exp15_ref",
        order_n=80,
        extra_rot_step=3,
        seq_len=16,
        full_pool_size=3600,
        full_train=2400,
        full_probe_train=320,
        full_eval=400,
        full_ghost_pool=160,
        full_epochs=30,
        quick_pool_size=1600,
        quick_train=640,
        quick_probe_train=160,
        quick_eval=160,
        quick_ghost_pool=80,
        quick_epochs=6,
        alpha=32.0,
        lr=5e-3,
        batch_size=64,
    ),
    W6RegimeSpec(
        name="d80_j3_scaled",
        order_n=80,
        extra_rot_step=3,
        seq_len=16,
        full_pool_size=7600,
        full_train=6400,
        full_probe_train=400,
        full_eval=400,
        full_ghost_pool=160,
        full_epochs=120,
        quick_pool_size=1600,
        quick_train=640,
        quick_probe_train=160,
        quick_eval=160,
        quick_ghost_pool=80,
        quick_epochs=6,
        alpha=64.0,
        lr=4e-3,
        batch_size=128,
    ),
    W6RegimeSpec(
        name="d30_j3_aligned",
        order_n=30,
        extra_rot_step=3,
        seq_len=12,
        full_pool_size=3600,
        full_train=2400,
        full_probe_train=300,
        full_eval=300,
        full_ghost_pool=60,
        full_epochs=120,
        quick_pool_size=1200,
        quick_train=640,
        quick_probe_train=160,
        quick_eval=160,
        quick_ghost_pool=60,
        quick_epochs=6,
        alpha=64.0,
        lr=4e-3,
        batch_size=64,
    ),
    W6RegimeSpec(
        name="d40_j3_aligned",
        order_n=40,
        extra_rot_step=3,
        seq_len=14,
        full_pool_size=4800,
        full_train=3200,
        full_probe_train=320,
        full_eval=400,
        full_ghost_pool=80,
        full_epochs=120,
        quick_pool_size=1400,
        quick_train=640,
        quick_probe_train=160,
        quick_eval=160,
        quick_ghost_pool=80,
        quick_epochs=6,
        alpha=64.0,
        lr=4e-3,
        batch_size=128,
    ),
)


def anchored_scale(output_dim: int, latent_dim: int) -> float:
    """Domain-agnostic shape-ratio scale: 2.0 if output_dim > latent_dim else 1.0."""
    if isinstance(output_dim, bool) or not isinstance(output_dim, (int, np.integer)):
        raise ValueError(f"output_dim must be a positive int (got {output_dim!r}).")
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, (int, np.integer)):
        raise ValueError(f"latent_dim must be a positive int (got {latent_dim!r}).")
    out_i = int(output_dim)
    lat_i = int(latent_dim)
    if out_i < 1 or lat_i < 1:
        raise ValueError(f"output_dim ({out_i}) and latent_dim ({lat_i}) must be >= 1.")
    return 2.0 if out_i > lat_i else 1.0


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
            "--allow-artifacts-output. Use /tmp/exp16_w6wd_pilot or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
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
    return path


def make_canonical_lora_config(*, alpha: float = 64.0) -> FixedBasisLoRAConfig:
    """Build frozen canonical U3-A.2 Fixed-Basis LoRA configuration."""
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
        alpha=float(alpha),
        backbone_seed=0,
        basis_seed=100,
        use_lora_bias=False,
    )


def _check_dp_word_capacity(params: FiniteGroupParams, label: str) -> dict[str, int]:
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
            f"seq_len={params.seq_len}, below required {need_per_state} for pool_size={params.pool_size}."
        )
    return {"min_words_per_state": int(min_words), "required_per_state": int(need_per_state)}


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
) -> float:
    max_diff = 0.0
    cur_params = dict(model.named_parameters())
    for k, old_t in frozen_before.items():
        diff = float(torch.max(torch.abs(cur_params[k].detach().cpu() - old_t)).item())
        if diff > max_diff:
            max_diff = diff
    cur_bufs = dict(model.named_buffers())
    for k, old_b in buffers_before.items():
        diff = float(torch.max(torch.abs(cur_bufs[k].detach().cpu() - old_b)).item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _build_ghost_graph_from_latent(
    world_id: str,
    body_id: str,
    ghost_anchors: AnchorSet,
    z_ghost: np.ndarray,
    gt_chart: Any,
    *,
    seed: int,
    k: int = 10,
) -> GhostGraph:
    bundle = EmbeddingBundle(
        body_id=body_id,
        layer_name="latent",
        anchor_ids=ghost_anchors.anchor_ids,
        embeddings=z_ghost.astype(np.float32),
    )
    eff_k = min(k, max(1, int(ghost_anchors.n_anchors) - 1))
    chart = build_local_chart(bundle, k=eff_k, metric="cosine")
    cal = calibrate_pair(chart, gt_chart, n_permutations=20, seed=seed)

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


def _train_and_eval_w6_regime(
    spec: W6RegimeSpec,
    *,
    quick: bool,
    seed_offset: int,
    device: torch.device,
) -> dict[str, Any]:
    """Train and evaluate one World #6 FiniteGroupWorld regime with Fixed-Basis LoRA."""
    pool_size = spec.quick_pool_size if quick else spec.full_pool_size
    n_train = spec.quick_train if quick else spec.full_train
    n_probe = spec.quick_probe_train if quick else spec.full_probe_train
    n_eval = spec.quick_eval if quick else spec.full_eval
    n_ghost = spec.quick_ghost_pool if quick else spec.full_ghost_pool
    epochs = spec.quick_epochs if quick else spec.full_epochs

    params = FiniteGroupParams(
        group_family="dihedral",
        order_n=spec.order_n,
        extra_rot_step=spec.extra_rot_step,
        seq_len=spec.seq_len,
        world_seed=spec.world_seed,
        pool_size=pool_size,
    )
    dp_info = _check_dp_word_capacity(params, spec.name)
    world = FiniteGroupWorld(params)

    # Strict P-1 / P-2 contract: ensure dispersed_thinning_v2 is always active (never fallback)
    if n_ghost <= 10 or n_ghost > world.n_ghost_reserve:
        raise ValueError(
            f"{spec.name}: ghost_pool={n_ghost} violates 10 < ghost_pool <= n_ghost_reserve ({world.n_ghost_reserve})."
        )

    split_cfg = {
        "ghost_pool": n_ghost,
        "train": n_train,
        "probe_train": n_probe,
        "eval": n_eval,
    }
    splits = world.sample_disjoint_splits(split_cfg, seed=spec.world_seed + 900 + seed_offset)
    assert_disjoint_anchor_sets(splits)
    overlap = float(world.compute_string_overlap_rate(splits))
    if overlap != 0.0:
        raise RuntimeError(f"{spec.name}: non-zero string_overlap_rate={overlap:.6f}.")

    tok_tr = world.get_tokens(splits["train"]).astype(np.int64)
    tok_pr = world.get_tokens(splits["probe_train"]).astype(np.int64)
    tok_ev = world.get_tokens(splits["eval"]).astype(np.int64)
    tok_gh = world.get_tokens(splits["ghost_pool"]).astype(np.int64)
    y_tr = world.render_targets(splits["train"])["group_element"].astype(np.int64)
    y_pr = world.render_targets(splits["probe_train"])["group_element"].astype(np.int64)
    y_ev = world.render_targets(splits["eval"])["group_element"].astype(np.int64)

    n_classes = int(world.n_total_states)
    lora_cfg = make_canonical_lora_config(alpha=spec.alpha)
    latent_dim = lora_cfg.backbone_config.latent_dim
    scale_val = anchored_scale(n_classes, latent_dim)

    seed_runtime(spec.world_seed + 1234 + seed_offset)
    adapter = SequenceInputAdapter(
        vocab_size=params.vocab_size,
        d_model=lora_cfg.backbone_config.d_model,
        max_seq_len=params.seq_len,
        seed=42,
        pos_scale=0.25,
    )
    trunk = FixedBasisLoRATrunk(lora_cfg)
    head = build_frozen_anchored_output_head(
        latent_dim=latent_dim,
        output_dim=n_classes,
        seed=ANCHORED_HEAD_SEED_W6,
        task_type="classification",
        use_target_norm=False,
        scale=scale_val,
        basis="harmonic",
    )
    model = LoRATrunkModel(adapter, trunk, head).to(device=device)

    trainable_count = int(trunk.build_manifest().total_params)
    n_groups = len(trunk.layer_group_slices())
    if trainable_count != EXPECTED_TRAINABLE_PARAMS or n_groups != EXPECTED_LAYER_GROUPS:
        raise RuntimeError(
            f"Unexpected LoRA shape: params={trainable_count} (exp {EXPECTED_TRAINABLE_PARAMS}), "
            f"groups={n_groups} (exp {EXPECTED_LAYER_GROUPS})."
        )

    frozen_before, buffers_before = _snapshot_frozen_state(model)

    x_tr_t = torch.from_numpy(tok_tr).to(device=device)
    x_pr_t = torch.from_numpy(tok_pr).to(device=device)
    x_ev_t = torch.from_numpy(tok_ev).to(device=device)
    x_gh_t = torch.from_numpy(tok_gh).to(device=device)
    y_tr_t = torch.from_numpy(y_tr).to(device=device)

    def _eval_model(tag: str) -> tuple[float, float, dict[str, Any], np.ndarray]:
        model.eval()
        with torch.no_grad():
            h_pr = model.input_adapter(x_pr_t)
            z_pr = model.trunk(h_pr)
            h_ev = model.input_adapter(x_ev_t)
            z_ev = model.trunk(h_ev)
            logits_ev = model.output_head(z_ev)
            preds_ev = torch.argmax(logits_ev.float(), dim=-1).cpu().numpy().astype(np.int64)
            direct_acc = float(np.mean(preds_ev == y_ev))
            z_pr_np = z_pr.detach().cpu().numpy().astype(np.float32)
            z_ev_np = z_ev.detach().cpu().numpy().astype(np.float32)
            z_gh_np = model.trunk(model.input_adapter(x_gh_t)).detach().cpu().numpy().astype(np.float32)

        probe_res = evaluate_frozen_classification_probe(
            z_pr_np, y_pr, z_ev_np, y_ev, num_classes=n_classes, ridge_alpha=1e-2
        )
        health = check_representation_health(
            EmbeddingBundle(
                body_id=f"{spec.name}_{tag}",
                layer_name="latent",
                anchor_ids=splits["eval"].anchor_ids,
                embeddings=z_ev_np,
            )
        )
        return direct_acc, float(probe_res.accuracy), health.to_dict(), z_gh_np

    rand_direct, rand_probe, rand_health, _ = _eval_model("rand")

    trainable_params = [p for p in model.trunk.parameters() if p.requires_grad]
    init_lora_l2 = float(np.linalg.norm(model.pack_trunk_weights().astype(np.float64)))
    opt = torch.optim.AdamW(
        trainable_params,
        lr=spec.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=spec.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1), eta_min=spec.lr * 0.05
    )
    np_rng = np.random.default_rng(spec.world_seed + 1234 + seed_offset)

    t0 = time.perf_counter()
    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = np_rng.permutation(n_train)
        ep_loss = 0.0
        for start in range(0, n_train, spec.batch_size):
            idx_t = torch.from_numpy(perm[start : start + spec.batch_size].astype(np.int64)).to(
                device=device
            )
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h_in = model.input_adapter(x_tr_t[idx_t])
            z = model.trunk(h_in)
            logits = model.output_head(z)
            loss = F.cross_entropy(logits.float(), y_tr_t[idx_t])
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"{spec.name}: non-finite loss encountered during training.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            opt.step()
            ep_loss += float(loss.item()) * int(idx_t.shape[0])
        sched.step()
        final_loss = ep_loss / float(max(n_train, 1))
    wall_clock_sec = float(time.perf_counter() - t0)

    model.eval()
    frozen_diff = _verify_frozen_invariance(model, frozen_before, buffers_before)
    weight_vec = model.pack_trunk_weights().astype(np.float32)
    final_lora_l2 = float(np.linalg.norm(weight_vec.astype(np.float64)))

    direct_acc, probe_acc, health_dict, z_gh_np = _eval_model("trained")

    gt_chart = world.ground_truth_chart(
        splits["ghost_pool"], k=min(10, max(1, n_ghost - 1))
    )
    ghost_graph = _build_ghost_graph_from_latent(
        world.world_id,
        f"w6_{spec.name}_s{seed_offset}",
        splits["ghost_pool"],
        z_gh_np,
        gt_chart,
        seed=5000 + seed_offset,
    )

    l2_ratio_vs_5w_min = float(final_lora_l2 / EXP13_5W_REFERENCE_L2_MIN)
    l2_ratio_vs_5w_max = float(final_lora_l2 / EXP13_5W_REFERENCE_L2_MAX)

    all_finite = bool(
        math.isfinite(final_loss)
        and math.isfinite(final_lora_l2)
        and math.isfinite(direct_acc)
        and math.isfinite(probe_acc)
        and math.isfinite(float(health_dict["effective_rank"]))
        and bool(np.all(np.isfinite(weight_vec)))
    )

    metrics = {
        "regime_name": spec.name,
        "world_id": world.world_id,
        "order_n": int(spec.order_n),
        "extra_rot_step": int(spec.extra_rot_step),
        "seq_len": int(spec.seq_len),
        "n_classes": int(n_classes),
        "diameter": int(world.diameter),
        "n_ghost_reserve": int(world.n_ghost_reserve),
        "ghost_state_sampling_version": GHOST_STATE_SAMPLING_VERSION,
        "pool_size": int(pool_size),
        "split_sizes": split_cfg,
        "string_overlap_rate": overlap,
        "dp_word_capacity": dp_info,
        "alpha": float(spec.alpha),
        "rank": int(lora_cfg.rank),
        "base_init_scale": float(lora_cfg.backbone_config.base_init_scale),
        "anchored_scale": float(scale_val),
        "lr": float(spec.lr),
        "batch_size": int(spec.batch_size),
        "epochs": int(epochs),
        "trainable_param_count": trainable_count,
        "n_layer_groups": n_groups,
        "final_train_loss": float(final_loss),
        "init_lora_l2": float(init_lora_l2),
        "final_lora_l2": float(final_lora_l2),
        "l2_ratio_vs_exp13_5w_min": l2_ratio_vs_5w_min,
        "l2_ratio_vs_exp13_5w_max": l2_ratio_vs_5w_max,
        "direct_acc": float(direct_acc),
        "probe_acc": float(probe_acc),
        "random_direct_acc": float(rand_direct),
        "random_probe_acc": float(rand_probe),
        "oracle_gt_random_direct": bool(direct_acc > rand_direct),
        "oracle_gt_random_probe": bool(probe_acc > rand_probe),
        "effective_rank": float(health_dict["effective_rank"]),
        "participation_ratio": float(health_dict["participation_ratio"]),
        "is_collapsed": bool(health_dict["is_collapsed"]),
        "rand_effective_rank": float(rand_health["effective_rank"]),
        "frozen_non_lora_max_abs_diff": float(frozen_diff),
        "all_finite": all_finite,
        "wall_clock_sec": wall_clock_sec,
    }
    print(
        f"  [W6Pilot/{spec.name:18s}] classes={n_classes:3d} ep={epochs:3d} "
        f"direct={direct_acc:.3f} (rand={rand_direct:.3f}) "
        f"probe={probe_acc:.3f} (rand={rand_probe:.3f}) "
        f"l2={final_lora_l2:.2f} ({l2_ratio_vs_5w_min:.2f}x 5W_min) "
        f"erank={health_dict['effective_rank']:.1f} frozen_diff={frozen_diff:.1e} "
        f"({wall_clock_sec:.1f}s)",
        flush=True,
    )
    return {
        "metrics": metrics,
        "weight_vector": weight_vec,
        "ghost_graph": ghost_graph,
        "layer_groups": trunk.layer_group_slices(),
    }


def _partition_anchor_set(
    anchors: AnchorSet,
    sizes: Mapping[str, int],
    seed: int,
) -> dict[str, AnchorSet]:
    total_needed = sum(sizes.values())
    all_ids = anchors.anchor_ids
    n_all = int(all_ids.shape[0])
    if total_needed > n_all:
        raise ValueError(f"Requested {total_needed} anchors, but only {n_all} available.")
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
        out[name] = AnchorSet(world_id=anchors.world_id, anchor_ids=chosen_ids, metadata=sliced_meta)
        cursor += count
    assert_disjoint_anchor_sets(out)
    return out


def _build_5w_pilot_splits(universe: str, seed: int) -> dict[str, Any]:
    if universe == "pendulum":
        w = PendulumWorld()
        sp = _partition_anchor_set(
            w.sample_anchors(1200, seed=seed + 10),
            {"train": 700, "probe_train": 160, "eval": 160, "ghost_pool": 120},
            seed=seed + 11,
        )
        return {
            "world_id": w.world_id,
            "splits": sp,
            "x_tr": w.render_views(sp["train"])["numeric"].data.astype(np.float32),
            "y_tr": w.render_targets(sp["train"])["next_state"].astype(np.float32),
            "x_gh": w.render_views(sp["ghost_pool"])["numeric"].data.astype(np.float32),
            "gt_chart": w.ground_truth_chart(sp["ghost_pool"], k=10),
            "task_type": "regression",
            "input_dim": 3,
            "output_dim": 3,
        }
    if universe == "lorenz":
        w = LorenzWorld()
        sp = _partition_anchor_set(
            w.sample_anchors(1200, seed=seed + 20),
            {"train": 700, "probe_train": 160, "eval": 160, "ghost_pool": 120},
            seed=seed + 21,
        )
        return {
            "world_id": w.world_id,
            "splits": sp,
            "x_tr": w.render_views(sp["train"])["numeric"].data.astype(np.float32),
            "y_tr": w.render_targets(sp["train"])["next_state"].astype(np.float32),
            "x_gh": w.render_views(sp["ghost_pool"])["numeric"].data.astype(np.float32),
            "gt_chart": w.ground_truth_chart(sp["ghost_pool"], k=10),
            "task_type": "regression",
            "input_dim": 3,
            "output_dim": 3,
        }
    if universe == "maze":
        w = MazeWorld()
        sp = w.sample_disjoint_splits(
            {"train": 560, "probe_train": 140, "eval": 140, "ghost_pool": 120},
            seed=seed + 30,
        )
        assert_disjoint_anchor_sets(sp)
        return {
            "world_id": w.world_id,
            "splits": sp,
            "x_tr": w.render_views(sp["train"])["symbolic"].data.astype(np.float32),
            "y_tr": w.render_targets(sp["train"])["landmark_distances"].astype(np.float32),
            "x_gh": w.render_views(sp["ghost_pool"])["symbolic"].data.astype(np.float32),
            "gt_chart": w.ground_truth_chart(sp["ghost_pool"], k=10),
            "task_type": "regression",
            "input_dim": 60,
            "output_dim": 8,
        }
    if universe == "modular":
        p = 59
        w = ModularArithWorld(p=p, operation="add")
        all_a = AnchorSet(world_id=w.world_id, anchor_ids=np.arange(w.n_total_pairs, dtype=np.int64))
        sp = _partition_anchor_set(
            all_a,
            {"train": 1600, "probe_train": 300, "eval": 300, "ghost_pool": 120},
            seed=seed + 40,
        )
        return {
            "world_id": w.world_id,
            "splits": sp,
            "x_tr": w.render_views(sp["train"])["tokens"].data.astype(np.int64),
            "y_tr": w.targets_for_anchors(sp["train"]).astype(np.int64),
            "x_gh": w.render_views(sp["ghost_pool"])["tokens"].data.astype(np.int64),
            "gt_chart": w.ground_truth_chart(sp["ghost_pool"], k=10),
            "task_type": "classification",
            "vocab_size": p,
            "seq_len": 2,
            "pos_scale": 0.0,
            "output_dim": p,
        }
    if universe == "dyck":
        w = DyckWorld(
            DyckParams(
                mode="dyck_stack",
                n_types=2,
                max_depth=7,
                seq_len=20,
                world_seed=42,
                pool_size=2400,
                max_k=4,
                max_depth_slots=8,
            )
        )
        sp = w.sample_disjoint_splits(
            {"train": 1200, "probe_train": 300, "eval": 300, "ghost_pool": 120},
            seed=seed + 50,
        )
        assert_disjoint_anchor_sets(sp)
        y_tr = w.render_targets(sp["train"])["stack_slots"].astype(np.int64)
        return {
            "world_id": w.world_id,
            "splits": sp,
            "x_tr": w.get_tokens(sp["train"]).astype(np.int64),
            "y_tr": y_tr,
            "x_gh": w.get_tokens(sp["ghost_pool"]).astype(np.int64),
            "gt_chart": w.ground_truth_chart(sp["ghost_pool"], k=10),
            "task_type": "dyck_multislot",
            "vocab_size": 9,
            "seq_len": 20,
            "pos_scale": 0.25,
            "n_slot_classes": 3,
            "output_dim": int(y_tr.shape[1]) * 3,
        }
    raise ValueError(f"Unknown universe: {universe!r}")


def _collect_real_5w_trunks(
    *,
    exp13_dir: Path | None,
    quick: bool,
    device: torch.device,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[GhostGraph]], str]:
    """Load real 5W trunks from ``--exp13-dir`` or train lightweight real 5W pilot trunks on CPU."""
    lora_cfg = make_canonical_lora_config(alpha=64.0)
    latent_dim = lora_cfg.backbone_config.latent_dim
    d_model = lora_cfg.backbone_config.d_model
    seeds = (0, 1)

    if exp13_dir is not None and (exp13_dir / "checkpoints").is_dir():
        ckpt_dir = exp13_dir / "checkpoints"
        loaded_w: dict[str, list[np.ndarray]] = {u: [] for u in EXP13_5W_UNIVERSES}
        loaded_g: dict[str, list[GhostGraph]] = {u: [] for u in EXP13_5W_UNIVERSES}
        found_all = True
        for u in EXP13_5W_UNIVERSES:
            for s in (0, 1, 2, 3):
                stem = f"anchored_harmonic_corpus_{u}_seed{s:03d}"
                t_path = ckpt_dir / f"{stem}_trunk.safetensors"
                m_path = ckpt_dir / f"{stem}_meta.json"
                if t_path.is_file() and m_path.is_file():
                    trunk, _ = load_lora_trunk_safetensors(t_path)
                    meta = json.loads(m_path.read_text(encoding="utf-8"))
                    gg_raw = meta["ghost_graph"]
                    gg = GhostGraph(
                        world_id=str(gg_raw["world_id"]),
                        anchor_ids=np.asarray(gg_raw["anchor_ids"], dtype=np.int64),
                        source_ids=tuple(str(x) for x in gg_raw["source_ids"]),
                        adjacency_indices=np.asarray(gg_raw["adjacency_indices"], dtype=np.int64),
                        edge_weights=np.asarray(gg_raw["edge_weights"], dtype=np.float32),
                        null_baseline_mean=float(gg_raw["null_baseline_mean"]),
                        null_baseline_std=float(gg_raw["null_baseline_std"]),
                        calibrated_alignment_score=float(gg_raw["calibrated_alignment_score"]),
                    )
                    loaded_w[u].append(trunk.pack_weights().astype(np.float32))
                    loaded_g[u].append(gg)
            if len(loaded_w[u]) == 0:
                found_all = False
                break
        if found_all:
            return loaded_w, loaded_g, f"loaded_exp13_checkpoints:{ckpt_dir}"

    weights_by_u: dict[str, list[np.ndarray]] = {u: [] for u in EXP13_5W_UNIVERSES}
    graphs_by_u: dict[str, list[GhostGraph]] = {u: [] for u in EXP13_5W_UNIVERSES}
    epochs_by_u = {
        "pendulum": 6 if quick else 16,
        "lorenz": 6 if quick else 16,
        "maze": 8 if quick else 20,
        "modular": 12 if quick else 35,
        "dyck": 6 if quick else 16,
    }
    lr_by_u = {
        "pendulum": 4e-3,
        "lorenz": 4e-3,
        "maze": 4e-3,
        "modular": 4e-3,
        "dyck": 5e-3,
    }
    wd_by_u = {
        "pendulum": 1e-2,
        "lorenz": 1e-2,
        "maze": 1e-2,
        "modular": 3.0,
        "dyck": 1e-2,
    }
    bs_by_u = {
        "pendulum": 128,
        "lorenz": 128,
        "maze": 64,
        "modular": 512,
        "dyck": 256,
    }

    for u_idx, u in enumerate(EXP13_5W_UNIVERSES):
        for s in seeds:
            info = _build_5w_pilot_splits(u, s)
            out_dim = int(info["output_dim"])
            sc = anchored_scale(out_dim, latent_dim)
            seed_runtime(s * 1000 + u_idx * 31 + 32)
            trunk = FixedBasisLoRATrunk(lora_cfg)
            if info["task_type"] == "regression":
                adapter = build_frozen_orthogonal_input_adapter(
                    int(info["input_dim"]),
                    d_model,
                    seed=200 + u_idx,
                    use_input_norm=True,
                )
                x_mean = np.mean(info["x_tr"], axis=0)
                x_std = np.where(np.std(info["x_tr"], axis=0) < 1e-6, 1.0, np.std(info["x_tr"], axis=0))
                y_mean = np.mean(info["y_tr"], axis=0)
                y_std = np.where(np.std(info["y_tr"], axis=0) < 1e-6, 1.0, np.std(info["y_tr"], axis=0))
                adapter.set_input_stats(x_mean, x_std)
                head = build_frozen_anchored_output_head(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    seed=500 + u_idx,
                    task_type="regression",
                    use_target_norm=True,
                    scale=sc,
                    basis="harmonic",
                )
                head.set_target_stats(y_mean, y_std)
            else:
                adapter = SequenceInputAdapter(
                    vocab_size=int(info["vocab_size"]),
                    d_model=d_model,
                    max_seq_len=int(info["seq_len"]),
                    seed=200 + u_idx,
                    pos_scale=float(info["pos_scale"]),
                )
                head = build_frozen_anchored_output_head(
                    latent_dim=latent_dim,
                    output_dim=out_dim,
                    seed=500 + u_idx,
                    task_type="classification",
                    use_target_norm=False,
                    scale=sc,
                    basis="harmonic",
                )
            model = LoRATrunkModel(adapter, trunk, head).to(device=device)

            x_tr_t = torch.from_numpy(info["x_tr"]).to(device=device)
            y_tr_t = torch.from_numpy(info["y_tr"]).to(device=device)
            if info["task_type"] == "regression":
                y_norm_t = (y_tr_t - head.target_mean.to(device=device)) / head.target_std.to(device=device)
            else:
                y_norm_t = y_tr_t

            trainable = [p for p in model.trunk.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(
                trainable,
                lr=lr_by_u[u],
                betas=(0.9, 0.98),
                eps=1e-8,
                weight_decay=wd_by_u[u],
            )
            n_tr = int(x_tr_t.shape[0])
            bs = min(bs_by_u[u], n_tr)
            rng = np.random.default_rng(s * 100 + u_idx)
            model.train()
            for _ in range(epochs_by_u[u]):
                perm = rng.permutation(n_tr)
                for st in range(0, n_tr, bs):
                    idx_t = torch.from_numpy(perm[st : st + bs].astype(np.int64)).to(device=device)
                    opt.zero_grad(set_to_none=True)
                    if info["task_type"] == "regression":
                        out = model.forward_normalized(x_tr_t[idx_t])
                        loss = F.mse_loss(out.float(), y_norm_t[idx_t].float())
                    elif info["task_type"] == "classification":
                        out = model(x_tr_t[idx_t])
                        loss = F.cross_entropy(out.float(), y_norm_t[idx_t].long())
                    else:
                        out = model(x_tr_t[idx_t])
                        n_cls = int(info["n_slot_classes"])
                        loss = F.cross_entropy(
                            out.float().reshape(-1, n_cls), y_norm_t[idx_t].long().reshape(-1)
                        )
                    loss.backward()
                    if u != "modular":
                        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                    opt.step()

            model.eval()
            with torch.no_grad():
                x_gh_t = torch.from_numpy(info["x_gh"]).to(device=device)
                z_gh = model.trunk(model.input_adapter(x_gh_t)).detach().cpu().numpy().astype(np.float32)

            gg = _build_ghost_graph_from_latent(
                info["world_id"],
                f"pilot5w_{u}_s{s}",
                info["splits"]["ghost_pool"],
                z_gh,
                info["gt_chart"],
                seed=7000 + u_idx * 10 + s,
            )
            weights_by_u[u].append(model.pack_trunk_weights().astype(np.float32))
            graphs_by_u[u].append(gg)

    return weights_by_u, graphs_by_u, "trained_real_5w_cpu_pilot_trunks"


def _evaluate_joint_6w_svd_comparison(
    weights_by_u: Mapping[str, Sequence[np.ndarray]],
    graphs_by_u: Mapping[str, Sequence[GhostGraph]],
    layer_groups: tuple[tuple[int, int], ...],
    *,
    quick: bool,
) -> dict[str, Any]:
    """Compare ``norm_decoupled_group`` vs ``coord_zscore`` SVD subspace retention on real 6W trunks."""
    universes = tuple(weights_by_u.keys())
    all_w: list[np.ndarray] = []
    all_g: list[GhostGraph] = []
    labels: list[str] = []
    for u in universes:
        for wv, gg in zip(weights_by_u[u], graphs_by_u[u]):
            all_w.append(wv)
            all_g.append(gg)
            labels.append(u)

    w_mat = np.stack(all_w, axis=0).astype(np.float32)
    raw_l2_by_u = {
        u: float(np.mean([np.linalg.norm(wv.astype(np.float64)) for wv in weights_by_u[u]]))
        for u in universes
    }
    raw_l2_min = min(raw_l2_by_u.values())
    raw_l2_max = max(raw_l2_by_u.values())
    raw_l2_ratio = float(raw_l2_max / max(raw_l2_min, _EPS))

    # Measure direction L2 ratio after per-group unit-RMS normalization
    eps_sq = 1e-12
    w_dir = np.empty_like(w_mat, dtype=np.float64)
    for start, stop in layer_groups:
        block = w_mat[:, start:stop].astype(np.float64)
        s_g = np.sqrt(np.mean(block * block, axis=1, keepdims=True) + eps_sq)
        w_dir[:, start:stop] = block / s_g
    dir_l2_by_u = {}
    for u in universes:
        idx = [i for i, lbl in enumerate(labels) if lbl == u]
        dir_l2_by_u[u] = float(np.mean(np.linalg.norm(w_dir[idx], axis=1)))
    dir_l2_ratio = float(max(dir_l2_by_u.values()) / max(min(dir_l2_by_u.values()), _EPS))

    modes_out: dict[str, Any] = {}
    max_cap = max(2, min(64, int(w_mat.shape[0]) - 1))
    for norm_mode in ("norm_decoupled_group", "coord_zscore"):
        cfg = WeightDiffusionConfig(
            latent_dim=max_cap,
            hidden_dim=64,
            n_blocks=2,
            diffusion_steps=4,
            epochs=2 if quick else 4,
            batch_size=min(8, int(w_mat.shape[0])),
            normalization_mode=norm_mode,
            svd_variance_threshold=0.95,
            min_latent_dim=1,
            max_latent_dim=max_cap,
            cond_norm_mode="block" if norm_mode == "norm_decoupled_group" else "none",
            seed=42,
        )
        wd = ConditionalWeightDiffusion(cfg)
        train_res = wd.fit(w_mat, all_g, layer_groups=layer_groups)
        w_hat = wd.reconstruct_weights(w_mat).astype(np.float64)

        per_u_stats: dict[str, Any] = {}
        retentions: list[float] = []
        cos_sims: list[float] = []
        for u in universes:
            idx = [i for i, lbl in enumerate(labels) if lbl == u]
            w_u = w_mat[idx].astype(np.float64)
            wh_u = w_hat[idx].astype(np.float64)
            norms_u = np.linalg.norm(w_u, axis=1)
            diff_u = np.linalg.norm(w_u - wh_u, axis=1)
            rel_err_u = diff_u / np.maximum(norms_u, _EPS)
            # Energy retention = 1 - ||w - w_hat||^2 / ||w||^2 (clamped [0, 1])
            energy_ret_u = np.clip(1.0 - (diff_u ** 2) / np.maximum(norms_u ** 2, _EPS), 0.0, 1.0)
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
            "effective_latent_dim": int(train_res.latent_dim),
            "dir_latent_dim": int(train_res.dir_latent_dim or train_res.latent_dim),
            "explained_variance_ratio": float(train_res.explained_variance_ratio),
            "min_domain_energy_retention": float(min(retentions)),
            "mean_domain_energy_retention": float(np.mean(retentions)),
            "min_domain_cosine_similarity": float(min(cos_sims)),
            "per_universe": per_u_stats,
        }

    ceiling = evaluate_svd_reconstruction_ceiling(
        w_mat,
        sorted({min(4, max_cap), min(8, max_cap), max_cap}),
    )
    ceiling_summary = {
        str(k): {
            "effective_latent_dim": int(v["effective_latent_dim"]),
            "explained_variance_ratio": float(v["explained_variance_ratio"]),
            "mean_rel_l2_error": float(v["mean_rel_l2_error"]),
            "max_rel_l2_error": float(v["max_rel_l2_error"]),
        }
        for k, v in ceiling.items()
    }

    return {
        "n_total_trunks": int(w_mat.shape[0]),
        "universes": list(universes),
        "raw_l2_by_universe": raw_l2_by_u,
        "raw_l2_ratio": raw_l2_ratio,
        "dir_l2_by_universe": dir_l2_by_u,
        "dir_l2_ratio": dir_l2_ratio,
        "modes": modes_out,
        "coord_zscore_svd_ceiling": ceiling_summary,
    }


def _select_recommended_regime_and_gates(
    regime_results: Mapping[str, Mapping[str, Any]],
    svd_comparison: Mapping[str, Any],
    *,
    quick: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select the winning World #6 regime and calibrate S3B-G1..G5 thresholds honestly."""
    candidates = [
        r for r in regime_results.values()
        if r["alpha"] >= 64.0
        and not r["is_collapsed"]
        and r["all_finite"]
        and r["frozen_non_lora_max_abs_diff"] == 0.0
        and r["string_overlap_rate"] == 0.0
        and r["oracle_gt_random_direct"]
        and r["oracle_gt_random_probe"]
    ]
    if not candidates:
        candidates = [
            r for r in regime_results.values()
            if not r["is_collapsed"] and r["all_finite"]
        ]
    if not candidates:
        candidates = list(regime_results.values())

    def _score_candidate(rec: Mapping[str, Any]) -> tuple[float, float, float]:
        # Primary: balanced direct + probe accuracy; Secondary: L2 close to 5W median (~6-15); Tertiary: faster wall clock
        acc_score = 0.5 * float(rec["direct_acc"]) + 0.5 * float(rec["probe_acc"])
        l2 = float(rec["final_lora_l2"])
        l2_penalty = -abs(math.log(max(l2, 1.0) / 10.0))
        return (round(acc_score, 4), l2_penalty, -float(rec["wall_clock_sec"]))

    best = max(candidates, key=_score_candidate)
    best_name = str(best["regime_name"])
    best_spec = next(sp for sp in W6_REGIME_SPECS if sp.name == best_name)

    nd_mode = svd_comparison["modes"]["norm_decoupled_group"]
    nd_min_ret = float(nd_mode["min_domain_energy_retention"])
    # Calibrate S3B-G2 retention threshold conservatively below measured pilot retention, >= 0.70
    calibrated_svd_min_ret = round(max(0.70, min(0.85, nd_min_ret - 0.05)), 2)

    recommended = {
        "regime_name": best_name,
        "group_family": "dihedral",
        "order_n": int(best_spec.order_n),
        "extra_rot_step": int(best_spec.extra_rot_step),
        "seq_len": int(best_spec.seq_len),
        "n_classes": int(best["n_classes"]),
        "pool_size": int(best_spec.full_pool_size),
        "train_size": int(best_spec.full_train),
        "probe_train_size": int(best_spec.full_probe_train),
        "eval_size": int(best_spec.full_eval),
        "ghost_pool_size": int(best_spec.full_ghost_pool),
        "epochs": int(best_spec.full_epochs),
        "alpha": float(best_spec.alpha),
        "rank": 32,
        "base_init_scale": 0.1,
        "lr": float(best_spec.lr),
        "batch_size": int(best_spec.batch_size),
        "weight_decay": float(best_spec.weight_decay),
        "pilot_direct_acc": float(best["direct_acc"]),
        "pilot_probe_acc": float(best["probe_acc"]),
        "pilot_final_lora_l2": float(best["final_lora_l2"]),
        "pilot_l2_ratio_vs_5w_min": float(best["l2_ratio_vs_exp13_5w_min"]),
        "quick_mode_note": (
            "Quick mode uses 6 epochs; full-epoch calibration is authoritative." if quick else "Full CPU pilot calibration."
        ),
    }

    calibrated_gates = {
        "calibration_basis": "exp13_5w_baselines + exp15_w6_baselines + exp16_w6wd_pilot",
        "S3B-G1": {
            "description": "Contract/AST/frozen/v3 roundtrip (0.0) + 24 causal controls (6W x 4 controls)",
            "frozen_non_lora_max_abs_diff_eq": 0.0,
            "v3_safetensors_roundtrip_max_abs_diff_eq": 0.0,
            "min_direct_wins_of_24": 18,
            "min_probe_wins_of_24": 20,
            "min_6w_matched_direct": 0.45,
            "min_6w_matched_probe": 0.50,
            "min_w6_corpus_direct_acc": round(max(0.50, min(0.85, float(best["direct_acc"]) - 0.10)), 2)
            if not quick
            else 0.70,
            "min_w6_corpus_probe_acc": round(max(0.15, min(0.85, float(best["probe_acc"]) - 0.05)), 2)
            if not quick
            else 0.20,
            "min_w6_probe_vs_random_ratio": 5.0,
        },
        "S3B-G2": {
            "description": "norm_decoupled_group joint 6W SVD retention & cross-world direction L2 balance",
            "min_norm_decoupled_domain_retention": calibrated_svd_min_ret,
            "max_dir_l2_ratio": 1.05,
        },
        "S3B-G3": {
            "description": "1-4 step Reflow retention + pure-ODE speedup + v3 safetensors exact roundtrip",
            "min_1step_direct_retention": 0.85,
            "min_4step_direct_retention": 0.90,
            "min_1step_pure_ode_speedup": 25.0,
            "min_4step_pure_ode_speedup": 8.0,
            "v3_safetensors_roundtrip_max_abs_diff_eq": 0.0,
        },
        "S3B-G4": {
            "description": "OOD normal-region bit-invariance + Rewired-Null attenuation",
            "in_domain_max_abs_diff_eq": 0.0,
            "max_rewired_ood_gate": 0.05,
        },
        "S3B-G5": {
            "description": "Track 2B supervised TTT Rocket across 6 worlds + Track 2A frozen diff == 0.0",
            "min_worlds_beating_both_controls_of_6": 5,
            "track2a_frozen_max_abs_diff_eq": 0.0,
        },
    }
    return recommended, calibrated_gates


def run_pilot(
    *,
    output_dir: str | Path = "/tmp/exp16_w6wd_pilot",
    allow_artifacts_output: bool = False,
    quick: bool = False,
    device: str = "cpu",
    exp13_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the Batch 3B-A World #6 CPU pilot and write ``summary.json``."""
    t_total = time.perf_counter()
    out_dir = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = resolve_runtime(RuntimePrecisionConfig(device=device, use_bf16=False))
    print(
        f"[exp16_w6wd_pilot] quick={quick} device={rt.device} "
        f"sampling={GHOST_STATE_SAMPLING_VERSION} output_dir={out_dir}",
        flush=True,
    )

    regime_metrics: dict[str, dict[str, Any]] = {}
    w6_weights_by_regime: dict[str, np.ndarray] = {}
    w6_graphs_by_regime: dict[str, GhostGraph] = {}
    layer_groups: tuple[tuple[int, int], ...] | None = None

    for idx, spec in enumerate(W6_REGIME_SPECS):
        res = _train_and_eval_w6_regime(
            spec,
            quick=quick,
            seed_offset=idx,
            device=rt.device,
        )
        regime_metrics[spec.name] = res["metrics"]
        w6_weights_by_regime[spec.name] = res["weight_vector"]
        w6_graphs_by_regime[spec.name] = res["ghost_graph"]
        if layer_groups is None:
            layer_groups = res["layer_groups"]

    if layer_groups is None:
        raise RuntimeError("No World #6 regimes executed.")

    exp13_path = Path(exp13_dir) if exp13_dir is not None else None
    weights_5w, graphs_5w, source_5w = _collect_real_5w_trunks(
        exp13_dir=exp13_path,
        quick=quick,
        device=rt.device,
    )

    # Train 1 additional real seed for the top alpha=64 candidate (quick) / include all alpha=64 W6 trunks
    # plus an extra seed of the provisional winner so W6 has >=2 trunks in the joint 6W SVD test.
    provisional_w6 = max(
        (m for m in regime_metrics.values() if m["alpha"] >= 64.0),
        key=lambda m: (0.5 * m["direct_acc"] + 0.5 * m["probe_acc"], -m["wall_clock_sec"]),
    )
    prov_spec = next(sp for sp in W6_REGIME_SPECS if sp.name == provisional_w6["regime_name"])
    extra_w6 = _train_and_eval_w6_regime(
        prov_spec,
        quick=quick,
        seed_offset=99,
        device=rt.device,
    )

    joint_weights: dict[str, list[np.ndarray]] = {u: list(weights_5w[u]) for u in EXP13_5W_UNIVERSES}
    joint_graphs: dict[str, list[GhostGraph]] = {u: list(graphs_5w[u]) for u in EXP13_5W_UNIVERSES}
    joint_weights["group"] = [w6_weights_by_regime[prov_spec.name], extra_w6["weight_vector"]]
    joint_graphs["group"] = [w6_graphs_by_regime[prov_spec.name], extra_w6["ghost_graph"]]

    svd_comparison = _evaluate_joint_6w_svd_comparison(
        joint_weights,
        joint_graphs,
        layer_groups,
        quick=quick,
    )

    recommended, calibrated_gates = _select_recommended_regime_and_gates(
        regime_metrics,
        svd_comparison,
        quick=quick,
    )

    elapsed = float(time.perf_counter() - t_total)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "elapsed_seconds": elapsed,
        "runtime": rt.to_dict(),
        "ghost_state_sampling_version": GHOST_STATE_SAMPLING_VERSION,
        "canonical_lora_shape": {
            "trainable_param_count": EXPECTED_TRAINABLE_PARAMS,
            "n_layer_groups": EXPECTED_LAYER_GROUPS,
            "rank": 32,
            "base_init_scale": 0.1,
            "head_basis": "harmonic",
            "anchored_scale_rule": "2.0 if output_dim > 32 else 1.0",
        },
        "exp13_5w_reference_lora_l2": dict(EXP13_5W_REFERENCE_LORA_L2),
        "w6_regimes": regime_metrics,
        "w6_joint_svd_extra_seed": extra_w6["metrics"],
        "joint_6w_svd_comparison": {
            "five_world_trunk_source": source_5w,
            "w6_regime_used": prov_spec.name,
            **svd_comparison,
        },
        "recommended_w6_regime": recommended,
        "pilot_calibrated_gates": calibrated_gates,
    }

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary)
    print(
        f"[exp16_w6wd_pilot] Done in {elapsed:.1f}s -> {summary_path} | "
        f"recommended={recommended['regime_name']} "
        f"nd_min_ret={svd_comparison['modes']['norm_decoupled_group']['min_domain_energy_retention']:.4f} "
        f"cz_min_ret={svd_comparison['modes']['coord_zscore']['min_domain_energy_retention']:.4f} "
        f"dir_l2_ratio={svd_comparison['dir_l2_ratio']:.4f}",
        flush=True,
    )
    return summary


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project Ghost Batch 3B-A: World #6 LoRA-WD CPU Pilot & 6W SVD Calibration."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp16_w6wd_pilot",
        help="Output directory for summary.json (blocked under artifacts/ unless --allow-artifacts-output).",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Explicitly allow writing under an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke mode (6 epochs per regime) for CI tests.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device spec (default: cpu).",
    )
    parser.add_argument(
        "--exp13-dir",
        type=str,
        default=None,
        help="Optional path to exp13 output directory with real 5W trunk checkpoints.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    run_pilot(
        output_dir=args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        quick=bool(args.quick),
        device=str(args.device),
        exp13_dir=args.exp13_dir,
    )


if __name__ == "__main__":
    main()

"""Batch R2-A Fast Diagnostic Pilot (exp10_r2a_pilot.py).

Diagnoses MazeWorld geometry/phase transition (P-G1), 3-modality learnability &
non-leakage & Trunk L2 scale (P-G2), Oracle > Random metric sanity (P-G3), and
2-Axis OOD preliminary separation against the read-only R-1 3-world Atlas (P-G4)
within ~2-4 minutes on CPU.

Usage:
    python experiments/exp10_r2a_pilot.py --quick --output-dir /tmp/exp10_r2a_quick
    python experiments/exp10_r2a_pilot.py --output-dir artifacts/exp10_maze_ood
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.bodies import HistorySeqBody, VisionCNNBody, compute_regression_metrics
from ghost.bodies.registry import (
    compute_standardization_stats,
    seed_everything,
    to_float32_tensor,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart, chart_to_adjacency_mask
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import (
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    ObservationView,
    assert_disjoint_anchor_sets,
)
from ghost.eval.layer_selector import select_best_ghost_layers
from ghost.eval.metrics import (
    compute_ghost_fingerprint,
    evaluate_chart_against_ground_truth,
    evaluate_ghost_against_ground_truth,
)
from ghost.genesis import (
    CanonicalMLPTrunk,
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    ConditionalWeightDiffusion,
    OutputHead,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    evaluate_frozen_linear_probe,
    load_canonical_trunk_safetensors,
    make_rewired_null_ghost,
)
from ghost.worlds.lorenz import LorenzParams, LorenzWorld
from ghost.worlds.maze import MazeParams, MazeWorld
from ghost.worlds.modular import ModularArithWorld
from ghost.worlds.pendulum import PendulumParams, PendulumWorld

EXP09_DIR = _REPO_ROOT / "artifacts" / "exp09_unified_3world_wd"
EXP09_WD_PATH = EXP09_DIR / "weight_diffusion_model.safetensors"
EXP09_CORPUS_DIR = EXP09_DIR / "corpus"
EXP09_MANIFEST_PATH = EXP09_CORPUS_DIR / "corpus_manifest.json"

TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)
ADAPTER_SEED_CONTINUOUS_3D = 1001
ADAPTER_SEED_MODULAR = 1002
ADAPTER_SEED_MAZE_SYMBOLIC = 1003

MAZE_GRID_SIZE = 32
MAZE_BRAID_RATIOS: tuple[float, ...] = (0.0, 0.15, 0.50)
MAZE_SEED = 42
MAZE_K = 10
METRIC = "cosine"


def _snapshot_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _verify_adapter_frozen(
    model: CanonicalTrunkModel,
    before_state: Mapping[str, torch.Tensor],
) -> bool:
    after_state = model.input_adapter.state_dict()
    if set(before_state.keys()) != set(after_state.keys()):
        return False
    for key, prev_tensor in before_state.items():
        if not torch.equal(prev_tensor, after_state[key]):
            return False
    if model.input_adapter.proj.weight.requires_grad:
        return False
    if model.input_adapter.proj.weight.grad is not None:
        return False
    if model.input_adapter.proj.bias is not None:
        if model.input_adapter.proj.bias.requires_grad:
            return False
        if model.input_adapter.proj.bias.grad is not None:
            return False
    return True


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


def _build_canonical_maze_model(
    input_dim: int,
    output_dim: int,
    *,
    init_seed: int,
) -> CanonicalTrunkModel:
    seed_everything(init_seed)
    adapter = build_frozen_orthogonal_input_adapter(
        input_dim,
        TRUNK_CFG.trunk_in_dim,
        seed=ADAPTER_SEED_MAZE_SYMBOLIC,
        use_input_norm=True,
    )
    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(
        TRUNK_CFG.latent_dim,
        output_dim,
        task_type="regression",
        use_target_norm=True,
    )
    model = CanonicalTrunkModel(adapter, trunk, head)
    model.eval()
    return model


def _extract_canonical_bundles(
    model: CanonicalTrunkModel,
    body_id: str,
    view: ObservationView,
) -> dict[str, EmbeddingBundle]:
    model.eval()
    with torch.no_grad():
        x_t = to_float32_tensor(np.asarray(view.data, dtype=np.float32))
        _, feats = model.forward_with_features(x_t)
    bundles: dict[str, EmbeddingBundle] = {}
    for lname in ("layer_1", "layer_2", "latent"):
        arr = feats[lname].detach().cpu().to(dtype=torch.float64).numpy()
        bundles[lname] = EmbeddingBundle(
            body_id=body_id,
            layer_name=lname,
            anchor_ids=view.anchor_ids,
            embeddings=arr,
        )
    return bundles


def _predict_canonical(model: CanonicalTrunkModel, view: ObservationView) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x_t = to_float32_tensor(np.asarray(view.data, dtype=np.float32))
        preds = model(x_t).detach().cpu().to(dtype=torch.float64).numpy()
    return preds


def _train_canonical_regressor(
    model: CanonicalTrunkModel,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> None:
    """Train CanonicalTrunkModel trunk+head with AdamW + CosineAnnealingLR while keeping InputAdapter frozen."""
    seed_everything(seed)
    x_np = np.asarray(inputs, dtype=np.float32)
    y_np = np.asarray(targets, dtype=np.float32)

    t_mean, t_std = compute_standardization_stats(y_np)
    model.output_head.set_target_stats(t_mean, t_std)
    y_norm_np = (y_np - t_mean[None, :]) / t_std[None, :]

    x_t = to_float32_tensor(x_np)
    y_norm_t = to_float32_tensor(y_norm_np)
    n = int(x_t.shape[0])

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    model.input_adapter.eval()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_t.index_select(0, idx)
            yb = y_norm_t.index_select(0, idx)
            pred_norm = model.forward_normalized(xb)
            loss = torch.mean((pred_norm - yb) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()
        scheduler.step()
    model.eval()


def _load_r1_trunk_l2_reference() -> dict[str, float]:
    """Read exact R-1 mean aligned trunk L2 norms per domain from exp09 corpus_manifest.json."""
    manifest = json.loads(EXP09_MANIFEST_PATH.read_text(encoding="utf-8"))
    by_domain: dict[str, list[float]] = {}
    for entry in manifest["entries"]:
        dom = str(entry["domain"])
        by_domain.setdefault(dom, []).append(float(entry["aligned_trunk_l2"]))
    return {dom: float(np.mean(vals)) for dom, vals in by_domain.items()}


def _build_3world_atlas_and_holdout_ghosts(
    *,
    quick: bool,
) -> tuple[list[GhostGraph], list[str], list[GhostGraph], list[str]]:
    """Build 3-world Atlas (18 Ghosts) and Holdout Known (6 Ghosts) from read-only exp09 trunks."""
    manifest = json.loads(EXP09_MANIFEST_PATH.read_text(encoding="utf-8"))
    entries_by_dom: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["entries"]:
        entries_by_dom.setdefault(str(entry["domain"]), []).append(entry)

    n_perm = 20 if quick else 80
    atlas_graphs: list[GhostGraph] = []
    atlas_labels: list[str] = []
    holdout_graphs: list[GhostGraph] = []
    holdout_labels: list[str] = []

    def _trunk_latent_chart(
        trunk: CanonicalMLPTrunk,
        view: ObservationView,
        *,
        input_dim: int,
        adapter_seed: int,
        use_input_norm: bool,
        k: int,
        body_id: str,
    ) -> LocalChart:
        adapter = build_frozen_orthogonal_input_adapter(
            input_dim,
            TRUNK_CFG.trunk_in_dim,
            seed=adapter_seed,
            use_input_norm=use_input_norm,
        )
        x_np = np.asarray(view.data, dtype=np.float32)
        if use_input_norm:
            mu, sd = compute_standardization_stats(x_np)
            adapter.set_input_stats(mu, sd)
        adapter.eval()
        trunk.eval()
        with torch.no_grad():
            x_t = to_float32_tensor(x_np)
            h_in = adapter(x_t)
            _, feats = trunk.forward_with_features(h_in)
            lat = feats["latent"].detach().cpu().to(dtype=torch.float64).numpy()
        bundle = EmbeddingBundle(
            body_id=body_id,
            layer_name="latent",
            anchor_ids=view.anchor_ids,
            embeddings=lat,
        )
        return build_local_chart(bundle, k=k, metric=METRIC)

    # 1. Pendulum (6 parameter values x 2 seeds = 12 trunks) -> 6 Atlas + 2 Holdout
    pend_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["pendulum"]:
        pend_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for p_idx, (length_val, pair) in enumerate(sorted(pend_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = PendulumWorld(params=PendulumParams(length=length_val), world_id=pair[0]["world_id"])
        # 1 Atlas ghost per length
        a_atlas = world.sample_anchors(160, seed=5000 + p_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
        cons = extract_consensus_ghost(world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=5100 + p_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Pendulum Atlas ghost for L={length_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("pendulum")

        # 2 Holdout ghosts (first 2 lengths, disjoint seed)
        if p_idx < 2:
            a_ho = world.sample_anchors(160, seed=5500 + p_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
            cons_ho = extract_consensus_ghost(world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=5600 + p_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Pendulum Holdout ghost for L={length_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("pendulum")

    # 2. Lorenz (6 parameter values x 2 seeds = 12 trunks) -> 6 Atlas + 2 Holdout
    lor_by_param: dict[float, list[dict[str, Any]]] = {}
    for e in entries_by_dom["lorenz"]:
        lor_by_param.setdefault(float(e["parameter_value"]), []).append(e)
    for l_idx, (rho_val, pair) in enumerate(sorted(lor_by_param.items())):
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[0]["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / pair[1]["safetensors_file"])
        world = LorenzWorld(params=LorenzParams(rho=rho_val), world_id=pair[0]["world_id"])
        a_atlas = world.sample_anchors(160, seed=6000 + l_idx)
        v_atlas = world.render_views(a_atlas)["numeric"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
        cons = extract_consensus_ghost(world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=6100 + l_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Lorenz Atlas ghost for rho={rho_val}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("lorenz")

        if l_idx < 2:
            a_ho = world.sample_anchors(160, seed=6500 + l_idx)
            v_ho = world.render_views(a_ho)["numeric"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[0]["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=3, adapter_seed=ADAPTER_SEED_CONTINUOUS_3D, use_input_norm=True, k=10, body_id=pair[1]["body_id"])
            cons_ho = extract_consensus_ghost(world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=6600 + l_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Lorenz Holdout ghost for rho={rho_val}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("lorenz")

    # 3. Modular Z_59 (12 trunks -> 6 pairs) -> 6 Atlas + 2 Holdout (NO retraining!)
    mod_entries = sorted(entries_by_dom["modular"], key=lambda x: str(x["body_id"]))
    mod_world = ModularArithWorld(p=59, operation="add")
    for m_idx in range(6):
        e0, e1 = mod_entries[2 * m_idx], mod_entries[2 * m_idx + 1]
        t0, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e0["safetensors_file"])
        t1, _ = load_canonical_trunk_safetensors(EXP09_CORPUS_DIR / e1["safetensors_file"])
        a_atlas = mod_world.sample_anchors(240, seed=7000 + m_idx)
        v_atlas = mod_world.render_views(a_atlas)["onehot"]
        c0 = _trunk_latent_chart(t0, v_atlas, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e0["body_id"])
        c1 = _trunk_latent_chart(t1, v_atlas, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e1["body_id"])
        cons = extract_consensus_ghost(mod_world.world_id, [c0, c1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=7100 + m_idx)
        if cons.ghost is None:
            raise RuntimeError(f"Failed to extract Modular Atlas ghost pair {m_idx}")
        atlas_graphs.append(cons.ghost)
        atlas_labels.append("modular")

        if m_idx < 2:
            a_ho = mod_world.sample_anchors(240, seed=7500 + m_idx)
            v_ho = mod_world.render_views(a_ho)["onehot"]
            h0 = _trunk_latent_chart(t0, v_ho, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e0["body_id"])
            h1 = _trunk_latent_chart(t1, v_ho, input_dim=118, adapter_seed=ADAPTER_SEED_MODULAR, use_input_norm=False, k=45, body_id=e1["body_id"])
            cons_ho = extract_consensus_ghost(mod_world.world_id, [h0, h1], min_agreement=0.67, mutual=False, n_permutations=n_perm, seed=7600 + m_idx)
            if cons_ho.ghost is None:
                raise RuntimeError(f"Failed to extract Modular Holdout ghost pair {m_idx}")
            holdout_graphs.append(cons_ho.ghost)
            holdout_labels.append("modular")

    return atlas_graphs, atlas_labels, holdout_graphs, holdout_labels


def run_pilot(*, quick: bool, output_dir: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    r1_ref_l2 = _load_r1_trunk_l2_reference()
    r1_wd = ConditionalWeightDiffusion.load(EXP09_WD_PATH)

    # Hyperparameters (unified across regimes; quick mode reduces epochs/permutations only)
    ep_canonical = 25 if quick else 180
    ep_vision = 12 if quick else 80
    ep_seq = 20 if quick else 140
    n_perm_sel = 10 if quick else 50
    n_perm_cal = 20 if quick else 100
    n_null_rewires = 6 if quick else 20

    split_sizes = {"train": 524, "probe_train": 180, "eval": 160, "ghost": 160}

    regimes_report: dict[str, Any] = {}
    maze_consensus_ghosts: dict[str, GhostGraph] = {}

    for r_idx, braid in enumerate(MAZE_BRAID_RATIOS):
        regime_key = f"braid_{braid:.2f}"
        t_reg = time.perf_counter()

        params = MazeParams(
            grid_size=MAZE_GRID_SIZE,
            braid_ratio=braid,
            maze_seed=MAZE_SEED,
            n_landmarks=8,
            walk_length=16,
            n_fourier_freqs=6,
        )
        world = MazeWorld(params)
        topo = world.topology

        splits = world.sample_disjoint_splits(split_sizes, seed=100 + r_idx)
        assert_disjoint_anchor_sets(splits)

        train_views = world.render_views(splits["train"])
        probe_views = world.render_views(splits["probe_train"])
        eval_views = world.render_views(splits["eval"])
        ghost_views = world.render_views(splits["ghost"])

        train_y = world.render_targets(splits["train"])["landmark_distances"]
        probe_y = world.render_targets(splits["probe_train"])["landmark_distances"]
        eval_y = world.render_targets(splits["eval"])["landmark_distances"]

        gt_chart = world.ground_truth_chart(splits["ghost"], k=MAZE_K)
        euc_chart = world.euclidean_baseline_chart(splits["ghost"], k=MAZE_K)
        gt_ghost_proxy = _chart_to_ghost_graph(gt_chart, world.world_id)
        gt_fp = compute_ghost_fingerprint(gt_ghost_proxy, n_eigenvalues=8)

        gt_mask = chart_to_adjacency_mask(gt_chart, min_weight=0.0)
        euc_mask = chart_to_adjacency_mask(euc_chart, min_weight=0.0)
        gt_euc_overlap = float(np.count_nonzero(gt_mask & euc_mask)) / float(
            max(int(np.count_nonzero(gt_mask)), 1)
        )
        gt_euc_cal = calibrate_pair(euc_chart, gt_chart, n_permutations=n_perm_cal, seed=200 + r_idx)

        # ---- Raw Input Baselines (3 views) ----
        raw_baselines: dict[str, Any] = {}
        for vname in ("symbolic", "image", "sequence"):
            raw_flat = np.asarray(ghost_views[vname].data, dtype=np.float64).reshape(
                splits["ghost"].n_anchors, -1
            )
            raw_bundle = EmbeddingBundle(
                body_id=f"raw_{vname}",
                layer_name="raw_input",
                anchor_ids=splits["ghost"].anchor_ids,
                embeddings=raw_flat,
            )
            raw_chart = build_local_chart(raw_bundle, k=MAZE_K, metric=METRIC)
            raw_cal = calibrate_pair(raw_chart, gt_chart, n_permutations=n_perm_cal, seed=300 + r_idx)
            raw_prf = evaluate_chart_against_ground_truth(raw_chart, gt_chart)
            raw_baselines[vname] = {
                "gt_maze_cal": float(raw_cal.calibrated_score),
                "gt_maze_raw": float(raw_cal.raw_score),
                "gt_maze_f1": float(raw_prf["f1"]),
            }

        # ---- Body 1: CanonicalMLPTrunk + frozen semi-orthogonal InputAdapter (symbolic) ----
        sym_dim = int(train_views["symbolic"].data.shape[1])
        out_dim = int(train_y.shape[1])
        can_model = _build_canonical_maze_model(sym_dim, out_dim, init_seed=1000 + r_idx)
        mu_in, sd_in = compute_standardization_stats(np.asarray(train_views["symbolic"].data, dtype=np.float32))
        can_model.input_adapter.set_input_stats(mu_in, sd_in)
        adapter_before = _snapshot_state(can_model.input_adapter)

        t0_can = time.perf_counter()
        _train_canonical_regressor(
            can_model,
            np.asarray(train_views["symbolic"].data, dtype=np.float32),
            np.asarray(train_y, dtype=np.float32),
            seed=1100 + r_idx,
            epochs=ep_canonical,
            batch_size=64,
            lr=3e-3,
            weight_decay=1e-4,
        )
        can_elapsed = float(time.perf_counter() - t0_can)
        adapter_frozen_ok = _verify_adapter_frozen(can_model, adapter_before)
        if not adapter_frozen_ok:
            raise RuntimeError(f"Frozen InputAdapter mutated during training in {regime_key}!")

        can_val_preds = _predict_canonical(can_model, eval_views["symbolic"])
        can_val_reg = compute_regression_metrics(eval_y, can_val_preds)
        can_ghost_bundles = _extract_canonical_bundles(can_model, "body_canonical_symbolic", ghost_views["symbolic"])
        can_health = check_representation_health(can_ghost_bundles["latent"])
        can_latent_chart = build_local_chart(can_ghost_bundles["latent"], k=MAZE_K, metric=METRIC)
        can_gt_cal = calibrate_pair(can_latent_chart, gt_chart, n_permutations=n_perm_cal, seed=400 + r_idx)
        can_gt_prf = evaluate_chart_against_ground_truth(can_latent_chart, gt_chart)
        trunk_l2 = float(np.linalg.norm(can_model.pack_trunk_weights().astype(np.float64)))

        # ---- Body 2: VisionCNNBody (image) ----
        vis_body = VisionCNNBody(
            body_id="body_vision_cnn",
            in_channels=5,
            image_size=MAZE_GRID_SIZE,
            output_dim=out_dim,
            init_seed=2000 + r_idx,
        )
        t0_vis = time.perf_counter()
        vis_body.fit(
            train_views["image"],
            train_y,
            seed=2100 + r_idx,
            epochs=ep_vision,
            batch_size=64,
            lr=2e-3,
            weight_decay=1e-4,
        )
        vis_elapsed = float(time.perf_counter() - t0_vis)
        vis_val_preds = vis_body.predict(eval_views["image"])
        vis_val_reg = compute_regression_metrics(eval_y, vis_val_preds)
        vis_ghost_bundles = vis_body.extract_embeddings(ghost_views["image"], vis_body.available_layers)
        vis_health = check_representation_health(vis_ghost_bundles["latent"])
        vis_latent_chart = build_local_chart(vis_ghost_bundles["latent"], k=MAZE_K, metric=METRIC)
        vis_gt_cal = calibrate_pair(vis_latent_chart, gt_chart, n_permutations=n_perm_cal, seed=410 + r_idx)
        vis_gt_prf = evaluate_chart_against_ground_truth(vis_latent_chart, gt_chart)

        # ---- Body 3: HistorySeqBody (sequence) ----
        seq_body = HistorySeqBody(
            body_id="body_history_seq",
            sequence_length=params.walk_length,
            input_features=10,
            output_dim=out_dim,
            init_seed=3000 + r_idx,
        )
        t0_seq = time.perf_counter()
        seq_body.fit(
            train_views["sequence"],
            train_y,
            seed=3100 + r_idx,
            epochs=ep_seq,
            batch_size=64,
            lr=3e-3,
            weight_decay=1e-4,
        )
        seq_elapsed = float(time.perf_counter() - t0_seq)
        seq_val_preds = seq_body.predict(eval_views["sequence"])
        seq_val_reg = compute_regression_metrics(eval_y, seq_val_preds)
        seq_ghost_bundles = seq_body.extract_embeddings(ghost_views["sequence"], seq_body.available_layers)
        seq_health = check_representation_health(seq_ghost_bundles["latent"])
        seq_latent_chart = build_local_chart(seq_ghost_bundles["latent"], k=MAZE_K, metric=METRIC)
        seq_gt_cal = calibrate_pair(seq_latent_chart, gt_chart, n_permutations=n_perm_cal, seed=420 + r_idx)
        seq_gt_prf = evaluate_chart_against_ground_truth(seq_latent_chart, gt_chart)

        # ---- Layer Selection & 3-Body Consensus Ghost ----
        body_layer_charts: dict[str, dict[str, LocalChart]] = {
            "body_canonical_symbolic": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in can_ghost_bundles.items()
            },
            "body_vision_cnn": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in vis_ghost_bundles.items()
            },
            "body_history_seq": {
                lname: build_local_chart(b, k=MAZE_K, metric=METRIC)
                for lname, b in seq_ghost_bundles.items()
            },
        }
        sel_res = select_best_ghost_layers(
            body_layer_charts, n_permutations=n_perm_sel, seed=500 + r_idx
        )
        selected_charts = [
            body_layer_charts[bid][lname] for bid, lname in sel_res.selected_layers.items()
        ]
        cons_res = extract_consensus_ghost(
            world.world_id,
            selected_charts,
            min_agreement=0.67,
            mutual=False,
            n_permutations=n_perm_cal,
            seed=600 + r_idx,
        )
        if cons_res.ghost is None:
            raise RuntimeError(f"Consensus Ghost extraction produced empty graph for {regime_key}!")
        cons_ghost = cons_res.ghost
        maze_consensus_ghosts[regime_key] = cons_ghost

        cons_chart = _ghost_to_local_chart(cons_ghost, source_id=f"{regime_key}_consensus")
        cons_gt_cal = calibrate_pair(cons_chart, gt_chart, n_permutations=n_perm_cal, seed=650 + r_idx)
        cons_gt_prf = evaluate_ghost_against_ground_truth(cons_ghost, gt_chart)
        cons_fp = compute_ghost_fingerprint(cons_ghost, n_eigenvalues=8)

        # Rewired Nulls (Deg & ER) GT calibration check
        null_deg = make_rewired_null_ghost(cons_ghost, seed=700 + r_idx, mode="degree_preserving")
        null_er = make_rewired_null_ghost(cons_ghost, seed=750 + r_idx, mode="erdos_renyi")
        null_deg_cal = calibrate_pair(
            _ghost_to_local_chart(null_deg, "null_deg"), gt_chart, n_permutations=n_perm_cal, seed=710 + r_idx
        )
        null_er_cal = calibrate_pair(
            _ghost_to_local_chart(null_er, "null_er"), gt_chart, n_permutations=n_perm_cal, seed=760 + r_idx
        )

        # ---- Oracle > Random Metric Sanity Check (P-1 / P-G3) ----
        rand_model = _build_canonical_maze_model(sym_dim, out_dim, init_seed=9000 + r_idx)
        rand_model.input_adapter.set_input_stats(mu_in, sd_in)
        t_mean, t_std = compute_standardization_stats(np.asarray(train_y, dtype=np.float32))
        rand_model.output_head.set_target_stats(t_mean, t_std)

        def _eval_oracle_vs_random_model(m: CanonicalTrunkModel, tag: str, s_off: int) -> dict[str, float]:
            probe_b = _extract_canonical_bundles(m, tag, probe_views["symbolic"])["latent"]
            eval_b = _extract_canonical_bundles(m, tag, eval_views["symbolic"])["latent"]
            ghost_b = _extract_canonical_bundles(m, tag, ghost_views["symbolic"])["latent"]
            probe_res = evaluate_frozen_linear_probe(probe_b, probe_y, eval_b, eval_y)
            ho_preds = _predict_canonical(m, eval_views["symbolic"])
            ho_reg = compute_regression_metrics(eval_y, ho_preds)
            g_chart = build_local_chart(ghost_b, k=MAZE_K, metric=METRIC)
            c_gt = calibrate_pair(g_chart, gt_chart, n_permutations=n_perm_cal, seed=800 + s_off)
            c_ref = calibrate_pair(g_chart, cons_chart, n_permutations=n_perm_cal, seed=850 + s_off)
            return {
                "frozen_probe_r2": float(probe_res.r2),
                "holdout_r2": float(ho_reg["r2"]),
                "gt_maze_cal": float(c_gt.calibrated_score),
                "ref_ghost_calibrated_alignment": float(c_ref.calibrated_score),
            }

        oracle_metrics = _eval_oracle_vs_random_model(can_model, "supervised_oracle", r_idx * 10)
        random_metrics = _eval_oracle_vs_random_model(rand_model, "random_init", r_idx * 10 + 1)
        oracle_gt_random = {
            k: bool(oracle_metrics[k] > random_metrics[k]) for k in oracle_metrics
        }

        # R-1 75D OOD diagnostics on Maze consensus Ghost & its Rewired Nulls
        r1_ood_maze = r1_wd.compute_condition_ood_diagnostics(cons_ghost)
        r1_ood_null_deg = r1_wd.compute_condition_ood_diagnostics(null_deg)
        r1_ood_null_er = r1_wd.compute_condition_ood_diagnostics(null_er)

        regimes_report[regime_key] = {
            "params": params.to_dict(),
            "world_id": world.world_id,
            "elapsed_sec": float(time.perf_counter() - t_reg),
            "geometry": {
                "diameter": int(topo.diameter),
                "n_undirected_edges": int(topo.n_undirected_edges),
                "n_connected_components": int(topo.n_connected_components),
                "betti_1": int(topo.betti_1),
                "dead_end_ratio": float(topo.dead_end_ratio),
                "mean_detour_ratio": float(topo.mean_detour_ratio),
                "split_sizes": dict(split_sizes),
                "split_overlap_ratio": 0.0,
                "gt_chart_n_cc": int(gt_fp.n_connected_components),
                "gt_chart_lcc_ratio": float(gt_fp.largest_component_ratio),
                "gt_chart_isolated_ratio": float(gt_fp.isolated_node_ratio),
                "gt_vs_euclidean_overlap": gt_euc_overlap,
                "gt_vs_euclidean_cal": float(gt_euc_cal.calibrated_score),
            },
            "raw_input_baselines": raw_baselines,
            "bodies": {
                "canonical_symbolic": {
                    "val_r2": float(can_val_reg["r2"]),
                    "val_mse": float(can_val_reg["mse"]),
                    "effective_rank": float(can_health.effective_rank),
                    "is_collapsed": bool(can_health.is_collapsed),
                    "gt_maze_cal": float(can_gt_cal.calibrated_score),
                    "gt_maze_f1": float(can_gt_prf["f1"]),
                    "trunk_l2": trunk_l2,
                    "trunk_l2_ratio_vs_r1": {
                        dom: float(trunk_l2 / max(ref_val, 1e-12))
                        for dom, ref_val in r1_ref_l2.items()
                    },
                    "adapter_frozen_verified": bool(adapter_frozen_ok),
                    "elapsed_sec": can_elapsed,
                },
                "vision_cnn": {
                    "val_r2": float(vis_val_reg["r2"]),
                    "val_mse": float(vis_val_reg["mse"]),
                    "effective_rank": float(vis_health.effective_rank),
                    "is_collapsed": bool(vis_health.is_collapsed),
                    "gt_maze_cal": float(vis_gt_cal.calibrated_score),
                    "gt_maze_f1": float(vis_gt_prf["f1"]),
                    "elapsed_sec": vis_elapsed,
                },
                "history_seq": {
                    "val_r2": float(seq_val_reg["r2"]),
                    "val_mse": float(seq_val_reg["mse"]),
                    "effective_rank": float(seq_health.effective_rank),
                    "is_collapsed": bool(seq_health.is_collapsed),
                    "gt_maze_cal": float(seq_gt_cal.calibrated_score),
                    "gt_maze_f1": float(seq_gt_prf["f1"]),
                    "elapsed_sec": seq_elapsed,
                },
            },
            "consensus_ghost": {
                "selected_layers": dict(sel_res.selected_layers),
                "n_edges": int(cons_ghost.n_edges),
                "n_cc": int(cons_fp.n_connected_components),
                "largest_component_ratio": float(cons_fp.largest_component_ratio),
                "isolated_node_ratio": float(cons_fp.isolated_node_ratio),
                "calibrated_alignment_score": float(cons_ghost.calibrated_alignment_score),
                "gt_maze_cal": float(cons_gt_cal.calibrated_score),
                "gt_maze_f1": float(cons_gt_prf["f1"]),
                "rewired_deg_gt_maze_cal": float(null_deg_cal.calibrated_score),
                "rewired_er_gt_maze_cal": float(null_er_cal.calibrated_score),
            },
            "oracle_vs_random": {
                "supervised_oracle": oracle_metrics,
                "random_init": random_metrics,
                "oracle_gt_random": oracle_gt_random,
                "all_pass": bool(all(oracle_gt_random.values())),
            },
            "r1_75d_ood": {
                "maze_consensus": r1_ood_maze,
                "maze_rewired_deg": r1_ood_null_deg,
                "maze_rewired_er": r1_ood_null_er,
            },
        }

    # ---- Part 4: Two-Axis OOD Preliminary Diagnosis against 3-World Atlas ----
    t0_ood = time.perf_counter()
    atlas_graphs, atlas_labels, holdout_graphs, holdout_labels = _build_3world_atlas_and_holdout_ghosts(
        quick=quick
    )
    ood_cfg = TwoAxisOODConfig(
        k_neighbors=3,
        n_null_rewires=n_null_rewires,
        seed=42,
    )
    detector = TwoAxisOODDetector(ood_cfg).fit(atlas_graphs, cluster_labels=atlas_labels)

    known_results = detector.score_batch(holdout_graphs, seed_offset=100)
    maze_keys = list(maze_consensus_ghosts.keys())
    maze_graphs = [maze_consensus_ghosts[k] for k in maze_keys]
    maze_results = detector.score_batch(maze_graphs, seed_offset=2000)

    noise_graphs: list[GhostGraph] = []
    noise_tags: list[str] = []
    for idx, k in enumerate(maze_keys):
        noise_graphs.append(make_rewired_null_ghost(maze_consensus_ghosts[k], seed=8000 + idx, mode="degree_preserving"))
        noise_tags.append(f"{k}_rewired_deg")
        noise_graphs.append(make_rewired_null_ghost(maze_consensus_ghosts[k], seed=8100 + idx, mode="erdos_renyi"))
        noise_tags.append(f"{k}_rewired_er")
    for idx, (g, lbl) in enumerate(zip(holdout_graphs, holdout_labels)):
        noise_graphs.append(make_rewired_null_ghost(g, seed=8200 + idx, mode="degree_preserving"))
        noise_tags.append(f"{lbl}_ho{idx}_rewired_deg")
        noise_graphs.append(make_rewired_null_ghost(g, seed=8300 + idx, mode="erdos_renyi"))
        noise_tags.append(f"{lbl}_ho{idx}_rewired_er")
    noise_results = detector.score_batch(noise_graphs, seed_offset=5000)

    def _quadrant_counts(results: Sequence[Any]) -> dict[str, int]:
        counts = {
            "known_in_atlas": 0,
            "unknown_frontier": 0,
            "broken_noise": 0,
            "degenerate_in_range": 0,
        }
        for r in results:
            counts[r.quadrant] += 1
        return counts

    axis1_auroc = TwoAxisOODDetector.compute_auroc(
        [r.atlas_nearest_k_rms_dist for r in maze_results],
        [r.atlas_nearest_k_rms_dist for r in known_results],
    )
    axis2_auroc = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in maze_results],
        [r.struct_z_score for r in noise_results],
    )
    axis2_auroc_all_structured_vs_noise = TwoAxisOODDetector.compute_auroc(
        [r.struct_z_score for r in (known_results + maze_results)],
        [r.struct_z_score for r in noise_results],
    )

    ood_section = {
        "elapsed_sec": float(time.perf_counter() - t0_ood),
        "config": ood_cfg.to_dict(),
        "atlas_size": int(detector.atlas_size),
        "atlas_cluster_counts": {
            lbl: int(sum(1 for x in atlas_labels if x == lbl)) for lbl in sorted(set(atlas_labels))
        },
        "loo_stats": detector.loo_stats,
        "auroc": {
            "axis1_maze_vs_known_holdout": float(axis1_auroc),
            "axis2_maze_vs_rewired_null": float(axis2_auroc),
            "axis2_all_structured_vs_rewired_null": float(axis2_auroc_all_structured_vs_noise),
        },
        "quadrant_counts": {
            "known_in_atlas_holdout": _quadrant_counts(known_results),
            "unknown_frontier_maze": _quadrant_counts(maze_results),
            "broken_noise_rewired": _quadrant_counts(noise_results),
        },
        "per_item": {
            "known_holdout": [
                {"label": lbl, **res.to_dict()} for lbl, res in zip(holdout_labels, known_results)
            ],
            "maze_regimes": {
                k: res.to_dict() for k, res in zip(maze_keys, maze_results)
            },
            "broken_noise": [
                {"tag": tag, **res.to_dict()} for tag, res in zip(noise_tags, noise_results)
            ],
        },
    }

    # ---- Pre-registered Pilot Gate Evaluation (P-G1 .. P-G4) ----
    bettis = [regimes_report[f"braid_{b:.2f}"]["geometry"]["betti_1"] for b in MAZE_BRAID_RATIOS]
    detour_0 = regimes_report["braid_0.00"]["geometry"]["mean_detour_ratio"]
    pg1_pass = bool(
        bettis[0] == 0
        and detour_0 > 1.5
        and all(bettis[i] < bettis[i + 1] for i in range(len(bettis) - 1))
        and all(regimes_report[k]["geometry"]["split_overlap_ratio"] == 0.0 for k in regimes_report)
    )

    pg2_per_regime: dict[str, bool] = {}
    pg2_ideal_all3: dict[str, bool] = {}
    for k, rep in regimes_report.items():
        r2s = [rep["bodies"][b]["val_r2"] for b in ("canonical_symbolic", "vision_cnn", "history_seq")]
        collapsed = [rep["bodies"][b]["is_collapsed"] for b in ("canonical_symbolic", "vision_cnn", "history_seq")]
        cons_cal = rep["consensus_ghost"]["gt_maze_cal"]
        max_raw_cal = max(rep["raw_input_baselines"][v]["gt_maze_cal"] for v in ("symbolic", "image", "sequence"))
        max_null_cal = max(
            rep["consensus_ghost"]["rewired_deg_gt_maze_cal"],
            rep["consensus_ghost"]["rewired_er_gt_maze_cal"],
        )
        n_ge_80 = sum(1 for v in r2s if v >= 0.80)
        pg2_per_regime[k] = bool(
            n_ge_80 >= 2
            and not any(collapsed)
            and cons_cal > max_raw_cal
            and cons_cal > max_null_cal
        )
        pg2_ideal_all3[k] = bool(n_ge_80 == 3)
    if all(pg2_per_regime.values()):
        pg2_status = "PASS"
    elif any(pg2_per_regime.values()):
        pg2_status = "PARTIAL"
    else:
        pg2_status = "FAIL"

    pg3_all = all(rep["oracle_vs_random"]["all_pass"] for rep in regimes_report.values())
    pg3_any = any(rep["oracle_vs_random"]["all_pass"] for rep in regimes_report.values())
    pg3_status = "PASS" if pg3_all else ("PARTIAL" if pg3_any else "FAIL")

    maze_frontier_count = ood_section["quadrant_counts"]["unknown_frontier_maze"]["unknown_frontier"]
    if axis1_auroc >= 0.90 and axis2_auroc >= 0.90 and maze_frontier_count == len(maze_keys):
        pg4_status = "PASS"
    elif axis1_auroc >= 0.70 and axis2_auroc >= 0.70:
        pg4_status = "PARTIAL"
    else:
        pg4_status = "FAIL"

    total_elapsed = float(time.perf_counter() - t_start)

    report: dict[str, Any] = {
        "schema_version": "exp10_r2a_pilot_v1",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": bool(quick),
        "total_elapsed_sec": total_elapsed,
        "r1_reference_trunk_l2": r1_ref_l2,
        "hyperparams": {
            "grid_size": MAZE_GRID_SIZE,
            "braid_ratios": list(MAZE_BRAID_RATIOS),
            "maze_seed": MAZE_SEED,
            "k": MAZE_K,
            "metric": METRIC,
            "ep_canonical": ep_canonical,
            "ep_vision": ep_vision,
            "ep_seq": ep_seq,
            "n_perm_sel": n_perm_sel,
            "n_perm_cal": n_perm_cal,
            "n_null_rewires": n_null_rewires,
        },
        "gates": {
            "P-G1": "PASS" if pg1_pass else "FAIL",
            "P-G2": pg2_status,
            "P-G2_per_regime": pg2_per_regime,
            "P-G2_ideal_all3_r2_ge_080": pg2_ideal_all3,
            "P-G3": pg3_status,
            "P-G4": pg4_status,
        },
        "regimes": regimes_report,
        "two_axis_ood": ood_section,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "r2a_pilot_diagnostics.json"
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[exp10_r2a_pilot] Saved diagnostics to {out_path} ({total_elapsed:.1f}s)")
    print(
        f"[exp10_r2a_pilot] Gates: P-G1={report['gates']['P-G1']}, "
        f"P-G2={report['gates']['P-G2']}, P-G3={report['gates']['P-G3']}, "
        f"P-G4={report['gates']['P-G4']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Ghost Batch R2-A Fast Diagnostic Pilot")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke pilot (<30s)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "artifacts" / "exp10_maze_ood",
        help="Output directory for r2a_pilot_diagnostics.json",
    )
    args = parser.parse_args()
    run_pilot(quick=bool(args.quick), output_dir=args.output_dir)


if __name__ == "__main__":
    main()

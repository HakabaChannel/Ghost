"""Batch R2W5-A Pilot: World #5 Dyck-k / DFA foundation, 3-body Consensus Ghost,
frozen 4W Atlas 2-axis OOD fault diagnostics, and Phase U-3 CanonicalMLPTrunk probe.

Zero bare ``assert`` statements and zero ``pickle`` imports.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from ghost.bodies.dyck import DyckGRUBody, DyckPairCNNBody, DyckTransformerBody
from ghost.bodies.dyck.common import (
    compute_multi_slot_loss,
    compute_multi_slot_metrics,
    compute_weight_l2_norm,
    evaluate_multi_slot_model,
)
from ghost.core.consensus import extract_consensus_ghost
from ghost.core.knn import build_local_chart
from ghost.core.null_calibration import calibrate_pair
from ghost.core.types import (
    AnchorSet,
    EmbeddingBundle,
    GhostGraph,
    LocalChart,
    ObservationView,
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
    InputAdapter,
    OutputHead,
    TwoAxisOODConfig,
    TwoAxisOODDetector,
    build_frozen_orthogonal_input_adapter,
    check_representation_health,
    make_rewired_null_ghost,
)
from ghost.genesis.conditioning import GhostConditionConfig
from ghost.runtime import (
    RuntimePrecisionConfig,
    autocast_context,
    resolve_runtime,
    seed_runtime,
    to_fp32_cpu_numpy,
)
from ghost.worlds.dyck import DyckParams, DyckWorld
from ghost.worlds.dyck.automaton import compute_state_distance_matrix

EXP10_DIR = _REPO_ROOT / "artifacts" / "exp10_maze_ood"
EXP10_OOD_4W_PATH = EXP10_DIR / "ood_detector_4world.json"
EXP10_CORPUS_MANIFEST_PATH = EXP10_DIR / "corpus_4world" / "corpus_manifest_4world.json"
U25_SUMMARY_PATH = _REPO_ROOT / "artifacts" / "phase_u25_ood_audit" / "summary.json"

DEFAULT_OUTPUT_DIR = _REPO_ROOT / "artifacts" / "exp11_dyck_ood"
DIAG_FILENAME = "r2w5a_pilot_diagnostics.json"

WORLD_SEED = 42
KNN_K = 10
METRIC = "cosine"
MIN_AGREEMENT = 0.66

TRUNK_CFG = CanonicalTrunkConfig(
    trunk_in_dim=128,
    hidden_dims=(64, 64),
    latent_dim=32,
    activation="gelu",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _reconstruct_frozen_4w_detector(n_null_rewires: int) -> tuple[TwoAxisOODDetector, dict[str, Any]]:
    """Zero-retrain reconstruction of frozen 4W Atlas (cluster_independent 0.15 / 0.05)."""
    with EXP10_OOD_4W_PATH.open("r", encoding="utf-8") as f:
        raw_4w = json.load(f)
    with U25_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        u25_summary = json.load(f)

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
            f"Reconstructed 4W Atlas thresholds drifted from phase_u25_ood_audit (max_abs_diff={max_diff:.3e} > 1e-10)."
        )

    audit = {
        "source_detector_json": str(EXP10_OOD_4W_PATH.relative_to(_REPO_ROOT)),
        "reference_u25_summary": str(U25_SUMMARY_PATH.relative_to(_REPO_ROOT)),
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


def _score_graph_two_axis(
    detector: TwoAxisOODDetector,
    graph: GhostGraph,
    *,
    seed: int,
) -> dict[str, Any]:
    a1 = detector.score_axis1(graph)
    a2 = detector.score_axis2(graph, seed=seed)
    full = detector.score(graph, seed=seed)
    speedup = float(full.total_latency_ms / max(a1.axis1_latency_ms, 1e-9))
    return {
        "atlas_ood_ratio": float(a1.atlas_ood_ratio),
        "local_block_ood_ratio": float(a1.local_block_ood_ratio)
        if a1.local_block_ood_ratio is not None
        else None,
        "geodesic_block_ood_ratio": float(a1.geodesic_block_ood_ratio)
        if a1.geodesic_block_ood_ratio is not None
        else None,
        "dominant_atlas_block": str(a1.dominant_atlas_block),
        "closest_cluster": a1.closest_cluster,
        "per_cluster_ood_ratio": {
            k: float(v) for k, v in a1.per_cluster_ood_ratio.items()
        },
        "is_ood_atlas": bool(full.is_ood_atlas),
        "struct_z_score": float(a2.struct_z_score),
        "struct_empirical_p": float(a2.struct_empirical_p),
        "is_structured": bool(full.is_structured),
        "quadrant": str(full.quadrant),
        "top_atlas_drivers": [[str(k), float(v)] for k, v in a1.top_atlas_drivers],
        "axis1_latency_ms": float(a1.axis1_latency_ms),
        "axis2_latency_ms": float(a2.axis2_latency_ms),
        "total_latency_ms": float(full.total_latency_ms),
        "speedup_ratio": speedup,
    }


def _build_row_orthonormal_adapter(
    input_dim: int,
    trunk_in_dim: int,
    *,
    seed: int,
) -> tuple[InputAdapter, float]:
    """Build a frozen row-orthonormal projection adapter (``W W^T = I``) when ``in_dim > trunk_in_dim``."""
    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((input_dim, trunk_in_dim)).astype(np.float64)
    q_mat, r_mat = np.linalg.qr(gauss, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    w_f64 = (q_mat * signs[None, :]).T  # (trunk_in_dim, input_dim)
    w_f32 = np.array(w_f64, dtype=np.float32, copy=True, order="C")
    gram_err = float(np.max(np.abs((w_f32 @ w_f32.T) - np.eye(trunk_in_dim, dtype=np.float32))))
    adapter = InputAdapter(
        input_dim=input_dim,
        trunk_in_dim=trunk_in_dim,
        use_input_norm=False,
        activation=None,
    )
    with torch.no_grad():
        adapter.proj.weight.copy_(torch.from_numpy(w_f32))
        if adapter.proj.bias is not None:
            adapter.proj.bias.zero_()
    adapter.proj.weight.requires_grad_(False)
    if adapter.proj.bias is not None:
        adapter.proj.bias.requires_grad_(False)
    adapter.eval()
    return adapter, gram_err


class _CanonicalSlotNet(nn.Module):
    def __init__(
        self,
        adapter: InputAdapter,
        trunk: CanonicalMLPTrunk,
        head: OutputHead,
        *,
        max_depth_slots: int = 8,
        num_slot_classes: int = 5,
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.trunk = trunk
        self.head = head
        self.max_depth_slots = max_depth_slots
        self.num_slot_classes = num_slot_classes

    def forward_with_latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h = self.adapter(x)
        z = self.trunk(h)
        logits = self.head(z).reshape(x.shape[0], self.max_depth_slots, self.num_slot_classes)
        return logits, z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_latent(x)
        return logits


def _run_u3_canonical_probe(
    world: DyckWorld,
    splits: Mapping[str, AnchorSet],
    *,
    input_mode: str,
    adapter_seed: int,
    train_seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    runtime_cfg: RuntimePrecisionConfig,
    ref_4w_l2_means: Mapping[str, float],
    ref_4w_overall_l2: float,
) -> dict[str, Any]:
    """Train CanonicalMLPTrunk + frozen adapter + OutputHead(32, 40) on Dyck flat one-hot."""
    if input_mode == "unified_180":
        x_train = world.render_flat_onehot_view(splits["train"]).data
        x_probe = world.render_flat_onehot_view(splits["probe_train"]).data
        x_eval = world.render_flat_onehot_view(splits["eval"]).data
        input_dim = int(x_train.shape[1])
        adapter, gram_err = _build_row_orthonormal_adapter(input_dim, TRUNK_CFG.trunk_in_dim, seed=adapter_seed)
        adapter_kind = "frozen_row_orthonormal_projection_WWT_eq_I"
        adapter_note = (
            "build_frozen_orthogonal_input_adapter strictly requires input_dim <= trunk_in_dim; "
            "used frozen reduced-QR row-orthonormal projection (180 -> 128, W W^T = I_128)."
        )
    elif input_mode == "compact_active_vocab":
        tok_train = world.get_tokens(splits["train"])
        tok_probe = world.get_tokens(splits["probe_train"])
        tok_eval = world.get_tokens(splits["eval"])
        v_active = 2 * world.params.n_types + 1
        seq_len = world.params.seq_len

        def _flat_active(toks: np.ndarray) -> np.ndarray:
            out = np.zeros((toks.shape[0], seq_len, v_active), dtype=np.float32)
            out[np.arange(toks.shape[0])[:, None], np.arange(seq_len)[None, :], toks] = 1.0
            return np.ascontiguousarray(out.reshape(toks.shape[0], -1), dtype=np.float32)

        x_train = _flat_active(tok_train)
        x_probe = _flat_active(tok_probe)
        x_eval = _flat_active(tok_eval)
        input_dim = int(x_train.shape[1])
        adapter = build_frozen_orthogonal_input_adapter(
            input_dim, TRUNK_CFG.trunk_in_dim, seed=adapter_seed, use_input_norm=False
        )
        w = adapter.proj.weight.detach().cpu().numpy().astype(np.float32)
        gram_err = float(np.max(np.abs((w.T @ w) - np.eye(input_dim, dtype=np.float32))))
        adapter_kind = "build_frozen_orthogonal_input_adapter_WTW_eq_I"
        adapter_note = f"Exact build_frozen_orthogonal_input_adapter({input_dim}, 128, seed={adapter_seed})."
    else:
        raise ValueError(f"Unknown input_mode: {input_mode!r}")

    y_train = world.render_targets(splits["train"])["stack_slots"]
    y_probe = world.render_targets(splits["probe_train"])["stack_slots"]
    y_eval = world.render_targets(splits["eval"])["stack_slots"]

    runtime = resolve_runtime(runtime_cfg)
    _, np_rng = seed_runtime(train_seed, deterministic=runtime_cfg.deterministic)

    trunk = CanonicalMLPTrunk(TRUNK_CFG)
    head = OutputHead(32, 40, task_type="classification", use_target_norm=False)
    net = _CanonicalSlotNet(adapter, trunk, head).to(device=runtime.device)

    init_trunk_l2 = compute_weight_l2_norm(trunk)
    adapter_before = {k: v.detach().clone() for k, v in adapter.state_dict().items()}

    xt = torch.from_numpy(np.array(x_train, dtype=np.float32, copy=True))
    xp = torch.from_numpy(np.array(x_probe, dtype=np.float32, copy=True))
    xe = torch.from_numpy(np.array(x_eval, dtype=np.float32, copy=True))
    yt = torch.from_numpy(np.array(y_train, dtype=np.int64, copy=True))
    ye = torch.from_numpy(np.array(y_eval, dtype=np.int64, copy=True))

    trainable_params = list(trunk.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05
    )

    n_samples = int(xt.shape[0])
    eff_bs = min(batch_size, n_samples)
    t0 = time.perf_counter()
    net.train()
    for _ in range(epochs):
        perm = np_rng.permutation(n_samples)
        for start in range(0, n_samples, eff_bs):
            idx = torch.from_numpy(perm[start : start + eff_bs].astype(np.int64))
            xb = xt[idx].to(device=runtime.device)
            yb = yt[idx].to(device=runtime.device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(runtime, phase="train"):
                logits = net(xb)
            with autocast_context(runtime, phase="loss"):
                loss = compute_multi_slot_loss(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()
        scheduler.step()
    elapsed = float(time.perf_counter() - t0)

    adapter_unchanged = all(
        torch.equal(adapter_before[k], v) for k, v in adapter.state_dict().items()
    )
    net.eval()
    eval_metrics = evaluate_multi_slot_model(net, xe, ye, runtime)
    final_trunk_l2 = compute_weight_l2_norm(trunk)

    with torch.no_grad():
        _, z_probe_t = net.forward_with_latent(xp.to(device=runtime.device))
        _, z_eval_t = net.forward_with_latent(xe.to(device=runtime.device))
    z_probe = to_fp32_cpu_numpy(z_probe_t, name="u3_z_probe")
    z_eval = to_fp32_cpu_numpy(z_eval_t, name="u3_z_eval")
    probe_metrics = _fit_frozen_linear_slot_probe(
        z_probe, y_probe, z_eval, y_eval, seed=train_seed + 50
    )

    l2_ratios = {
        dom: float(final_trunk_l2 / max(val, 1e-12)) for dom, val in ref_4w_l2_means.items()
    }
    l2_ratios["overall_4w_mean"] = float(final_trunk_l2 / max(ref_4w_overall_l2, 1e-12))

    return {
        "world_id": world.world_id,
        "input_mode": input_mode,
        "input_dim": input_dim,
        "adapter_kind": adapter_kind,
        "adapter_note": adapter_note,
        "adapter_gram_err": gram_err,
        "adapter_frozen_unchanged": bool(adapter_unchanged),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "elapsed_sec": elapsed,
        "init_trunk_l2_norm": init_trunk_l2,
        "trunk_l2_norm": final_trunk_l2,
        "l2_ratios_vs_4w": l2_ratios,
        "eval_metrics": eval_metrics,
        "frozen_linear_probe_metrics": probe_metrics,
    }


def _load_4w_trunk_l2_reference() -> tuple[dict[str, float], float]:
    with EXP10_CORPUS_MANIFEST_PATH.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    by_dom: dict[str, list[float]] = {}
    all_vals: list[float] = []
    for entry in manifest["entries"]:
        val = float(entry["aligned_trunk_l2"])
        by_dom.setdefault(str(entry["domain"]), []).append(val)
        all_vals.append(val)
    dom_means = {dom: float(statistics.mean(vals)) for dom, vals in sorted(by_dom.items())}
    overall = float(statistics.mean(all_vals))
    return dom_means, overall


def _build_world_specs() -> list[tuple[str, DyckParams, bool]]:
    """Return ``(label, params, is_primary_dyck)`` for the 5 benchmark worlds."""
    return [
        (
            "dyck_k2_d7",
            DyckParams(mode="dyck_stack", n_types=2, max_depth=7, seq_len=20, world_seed=WORLD_SEED),
            True,
        ),
        (
            "dyck_k3_d5",
            DyckParams(mode="dyck_stack", n_types=3, max_depth=5, seq_len=20, world_seed=WORLD_SEED),
            True,
        ),
        (
            "dyck_k4_d4",
            DyckParams(mode="dyck_stack", n_types=4, max_depth=4, seq_len=20, world_seed=WORLD_SEED),
            True,
        ),
        (
            "dfa_ring_counter",
            DyckParams(
                mode="dfa_ring_counter",
                n_types=4,
                max_depth=4,
                counter_mod=4,
                seq_len=20,
                world_seed=WORLD_SEED,
            ),
            False,
        ),
        (
            "dfa_stack_parity",
            DyckParams(
                mode="dfa_stack_parity",
                n_types=2,
                max_depth=6,
                parity_mod=2,
                seq_len=20,
                world_seed=WORLD_SEED,
            ),
            False,
        ),
    ]


def _run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    quick = bool(args.quick)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime_cfg = RuntimePrecisionConfig(
        device=args.device,
        use_bf16=bool(args.bf16),
        deterministic=False,
        seed=WORLD_SEED,
    )
    resolved_rt = resolve_runtime(runtime_cfg)

    if quick:
        split_sizes = {"train": 600, "probe_train": 160, "eval": 160, "ghost": 160}
        body_epochs = 4
        u3_epochs = 5
        n_perm_cal = 30
        n_null_rewires = 10
        train_dfa_bodies = False
    else:
        split_sizes = {"train": 2400, "probe_train": 320, "eval": 400, "ghost": 160}
        body_epochs = 40
        u3_epochs = 45
        n_perm_cal = 100
        n_null_rewires = 25
        train_dfa_bodies = True

    print(
        f"[R2W5-A] quick={quick} device={resolved_rt.device} amp={resolved_rt.amp_enabled} "
        f"body_epochs={body_epochs} n_null_rewires={n_null_rewires}",
        flush=True,
    )

    detector, atlas_audit = _reconstruct_frozen_4w_detector(n_null_rewires=n_null_rewires)
    print(
        f"[R2W5-A] Frozen 4W Atlas verified (max_abs_diff={atlas_audit['max_abs_diff']:.3e})",
        flush=True,
    )
    ref_4w_l2_means, ref_4w_overall_l2 = _load_4w_trunk_l2_reference()

    specs = _build_world_specs()
    section1_worlds: dict[str, Any] = {}
    section2_bodies: dict[str, Any] = {}
    section3_ood: dict[str, Any] = {
        "atlas_reconstruction_audit": atlas_audit,
        "gt_graphs": {},
        "consensus_ghosts": {},
        "rewired_nulls": {},
        "broken_noise_rejection": {},
    }
    section4_u3: dict[str, Any] = {
        "reference_4w_trunk_l2": {
            "per_domain_mean": ref_4w_l2_means,
            "overall_mean": ref_4w_overall_l2,
        },
        "probes": {},
    }

    total_null_tested = 0
    total_null_rejected = 0

    for w_idx, (w_label, w_params, is_primary) in enumerate(specs):
        print(f"[R2W5-A] Building world {w_label} ({w_params.mode})...", flush=True)
        world = DyckWorld(w_params)
        splits = world.sample_disjoint_splits(split_sizes, seed=WORLD_SEED + 100 * w_idx)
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

        section1_worlds[w_label] = {
            "world_id": world.world_id,
            "params": w_params.to_dict(),
            "is_primary_dyck": bool(is_primary),
            "string_overlap_rate": float(overlap_rate),
            "gt_graph_stats": gt_stats,
            "surface_hamming_vs_gt": {
                "calibrated_alignment": float(ham_cal.calibrated_score),
                "raw_score": float(ham_cal.raw_score),
                "f1": float(ham_prf["f1"]),
            },
        }

        # Axis 1/2 scoring for GT graph
        gt_ood = _score_graph_two_axis(detector, gt_ghost, seed=7000 + w_idx * 100)
        section3_ood["gt_graphs"][w_label] = gt_ood

        # Section 2: 3-body training & Consensus Ghost
        should_train_bodies = is_primary or train_dfa_bodies
        if should_train_bodies:
            train_views = world.render_views(splits["train"])
            probe_views = world.render_views(splits["probe_train"])
            eval_views = world.render_views(splits["eval"])
            ghost_views = world.render_views(ghost_anchors)

            train_y = world.render_targets(splits["train"])["stack_slots"]
            probe_y = world.render_targets(splits["probe_train"])["stack_slots"]
            eval_y = world.render_targets(splits["eval"])["stack_slots"]

            # Raw 3 views baseline charts
            raw_view_scores: dict[str, Any] = {
                "tokens_hamming": {
                    "calibrated_alignment": float(ham_cal.calibrated_score),
                    "f1": float(ham_prf["f1"]),
                }
            }
            for rv_name, rv_data in [
                ("onehot_seq", ghost_views["onehot_seq"].data.reshape(ghost_anchors.n_anchors, -1)),
                ("pair_grid", ghost_views["pair_grid"].data.reshape(ghost_anchors.n_anchors, -1)),
            ]:
                rv_bundle = EmbeddingBundle(
                    body_id=f"raw_{rv_name}",
                    layer_name="raw",
                    anchor_ids=ghost_anchors.anchor_ids,
                    embeddings=np.asarray(rv_data, dtype=np.float32),
                )
                rv_chart = build_local_chart(rv_bundle, k=KNN_K, metric=METRIC)
                rv_cal = calibrate_pair(rv_chart, gt_chart, n_permutations=n_perm_cal, seed=600 + w_idx)
                rv_prf = evaluate_chart_against_ground_truth(rv_chart, gt_chart)
                raw_view_scores[rv_name] = {
                    "calibrated_alignment": float(rv_cal.calibrated_score),
                    "f1": float(rv_prf["f1"]),
                }
            max_raw_cal = max(v["calibrated_alignment"] for v in raw_view_scores.values())
            max_raw_f1 = max(v["f1"] for v in raw_view_scores.values())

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
                    3e-3,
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
                    4e-3,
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
                    3e-3,
                ),
            ]

            body_reports: dict[str, Any] = {}
            body_layer_charts: dict[str, dict[str, LocalChart]] = {}
            layer_gt_scans: dict[str, dict[str, Any]] = {}

            for b_idx, (b_name, v_name, body, rand_body, lr_val) in enumerate(body_defs):
                t0_b = time.perf_counter()
                train_rep = body.fit(
                    train_views[v_name],
                    train_y,
                    seed=1100 + w_idx * 10 + b_idx,
                    epochs=body_epochs,
                    batch_size=64,
                    lr=lr_val,
                    betas=(0.9, 0.999),
                    eps=1e-8,
                    weight_decay=1e-4,
                    grad_clip=5.0,
                    runtime_config=runtime_cfg,
                )
                elapsed_b = float(time.perf_counter() - t0_b)

                eval_preds = body.predict(eval_views[v_name], runtime_config=runtime_cfg)
                eval_metrics = compute_multi_slot_metrics(eval_y, eval_preds)

                # Oracle vs Random frozen linear probe on latent embeddings
                z_probe_tr = body.extract_embeddings(
                    probe_views[v_name], ["latent"], runtime_config=runtime_cfg
                )["latent"].embeddings
                z_eval_tr = body.extract_embeddings(
                    eval_views[v_name], ["latent"], runtime_config=runtime_cfg
                )["latent"].embeddings
                probe_trained = _fit_frozen_linear_slot_probe(
                    z_probe_tr, probe_y, z_eval_tr, eval_y, seed=4000 + w_idx * 10 + b_idx
                )

                z_probe_rd = rand_body.extract_embeddings(
                    probe_views[v_name], ["latent"], runtime_config=runtime_cfg
                )["latent"].embeddings
                z_eval_rd = rand_body.extract_embeddings(
                    eval_views[v_name], ["latent"], runtime_config=runtime_cfg
                )["latent"].embeddings
                probe_rand = _fit_frozen_linear_slot_probe(
                    z_probe_rd, probe_y, z_eval_rd, eval_y, seed=4000 + w_idx * 10 + b_idx
                )

                ghost_bundles = body.extract_embeddings(
                    ghost_views[v_name], body.available_layers, runtime_config=runtime_cfg
                )
                health = check_representation_health(ghost_bundles["latent"])
                l_charts: dict[str, LocalChart] = {}
                l_scan: dict[str, Any] = {}
                for lname in body.available_layers:
                    ch = build_local_chart(ghost_bundles[lname], k=KNN_K, metric=METRIC)
                    l_charts[lname] = ch
                    cal_l = calibrate_pair(
                        ch, gt_chart, n_permutations=n_perm_cal, seed=800 + w_idx * 10 + b_idx
                    )
                    prf_l = evaluate_chart_against_ground_truth(ch, gt_chart)
                    l_scan[lname] = {
                        "calibrated_alignment": float(cal_l.calibrated_score),
                        "f1": float(prf_l["f1"]),
                    }
                body_layer_charts[body.body_id] = l_charts
                layer_gt_scans[b_name] = l_scan

                body_reports[b_name] = {
                    "body_id": body.body_id,
                    "view_name": v_name,
                    "parameter_count": int(body.spec().hyperparams["parameter_count"]),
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
                    f"slot={eval_metrics['slot_acc']:.3f} top={eval_metrics['top_of_stack_acc']:.3f} "
                    f"({elapsed_b:.1f}s)",
                    flush=True,
                )

            # Unsupervised layer selection + 3-body consensus ghost
            selection = select_best_ghost_layers(
                body_layer_charts, n_permutations=n_perm_cal, seed=900 + w_idx
            )
            selected_charts_list = [
                body_layer_charts[bid][lname]
                for bid, lname in selection.selected_layers.items()
            ]
            consensus_res = extract_consensus_ghost(
                world_id=world.world_id,
                charts=selected_charts_list,
                min_agreement=MIN_AGREEMENT,
                mutual=True,
                n_permutations=n_perm_cal,
                seed=920 + w_idx,
                body_reliability_weights=selection.body_reliability_weights,
            )
            consensus_ghost = consensus_res.ghost
            if consensus_ghost is None:
                raise RuntimeError(
                    f"Consensus ghost extraction returned None for {w_label} (min_agreement={MIN_AGREEMENT})."
                )
            cg_stats = _compute_undirected_graph_stats(consensus_ghost, state_dist)
            cg_gt_eval = evaluate_ghost_against_ground_truth(consensus_ghost, gt_chart)
            cg_chart = _ghost_to_local_chart(consensus_ghost, f"{w_label}_consensus")
            cg_gt_cal = calibrate_pair(cg_chart, gt_chart, n_permutations=n_perm_cal, seed=950 + w_idx)

            # Rewired Null controls (Degree-preserving & ER)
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
            null_dp_f1 = evaluate_ghost_against_ground_truth(null_dp, gt_chart)["f1"]
            null_er_f1 = evaluate_ghost_against_ground_truth(null_er, gt_chart)["f1"]
            max_null_cal = max(float(null_dp_cal.calibrated_score), float(null_er_cal.calibrated_score))
            max_null_f1 = max(float(null_dp_f1), float(null_er_f1))

            section2_bodies[w_label] = {
                "world_id": world.world_id,
                "is_primary_dyck": bool(is_primary),
                "bodies": body_reports,
                "selected_layers": dict(selection.selected_layers),
                "selection_mean_pairwise_alignment": float(selection.mean_calibrated_alignment),
                "reliability_weights": dict(selection.body_reliability_weights),
                "consensus_ghost": {
                    "min_agreement": MIN_AGREEMENT,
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
                        "f1": float(null_dp_f1),
                    },
                    "erdos_renyi": {
                        "calibrated_alignment": float(null_er_cal.calibrated_score),
                        "f1": float(null_er_f1),
                    },
                    "max_null_calibrated_alignment": float(max_null_cal),
                    "max_null_f1": float(max_null_f1),
                },
                "beats_max_rewired_null_cal": bool(float(cg_gt_cal.calibrated_score) > max_null_cal),
                "beats_max_raw_views_cal": bool(float(cg_gt_cal.calibrated_score) > max_raw_cal),
                "beats_max_rewired_null_f1": bool(float(cg_gt_eval["f1"]) > max_null_f1),
                "beats_max_raw_views_f1": bool(float(cg_gt_eval["f1"]) > max_raw_f1),
            }

            # Section 3: 2-Axis OOD on Consensus Ghost & Rewired Nulls
            cg_ood = _score_graph_two_axis(detector, consensus_ghost, seed=8000 + w_idx * 100)
            ndp_ood = _score_graph_two_axis(detector, null_dp, seed=8500 + w_idx * 100)
            ner_ood = _score_graph_two_axis(detector, null_er, seed=8700 + w_idx * 100)
            section3_ood["consensus_ghosts"][w_label] = cg_ood
            section3_ood["rewired_nulls"][w_label] = {
                "degree_preserving": ndp_ood,
                "erdos_renyi": ner_ood,
            }
            for item in (ndp_ood, ner_ood):
                total_null_tested += 1
                if not item["is_structured"]:
                    total_null_rejected += 1

        # Section 4: Phase U-3 CanonicalMLPTrunk probe on dyck_k2_d7 & dyck_k3_d5
        if w_label in ("dyck_k2_d7", "dyck_k3_d5"):
            print(f"[R2W5-A] Running U-3 CanonicalMLPTrunk probe on {w_label}...", flush=True)
            section4_u3["probes"][f"{w_label}_unified_180"] = _run_u3_canonical_probe(
                world,
                splits,
                input_mode="unified_180",
                adapter_seed=1004,
                train_seed=6000 + w_idx,
                epochs=u3_epochs,
                batch_size=64,
                lr=3e-3,
                weight_decay=1e-4,
                runtime_cfg=runtime_cfg,
                ref_4w_l2_means=ref_4w_l2_means,
                ref_4w_overall_l2=ref_4w_overall_l2,
            )
            if w_label == "dyck_k2_d7":
                section4_u3["probes"][f"{w_label}_compact_100"] = _run_u3_canonical_probe(
                    world,
                    splits,
                    input_mode="compact_active_vocab",
                    adapter_seed=1004,
                    train_seed=6100 + w_idx,
                    epochs=u3_epochs,
                    batch_size=64,
                    lr=3e-3,
                    weight_decay=1e-4,
                    runtime_cfg=runtime_cfg,
                    ref_4w_l2_means=ref_4w_l2_means,
                    ref_4w_overall_l2=ref_4w_overall_l2,
                )

    section3_ood["broken_noise_rejection"] = {
        "n_tested": int(total_null_tested),
        "n_rejected": int(total_null_rejected),
        "rejection_rate": float(total_null_rejected / total_null_tested) if total_null_tested > 0 else None,
    }

    # Evaluate pre-registered gates (honest reporting, zero threshold relaxation)
    g1_overlap_ok = all(w["string_overlap_rate"] == 0.0 for w in section1_worlds.values())
    g1_conn_ok = all(
        w["gt_graph_stats"]["lcc_ratio"] == 1.0
        and w["gt_graph_stats"]["isolated_ratio"] == 0.0
        and w["gt_graph_stats"]["d0_share"] == 0.0
        for w in section1_worlds.values()
    )
    g1_div_ok = all(
        w["surface_hamming_vs_gt"]["calibrated_alignment"] < 0.99
        for w in section1_worlds.values()
    )
    g1_atlas_ok = bool(atlas_audit["verified_within_1e10"])

    primary_keys = [lbl for lbl, _, isp in specs if isp]
    g2_body_acc_ok = all(
        section2_bodies[wk]["bodies"][bn]["eval_metrics"]["exact_match_acc"] >= 0.85
        and section2_bodies[wk]["bodies"][bn]["eval_metrics"]["slot_acc"] >= 0.95
        for wk in primary_keys
        for bn in ("transformer", "gru", "pair_cnn")
    )
    g2_oracle_ok = all(
        section2_bodies[wk]["bodies"][bn]["oracle_vs_random_probe"]["oracle_gt_random_exact"]
        and section2_bodies[wk]["bodies"][bn]["oracle_vs_random_probe"]["oracle_gt_random_slot"]
        for wk in primary_keys
        for bn in ("transformer", "gru", "pair_cnn")
    )
    n_beat_null = sum(1 for wk in primary_keys if section2_bodies[wk]["beats_max_rewired_null_cal"])
    n_beat_raw = sum(1 for wk in primary_keys if section2_bodies[wk]["beats_max_raw_views_cal"])

    gt_dyck_q2 = sum(
        1 for wk in primary_keys if section3_ood["gt_graphs"][wk]["quadrant"] == "unknown_frontier"
    )
    cg_dyck_q2 = sum(
        1
        for wk in primary_keys
        if section3_ood["consensus_ghosts"].get(wk, {}).get("quadrant") == "unknown_frontier"
    )
    all_speedups = [
        section3_ood["gt_graphs"][wk]["speedup_ratio"] for wk in section3_ood["gt_graphs"]
    ] + [
        section3_ood["consensus_ghosts"][wk]["speedup_ratio"]
        for wk in section3_ood["consensus_ghosts"]
    ]
    min_speedup = float(min(all_speedups)) if all_speedups else 0.0
    mean_speedup = float(statistics.mean(all_speedups)) if all_speedups else 0.0

    gates = {
        "R2W5A-G1": {
            "status": "PASS" if (g1_overlap_ok and g1_conn_ok and g1_div_ok and g1_atlas_ok) else "FAIL",
            "string_overlap_all_zero": g1_overlap_ok,
            "connectivity_and_d0_zero": g1_conn_ok,
            "surface_hamming_diverges": g1_div_ok,
            "atlas_4w_threshold_match_1e10": g1_atlas_ok,
        },
        "R2W5A-G2": {
            "status": "PASS"
            if (g2_body_acc_ok and g2_oracle_ok and n_beat_null == 3 and n_beat_raw >= 2)
            else "FAIL",
            "all_9_bodies_acc_gate": g2_body_acc_ok,
            "oracle_gt_random_all_9": g2_oracle_ok,
            "n_dyck_beat_max_rewired_null": n_beat_null,
            "n_dyck_beat_max_raw_views": n_beat_raw,
        },
        "R2W5A-G3": {
            "status": "PASS"
            if (
                gt_dyck_q2 == 3
                and cg_dyck_q2 >= 2
                and (section3_ood["broken_noise_rejection"]["rejection_rate"] or 0.0) == 1.0
                and mean_speedup >= 10.0
            )
            else "PARTIAL",
            "gt_dyck_quadrant_ii_count": gt_dyck_q2,
            "consensus_dyck_quadrant_ii_count": cg_dyck_q2,
            "broken_noise_rejection_rate": section3_ood["broken_noise_rejection"]["rejection_rate"],
            "min_axis1_speedup_ratio": min_speedup,
            "mean_axis1_speedup_ratio": mean_speedup,
        },
        "R2W5A-G4": {
            "status": "DIAGNOSTIC",
            "probe_keys": sorted(section4_u3["probes"].keys()),
        },
    }

    total_elapsed = float(time.perf_counter() - t_start)
    payload = {
        "schema_version": "r2w5a_pilot_v1",
        "created_at": _utc_now_iso(),
        "quick_mode": quick,
        "runtime": resolved_rt.to_dict(),
        "split_sizes": split_sizes,
        "body_epochs": body_epochs,
        "u3_epochs": u3_epochs,
        "n_perm_cal": n_perm_cal,
        "n_null_rewires": n_null_rewires,
        "total_elapsed_sec": total_elapsed,
        "gates": gates,
        "section1_graph_health": section1_worlds,
        "section2_bodies_and_consensus": section2_bodies,
        "section3_two_axis_ood": section3_ood,
        "section4_u3_canonical_probe": section4_u3,
    }

    out_path = out_dir / DIAG_FILENAME
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
    print(f"[R2W5-A] Done in {total_elapsed:.1f}s -> {out_path}", flush=True)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R2W5-A Dyck-k / DFA Pilot & Diagnostics")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    _run_pilot(_parse_args())


if __name__ == "__main__":
    main()

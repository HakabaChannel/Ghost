"""Pure-PyTorch contrastive local-manifold losses for labelless Ghost sculpting (M7A, R7A-1).

This module MUST remain strictly domain-agnostic and labelless:
no imports from ``ghost.worlds``, ``ghost.bodies``, ``ghost.eval``, or ``ghost.viz``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ghost.core.types import GhostGraph


def ghost_graph_to_tensors(
    ghost_graph: GhostGraph,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and convert a ``GhostGraph`` into PyTorch edge-index and weight tensors."""
    if not isinstance(ghost_graph, GhostGraph):
        raise ValueError("ghost_graph must be a GhostGraph instance.")

    adj_np = np.array(ghost_graph.adjacency_indices, dtype=np.int64, copy=True)
    weights_np = np.array(ghost_graph.edge_weights, dtype=np.float32, copy=True)

    if adj_np.ndim != 2 or adj_np.shape[1] != 2 or adj_np.shape[0] < 1:
        raise ValueError(
            f"ghost_graph.adjacency_indices must have shape (E>=1, 2), got {adj_np.shape}."
        )
    if not bool(np.all(np.isfinite(weights_np))) or bool(np.any(weights_np <= 0.0)):
        raise ValueError("ghost_graph.edge_weights must be strictly positive and finite.")

    adj_t = torch.from_numpy(adj_np)
    weights_t = torch.from_numpy(weights_np)
    if device is not None:
        adj_t = adj_t.to(device=device)
        weights_t = weights_t.to(device=device)
    return adj_t, weights_t


def _validate_positive_float(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0.0 (got {fval}).")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    return fval


def ghost_contrastive_loss(
    embeddings: torch.Tensor,
    adjacency_indices: torch.Tensor,
    edge_weights: torch.Tensor,
    *,
    temperature: float = 0.15,
    var_weight: float = 1.0,
    var_target: float = 0.5,
    cov_weight: float = 0.04,
    soft_norm_c: float = 0.0,
    eps: float = 1e-8,
    return_components: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute anti-collapse Ghost Contrastive Loss over a local-neighborhood graph.

    Combines three strictly labelless terms on ``Z in R^{N x D}``:
    1. **Weighted Cosine InfoNCE (Graph Contrastive)**: pulls Ghost-edge neighbors
       ``(u, v)`` together on the unit hypersphere proportionally to ``edge_weights``
       while pushing all non-self anchors ``k != u`` apart via temperature-scaled
       softmax logits. When ``soft_norm_c > 0.0``, uses soft-normalized cosine
       embeddings ``z / sqrt(||z||_2^2 + c^2)`` so zero-norm collapse incurs a
       strict cosine-similarity penalty even without explicit variance regularization.
    2. **VICReg Variance Hinge**: penalizes per-dimension standard deviations below
       ``var_target`` to prevent constant/point collapse.
    3. **VICReg Covariance Decorrelation**: lightly penalizes off-diagonal feature
       covariances to prevent dimensional collapse and maintain high effective rank.
    """
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2D torch.Tensor of shape (N, D).")
    n_nodes, feat_dim = int(embeddings.shape[0]), int(embeddings.shape[1])
    if n_nodes < 2 or feat_dim < 1:
        raise ValueError(
            f"embeddings must have shape (N >= 2, D >= 1), got {tuple(embeddings.shape)}."
        )
    if not bool(torch.isfinite(embeddings).all().item()):
        raise ValueError("embeddings must contain only finite values (no NaN/Inf).")

    if (
        not isinstance(adjacency_indices, torch.Tensor)
        or adjacency_indices.ndim != 2
        or int(adjacency_indices.shape[1]) != 2
        or int(adjacency_indices.shape[0]) < 1
    ):
        raise ValueError("adjacency_indices must be a 2D tensor of shape (E >= 1, 2).")
    if (
        not isinstance(edge_weights, torch.Tensor)
        or edge_weights.ndim != 1
        or int(edge_weights.shape[0]) != int(adjacency_indices.shape[0])
    ):
        raise ValueError("edge_weights must be a 1D tensor matching adjacency_indices.")

    src_idx = adjacency_indices[:, 0].to(dtype=torch.long)
    dst_idx = adjacency_indices[:, 1].to(dtype=torch.long)
    if (
        bool((src_idx < 0).any().item())
        or bool((src_idx >= n_nodes).any().item())
        or bool((dst_idx < 0).any().item())
        or bool((dst_idx >= n_nodes).any().item())
    ):
        raise ValueError(f"adjacency_indices must be within [0, {n_nodes}).")
    if bool((src_idx == dst_idx).any().item()):
        raise ValueError("adjacency_indices must not contain self-loops.")

    weights = edge_weights.to(dtype=embeddings.dtype, device=embeddings.device)
    if not bool(torch.isfinite(weights).all().item()) or bool((weights <= 0.0).any().item()):
        raise ValueError("edge_weights must be finite and strictly positive.")

    tau = _validate_positive_float(temperature, "temperature")
    w_var = _validate_positive_float(var_weight, "var_weight", allow_zero=True)
    target_std = _validate_positive_float(var_target, "var_target")
    w_cov = _validate_positive_float(cov_weight, "cov_weight", allow_zero=True)
    soft_c = _validate_positive_float(soft_norm_c, "soft_norm_c", allow_zero=True)
    eps_val = _validate_positive_float(eps, "eps")
    tiny = float(torch.finfo(embeddings.dtype).tiny)
    eps_safe = max(eps_val, tiny)

    # 1. Weighted Cosine InfoNCE over GhostGraph edges (scale-invariant, overflow/underflow-safe).
    # Detach row_max so scaling leaves both forward values and exact gradients unchanged, and
    # replace exact-zero rows with 1.0 before vector_norm so backward never hits 0/0.
    row_max = embeddings.detach().abs().amax(dim=1, keepdim=True)
    has_signal = row_max > 0.0
    safe_row_max = torch.where(has_signal, row_max, torch.ones_like(row_max))
    z_for_norm = torch.where(has_signal, embeddings / safe_row_max, torch.ones_like(embeddings))
    unit_row_norm = torch.linalg.vector_norm(z_for_norm, ord=2, dim=1, keepdim=True)

    if soft_c > 0.0:
        c_tensor = embeddings.new_full((1, 1), soft_c)
        scale = torch.maximum(row_max, c_tensor).clamp(min=eps_safe)
        z_scaled = embeddings / scale
        norm_scaled = torch.where(
            has_signal,
            (row_max / scale) * unit_row_norm,
            torch.zeros_like(row_max),
        )
        c_scaled = c_tensor / scale
        denom_scaled = torch.clamp(torch.hypot(norm_scaled, c_scaled), min=eps_safe / scale)
        z_unit = z_scaled / denom_scaled
    else:
        scale = row_max.clamp(min=eps_safe)
        z_scaled = embeddings / scale
        norm_scaled = torch.where(
            has_signal,
            (row_max / scale) * unit_row_norm,
            torch.zeros_like(row_max),
        )
        denom_scaled = torch.clamp(norm_scaled, min=eps_safe / scale)
        z_unit = z_scaled / denom_scaled
    sim_matrix = (z_unit @ z_unit.T) / tau

    diag_mask = torch.eye(n_nodes, dtype=torch.bool, device=embeddings.device)
    logits = sim_matrix.masked_fill(diag_mask, float("-inf"))
    log_probs = F.log_softmax(logits, dim=1)

    pos_log_probs = log_probs[src_idx, dst_idx]
    contrastive_loss = -(weights * pos_log_probs).sum() / torch.clamp(weights.sum(), min=eps_safe)

    # 2. VICReg Variance Hinge (prevents constant/point collapse).
    # 3. VICReg Covariance Decorrelation (prevents dimensional collapse).
    total_loss = contrastive_loss
    need_active_vicreg = w_var > 0.0 or w_cov > 0.0
    need_diag_vicreg = return_components and (w_var == 0.0 or w_cov == 0.0)

    if need_active_vicreg:
        z_centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    else:
        z_centered = embeddings

    if need_diag_vicreg:
        # Compute detached zero-weight diagnostics in float64 so extreme float32 inputs
        # (e.g. ~1e20) yield exact, finite diagnostic components instead of Inf/NaN.
        with torch.no_grad():
            z_det64 = embeddings.detach().to(dtype=torch.float64)
            zc_det64 = z_det64 - z_det64.mean(dim=0, keepdim=True)
    else:
        zc_det64 = embeddings

    if w_var > 0.0:
        dim_std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
        variance_loss = F.relu(target_std - dim_std).mean()
        total_loss = total_loss + w_var * variance_loss
    elif return_components:
        with torch.no_grad():
            dim_std = torch.sqrt(zc_det64.var(dim=0, unbiased=False) + 1e-4)
            variance_loss = F.relu(target_std - dim_std).mean()
    else:
        variance_loss = embeddings.new_zeros(())

    if w_cov > 0.0:
        if feat_dim > 1:
            cov = (z_centered.T @ z_centered) / float(max(n_nodes - 1, 1))
            off_diag_mask = ~torch.eye(feat_dim, dtype=torch.bool, device=embeddings.device)
            off_diag = cov[off_diag_mask]
            covariance_loss = (off_diag * off_diag).sum() / float(feat_dim)
        else:
            covariance_loss = embeddings.new_zeros(())
        total_loss = total_loss + w_cov * covariance_loss
    elif return_components:
        with torch.no_grad():
            if feat_dim > 1:
                cov = (zc_det64.T @ zc_det64) / float(max(n_nodes - 1, 1))
                off_diag_mask = ~torch.eye(feat_dim, dtype=torch.bool, device=embeddings.device)
                off_diag = cov[off_diag_mask]
                covariance_loss = (off_diag * off_diag).sum() / float(feat_dim)
            else:
                covariance_loss = embeddings.new_zeros(())
    else:
        covariance_loss = embeddings.new_zeros(())

    if return_components:
        return total_loss, {
            "total_loss": float(total_loss.detach().cpu().item()),
            "contrastive_loss": float(contrastive_loss.detach().cpu().item()),
            "variance_loss": float(variance_loss.detach().cpu().item()),
            "covariance_loss": float(covariance_loss.detach().cpu().item()),
        }
    return total_loss

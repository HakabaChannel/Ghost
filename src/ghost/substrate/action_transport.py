"""Discrete algorithmic Action-Typed Sheaf Executor (Phase G-0).

Executes batched non-commutative Householder / orthogonal action transport
directly on an ``ActionTypedGhostSheaf`` (e.g., Modular Z_59, Dyck-2 stack
automaton), alongside an undirected ``scalar_diffusion`` falsification baseline.

Invariants
----------
- Zero bare ``assert`` statements (all contract checks raise ``ValueError``).
- Zero per-sample or per-edge Python loops inside ``rollout_sequence()``.
- ``fp32`` geometric transport preserved even under ``bf16`` autocast.
- Extreme-scale (``+-1e2 .. +-1e4``) numerical stability with zero NaN/Inf.
- Exact ``safetensors`` roundtrip serialization (``max_abs_diff == 0.0``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.core.sheaf import ActionTypedGhostSheaf, build_transition_state_basis
from ghost.runtime.device import fp32_guard_context

_ALLOWED_ACTION_TRANSPORT_MODES: frozenset[str] = frozenset(
    {"householder", "orthogonal", "scalar_diffusion"}
)
_ALLOWED_EXECUTION_BACKENDS: frozenset[str] = frozenset(
    {"auto", "sequential", "kgram", "batched_gemm"}
)
_EXECUTOR_SAFETENSORS_FORMAT: str = "ghost_action_typed_sheaf_executor_safetensors_v1"
_DENSE_DIFFUSION_MAX_NODES: int = 1024
_BATCHED_GEMM_MAX_ACTIONS: int = 16
_KGRAM_AUTO_MAX_STALK_DIM: int = 64
_EPS: float = 1e-6
_LOGIT_CLAMP: float = 50.0


def _validate_positive_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value} (got {value!r}).")
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {ival}).")
    return ival


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    return fval


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed.")


def _parse_json_object(raw_json: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw_json, str):
        raise ValueError(f"{label} must be a JSON string (got {type(raw_json).__name__}).")
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must decode to a JSON object.")
    return parsed


def _safe_l2_normalize(x: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    x_scaled = x / scale
    eps_scaled = eps / scale
    norm_scaled = torch.sqrt(torch.sum(x_scaled * x_scaled, dim=-1, keepdim=True) + eps_scaled * eps_scaled)
    return x_scaled / norm_scaled


def _factorize_orthogonal_to_householder(q_mats: np.ndarray) -> np.ndarray:
    """Factorize orthogonal matrices ``(A, d, d)`` into exact Householder vectors ``(A, d, d)``.

    Every orthogonal matrix ``Q in O(d)`` decomposes as a product of at most ``d``
    Householder reflectors ``H_0 H_1 ... H_{d-1}`` (applied from ``k = d-1`` down to ``0``
    or equivalently stored in application order ``k = 0..d-1`` such that applying
    ``x <- x - 2 (x . v_k) v_k`` for ``k = 0..K-1`` computes ``Q x``).
    """
    q = np.asarray(q_mats, dtype=np.float64)
    n_actions, d, _ = q.shape
    vectors = np.zeros((n_actions, d, d), dtype=np.float64)

    for a in range(n_actions):
        rem = q[a].copy()
        vecs_a: list[np.ndarray] = []
        for col in range(d):
            x = rem[col:, col].copy()
            norm_x = float(np.linalg.norm(x))
            if norm_x <= 1e-12:
                vecs_a.append(np.zeros(d, dtype=np.float64))
                continue
            target = np.zeros_like(x)
            target[0] = 1.0
            diff = x - target
            diff_norm = float(np.linalg.norm(diff))
            if diff_norm <= 1e-12:
                vecs_a.append(np.zeros(d, dtype=np.float64))
                continue
            v_sub = diff / diff_norm
            v_full = np.zeros(d, dtype=np.float64)
            v_full[col:] = v_sub
            # Left-multiply rem by H_v: rem <- rem - 2 v (v^T rem)
            rem[col:, col:] -= 2.0 * np.outer(v_sub, v_sub @ rem[col:, col:])
            vecs_a.append(v_full)
        # rem is now I (since H_{d-1} ... H_0 Q = I => Q = H_0 ... H_{d-1}).
        # Application order on vector x to compute Q x is k = d-1 down to 0, so reverse!
        for idx, vec in enumerate(reversed(vecs_a)):
            vectors[a, idx, :] = vec

    return np.ascontiguousarray(vectors, dtype=np.float32)


def _detect_householder_order(
    action_transforms: np.ndarray,
    householder_vectors: np.ndarray,
) -> bool:
    """Detect whether ``householder_vectors`` applies forward (``k=0..K-1``) or reverse (``k=K-1..0``).

    Returns ``True`` if reverse order (``k=K-1..0``) reconstructs ``action_transforms``
    more accurately than forward order (``k=0..K-1``).
    """
    q_ref = np.asarray(action_transforms, dtype=np.float64)
    v_all = np.asarray(householder_vectors, dtype=np.float64)
    n_actions, k_ref, d = v_all.shape
    eye = np.eye(d, dtype=np.float64)

    err_fwd = 0.0
    err_rev = 0.0
    for a in range(n_actions):
        mat_fwd = eye.copy()
        for k in range(k_ref):
            v = v_all[a, k]
            mat_fwd = mat_fwd - 2.0 * np.outer(v, v @ mat_fwd)
        err_fwd = max(err_fwd, float(np.max(np.abs(mat_fwd - q_ref[a]))))

        mat_rev = eye.copy()
        for k in range(k_ref - 1, -1, -1):
            v = v_all[a, k]
            mat_rev = mat_rev - 2.0 * np.outer(v, v @ mat_rev)
        err_rev = max(err_rev, float(np.max(np.abs(mat_rev - q_ref[a]))))

    return bool(err_rev < err_fwd)


def _build_action_consistent_anchor_states(
    sheaf: ActionTypedGhostSheaf,
    seed: int,
) -> np.ndarray:
    """Build deterministic state basis ``(M, d)`` aligned to ``sheaf``'s transition structure."""
    raw_seed = sheaf.metadata.get("seed", seed) if hasattr(sheaf, "metadata") else seed
    basis_seed = int(raw_seed) if isinstance(raw_seed, (int, np.integer)) and not isinstance(raw_seed, bool) else int(seed)
    psi = build_transition_state_basis(
        sheaf.edge_src,
        sheaf.edge_dst,
        sheaf.edge_action,
        sheaf.n_nodes,
        sheaf.n_actions,
        sheaf.stalk_dim,
        state_features=None,
        seed=basis_seed,
    )
    return np.ascontiguousarray(psi, dtype=np.float32)


@dataclass(frozen=True)
class ActionTransportConfig:
    """Frozen configuration for ``ActionTypedSheafExecutor``."""

    stalk_dim: int = 32
    transport_mode: str = "householder"
    n_diffusion_steps: int = 4
    damping: float = 0.0
    readout_temperature: float = 8.0
    fusion_block_size: int = 0
    max_fused_table_entries: int = 1024
    execution_backend: str = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "stalk_dim",
            _validate_positive_int(self.stalk_dim, "stalk_dim", min_value=2),
        )
        if (
            not isinstance(self.transport_mode, str)
            or self.transport_mode not in _ALLOWED_ACTION_TRANSPORT_MODES
        ):
            raise ValueError(
                f"transport_mode must be one of {sorted(_ALLOWED_ACTION_TRANSPORT_MODES)} "
                f"(got {self.transport_mode!r})."
            )
        object.__setattr__(
            self,
            "n_diffusion_steps",
            _validate_positive_int(self.n_diffusion_steps, "n_diffusion_steps", min_value=1),
        )
        object.__setattr__(
            self,
            "damping",
            _validate_finite_float(self.damping, "damping", min_value=0.0),
        )
        object.__setattr__(
            self,
            "readout_temperature",
            _validate_finite_float(
                self.readout_temperature, "readout_temperature", strictly_positive=True
            ),
        )
        object.__setattr__(
            self,
            "fusion_block_size",
            _validate_positive_int(self.fusion_block_size, "fusion_block_size", min_value=0),
        )
        object.__setattr__(
            self,
            "max_fused_table_entries",
            _validate_positive_int(
                self.max_fused_table_entries, "max_fused_table_entries", min_value=1
            ),
        )
        if (
            not isinstance(self.execution_backend, str)
            or self.execution_backend not in _ALLOWED_EXECUTION_BACKENDS
        ):
            raise ValueError(
                f"execution_backend must be one of {sorted(_ALLOWED_EXECUTION_BACKENDS)} "
                f"(got {self.execution_backend!r})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stalk_dim": self.stalk_dim,
            "transport_mode": self.transport_mode,
            "n_diffusion_steps": self.n_diffusion_steps,
            "damping": self.damping,
            "readout_temperature": self.readout_temperature,
            "fusion_block_size": self.fusion_block_size,
            "max_fused_table_entries": self.max_fused_table_entries,
            "execution_backend": self.execution_backend,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ActionTransportConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("ActionTransportConfig payload must be a mapping.")
        required = (
            "stalk_dim",
            "transport_mode",
            "n_diffusion_steps",
            "damping",
            "readout_temperature",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required ActionTransportConfig field: {key!r}.")
        return cls(
            stalk_dim=payload["stalk_dim"],
            transport_mode=payload["transport_mode"],
            n_diffusion_steps=payload["n_diffusion_steps"],
            damping=payload["damping"],
            readout_temperature=payload["readout_temperature"],
            fusion_block_size=payload.get("fusion_block_size", 1),
            max_fused_table_entries=payload.get("max_fused_table_entries", 1024),
            execution_backend=payload.get("execution_backend", "auto"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> ActionTransportConfig:
        return cls.from_dict(_parse_json_object(raw_json, "ActionTransportConfig"))


@dataclass(frozen=True)
class ActionMode1Result:
    """Outputs of pure 0-backprop Mode 1 rollout on ``ActionTypedSheafExecutor``."""

    final_states: torch.Tensor
    anchor_logits: torch.Tensor
    anchor_probs: torch.Tensor
    predicted_anchor_indices: torch.Tensor
    class_probs: torch.Tensor
    predicted_classes: torch.Tensor

    def to_numpy(self) -> dict[str, np.ndarray]:
        return {
            "final_states": self.final_states.detach().cpu().to(dtype=torch.float32).numpy(),
            "anchor_logits": self.anchor_logits.detach().cpu().to(dtype=torch.float32).numpy(),
            "anchor_probs": self.anchor_probs.detach().cpu().to(dtype=torch.float32).numpy(),
            "predicted_anchor_indices": self.predicted_anchor_indices.detach().cpu().numpy(),
            "class_probs": self.class_probs.detach().cpu().to(dtype=torch.float32).numpy(),
            "predicted_classes": self.predicted_classes.detach().cpu().numpy(),
        }


class ActionTypedSheafExecutor(nn.Module):
    """Batched non-commutative Householder/orthogonal discrete action sheaf executor."""

    def __init__(
        self,
        sheaf: ActionTypedGhostSheaf,
        anchor_states: np.ndarray | torch.Tensor | None = None,
        *,
        config: ActionTransportConfig | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not isinstance(sheaf, ActionTypedGhostSheaf):
            raise ValueError(
                f"sheaf must be an ActionTypedGhostSheaf instance (got {type(sheaf).__name__})."
            )
        if config is not None and not isinstance(config, ActionTransportConfig):
            raise ValueError(
                f"config must be an ActionTransportConfig instance or None (got {type(config).__name__})."
            )
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer (got {seed!r}).")

        resolved_cfg = (
            ActionTransportConfig(stalk_dim=int(sheaf.stalk_dim)) if config is None else config
        )
        if resolved_cfg.stalk_dim != int(sheaf.stalk_dim):
            raise ValueError(
                f"config.stalk_dim ({resolved_cfg.stalk_dim}) must match "
                f"sheaf.stalk_dim ({sheaf.stalk_dim})."
            )

        self._config = resolved_cfg
        self._world_id: str = sheaf.world_id
        self._n_nodes: int = int(sheaf.n_nodes)
        self._n_edges: int = int(sheaf.n_edges)
        self._n_actions: int = int(sheaf.n_actions)
        self._stalk_dim: int = int(sheaf.stalk_dim)
        self._action_labels: tuple[str, ...] = tuple(sheaf.action_labels)
        self._seed: int = int(seed)
        self._commutator_norm: float = float(sheaf.commutator_norm())
        self._use_dense_diffusion: bool = bool(self._n_nodes <= _DENSE_DIFFUSION_MAX_NODES)

        q_np = np.asarray(sheaf.action_transforms, dtype=np.float64)
        if sheaf.householder_vectors is not None:
            hh_np = np.asarray(sheaf.householder_vectors, dtype=np.float64)
            self._householder_reverse = _detect_householder_order(q_np, hh_np)
            hh_f32 = np.ascontiguousarray(hh_np, dtype=np.float32)
        else:
            hh_f32 = _factorize_orthogonal_to_householder(q_np)
            self._householder_reverse = False

        if anchor_states is not None:
            if isinstance(anchor_states, torch.Tensor):
                if anchor_states.dtype == torch.bool or anchor_states.is_complex():
                    raise ValueError(
                        f"anchor_states must be real numeric (got {anchor_states.dtype})."
                    )
                arr64 = anchor_states.detach().cpu().to(dtype=torch.float64).numpy()
            else:
                arr_raw = np.asarray(anchor_states)
                if (
                    arr_raw.dtype == np.bool_
                    or np.iscomplexobj(arr_raw)
                    or not np.issubdtype(arr_raw.dtype, np.number)
                ):
                    raise ValueError(
                        f"anchor_states must be real numeric (got {arr_raw.dtype})."
                    )
                arr64 = np.asarray(arr_raw, dtype=np.float64)
            if arr64.ndim != 2 or arr64.shape != (self._n_nodes, self._stalk_dim):
                raise ValueError(
                    f"anchor_states must have shape ({self._n_nodes}, {self._stalk_dim}), "
                    f"got {arr64.shape}."
                )
            if not bool(np.all(np.isfinite(arr64))):
                raise ValueError("anchor_states must contain only finite values.")
            anchor_f32 = np.ascontiguousarray(arr64, dtype=np.float32)
        else:
            anchor_f32 = _build_action_consistent_anchor_states(sheaf, self._seed)

        # Build undirected scalar graph adjacency for the scalar_diffusion falsification baseline.
        src_np = np.asarray(sheaf.edge_src, dtype=np.int64)
        dst_np = np.asarray(sheaf.edge_dst, dtype=np.int64)
        w_np = np.asarray(sheaf.edge_weights, dtype=np.float64)

        undir_src = np.concatenate([src_np, dst_np], axis=0)
        undir_dst = np.concatenate([dst_np, src_np], axis=0)
        undir_w = np.concatenate([w_np, w_np], axis=0)
        undir_deg = np.zeros(self._n_nodes, dtype=np.float64)
        np.add.at(undir_deg, undir_src, undir_w)
        undir_iso = (undir_deg <= 1e-12).astype(np.float32)
        undir_norm_w = (undir_w / np.maximum(undir_deg[undir_src], 1e-12)).astype(np.float32)

        self.register_buffer("action_transforms", torch.from_numpy(np.ascontiguousarray(q_np, dtype=np.float32)))
        self.register_buffer("householder_vectors", torch.from_numpy(hh_f32))
        self.register_buffer("anchor_states", torch.from_numpy(anchor_f32))
        self.register_buffer("undir_src", torch.from_numpy(undir_src.copy()))
        self.register_buffer("undir_dst", torch.from_numpy(undir_dst.copy()))
        self.register_buffer("undir_norm_weights", torch.from_numpy(undir_norm_w))
        self.register_buffer("undir_isolated", torch.from_numpy(undir_iso))

        if self._use_dense_diffusion:
            dense_u = np.zeros((self._n_nodes, self._n_nodes), dtype=np.float64)
            np.add.at(dense_u, (undir_src, undir_dst), undir_norm_w.astype(np.float64))
            iso_idx = np.flatnonzero(undir_iso > 0.5)
            if iso_idx.size > 0:
                dense_u[iso_idx, iso_idx] = 1.0
            self.register_buffer("undir_dense_adj", torch.from_numpy(dense_u.astype(np.float32)))
        else:
            self.register_buffer("undir_dense_adj", torch.empty((0, 0), dtype=torch.float32))

        self._resolved_fusion_block_size: int = 1
        self._register_fused_action_table()

    @classmethod
    def _from_serialized_buffers(
        cls,
        *,
        world_id: str,
        n_nodes: int,
        n_edges: int,
        n_actions: int,
        stalk_dim: int,
        action_labels: tuple[str, ...],
        seed: int,
        commutator_norm: float,
        householder_reverse: bool,
        config: ActionTransportConfig,
        tensors: Mapping[str, torch.Tensor],
    ) -> ActionTypedSheafExecutor:
        inst = cls.__new__(cls)
        nn.Module.__init__(inst)
        inst._config = config
        inst._world_id = world_id
        inst._n_nodes = n_nodes
        inst._n_edges = n_edges
        inst._n_actions = n_actions
        inst._stalk_dim = stalk_dim
        inst._action_labels = action_labels
        inst._seed = seed
        inst._commutator_norm = commutator_norm
        inst._householder_reverse = householder_reverse
        inst._use_dense_diffusion = bool(n_nodes <= _DENSE_DIFFUSION_MAX_NODES)

        expected_keys = (
            "action_transforms",
            "householder_vectors",
            "anchor_states",
            "undir_src",
            "undir_dst",
            "undir_norm_weights",
            "undir_isolated",
            "undir_dense_adj",
        )
        for key in expected_keys:
            if key not in tensors:
                raise ValueError(f"Serialized ActionTypedSheafExecutor missing tensor {key!r}.")
            inst.register_buffer(key, tensors[key].detach().cpu().contiguous().clone())
        inst._resolved_fusion_block_size = 1
        inst._register_fused_action_table()
        return inst

    @torch.no_grad()
    def _register_fused_action_table(self) -> None:
        """Precompute exact fast execution buffers (k-gram table and L2-resident SGEMM matrix).

        - ``kgram`` backend: precomputes ``Q_{c_{k-1}} ... Q_{c_0}`` over the extended
          alphabet ``V = n_actions + 1`` (where ``n_actions`` is identity pad ``I_d``)
          for small stalk dims (e.g., ``d <= 64``), compressing ``T`` steps into
          ``ceil(T / k)`` steps.
        - ``batched_gemm`` backend: packs ``[Q_0^T, ..., Q_{A-1}^T, I_d]`` into a single
          L2-resident ``(d, (A + 1) * d)`` matrix so each step executes one zero-copy
          BLAS SGEMM ``x @ Qt_ext_all`` instead of per-sample ``index_select + bmm``.
        - ``auto`` selects ``kgram`` when ``d <= 64`` and ``k >= 2``, else ``batched_gemm``
          when ``n_actions <= 16``, else ``sequential``.
        Registered as ``persistent=False`` buffers to preserve exact v1 ``safetensors``
        roundtrip compatibility (``max_abs_diff == 0.0``).
        """
        self._resolved_fusion_block_size = 1
        self._resolved_backend: str = "sequential"

        empty_3d = torch.empty((0, 0, 0), dtype=torch.float32)
        empty_2d = torch.empty((0, 0), dtype=torch.float32)
        empty_1d = torch.empty((0,), dtype=torch.long)

        if self._config.transport_mode != "orthogonal":
            self.register_buffer("fused_block_transforms", empty_3d, persistent=False)
            self.register_buffer("fused_radix_powers", empty_1d, persistent=False)
            self.register_buffer("fused_all_action_qt_ext", empty_2d, persistent=False)
            return

        q_base = self.action_transforms.detach().to(dtype=torch.float32)
        eye = torch.eye(self._stalk_dim, dtype=torch.float32, device=q_base.device).unsqueeze(0)
        q_ext = torch.cat([q_base, eye], dim=0)  # (V, d, d)
        vocab = self._n_actions + 1

        # Always build the compact L2-resident (d, V*d) SGEMM pack when A <= 16 or explicitly requested.
        req_backend = self._config.execution_backend
        build_gemm = (
            req_backend == "batched_gemm"
            or (req_backend == "auto" and self._n_actions <= _BATCHED_GEMM_MAX_ACTIONS)
        )
        if build_gemm:
            qt_ext_all = (
                q_ext.transpose(1, 2)
                .transpose(0, 1)
                .reshape(self._stalk_dim, vocab * self._stalk_dim)
                .contiguous()
            )
            self.register_buffer("fused_all_action_qt_ext", qt_ext_all, persistent=False)
        else:
            self.register_buffer("fused_all_action_qt_ext", empty_2d, persistent=False)

        # Resolve k-gram fusion block size when damping == 0 and backend allows k-gram.
        can_kgram = (
            self._config.damping == 0.0
            and req_backend in ("auto", "kgram")
            and (req_backend == "kgram" or self._stalk_dim <= _KGRAM_AUTO_MAX_STALK_DIM)
        )
        max_entries = int(self._config.max_fused_table_entries)
        req_k = int(self._config.fusion_block_size)
        resolved_k = 1
        if can_kgram:
            if req_k == 0:
                for cand_k in (2, 3, 4):
                    if (vocab**cand_k) <= max_entries:
                        resolved_k = cand_k
                    else:
                        break
            else:
                if req_k > 1 and (vocab**req_k) > max_entries:
                    raise ValueError(
                        f"fusion_block_size={req_k} requires {vocab}^{req_k}={vocab**req_k} entries, "
                        f"exceeding max_fused_table_entries={max_entries}."
                    )
                resolved_k = req_k

        if resolved_k >= 2:
            table = q_ext
            for _ in range(1, resolved_k):
                table = torch.matmul(q_ext.unsqueeze(0), table.unsqueeze(1)).reshape(
                    -1, self._stalk_dim, self._stalk_dim
                )
            powers = [vocab ** (resolved_k - 1 - pos) for pos in range(resolved_k)]
            self._resolved_fusion_block_size = resolved_k
            self.register_buffer("fused_block_transforms", table.contiguous(), persistent=False)
            self.register_buffer(
                "fused_radix_powers",
                torch.tensor(powers, dtype=torch.long, device=q_base.device),
                persistent=False,
            )
        else:
            self.register_buffer("fused_block_transforms", empty_3d, persistent=False)
            self.register_buffer("fused_radix_powers", empty_1d, persistent=False)

        # Resolve active orthogonal execution backend
        if req_backend == "sequential":
            self._resolved_backend = "sequential"
        elif req_backend == "kgram":
            self._resolved_backend = "kgram" if resolved_k >= 2 else "sequential"
        elif req_backend == "batched_gemm":
            self._resolved_backend = "batched_gemm"
        else:
            # auto
            if resolved_k >= 2:
                self._resolved_backend = "kgram"
            elif build_gemm:
                self._resolved_backend = "batched_gemm"
            else:
                self._resolved_backend = "sequential"

    @property
    def resolved_fusion_block_size(self) -> int:
        return self._resolved_fusion_block_size

    @property
    def resolved_execution_backend(self) -> str:
        return self._resolved_backend

    @property
    def config(self) -> ActionTransportConfig:
        return self._config

    @property
    def world_id(self) -> str:
        return self._world_id

    @property
    def n_nodes(self) -> int:
        return self._n_nodes

    @property
    def n_edges(self) -> int:
        return self._n_edges

    @property
    def n_actions(self) -> int:
        return self._n_actions

    @property
    def stalk_dim(self) -> int:
        return self._stalk_dim

    @property
    def action_labels(self) -> tuple[str, ...]:
        return self._action_labels

    @property
    def commutator_norm(self) -> float:
        return self._commutator_norm

    def _apply_householder_step(self, x: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        """Apply batched Householder reflection product ``H_K ... H_1 x`` for actions ``(B,)``."""
        v_step = self.householder_vectors.index_select(0, action_idx)  # (B, K_ref, d)
        k_ref = int(v_step.shape[1])
        indices = range(k_ref - 1, -1, -1) if self._householder_reverse else range(k_ref)
        y = x
        for k in indices:
            v = v_step[:, k, :]  # (B, d)
            dot = torch.sum(y * v, dim=-1, keepdim=True)  # (B, 1)
            y = y - 2.0 * dot * v
        return y

    def _apply_orthogonal_step(self, x: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        """Apply batched dense orthogonal action operator ``Q_{a_t} x`` for actions ``(B,)``."""
        q_step = self.action_transforms.index_select(0, action_idx)  # (B, d, d)
        return torch.bmm(q_step, x.unsqueeze(-1)).squeeze(-1)

    def _apply_scalar_diffusion_baseline(self, init_states: torch.Tensor) -> torch.Tensor:
        """Undirected scalar Laplacian diffusion baseline (ignores action types & order)."""
        anchors = self.anchor_states.to(device=init_states.device, dtype=torch.float32)
        q_unit = _safe_l2_normalize(init_states)
        a_unit = _safe_l2_normalize(anchors)
        logits = (self._config.readout_temperature * (q_unit @ a_unit.transpose(0, 1))).clamp(
            min=-_LOGIT_CLAMP,
            max=_LOGIT_CLAMP,
        )
        p = F.softmax(logits, dim=-1)  # (B, M)

        decay = math.exp(-float(self._config.damping))
        step_rate = 0.5 * decay
        for _ in range(self._config.n_diffusion_steps):
            if self._use_dense_diffusion and self.undir_dense_adj.numel() > 0:
                p_diff = p @ self.undir_dense_adj
            else:
                contrib = p.index_select(1, self.undir_src) * self.undir_norm_weights.unsqueeze(0)
                p_diff = torch.zeros_like(p)
                p_diff.index_add_(1, self.undir_dst, contrib)
                p_diff = p_diff + p * self.undir_isolated.unsqueeze(0)
            p = (1.0 - step_rate) * p + step_rate * p_diff

        diffused = p @ anchors
        return decay * diffused + (1.0 - decay) * init_states

    def rollout_sequence(
        self,
        init_states: torch.Tensor,
        action_sequences: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out a batch of initial states ``(B, d)`` under discrete actions ``(B, T)``."""
        if not isinstance(init_states, torch.Tensor):
            raise ValueError(f"init_states must be a torch.Tensor (got {type(init_states).__name__}).")
        if not isinstance(action_sequences, torch.Tensor):
            raise ValueError(
                f"action_sequences must be a torch.Tensor (got {type(action_sequences).__name__})."
            )
        if init_states.ndim != 2 or int(init_states.shape[1]) != self._stalk_dim:
            raise ValueError(
                f"init_states must have shape (B, {self._stalk_dim}), got {tuple(init_states.shape)}."
            )
        if action_sequences.ndim != 2:
            raise ValueError(
                f"action_sequences must have shape (B, T), got {tuple(action_sequences.shape)}."
            )
        if int(action_sequences.shape[0]) != int(init_states.shape[0]):
            raise ValueError(
                f"Batch size mismatch: init_states has {init_states.shape[0]}, "
                f"action_sequences has {action_sequences.shape[0]}."
            )
        if int(init_states.shape[0]) < 1:
            raise ValueError("Batch size must be >= 1.")
        if action_sequences.is_floating_point() or action_sequences.dtype == torch.bool:
            raise ValueError(
                f"action_sequences must have integer dtype (got {action_sequences.dtype})."
            )

        dev_type = init_states.device.type if init_states.device.type in ("cpu", "cuda", "mps") else "cpu"
        with fp32_guard_context(dev_type):
            x = init_states.to(dtype=torch.float32)
            actions = action_sequences.to(device=x.device, dtype=torch.long)

            if valid_mask is not None:
                if not isinstance(valid_mask, torch.Tensor):
                    raise ValueError("valid_mask must be a torch.Tensor or None.")
                if tuple(valid_mask.shape) != tuple(actions.shape):
                    raise ValueError(
                        f"valid_mask shape {tuple(valid_mask.shape)} must match "
                        f"action_sequences shape {tuple(actions.shape)}."
                    )
                step_valid = valid_mask.to(device=x.device, dtype=torch.bool) & (actions >= 0)
            else:
                step_valid = actions >= 0

            # Validate active action indices are in [0, n_actions).
            if bool(step_valid.any().item()):
                active_acts = actions[step_valid]
                max_act = int(active_acts.max().item())
                if max_act >= self._n_actions:
                    raise ValueError(
                        f"action_sequences contains out-of-range action index {max_act} "
                        f"(n_actions={self._n_actions})."
                    )

            mode = self._config.transport_mode
            if mode == "scalar_diffusion":
                return self._apply_scalar_diffusion_baseline(x)

            seq_len = int(actions.shape[1])
            decay = math.exp(-float(self._config.damping))

            if (
                mode == "orthogonal"
                and decay == 1.0
                and self._resolved_backend == "kgram"
                and self._resolved_fusion_block_size >= 2
                and self.fused_block_transforms.numel() > 0
                and seq_len >= 2
            ):
                k = self._resolved_fusion_block_size
                pad_sym = self._n_actions
                codes = torch.where(
                    step_valid,
                    actions.clamp(min=0, max=self._n_actions - 1),
                    torch.full_like(actions, pad_sym),
                )
                rem = seq_len % k
                if rem != 0:
                    pad_len = k - rem
                    pad_tail = torch.full(
                        (int(codes.shape[0]), pad_len),
                        pad_sym,
                        dtype=torch.long,
                        device=codes.device,
                    )
                    codes = torch.cat([codes, pad_tail], dim=1)
                n_blocks = int(codes.shape[1]) // k
                blocks = codes.view(int(codes.shape[0]), n_blocks, k)
                block_ids = torch.sum(
                    blocks * self.fused_radix_powers.view(1, 1, k), dim=-1
                )  # (B, n_blocks)
                for b_idx in range(n_blocks):
                    q_blk = self.fused_block_transforms.index_select(0, block_ids[:, b_idx])
                    x = torch.bmm(q_blk, x.unsqueeze(-1)).squeeze(-1)
                return x

            if (
                mode == "orthogonal"
                and self._resolved_backend == "batched_gemm"
                and self.fused_all_action_qt_ext.numel() > 0
            ):
                batch_size = int(x.shape[0])
                vocab = self._n_actions + 1
                pad_sym = self._n_actions
                codes = torch.where(
                    step_valid,
                    actions.clamp(min=0, max=self._n_actions - 1),
                    torch.full_like(actions, pad_sym),
                )
                row_offsets = torch.arange(batch_size, device=x.device, dtype=torch.long).unsqueeze(1) * vocab
                flat_indices = row_offsets + codes  # (B, T)
                qt_ext_all = self.fused_all_action_qt_ext
                for t in range(seq_len):
                    y_all = (x @ qt_ext_all).view(batch_size * vocab, self._stalk_dim)
                    x_trans = y_all.index_select(0, flat_indices[:, t])
                    if decay < 1.0:
                        mask_t = step_valid[:, t].unsqueeze(-1)
                        x_next = decay * x_trans + (1.0 - decay) * x
                        x = torch.where(mask_t, x_next, x)
                    else:
                        x = x_trans
                return x

            for t in range(seq_len):
                act_t = actions[:, t].clamp(min=0, max=self._n_actions - 1)
                mask_t = step_valid[:, t].unsqueeze(-1)  # (B, 1)
                if mode == "householder":
                    x_trans = self._apply_householder_step(x, act_t)
                else:
                    x_trans = self._apply_orthogonal_step(x, act_t)
                if decay < 1.0:
                    x_next = decay * x_trans + (1.0 - decay) * x
                else:
                    x_next = x_trans
                x = torch.where(mask_t, x_next, x)

            return x

    def forward(
        self,
        init_states: torch.Tensor,
        action_sequences: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.rollout_sequence(init_states, action_sequences, valid_mask=valid_mask)

    @torch.no_grad()
    def predict_mode1_from_actions(
        self,
        init_states: torch.Tensor | np.ndarray,
        action_sequences: torch.Tensor | np.ndarray,
        *,
        valid_mask: torch.Tensor | np.ndarray | None = None,
        anchor_class_labels: torch.Tensor | np.ndarray | None = None,
    ) -> ActionMode1Result:
        """Pure 0-backprop Mode 1 rollout mapping ``(init_states, action_sequences)`` to readout."""
        device = self.anchor_states.device
        if isinstance(init_states, torch.Tensor):
            init_t = init_states.to(device=device)
        else:
            init_arr = np.asarray(init_states)
            init_t = torch.from_numpy(init_arr).to(device=device)

        if init_t.ndim == 1:
            if init_t.is_floating_point() or init_t.dtype == torch.bool:
                raise ValueError("1D init_states must be integer anchor indices.")
            idx = init_t.to(dtype=torch.long)
            if int(idx.min().item()) < 0 or int(idx.max().item()) >= self._n_nodes:
                raise ValueError(
                    f"1D init_states indices must be in [0, {self._n_nodes})."
                )
            x0 = self.anchor_states.index_select(0, idx)
        elif init_t.ndim == 2:
            if init_t.dtype == torch.bool or init_t.is_complex():
                raise ValueError(f"2D init_states must be real numeric (got {init_t.dtype}).")
            x0 = init_t.to(dtype=torch.float32)
            if not bool(torch.all(torch.isfinite(x0)).item()):
                raise ValueError("init_states must contain only finite values.")
        else:
            raise ValueError(f"init_states must be 1D indices or 2D states, got ndim={init_t.ndim}.")

        if isinstance(action_sequences, torch.Tensor):
            act_t = action_sequences.to(device=device, dtype=torch.long)
        else:
            act_arr = np.asarray(action_sequences)
            if act_arr.dtype == np.bool_ or not np.issubdtype(act_arr.dtype, np.integer):
                raise ValueError(f"action_sequences must have integer dtype (got {act_arr.dtype}).")
            act_t = torch.from_numpy(np.asarray(act_arr, dtype=np.int64)).to(device=device)

        mask_t: torch.Tensor | None = None
        if valid_mask is not None:
            if isinstance(valid_mask, torch.Tensor):
                mask_t = valid_mask.to(device=device, dtype=torch.bool)
            else:
                mask_t = torch.from_numpy(np.asarray(valid_mask, dtype=bool)).to(device=device)

        dev_type = device.type if device.type in ("cpu", "cuda", "mps") else "cpu"
        with fp32_guard_context(dev_type):
            final_states = self.rollout_sequence(x0, act_t, valid_mask=mask_t)
            f_unit = _safe_l2_normalize(final_states)
            a_unit = _safe_l2_normalize(self.anchor_states.to(dtype=torch.float32))
            anchor_logits = (
                self._config.readout_temperature * (f_unit @ a_unit.transpose(0, 1))
            ).clamp(min=-_LOGIT_CLAMP, max=_LOGIT_CLAMP)
            anchor_probs = F.softmax(anchor_logits, dim=-1)
            pred_anchors = torch.argmax(anchor_logits, dim=-1)

            if anchor_class_labels is not None:
                if isinstance(anchor_class_labels, torch.Tensor):
                    cls_t = anchor_class_labels.to(device=device, dtype=torch.long)
                else:
                    cls_arr = np.asarray(anchor_class_labels)
                    if cls_arr.dtype == np.bool_ or not np.issubdtype(cls_arr.dtype, np.integer):
                        raise ValueError("anchor_class_labels must have integer dtype.")
                    cls_t = torch.from_numpy(np.asarray(cls_arr, dtype=np.int64)).to(device=device)
                if cls_t.ndim != 1 or int(cls_t.shape[0]) != self._n_nodes:
                    raise ValueError(
                        f"anchor_class_labels must have shape ({self._n_nodes},), "
                        f"got {tuple(cls_t.shape)}."
                    )
                if int(cls_t.min().item()) < 0:
                    raise ValueError("anchor_class_labels must be non-negative.")
                n_classes = int(cls_t.max().item()) + 1
                class_probs = torch.zeros(
                    (int(anchor_probs.shape[0]), n_classes),
                    dtype=torch.float32,
                    device=device,
                )
                class_probs.scatter_add_(
                    1,
                    cls_t.unsqueeze(0).expand(int(anchor_probs.shape[0]), -1),
                    anchor_probs,
                )
                pred_classes = torch.argmax(class_probs, dim=-1)
            else:
                class_probs = anchor_probs
                pred_classes = pred_anchors

        return ActionMode1Result(
            final_states=final_states,
            anchor_logits=anchor_logits,
            anchor_probs=anchor_probs,
            predicted_anchor_indices=pred_anchors,
            class_probs=class_probs,
            predicted_classes=pred_classes,
        )

    def save_executor_safetensors(self, path: str | Path) -> Path:
        """Serialize executor buffers and config to ``safetensors``."""
        return save_executor_safetensors(self, path)

    @classmethod
    def load_executor_safetensors(cls, path: str | Path) -> ActionTypedSheafExecutor:
        """Load an ``ActionTypedSheafExecutor`` from ``safetensors`` with exact fidelity."""
        return load_executor_safetensors(path)


def save_executor_safetensors(
    executor: ActionTypedSheafExecutor,
    path: str | Path,
) -> Path:
    """Save an ``ActionTypedSheafExecutor`` strictly via ``safetensors``."""
    if not isinstance(executor, ActionTypedSheafExecutor):
        raise ValueError(
            f"executor must be an ActionTypedSheafExecutor instance (got {type(executor).__name__})."
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    for key, val in executor.state_dict().items():
        tensor = val.detach().cpu().contiguous().clone()
        if tensor.is_floating_point() and tensor.numel() > 0:
            if not bool(torch.all(torch.isfinite(tensor)).item()):
                raise ValueError(f"Buffer {key!r} contains non-finite values.")
        tensors[key] = tensor

    metadata = {
        "format": _EXECUTOR_SAFETENSORS_FORMAT,
        "world_id": executor.world_id,
        "n_nodes": str(executor.n_nodes),
        "n_edges": str(executor.n_edges),
        "n_actions": str(executor.n_actions),
        "stalk_dim": str(executor.stalk_dim),
        "action_labels_json": json.dumps(list(executor.action_labels), allow_nan=False),
        "seed": str(executor._seed),
        "commutator_norm": repr(float(executor.commutator_norm)),
        "householder_reverse": "1" if executor._householder_reverse else "0",
        "config_json": executor.config.to_json(),
    }
    safetensors_save_file(tensors, str(out_path), metadata=metadata)
    return out_path


def load_executor_safetensors(path: str | Path) -> ActionTypedSheafExecutor:
    """Load an ``ActionTypedSheafExecutor`` from ``safetensors`` with strict validation."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Executor safetensors file not found: {in_path}")

    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if meta.get("format") != _EXECUTOR_SAFETENSORS_FORMAT:
                raise ValueError(
                    f"Unexpected safetensors format {meta.get('format')!r} "
                    f"(expected {_EXECUTOR_SAFETENSORS_FORMAT!r})."
                )
            config = ActionTransportConfig.from_json(meta.get("config_json", ""))
            world_id = str(meta.get("world_id", ""))
            if not world_id.strip():
                raise ValueError("Serialized executor metadata has empty world_id.")
            n_nodes = _validate_positive_int(int(meta["n_nodes"]), "n_nodes")
            n_edges = _validate_positive_int(int(meta["n_edges"]), "n_edges")
            n_actions = _validate_positive_int(int(meta["n_actions"]), "n_actions")
            stalk_dim = _validate_positive_int(int(meta["stalk_dim"]), "stalk_dim", min_value=2)
            raw_labels = json.loads(meta["action_labels_json"], parse_constant=_reject_json_constant)
            if not isinstance(raw_labels, list) or len(raw_labels) != n_actions:
                raise ValueError("Serialized action_labels_json is invalid.")
            action_labels = tuple(str(lbl) for lbl in raw_labels)
            seed = int(meta["seed"])
            commutator_norm = _validate_finite_float(
                float(meta["commutator_norm"]), "commutator_norm", min_value=0.0
            )
            householder_reverse = meta.get("householder_reverse") == "1"

            tensors: dict[str, torch.Tensor] = {}
            for key in handle.keys():
                t = handle.get_tensor(key)
                if t.is_floating_point() and t.numel() > 0:
                    if not bool(torch.all(torch.isfinite(t)).item()):
                        raise ValueError(f"Loaded tensor {key!r} contains non-finite values.")
                tensors[key] = t
    except SafetensorError as exc:
        raise ValueError(f"Failed to read safetensors file {in_path}: {exc}") from exc

    return ActionTypedSheafExecutor._from_serialized_buffers(
        world_id=world_id,
        n_nodes=n_nodes,
        n_edges=n_edges,
        n_actions=n_actions,
        stalk_dim=stalk_dim,
        action_labels=action_labels,
        seed=seed,
        commutator_norm=commutator_norm,
        householder_reverse=householder_reverse,
        config=config,
        tensors=tensors,
    )

"""Domain-agnostic canonical trunk corpus utilities (R1-A).

Provides:
- Deterministic, frozen semi-orthogonal ``InputAdapter`` construction.
- Strict pairwise disjointness validation for ``AnchorSet`` splits (``python -O`` safe).
- Two-stage exact Hungarian Weight Matching across arbitrary heterogeneous domains.
- Truncated-SVD latent reconstruction ceiling diagnostics matching
  ``ConditionalWeightDiffusion._fit_subspace`` and ``_decode_latent``.

Invariants
----------
- Pure standard library + ``numpy`` + ``torch`` + ``ghost.core.types`` + ``ghost.genesis.weight_codec``.
- ZERO imports from ``ghost.worlds``, ``scipy``, or ``pickle``.
- ZERO hardcoded domain names, fixed dimensions, or dataset hyperparameters.
- ZERO bare ``assert`` statements (all contract checks raise explicit exceptions).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from ghost.core.types import AnchorSet, assert_disjoint_anchor_sets
from ghost.genesis.weight_codec import (
    CanonicalTrunkConfig,
    CanonicalTrunkModel,
    InputAdapter,
    OutputHead,
    align_mlp_to_reference,
)

_STD_EPS: float = 1e-6
_NORM_EPS: float = 1e-12
_FORWARD_TOL: float = 1e-4
_FORWARD_RTOL: float = 1e-5
_PROBE_BATCH_SIZE: int = 16


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r}).")
    return int(value)


def _validate_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r}).")
    return value


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string (got {value!r}).")
    return value


def build_frozen_orthogonal_input_adapter(
    input_dim: int,
    trunk_in_dim: int,
    *,
    seed: int,
    use_input_norm: bool = False,
) -> InputAdapter:
    """Build a deterministic, completely frozen semi-orthogonal ``InputAdapter``.

    Constructs ``W in R^{trunk_in_dim x input_dim}`` via sign-normalized reduced QR
    decomposition in ``float64`` such that ``W^T W = I_{input_dim}`` (within
    ``float32`` rounding error ``< 1e-5``) and sets ``bias = 0`` with
    ``activation = None``. Rejects ``input_dim > trunk_in_dim`` with ``ValueError``.
    """
    in_dim = _validate_positive_int(input_dim, "input_dim")
    out_dim = _validate_positive_int(trunk_in_dim, "trunk_in_dim")
    seed_val = _validate_int(seed, "seed")
    norm_flag = _validate_strict_bool(use_input_norm, "use_input_norm")

    if in_dim > out_dim:
        raise ValueError(
            f"input_dim ({in_dim}) must be <= trunk_in_dim ({out_dim}) for semi-orthogonal embedding."
        )

    rng = np.random.default_rng(seed_val)
    gaussian = rng.standard_normal((out_dim, in_dim)).astype(np.float64)
    q_mat, r_mat = np.linalg.qr(gaussian, mode="reduced")
    diag_r = np.diag(r_mat)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    w_f64 = q_mat * signs[None, :]

    if not bool(np.all(np.isfinite(w_f64))):
        raise RuntimeError("QR decomposition produced non-finite orthogonal adapter weights.")

    w_f32 = np.array(w_f64, dtype=np.float32, copy=True, order="C")
    gram_err = float(np.max(np.abs((w_f32.T @ w_f32) - np.eye(in_dim, dtype=np.float32))))
    if not math.isfinite(gram_err) or gram_err >= _FORWARD_TOL:
        raise RuntimeError(
            f"Semi-orthogonal adapter failed W^T W = I check (max_abs_err={gram_err:.3e})."
        )

    adapter = InputAdapter(
        input_dim=in_dim,
        trunk_in_dim=out_dim,
        use_input_norm=norm_flag,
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
    return adapter


def _validate_positive_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite real number (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0 (got {value!r}).")
    return fval


def build_frozen_anchored_output_head(
    latent_dim: int,
    output_dim: int,
    *,
    seed: int,
    task_type: str = "regression",
    use_target_norm: bool = False,
    scale: float = 1.0,
    basis: str = "qr",
) -> OutputHead:
    """Build a deterministic, completely frozen orthogonal/tight-frame anchored ``OutputHead``.

    Constructs ``W in R^{output_dim x latent_dim}`` in ``float64``:
    - If ``output_dim <= latent_dim`` (both ``basis='qr'`` and ``basis='harmonic'``):
      sign-normalized reduced QR row-orthogonal ``Q`` (``Q Q^T = I_{output_dim}``),
      ``W = scale * Q`` (every row has exact L2 norm ``scale``).
    - If ``output_dim > latent_dim`` and ``basis='qr'``:
      column-orthogonal tight frame ``Q`` via sign-normalized reduced QR from
      ``np.random.default_rng(seed)`` (``Q^T Q = I_{latent_dim}``),
      ``W = scale * sqrt(output_dim / latent_dim) * Q`` (exact column isotropy
      ``W^T W = scale^2 * (output_dim / latent_dim) * I_{latent_dim}`` and mean
      squared row norm ``scale^2``).
    - If ``output_dim > latent_dim`` and ``basis='harmonic'``:
      deterministic orthonormal real-Fourier tight-frame columns
      ``sqrt(2 / N) cos(2 pi k n / N)``, ``sqrt(2 / N) sin(2 pi k n / N)`` for
      ``k = 1..floor(L / 2)`` (plus the DC column ``1 / sqrt(N)`` when ``L`` is odd),
      scaled by ``scale * sqrt(output_dim / latent_dim)``. Satisfies ``Q^T Q = I_L``,
      exact isotropic tight frame ``W^T W = scale^2 * (N / L) * I_L``, AND strictly
      uniform row L2 norm ``||W_n||_2 = scale`` for every class ``n``.

    Zeroes ``head.head.bias``, sets ``requires_grad_(False)`` on both ``weight``
    and ``bias``, sets ``head.eval()``, and returns the frozen ``OutputHead``.
    """
    lat_dim = _validate_positive_int(latent_dim, "latent_dim")
    out_dim = _validate_positive_int(output_dim, "output_dim")
    seed_val = _validate_int(seed, "seed")
    norm_flag = _validate_strict_bool(use_target_norm, "use_target_norm")
    scale_val = _validate_positive_finite_float(scale, "scale")
    if not isinstance(basis, str) or basis not in ("qr", "harmonic"):
        raise ValueError(f"basis must be 'qr' or 'harmonic' (got {basis!r}).")

    # nn.Linear default init consumes the global torch RNG; isolate it so that building
    # an anchored head never perturbs the caller's RNG stream (weights are overwritten below).
    with torch.random.fork_rng(devices=[]):
        head = OutputHead(
            latent_dim=lat_dim,
            output_dim=out_dim,
            task_type=task_type,
            use_target_norm=norm_flag,
        )

    rng = np.random.default_rng(seed_val)
    if out_dim <= lat_dim:
        gaussian = rng.standard_normal((lat_dim, out_dim)).astype(np.float64)
        q_mat, r_mat = np.linalg.qr(gaussian, mode="reduced")
        diag_r = np.diag(r_mat)
        signs = np.where(diag_r >= 0.0, 1.0, -1.0)
        q_row = (q_mat * signs[None, :]).T  # (out_dim, lat_dim)
        if not bool(np.all(np.isfinite(q_row))):
            raise RuntimeError("QR decomposition produced non-finite anchored output head weights.")
        q_f32 = np.array(q_row, dtype=np.float32, copy=True, order="C")
        gram_err = float(np.max(np.abs((q_f32 @ q_f32.T) - np.eye(out_dim, dtype=np.float32))))
        if not math.isfinite(gram_err) or gram_err >= _FORWARD_TOL:
            raise RuntimeError(
                f"Anchored output head failed Q Q^T = I check (max_abs_err={gram_err:.3e})."
            )
        w_f64 = scale_val * q_row
    elif basis == "qr":
        gaussian = rng.standard_normal((out_dim, lat_dim)).astype(np.float64)
        q_mat, r_mat = np.linalg.qr(gaussian, mode="reduced")
        diag_r = np.diag(r_mat)
        signs = np.where(diag_r >= 0.0, 1.0, -1.0)
        q_col = q_mat * signs[None, :]  # (out_dim, lat_dim)
        if not bool(np.all(np.isfinite(q_col))):
            raise RuntimeError("QR decomposition produced non-finite anchored output head weights.")
        q_f32 = np.array(q_col, dtype=np.float32, copy=True, order="C")
        gram_err = float(np.max(np.abs((q_f32.T @ q_f32) - np.eye(lat_dim, dtype=np.float32))))
        if not math.isfinite(gram_err) or gram_err >= _FORWARD_TOL:
            raise RuntimeError(
                f"Anchored output head failed Q^T Q = I check (max_abs_err={gram_err:.3e})."
            )
        w_f64 = scale_val * math.sqrt(float(out_dim) / float(lat_dim)) * q_col
    else:
        n_idx = np.arange(out_dim, dtype=np.float64)
        m_pairs = lat_dim // 2
        cols: list[np.ndarray] = []
        norm_trig = math.sqrt(2.0 / float(out_dim))
        for k in range(1, m_pairs + 1):
            angles = (2.0 * math.pi * float(k) / float(out_dim)) * n_idx
            cols.append(norm_trig * np.cos(angles))
            cols.append(norm_trig * np.sin(angles))
        if lat_dim % 2 == 1:
            cols.append(np.full(out_dim, 1.0 / math.sqrt(float(out_dim)), dtype=np.float64))
        q_col = np.stack(cols, axis=1)  # (out_dim, lat_dim)
        if not bool(np.all(np.isfinite(q_col))):
            raise RuntimeError("Harmonic basis produced non-finite anchored output head weights.")
        q_f32 = np.array(q_col, dtype=np.float32, copy=True, order="C")
        gram_err = float(np.max(np.abs((q_f32.T @ q_f32) - np.eye(lat_dim, dtype=np.float32))))
        if not math.isfinite(gram_err) or gram_err >= _FORWARD_TOL:
            raise RuntimeError(
                f"Harmonic anchored output head failed Q^T Q = I check (max_abs_err={gram_err:.3e})."
            )
        w_f64 = scale_val * math.sqrt(float(out_dim) / float(lat_dim)) * q_col

    if not bool(np.all(np.isfinite(w_f64))):
        raise RuntimeError("Scaled anchored output head weights are non-finite.")

    w_f32 = np.array(w_f64, dtype=np.float32, copy=True, order="C")
    if not bool(np.all(np.isfinite(w_f32))):
        raise RuntimeError("float32 anchored output head weights overflowed to non-finite values.")

    with torch.no_grad():
        head.head.weight.copy_(torch.from_numpy(w_f32))
        if head.head.bias is not None:
            head.head.bias.zero_()

    head.head.weight.requires_grad_(False)
    if head.head.bias is not None:
        head.head.bias.requires_grad_(False)
    head.eval()
    return head


def output_head_fingerprint_sha256(head: OutputHead) -> str:
    """Compute a deterministic 64-char SHA-256 hex digest of an ``OutputHead``."""
    if not isinstance(head, OutputHead):
        raise ValueError(f"head must be an OutputHead instance (got {type(head).__name__}).")

    hasher = hashlib.sha256()
    cfg_json = json.dumps(
        head.config_dict(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    hasher.update(b"config:")
    hasher.update(cfg_json.encode("utf-8"))
    hasher.update(b"\n")

    for name, tensor in (("head.weight", head.head.weight), ("head.bias", head.head.bias)):
        if tensor is None:
            hasher.update(f"{name}:none\n".encode("utf-8"))
            continue
        arr = np.ascontiguousarray(
            tensor.detach().cpu().to(dtype=torch.float32).numpy(),
            dtype="<f4",
        )
        hasher.update(f"{name}:{tuple(arr.shape)}:".encode("utf-8"))
        hasher.update(arr.tobytes())
        hasher.update(b"\n")

    named_buffers = dict(head.named_buffers())
    for buf_name in ("target_mean", "target_std"):
        buf = named_buffers.get(buf_name)
        if buf is None:
            hasher.update(f"{buf_name}:none\n".encode("utf-8"))
            continue
        arr = np.ascontiguousarray(
            buf.detach().cpu().to(dtype=torch.float32).numpy(),
            dtype="<f4",
        )
        hasher.update(f"{buf_name}:{tuple(arr.shape)}:".encode("utf-8"))
        hasher.update(arr.tobytes())
        hasher.update(b"\n")

    return hasher.hexdigest()


def _summarize_distances(dists: Sequence[float]) -> dict[str, Any]:
    if len(dists) == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "n_pairs": 0,
        }
    arr = np.asarray(dists, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_pairs": int(arr.shape[0]),
    }


def _pairwise_within_l2(vectors: np.ndarray) -> tuple[list[float], dict[str, Any]]:
    n = int(vectors.shape[0])
    dists: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(float(np.linalg.norm(vectors[i] - vectors[j])))
    return dists, _summarize_distances(dists)


def _pairwise_between_l2(group_a: np.ndarray, group_b: np.ndarray) -> tuple[list[float], dict[str, Any]]:
    dists = [
        float(np.linalg.norm(group_a[i] - group_b[j]))
        for i in range(group_a.shape[0])
        for j in range(group_b.shape[0])
    ]
    return dists, _summarize_distances(dists)


def _compute_standardized_svd(
    weight_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize rows with the exact ``ConditionalWeightDiffusion._fit_subspace`` formula and run SVD."""
    w = np.asarray(weight_vectors, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError(f"weight_vectors must have shape (M >= 1, D >= 1), got {w.shape}.")
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("weight_vectors must contain only finite values.")

    w_mean = np.mean(w, axis=0)
    w_std_raw = np.std(w, axis=0, ddof=0)
    w_std = np.where(w_std_raw < _STD_EPS, 1.0, w_std_raw)
    w_norm = (w - w_mean[None, :]) / w_std[None, :]
    _, singular_values, vt = np.linalg.svd(w_norm, full_matrices=False)
    return w_mean, w_std, w_norm, singular_values, vt


def _svd_cumulative_variance(weight_vectors: np.ndarray) -> tuple[float, ...]:
    if int(weight_vectors.shape[0]) < 2:
        return (1.0,)
    _, _, _, singular_values, _ = _compute_standardized_svd(weight_vectors)
    energy = singular_values ** 2
    total = float(np.sum(energy))
    if total <= _NORM_EPS:
        return tuple(1.0 for _ in range(int(singular_values.shape[0])))
    cum = np.clip(np.cumsum(energy) / total, 0.0, 1.0)
    return tuple(float(v) for v in cum)


def _collect_alignment_stats(
    weights_by_domain: Mapping[str, np.ndarray],
    domain_order: Sequence[str],
) -> dict[str, Any]:
    within_by_domain: dict[str, dict[str, Any]] = {}
    all_within_dists: list[float] = []
    for dname in domain_order:
        dists, summary = _pairwise_within_l2(weights_by_domain[dname])
        within_by_domain[dname] = summary
        all_within_dists.extend(dists)

    between_by_pair: dict[str, dict[str, Any]] = {}
    all_between_dists: list[float] = []
    for idx_a in range(len(domain_order)):
        for idx_b in range(idx_a + 1, len(domain_order)):
            da = domain_order[idx_a]
            db = domain_order[idx_b]
            dists, summary = _pairwise_between_l2(weights_by_domain[da], weights_by_domain[db])
            between_by_pair[f"{da}__vs__{db}"] = summary
            all_between_dists.extend(dists)

    return {
        "within_domain_l2": within_by_domain,
        "combined_within_l2": _summarize_distances(all_within_dists),
        "between_domain_l2": between_by_pair,
        "combined_between_l2": _summarize_distances(all_between_dists),
    }


def _pack_domain_trunk_weights(
    models_by_domain: Mapping[str, Sequence[CanonicalTrunkModel]],
    domain_order: Sequence[str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    by_domain: dict[str, np.ndarray] = {}
    blocks: list[np.ndarray] = []
    for dname in domain_order:
        mat = np.stack(
            [m.pack_trunk_weights().astype(np.float64) for m in models_by_domain[dname]],
            axis=0,
        )
        by_domain[dname] = mat
        blocks.append(mat)
    combined = np.concatenate(blocks, axis=0)
    return by_domain, combined


def _copy_stats_plain(stats: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "within_domain_l2": {k: dict(v) for k, v in stats["within_domain_l2"].items()},
        "combined_within_l2": dict(stats["combined_within_l2"]),
        "between_domain_l2": {k: dict(v) for k, v in stats["between_domain_l2"].items()},
        "combined_between_l2": dict(stats["combined_between_l2"]),
    }


def _freeze_stats_mapping(stats: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(
        {
            "within_domain_l2": MappingProxyType(
                {k: MappingProxyType(dict(v)) for k, v in stats["within_domain_l2"].items()}
            ),
            "combined_within_l2": MappingProxyType(dict(stats["combined_within_l2"])),
            "between_domain_l2": MappingProxyType(
                {k: MappingProxyType(dict(v)) for k, v in stats["between_domain_l2"].items()}
            ),
            "combined_between_l2": MappingProxyType(dict(stats["combined_between_l2"])),
        }
    )


@dataclass(frozen=True)
class CanonicalAlignmentReport:
    """Frozen summary report produced by ``align_canonical_trunk_corpus``."""

    anchor_domain: str
    domain_names: tuple[str, ...]
    domain_counts: Mapping[str, int]
    representative_indices: Mapping[str, int]
    representative_ids: Mapping[str, str]
    trunk_chain: tuple[str, ...]
    full_chain: tuple[str, ...]
    n_total_models: int
    trunk_param_dim: int
    max_forward_discrepancy: float
    per_domain_max_forward_discrepancy: Mapping[str, float]
    before_stats: Mapping[str, Any]
    after_stats: Mapping[str, Any]
    svd_cumulative_variance_before: tuple[float, ...]
    svd_cumulative_variance_after: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable plain dictionary representation."""
        return {
            "anchor_domain": self.anchor_domain,
            "domain_names": list(self.domain_names),
            "domain_counts": dict(self.domain_counts),
            "representative_indices": dict(self.representative_indices),
            "representative_ids": dict(self.representative_ids),
            "trunk_chain": list(self.trunk_chain),
            "full_chain": list(self.full_chain),
            "n_total_models": self.n_total_models,
            "trunk_param_dim": self.trunk_param_dim,
            "max_forward_discrepancy": self.max_forward_discrepancy,
            "per_domain_max_forward_discrepancy": dict(self.per_domain_max_forward_discrepancy),
            "before": _copy_stats_plain(self.before_stats),
            "after": _copy_stats_plain(self.after_stats),
            "svd_cumulative_variance_before": list(self.svd_cumulative_variance_before),
            "svd_cumulative_variance_after": list(self.svd_cumulative_variance_after),
        }


def _model_param_device_dtype(model: CanonicalTrunkModel) -> tuple[torch.device, torch.dtype]:
    param = next(model.trunk.parameters())
    return param.device, param.dtype


def _forward_eval(model: CanonicalTrunkModel, x: torch.Tensor) -> torch.Tensor:
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            return model(x).detach().cpu().to(dtype=torch.float64).clone()
    finally:
        model.train(was_training)


def align_canonical_trunk_corpus(
    models_by_domain: Mapping[str, Sequence[CanonicalTrunkModel]],
    *,
    anchor_domain: str | None = None,
    max_iters: int = 15,
    probe_seed: int = 0,
    model_ids_by_domain: Mapping[str, Sequence[str]] | None = None,
) -> CanonicalAlignmentReport:
    """Align a multi-domain corpus of ``CanonicalTrunkModel`` instances in-place via two-stage Hungarian matching.

    Stage 1 (cross-domain): align each non-anchor domain's representative trunk
    ``models_by_domain[d][0].trunk`` to ``models_by_domain[anchor_domain][0].trunk``
    along ``trunk.linear_layer_chain``, leaving ``latent`` output rows invariant so
    each representative's forward pass with its own ``output_head`` is preserved.

    Stage 2 (within-domain): align ``models_by_domain[d][1:]`` to the aligned
    representative ``models_by_domain[d][0]`` along the full chain
    ``(*[f"trunk.{n}" for n in trunk.linear_layer_chain], "output_head.head")``.

    Verifies strict forward-pass preservation on deterministic probe inputs for
    every model and raises ``RuntimeError`` if ``max_abs_diff > 1e-4 + 1e-5 * max_ref_abs``.
    """
    if not isinstance(models_by_domain, Mapping) or len(models_by_domain) == 0:
        raise ValueError("models_by_domain must be a non-empty mapping of domain -> model sequence.")
    max_iters_val = _validate_positive_int(max_iters, "max_iters")
    probe_seed_val = _validate_int(probe_seed, "probe_seed")

    domain_order: list[str] = []
    validated_models: dict[str, list[CanonicalTrunkModel]] = {}
    ref_trunk_cfg: CanonicalTrunkConfig | None = None
    domain_counts: dict[str, int] = {}

    for raw_domain, seq in models_by_domain.items():
        dname = _validate_non_empty_str(raw_domain, "models_by_domain key")
        if isinstance(seq, (str, bytes, bytearray, Mapping)) or not isinstance(seq, Sequence):
            raise ValueError(f"models_by_domain[{dname!r}] must be a non-empty sequence of models.")
        if len(seq) == 0:
            raise ValueError(f"models_by_domain[{dname!r}] must not be empty.")

        domain_list: list[CanonicalTrunkModel] = []
        expected_out_dim: int | None = None
        for idx, model in enumerate(seq):
            if not isinstance(model, CanonicalTrunkModel):
                raise ValueError(
                    f"models_by_domain[{dname!r}][{idx}] must be a CanonicalTrunkModel "
                    f"(got {type(model).__name__})."
                )
            if ref_trunk_cfg is None:
                ref_trunk_cfg = model.trunk.config
            elif model.trunk.config != ref_trunk_cfg:
                raise ValueError(
                    f"CanonicalTrunkConfig mismatch at models_by_domain[{dname!r}][{idx}]: "
                    f"expected {ref_trunk_cfg}, got {model.trunk.config}."
                )
            out_dim = int(model.output_head.output_dim)
            if expected_out_dim is None:
                expected_out_dim = out_dim
            elif out_dim != expected_out_dim:
                raise ValueError(
                    f"OutputHead output_dim mismatch within domain {dname!r} at index {idx}: "
                    f"expected {expected_out_dim}, got {out_dim}."
                )
            domain_list.append(model)

        domain_order.append(dname)
        validated_models[dname] = domain_list
        domain_counts[dname] = len(domain_list)

    if anchor_domain is None:
        resolved_anchor = domain_order[0]
    else:
        resolved_anchor = _validate_non_empty_str(anchor_domain, "anchor_domain")
        if resolved_anchor not in validated_models:
            raise ValueError(
                f"anchor_domain {resolved_anchor!r} is not present in models_by_domain "
                f"(available={domain_order})."
            )

    rep_indices: dict[str, int] = {}
    rep_ids: dict[str, str] = {}
    if model_ids_by_domain is not None and not isinstance(model_ids_by_domain, Mapping):
        raise ValueError("model_ids_by_domain must be a mapping or None.")
    for dname in domain_order:
        rep_indices[dname] = 0
        if model_ids_by_domain is not None and dname in model_ids_by_domain:
            id_seq = model_ids_by_domain[dname]
            if isinstance(id_seq, (str, bytes, bytearray, Mapping)) or not isinstance(id_seq, Sequence):
                raise ValueError(f"model_ids_by_domain[{dname!r}] must be a sequence of strings.")
            if len(id_seq) != domain_counts[dname]:
                raise ValueError(
                    f"model_ids_by_domain[{dname!r}] length ({len(id_seq)}) must match "
                    f"model count ({domain_counts[dname]})."
                )
            rep_ids[dname] = _validate_non_empty_str(id_seq[0], f"model_ids_by_domain[{dname!r}][0]")
        else:
            rep_ids[dname] = f"{dname}[0]"

    ref_0 = validated_models[resolved_anchor][0]
    trunk_chain = tuple(ref_0.trunk.linear_layer_chain)
    full_chain = tuple(f"trunk.{lname}" for lname in trunk_chain) + ("output_head.head",)

    # Snapshot pre-alignment trunk weights and forward-pass outputs.
    before_by_domain, before_combined = _pack_domain_trunk_weights(validated_models, domain_order)
    before_stats = _collect_alignment_stats(before_by_domain, domain_order)
    svd_before = _svd_cumulative_variance(before_combined)

    probe_inputs_by_model: dict[tuple[str, int], torch.Tensor] = {}
    outputs_before: dict[tuple[str, int], torch.Tensor] = {}
    model_counter = 0
    for dname in domain_order:
        for idx, model in enumerate(validated_models[dname]):
            device, dtype = _model_param_device_dtype(model)
            gen = torch.Generator(device="cpu").manual_seed(probe_seed_val + model_counter)
            probe_x = torch.randn(
                (_PROBE_BATCH_SIZE, int(model.input_adapter.input_dim)),
                dtype=torch.float32,
                generator=gen,
            ).to(device=device, dtype=dtype)
            probe_inputs_by_model[(dname, idx)] = probe_x
            outputs_before[(dname, idx)] = _forward_eval(model, probe_x)
            model_counter += 1

    # Stage 1: Cross-domain representative trunk alignment (latent output rows stay fixed).
    for dname in domain_order:
        if dname == resolved_anchor:
            continue
        ref_d = validated_models[dname][0]
        align_mlp_to_reference(
            ref_d.trunk,
            ref_0.trunk,
            trunk_chain,
            probe_inputs=None,
            max_iters=max_iters_val,
        )

    # Stage 2: Within-domain full-chain alignment (aligns latent output rows + head input columns).
    for dname in domain_order:
        ref_d = validated_models[dname][0]
        for model in validated_models[dname][1:]:
            align_mlp_to_reference(
                model,
                ref_d,
                full_chain,
                probe_inputs=None,
                max_iters=max_iters_val,
            )

    # Verify strict forward-pass preservation across every model.
    max_fwd_disc = 0.0
    per_domain_max_disc: dict[str, float] = {}
    for dname in domain_order:
        dom_max = 0.0
        for idx, model in enumerate(validated_models[dname]):
            out_after = _forward_eval(model, probe_inputs_by_model[(dname, idx)])
            out_before = outputs_before[(dname, idx)]
            diff = float(torch.max(torch.abs(out_after - out_before)).item())
            ref_scale = float(torch.max(torch.abs(out_before)).item())
            tol = _FORWARD_TOL + _FORWARD_RTOL * ref_scale
            if not math.isfinite(diff) or diff > tol:
                raise RuntimeError(
                    f"Forward-pass discrepancy exceeded {tol:.1e} (atol={_FORWARD_TOL:.1e}, "
                    f"rtol={_FORWARD_RTOL:.1e}, ref_scale={ref_scale:.3e}) after alignment "
                    f"for domain={dname!r}, model_idx={idx}: max_abs_diff={diff:.3e}."
                )
            if diff > dom_max:
                dom_max = diff
            if diff > max_fwd_disc:
                max_fwd_disc = diff
        per_domain_max_disc[dname] = dom_max

    after_by_domain, after_combined = _pack_domain_trunk_weights(validated_models, domain_order)
    after_stats = _collect_alignment_stats(after_by_domain, domain_order)
    svd_after = _svd_cumulative_variance(after_combined)

    return CanonicalAlignmentReport(
        anchor_domain=resolved_anchor,
        domain_names=tuple(domain_order),
        domain_counts=MappingProxyType(domain_counts),
        representative_indices=MappingProxyType(rep_indices),
        representative_ids=MappingProxyType(rep_ids),
        trunk_chain=trunk_chain,
        full_chain=full_chain,
        n_total_models=int(after_combined.shape[0]),
        trunk_param_dim=int(after_combined.shape[1]),
        max_forward_discrepancy=max_fwd_disc,
        per_domain_max_forward_discrepancy=MappingProxyType(per_domain_max_disc),
        before_stats=_freeze_stats_mapping(before_stats),
        after_stats=_freeze_stats_mapping(after_stats),
        svd_cumulative_variance_before=svd_before,
        svd_cumulative_variance_after=svd_after,
    )


def evaluate_svd_reconstruction_ceiling(
    aligned_trunk_weights: np.ndarray,
    latent_dims: Sequence[int],
) -> dict[int, dict[str, Any]]:
    """Evaluate truncated-SVD reconstruction fidelity using ``ConditionalWeightDiffusion`` equations.

    Applies the exact standardization, truncated-SVD projection, isotropic RMS
    latent scaling, ``float32`` latent/statistics casting, and inverse transform
    used by ``ConditionalWeightDiffusion._fit_subspace`` and ``_decode_latent``.
    """
    w = np.asarray(aligned_trunk_weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 2 or w.shape[1] < 1:
        raise ValueError(
            f"aligned_trunk_weights must have shape (M >= 2, D >= 1), got {w.shape}."
        )
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("aligned_trunk_weights must contain only finite values.")

    if isinstance(latent_dims, (str, bytes, bytearray, Mapping)) or not isinstance(latent_dims, Sequence):
        raise ValueError("latent_dims must be a non-empty sequence of positive integers.")
    if len(latent_dims) == 0:
        raise ValueError("latent_dims must not be empty.")
    validated_dims = [_validate_positive_int(d, f"latent_dims[{idx}]") for idx, d in enumerate(latent_dims)]

    n_samples, raw_dim = int(w.shape[0]), int(w.shape[1])
    w_mean, w_std, w_norm, singular_values, vt = _compute_standardized_svd(w)
    w_mean_f32 = w_mean.astype(np.float32)
    w_std_f32 = w_std.astype(np.float32)
    total_energy = float(np.sum(singular_values ** 2))
    row_norms = np.linalg.norm(w, axis=1)

    results: dict[int, dict[str, Any]] = {}
    for req_dim in validated_dims:
        eff_dim = max(1, min(req_dim, n_samples - 1, raw_dim))
        components = vt[:eff_dim, :]  # (eff_dim, D)
        kept_energy = float(np.sum(singular_values[:eff_dim] ** 2))
        explained_var = float(kept_energy / total_energy) if total_energy > _NORM_EPS else 1.0
        explained_var = float(np.clip(explained_var, 0.0, 1.0))

        z_raw = w_norm @ components.T  # (M, d)
        z_mean = np.mean(z_raw, axis=0)
        z_centered = z_raw - z_mean[None, :]
        rms = float(np.sqrt(np.mean(z_centered ** 2)))
        scale_val = rms if rms >= _STD_EPS else 1.0
        z_std_f32 = np.full(eff_dim, scale_val, dtype=np.float32)
        z_mean_f32 = z_mean.astype(np.float32)
        components_f32 = components.astype(np.float32)
        z_norm = (z_centered / scale_val).astype(np.float32)

        # Exact _decode_latent inverse reconstruction path.
        z_rec = z_norm.astype(np.float64) * z_std_f32[None, :].astype(np.float64) + (
            z_mean_f32[None, :].astype(np.float64)
        )
        w_norm_hat = z_rec @ components_f32.astype(np.float64)
        w_hat_f32 = (
            w_norm_hat * w_std_f32[None, :].astype(np.float64) + w_mean_f32[None, :].astype(np.float64)
        ).astype(np.float32)

        diff_norms = np.linalg.norm(w_hat_f32.astype(np.float64) - w, axis=1)
        rel_errors = np.where(
            row_norms > _NORM_EPS,
            diff_norms / np.maximum(row_norms, _NORM_EPS),
            diff_norms,
        )
        results[req_dim] = {
            "requested_latent_dim": req_dim,
            "effective_latent_dim": eff_dim,
            "explained_variance_ratio": explained_var,
            "per_sample_rel_l2_error": [float(v) for v in rel_errors],
            "mean_rel_l2_error": float(np.mean(rel_errors)),
            "max_rel_l2_error": float(np.max(rel_errors)),
            "reconstructed_weights": w_hat_f32,
        }
    return results

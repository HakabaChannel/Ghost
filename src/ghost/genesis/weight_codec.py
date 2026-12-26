"""Generic model weight codec, exact NumPy Hungarian solver, and canonical MLP neuron alignment (M7C-1, R7C1-2).

Invariants
----------
- Pure standard library + ``numpy`` + ``torch`` (ZERO ``scipy`` or ``ghost.worlds`` imports).
- Dynamic weight manifest built from ``model.named_parameters()`` without hardcoding layer names.
- Exact O(N^3) Hungarian linear sum assignment solver (no greedy approximations).
- Canonical MLP neuron alignment preserves forward-pass outputs strictly (``< 1e-5``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn


@dataclass(frozen=True)
class ParamSpec:
    """JSON-serializable specification of a single parameter tensor slice in a flat weight vector."""

    name: str
    shape: tuple[int, ...]
    numel: int
    offset: int
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ParamSpec.name must be a non-empty string.")
        if not isinstance(self.shape, tuple) or any(
            isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) <= 0
            for d in self.shape
        ):
            raise ValueError(f"ParamSpec.shape must be a tuple of positive ints (got {self.shape!r}).")
        shape_tuple = tuple(int(d) for d in self.shape)
        object.__setattr__(self, "shape", shape_tuple)

        expected_numel = 1
        for dim in shape_tuple:
            expected_numel *= dim
        if isinstance(self.numel, bool) or not isinstance(self.numel, (int, np.integer)):
            raise ValueError(f"ParamSpec.numel must be an integer (got {self.numel!r}).")
        numel_val = int(self.numel)
        if numel_val != expected_numel:
            raise ValueError(
                f"ParamSpec.numel ({numel_val}) must equal product of shape {shape_tuple} ({expected_numel})."
            )
        object.__setattr__(self, "numel", numel_val)

        if isinstance(self.offset, bool) or not isinstance(self.offset, (int, np.integer)) or int(self.offset) < 0:
            raise ValueError(f"ParamSpec.offset must be a non-negative integer (got {self.offset!r}).")
        object.__setattr__(self, "offset", int(self.offset))

        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError("ParamSpec.dtype must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "numel": self.numel,
            "offset": self.offset,
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ParamSpec:
        if not isinstance(payload, Mapping):
            raise ValueError("ParamSpec payload must be a mapping.")
        for key in ("name", "shape", "numel", "offset"):
            if key not in payload:
                raise ValueError(f"Missing required ParamSpec field: {key!r}.")
        return cls(
            name=str(payload["name"]),
            shape=tuple(int(d) for d in payload["shape"]),
            numel=int(payload["numel"]),
            offset=int(payload["offset"]),
            dtype=str(payload.get("dtype", "float32")),
        )


@dataclass(frozen=True)
class WeightManifest:
    """Frozen, JSON-serializable manifest describing how module parameters map to a 1D vector."""

    specs: tuple[ParamSpec, ...]
    total_params: int

    def __post_init__(self) -> None:
        if not isinstance(self.specs, tuple) or len(self.specs) == 0:
            raise ValueError("WeightManifest.specs must be a non-empty tuple of ParamSpec.")
        seen: set[str] = set()
        cursor = 0
        for idx, spec in enumerate(self.specs):
            if not isinstance(spec, ParamSpec):
                raise ValueError(f"specs[{idx}] must be a ParamSpec instance.")
            if spec.name in seen:
                raise ValueError(f"Duplicate parameter name in WeightManifest: {spec.name!r}.")
            seen.add(spec.name)
            if spec.offset != cursor:
                raise ValueError(
                    f"Non-contiguous offset for {spec.name!r}: expected {cursor}, got {spec.offset}."
                )
            cursor += spec.numel
        if isinstance(self.total_params, bool) or not isinstance(self.total_params, (int, np.integer)):
            raise ValueError("total_params must be an integer.")
        total_val = int(self.total_params)
        if total_val != cursor:
            raise ValueError(
                f"total_params ({total_val}) must equal sum of spec numels ({cursor})."
            )
        object.__setattr__(self, "total_params", total_val)

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "specs": [spec.to_dict() for spec in self.specs],
            "total_params": self.total_params,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WeightManifest:
        if not isinstance(payload, Mapping):
            raise ValueError("WeightManifest payload must be a mapping.")
        if "specs" not in payload or "total_params" not in payload:
            raise ValueError("WeightManifest payload must contain 'specs' and 'total_params'.")
        specs = tuple(ParamSpec.from_dict(item) for item in payload["specs"])
        return cls(specs=specs, total_params=int(payload["total_params"]))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> WeightManifest:
        return cls.from_dict(json.loads(raw_json))


def build_weight_manifest(
    model: nn.Module,
    param_names: Sequence[str] | None = None,
) -> WeightManifest:
    """Dynamically build a ``WeightManifest`` from ``model.named_parameters()``.

    Buffers (such as ``input_mean`` / ``input_std``) are never included.
    When ``param_names is None``, all parameters with ``requires_grad=True`` are included.
    """
    if not isinstance(model, nn.Module):
        raise ValueError("model must be a torch.nn.Module instance.")

    named_params = dict(model.named_parameters())
    if param_names is None:
        selected_names = [name for name, param in model.named_parameters() if param.requires_grad]
    else:
        if isinstance(param_names, str) or not isinstance(param_names, Sequence):
            raise ValueError("param_names must be a sequence of parameter names or None.")
        selected_names = list(param_names)
        if len(set(selected_names)) != len(selected_names):
            raise ValueError("param_names must not contain duplicate entries.")
        missing = [name for name in selected_names if name not in named_params]
        if missing:
            raise ValueError(f"Unknown parameter name(s) not in model.named_parameters(): {missing}.")

    if len(selected_names) == 0:
        raise ValueError("No parameters selected for WeightManifest.")

    specs: list[ParamSpec] = []
    offset = 0
    for name in selected_names:
        param = named_params[name]
        shape = tuple(int(d) for d in param.shape)
        numel = int(param.numel())
        dtype_str = str(param.dtype).replace("torch.", "")
        specs.append(
            ParamSpec(
                name=name,
                shape=shape,
                numel=numel,
                offset=offset,
                dtype=dtype_str,
            )
        )
        offset += numel
    return WeightManifest(specs=tuple(specs), total_params=offset)


def pack_model_weights(model: nn.Module, manifest: WeightManifest) -> np.ndarray:
    """Pack selected ``model`` parameters into a contiguous 1D ``np.float32`` vector."""
    if not isinstance(model, nn.Module):
        raise ValueError("model must be a torch.nn.Module instance.")
    if not isinstance(manifest, WeightManifest):
        raise ValueError("manifest must be a WeightManifest instance.")

    named_params = dict(model.named_parameters())
    out = np.empty(manifest.total_params, dtype=np.float32)
    for spec in manifest.specs:
        if spec.name not in named_params:
            raise ValueError(f"Model is missing parameter {spec.name!r} required by manifest.")
        param = named_params[spec.name]
        if tuple(int(d) for d in param.shape) != spec.shape:
            raise ValueError(
                f"Shape mismatch for parameter {spec.name!r}: "
                f"manifest expects {spec.shape}, model has {tuple(param.shape)}."
            )
        arr = param.detach().cpu().to(dtype=torch.float32).contiguous().numpy().reshape(-1)
        out[spec.offset : spec.offset + spec.numel] = arr
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Packed model weights contain non-finite values.")
    return out


def unpack_model_weights(
    model: nn.Module,
    flat_weights: np.ndarray,
    manifest: WeightManifest,
) -> None:
    """Unpack a 1D flat weight vector into ``model`` parameters in-place under ``torch.no_grad()``."""
    if not isinstance(model, nn.Module):
        raise ValueError("model must be a torch.nn.Module instance.")
    if not isinstance(manifest, WeightManifest):
        raise ValueError("manifest must be a WeightManifest instance.")

    vec = np.asarray(flat_weights, dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != manifest.total_params:
        raise ValueError(
            f"flat_weights must have shape ({manifest.total_params},), got {vec.shape}."
        )
    if not bool(np.all(np.isfinite(vec))):
        raise ValueError("flat_weights must contain only finite values.")

    named_params = dict(model.named_parameters())
    for spec in manifest.specs:
        if spec.name not in named_params:
            raise ValueError(f"Model is missing parameter {spec.name!r} required by manifest.")
        param = named_params[spec.name]
        if tuple(int(d) for d in param.shape) != spec.shape:
            raise ValueError(
                f"Shape mismatch for parameter {spec.name!r}: "
                f"manifest expects {spec.shape}, model has {tuple(param.shape)}."
            )

    with torch.no_grad():
        for spec in manifest.specs:
            param = named_params[spec.name]
            chunk = vec[spec.offset : spec.offset + spec.numel].reshape(spec.shape)
            tensor = torch.from_numpy(np.array(chunk, dtype=np.float32, copy=True))
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))


def solve_linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve the minimum-cost linear sum assignment problem exactly in pure NumPy (O(N^3)).

    Implements the classical potential-based Hungarian algorithm (Kuhn-Munkres /
    Jonker-Volgenant shortest-augmenting-path formulation) supporting both square
    and rectangular cost matrices of arbitrary real finite values.

    Returns
    -------
    row_ind, col_ind : tuple[np.ndarray, np.ndarray]
        1D ``int64`` index arrays of length ``min(n_rows, n_cols)`` with ``row_ind``
        sorted in ascending order such that ``cost_matrix[row_ind, col_ind].sum()``
        is globally minimal.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost_matrix must be 2-dimensional, got shape {cost.shape}.")
    if cost.shape[0] == 0 or cost.shape[1] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not bool(np.all(np.isfinite(cost))):
        raise ValueError("cost_matrix must contain only finite numeric values.")

    transposed = False
    if cost.shape[0] > cost.shape[1]:
        cost = cost.T
        transposed = True

    n_rows, n_cols = cost.shape  # n_rows <= n_cols
    # 1-indexed arrays for shortest augmenting path Hungarian algorithm.
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = int(p[j0])
            row_cost = cost[i0 - 1]

            unused_mask = ~used[1:]
            reduced = row_cost - u[i0] - v[1:]
            improved = unused_mask & (reduced < minv[1:])
            if bool(np.any(improved)):
                improved_cols = np.flatnonzero(improved) + 1
                minv[improved_cols] = reduced[improved]
                way[improved_cols] = j0

            unused_cols = np.flatnonzero(unused_mask) + 1
            best_idx = int(np.argmin(minv[unused_cols]))
            j1 = int(unused_cols[best_idx])
            delta = float(minv[j1])

            used_cols = np.flatnonzero(used)
            u[p[used_cols]] += delta
            v[used_cols] -= delta
            minv[unused_cols] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    row_ind = np.arange(n_rows, dtype=np.int64)
    col_ind = row_to_col

    if transposed:
        order = np.argsort(col_ind)
        return col_ind[order], row_ind[order]
    return row_ind, col_ind


def _validate_linear_chain(
    target_model: nn.Module,
    reference_model: nn.Module,
    linear_layer_chain: Sequence[str],
) -> list[tuple[str, nn.Linear, nn.Linear]]:
    if isinstance(linear_layer_chain, str) or not isinstance(linear_layer_chain, Sequence):
        raise ValueError("linear_layer_chain must be a sequence of nn.Linear module names.")
    names = list(linear_layer_chain)
    if len(names) < 2:
        raise ValueError("linear_layer_chain must contain at least 2 consecutive nn.Linear layers.")
    if len(set(names)) != len(names):
        raise ValueError("linear_layer_chain must not contain duplicate layer names.")

    pairs: list[tuple[str, nn.Linear, nn.Linear]] = []
    for name in names:
        try:
            tgt_mod = target_model.get_submodule(name)
            ref_mod = reference_model.get_submodule(name)
        except AttributeError as exc:
            raise ValueError(f"Layer {name!r} not found in model: {exc}") from exc
        if not isinstance(tgt_mod, nn.Linear) or not isinstance(ref_mod, nn.Linear):
            raise ValueError(
                f"Layer {name!r} must be nn.Linear in both target_model and reference_model."
            )
        if (
            tgt_mod.in_features != ref_mod.in_features
            or tgt_mod.out_features != ref_mod.out_features
            or (tgt_mod.bias is None) != (ref_mod.bias is None)
        ):
            raise ValueError(
                f"Layer {name!r} shape/bias mismatch between target_model and reference_model."
            )
        pairs.append((name, tgt_mod, ref_mod))

    for idx in range(len(pairs) - 1):
        curr_name, curr_mod, _ = pairs[idx]
        next_name, next_mod, _ = pairs[idx + 1]
        if curr_mod.out_features != next_mod.in_features:
            raise ValueError(
                f"Incompatible chain dimensions between {curr_name!r} "
                f"(out={curr_mod.out_features}) and {next_name!r} (in={next_mod.in_features})."
            )
    return pairs


def _collect_linear_outputs(
    model: nn.Module,
    layer_names: Sequence[str],
    probe_inputs: torch.Tensor,
) -> dict[str, np.ndarray]:
    """Capture outputs of the specified linear layers via temporary forward hooks."""
    captured: dict[str, np.ndarray] = {}
    handles = []

    def _make_hook(lname: str):
        def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            arr = out.detach().cpu().to(dtype=torch.float64).numpy()
            if arr.ndim > 2:
                arr = arr.reshape(-1, arr.shape[-1])
            captured[lname] = arr

        return _hook

    for lname in layer_names:
        handles.append(model.get_submodule(lname).register_forward_hook(_make_hook(lname)))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            _ = model(probe_inputs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    for lname in layer_names:
        if lname not in captured:
            raise RuntimeError(
                f"Forward pass did not execute layer {lname!r}; cannot compute activation matching."
            )
    return captured


def _compute_activation_alignment_perms(
    target_model: nn.Module,
    reference_model: nn.Module,
    hidden_layer_names: Sequence[str],
    probe_inputs: torch.Tensor,
) -> list[np.ndarray]:
    """Compute per-hidden-layer optimal neuron permutations via activation correlation matching."""
    ref_acts = _collect_linear_outputs(reference_model, hidden_layer_names, probe_inputs)
    tgt_acts = _collect_linear_outputs(target_model, hidden_layer_names, probe_inputs)

    perms: list[np.ndarray] = []
    for lname in hidden_layer_names:
        a_ref = ref_acts[lname]  # (N, D)
        a_tgt = tgt_acts[lname]  # (N, D)
        a_ref_c = a_ref - np.mean(a_ref, axis=0, keepdims=True)
        a_tgt_c = a_tgt - np.mean(a_tgt, axis=0, keepdims=True)
        ref_norm = np.linalg.norm(a_ref_c, axis=0, keepdims=True)
        tgt_norm = np.linalg.norm(a_tgt_c, axis=0, keepdims=True)
        ref_unit = np.where(ref_norm > 1e-12, a_ref_c / np.maximum(ref_norm, 1e-12), 0.0)
        tgt_unit = np.where(tgt_norm > 1e-12, a_tgt_c / np.maximum(tgt_norm, 1e-12), 0.0)

        # Combine centered correlation with raw inner-product scale to break ties cleanly.
        corr_sim = ref_unit.T @ tgt_unit
        dot_sim = (a_ref.T @ a_tgt) / float(max(a_ref.shape[0], 1))
        sim = corr_sim + 1e-3 * dot_sim
        _, col_ind = solve_linear_sum_assignment(-sim)
        perms.append(col_ind)
    return perms


def _compute_weight_matching_perms(
    pairs: list[tuple[str, nn.Linear, nn.Linear]],
    max_iters: int,
) -> list[np.ndarray]:
    """Compute canonical neuron permutations via Git Re-Basin coordinate-ascent weight matching."""
    n_layers = len(pairs)
    n_hidden = n_layers - 1

    ref_w = [
        ref_mod.weight.detach().cpu().to(dtype=torch.float64).numpy()
        for _, _, ref_mod in pairs
    ]
    ref_b = [
        None
        if ref_mod.bias is None
        else ref_mod.bias.detach().cpu().to(dtype=torch.float64).numpy()
        for _, _, ref_mod in pairs
    ]
    tgt_w = [
        tgt_mod.weight.detach().cpu().to(dtype=torch.float64).numpy()
        for _, tgt_mod, _ in pairs
    ]
    tgt_b = [
        None
        if tgt_mod.bias is None
        else tgt_mod.bias.detach().cpu().to(dtype=torch.float64).numpy()
        for _, tgt_mod, _ in pairs
    ]

    perms: list[np.ndarray] = [
        np.arange(ref_w[idx].shape[0], dtype=np.int64) for idx in range(n_hidden)
    ]

    for _ in range(max_iters):
        changed = False
        for idx in range(n_hidden):
            # Current layer l weight with its input columns already permuted by perms[idx - 1].
            w_tgt_l = tgt_w[idx] if idx == 0 else tgt_w[idx][:, perms[idx - 1]]
            sim = ref_w[idx] @ w_tgt_l.T
            if ref_b[idx] is not None and tgt_b[idx] is not None:
                sim = sim + np.outer(ref_b[idx], tgt_b[idx])

            # Next layer l+1 weight with its output rows already permuted by perms[idx + 1].
            w_tgt_next = (
                tgt_w[idx + 1]
                if idx + 1 == n_hidden
                else tgt_w[idx + 1][perms[idx + 1], :]
            )
            sim = sim + ref_w[idx + 1].T @ w_tgt_next

            _, new_perm = solve_linear_sum_assignment(-sim)
            if not np.array_equal(new_perm, perms[idx]):
                perms[idx] = new_perm
                changed = True
        if not changed:
            break

    return perms


def align_mlp_state_dict_to_reference(
    target_model: nn.Module,
    reference_model: nn.Module,
    linear_layer_chain: Sequence[str],
    *,
    probe_inputs: torch.Tensor | None = None,
    max_iters: int = 10,
) -> dict[str, torch.Tensor]:
    """Align hidden-layer neuron order of ``target_model`` to ``reference_model`` (Git Re-Basin).

    Simultaneously permutes outgoing rows/biases of layer ``l`` and incoming columns
    of layer ``l + 1`` by the same exact Hungarian permutation ``P_l``, preserving
    the forward-pass function strictly while collapsing permutation symmetries.
    """
    if not isinstance(target_model, nn.Module) or not isinstance(reference_model, nn.Module):
        raise ValueError("target_model and reference_model must be torch.nn.Module instances.")
    if isinstance(max_iters, bool) or not isinstance(max_iters, (int, np.integer)) or int(max_iters) <= 0:
        raise ValueError(f"max_iters must be a positive integer (got {max_iters!r}).")

    pairs = _validate_linear_chain(target_model, reference_model, linear_layer_chain)
    hidden_names = [name for name, _, _ in pairs[:-1]]

    if probe_inputs is not None:
        if not isinstance(probe_inputs, torch.Tensor):
            raise ValueError("probe_inputs must be a torch.Tensor or None.")
        perms = _compute_activation_alignment_perms(
            target_model, reference_model, hidden_names, probe_inputs
        )
    else:
        perms = _compute_weight_matching_perms(pairs, int(max_iters))

    aligned_state: dict[str, torch.Tensor] = {
        k: v.detach().clone() for k, v in target_model.state_dict().items()
    }

    n_layers = len(pairs)
    for idx, (layer_name, tgt_mod, _) in enumerate(pairs):
        w_key = f"{layer_name}.weight"
        b_key = f"{layer_name}.bias"
        w = aligned_state[w_key]

        if idx > 0:
            prev_perm = torch.as_tensor(perms[idx - 1], dtype=torch.long, device=w.device)
            w = w.index_select(1, prev_perm)
        if idx < n_layers - 1:
            curr_perm = torch.as_tensor(perms[idx], dtype=torch.long, device=w.device)
            w = w.index_select(0, curr_perm)
            if tgt_mod.bias is not None and b_key in aligned_state:
                aligned_state[b_key] = aligned_state[b_key].index_select(0, curr_perm)

        aligned_state[w_key] = w.contiguous()

    return aligned_state


def align_mlp_to_reference(
    target_model: nn.Module,
    reference_model: nn.Module,
    linear_layer_chain: Sequence[str],
    *,
    probe_inputs: torch.Tensor | None = None,
    max_iters: int = 10,
) -> dict[str, torch.Tensor]:
    """Align ``target_model`` in-place to ``reference_model`` and return the aligned state_dict."""
    aligned_state = align_mlp_state_dict_to_reference(
        target_model,
        reference_model,
        linear_layer_chain,
        probe_inputs=probe_inputs,
        max_iters=max_iters,
    )
    target_model.load_state_dict(aligned_state, strict=True)
    return aligned_state


# ---------------------------------------------------------------------------
# Canonical Trunk + Thin InputAdapter / OutputHead contract & safetensors I/O
# ---------------------------------------------------------------------------

_ALLOWED_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
}
_ALLOWED_TASK_TYPES: frozenset[str] = frozenset({"regression", "classification"})
_TRUNK_SAFETENSORS_FORMAT = "ghost_canonical_trunk_safetensors_v1"
_MODEL_SAFETENSORS_FORMAT = "ghost_canonical_model_safetensors_v1"


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer (got {value!r}).")
    ival = int(value)
    if ival <= 0:
        raise ValueError(f"{name} must be > 0 (got {ival}).")
    return ival


def _validate_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool (got {value!r}).")
    return value


def _validate_activation(value: Any, name: str = "activation", *, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be one of {sorted(_ALLOWED_ACTIVATIONS)}, got None.")
    if not isinstance(value, str) or value not in _ALLOWED_ACTIVATIONS:
        raise ValueError(
            f"{name} must be one of {sorted(_ALLOWED_ACTIVATIONS)} (got {value!r})."
        )
    return value


def _make_activation(name: str) -> nn.Module:
    return _ALLOWED_ACTIVATIONS[name]()


def _validate_task_type(value: Any, name: str = "task_type") -> str:
    if not isinstance(value, str) or value not in _ALLOWED_TASK_TYPES:
        raise ValueError(f"{name} must be one of {sorted(_ALLOWED_TASK_TYPES)} (got {value!r}).")
    return value


def _validate_hidden_dims(value: Any, name: str = "hidden_dims") -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a non-empty sequence of positive integers (got {value!r}).")
    dims = tuple(_validate_positive_int(d, f"{name}[{idx}]") for idx, d in enumerate(value))
    if len(dims) == 0:
        raise ValueError(f"{name} must contain at least one positive integer.")
    return dims


def _validate_stats_pair(
    mean: Any,
    std: Any,
    expected_dim: int,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _to_1d_f32(val: Any, stat_name: str, *, require_positive: bool) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            if val.dtype == torch.bool or val.is_complex():
                raise ValueError(f"{label}_{stat_name} must be real-valued numeric (got dtype {val.dtype}).")
            arr64 = val.detach().cpu().to(dtype=torch.float64).numpy()
        else:
            raw = np.asarray(val)
            if (
                raw.dtype == np.bool_
                or np.iscomplexobj(raw)
                or not np.issubdtype(raw.dtype, np.number)
            ):
                raise ValueError(
                    f"{label}_{stat_name} must be real-valued numeric (got dtype {raw.dtype})."
                )
            arr64 = raw.astype(np.float64, copy=False)
        if arr64.ndim != 1 or arr64.shape != (expected_dim,):
            raise ValueError(
                f"{label}_{stat_name} must have shape ({expected_dim},), got {arr64.shape}."
            )
        if not bool(np.all(np.isfinite(arr64))):
            raise ValueError(f"{label}_{stat_name} must contain only finite values.")
        if require_positive and not bool(np.all(arr64 > 0.0)):
            raise ValueError(f"{label}_{stat_name} must contain strictly positive values.")
        arr32 = arr64.astype(np.float32)
        if not bool(np.all(np.isfinite(arr32))):
            raise ValueError(f"{label}_{stat_name} overflows float32.")
        if require_positive and not bool(np.all(arr32 > 0.0)):
            raise ValueError(f"{label}_{stat_name} underflows to non-positive in float32.")
        return torch.from_numpy(np.array(arr32, dtype=np.float32, copy=True))

    return (
        _to_1d_f32(mean, "mean", require_positive=False),
        _to_1d_f32(std, "std", require_positive=True),
    )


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


def _validate_user_metadata(metadata: Mapping[str, Any] | None) -> str:
    if metadata is None:
        return "{}"
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping or None.")
    for key in metadata.keys():
        if not isinstance(key, str):
            raise ValueError(f"metadata keys must be strings (got {key!r}).")
    try:
        return json.dumps(dict(metadata), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata must be strictly JSON-serializable without NaN/Inf: {exc}") from exc


def _require_exact_keys(
    mapping: Mapping[str, Any],
    expected_keys: set[str],
    label: str,
) -> None:
    actual_keys = set(mapping.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(f"{label} key mismatch: missing={missing}, extra={extra}.")


def _prepare_safetensors_dict(
    state_dict: Mapping[str, torch.Tensor],
    label: str,
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"State entry {key!r} in {label} must be a torch.Tensor.")
        tensor = val.detach().cpu().contiguous().clone()
        if tensor.is_floating_point() or tensor.is_complex():
            if not bool(torch.all(torch.isfinite(tensor)).item()):
                raise ValueError(f"Tensor {key!r} in {label} contains non-finite values.")
        tensors[key] = tensor
    return tensors


def _load_validated_state_dict(
    handle: Any,
    expected_state_dict: Mapping[str, torch.Tensor],
    label: str,
    *,
    strict_positive_keys: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    actual_keys = set(handle.keys())
    expected_keys = set(expected_state_dict.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(f"{label} tensor key mismatch: missing={missing}, extra={extra}.")

    loaded: dict[str, torch.Tensor] = {}
    for key, ref_tensor in expected_state_dict.items():
        tensor = handle.get_tensor(key)
        expected_shape = tuple(int(d) for d in ref_tensor.shape)
        actual_shape = tuple(int(d) for d in tensor.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"{label} shape mismatch for {key!r}: expected {expected_shape}, got {actual_shape}."
            )
        if tensor.dtype != ref_tensor.dtype:
            raise ValueError(
                f"{label} dtype mismatch for {key!r}: expected {ref_tensor.dtype}, got {tensor.dtype}."
            )
        if tensor.is_floating_point() or tensor.is_complex():
            if not bool(torch.all(torch.isfinite(tensor)).item()):
                raise ValueError(f"{label} tensor {key!r} contains non-finite values.")
        if key in strict_positive_keys:
            if not bool(torch.all(tensor > 0.0).item()):
                raise ValueError(f"{label} tensor {key!r} must contain strictly positive values.")
        loaded[key] = tensor.detach().cpu().contiguous().clone()
    return loaded


@dataclass(frozen=True)
class CanonicalTrunkConfig:
    """Frozen, domain-agnostic configuration for ``CanonicalMLPTrunk``."""

    trunk_in_dim: int = 64
    hidden_dims: tuple[int, ...] = (64, 64)
    latent_dim: int = 32
    activation: str = "gelu"

    def __post_init__(self) -> None:
        object.__setattr__(self, "trunk_in_dim", _validate_positive_int(self.trunk_in_dim, "trunk_in_dim"))
        object.__setattr__(self, "hidden_dims", _validate_hidden_dims(self.hidden_dims, "hidden_dims"))
        object.__setattr__(self, "latent_dim", _validate_positive_int(self.latent_dim, "latent_dim"))
        act_name = _validate_activation(self.activation, "activation", allow_none=False)
        if act_name is None:
            raise ValueError("activation must not be None.")
        object.__setattr__(self, "activation", act_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trunk_in_dim": self.trunk_in_dim,
            "hidden_dims": list(self.hidden_dims),
            "latent_dim": self.latent_dim,
            "activation": self.activation,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CanonicalTrunkConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("CanonicalTrunkConfig payload must be a mapping.")
        for key in ("trunk_in_dim", "hidden_dims", "latent_dim", "activation"):
            if key not in payload:
                raise ValueError(f"Missing required CanonicalTrunkConfig field: {key!r}.")
        return cls(
            trunk_in_dim=payload["trunk_in_dim"],
            hidden_dims=payload["hidden_dims"],
            latent_dim=payload["latent_dim"],
            activation=payload["activation"],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> CanonicalTrunkConfig:
        return cls.from_dict(_parse_json_object(raw_json, "CanonicalTrunkConfig"))


class CanonicalMLPTrunk(nn.Module):
    """Fixed-shape, domain-agnostic MLP trunk shared across heterogeneous adapters and heads."""

    def __init__(self, config: CanonicalTrunkConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, CanonicalTrunkConfig):
            raise ValueError("config must be a CanonicalTrunkConfig instance or None.")
        self._config = CanonicalTrunkConfig() if config is None else config

        in_dim = self._config.trunk_in_dim
        layer_names: list[str] = []
        for idx, h_dim in enumerate(self._config.hidden_dims, start=1):
            lname = f"layer_{idx}"
            setattr(self, lname, nn.Linear(in_dim, h_dim))
            layer_names.append(lname)
            in_dim = h_dim
        self.latent = nn.Linear(in_dim, self._config.latent_dim)
        layer_names.append("latent")
        self._linear_layer_chain: tuple[str, ...] = tuple(layer_names)
        self.act = _make_activation(self._config.activation)

    @property
    def config(self) -> CanonicalTrunkConfig:
        return self._config

    @property
    def linear_layer_chain(self) -> tuple[str, ...]:
        return self._linear_layer_chain

    def forward_with_features(
        self,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not isinstance(h_in, torch.Tensor):
            raise ValueError("h_in must be a torch.Tensor.")
        if h_in.ndim < 1 or int(h_in.shape[-1]) != self._config.trunk_in_dim:
            raise ValueError(
                f"Expected h_in last dimension {self._config.trunk_in_dim}, "
                f"got shape {tuple(h_in.shape)}."
            )
        features: dict[str, torch.Tensor] = {}
        h = h_in
        for lname in self._linear_layer_chain:
            layer = self.get_submodule(lname)
            h = self.act(layer(h))
            features[lname] = h
        return h, features

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        z, _ = self.forward_with_features(h_in)
        return z

    def build_manifest(self) -> WeightManifest:
        return build_weight_manifest(self)

    def pack_weights(self) -> np.ndarray:
        return pack_model_weights(self, self.build_manifest())

    def unpack_weights(self, flat_weights: np.ndarray) -> None:
        unpack_model_weights(self, flat_weights, self.build_manifest())


class InputAdapter(nn.Module):
    """Thin single-layer domain input projection into a ``CanonicalMLPTrunk``."""

    def __init__(
        self,
        input_dim: int,
        trunk_in_dim: int,
        *,
        use_input_norm: bool = True,
        activation: str | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = _validate_positive_int(input_dim, "input_dim")
        self.trunk_in_dim = _validate_positive_int(trunk_in_dim, "trunk_in_dim")
        self.use_input_norm = _validate_strict_bool(use_input_norm, "use_input_norm")
        self.activation = _validate_activation(activation, "activation", allow_none=True)

        self.proj = nn.Linear(self.input_dim, self.trunk_in_dim)
        self.act: nn.Module | None = None if self.activation is None else _make_activation(self.activation)
        if self.use_input_norm:
            self.register_buffer("input_mean", torch.zeros(self.input_dim, dtype=torch.float32))
            self.register_buffer("input_std", torch.ones(self.input_dim, dtype=torch.float32))

    def set_input_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        if not self.use_input_norm:
            raise ValueError("Cannot set input stats when use_input_norm=False.")
        mean_t, std_t = _validate_stats_pair(mean, std, self.input_dim, "input")
        with torch.no_grad():
            self.input_mean.copy_(mean_t.to(device=self.input_mean.device, dtype=self.input_mean.dtype))
            self.input_std.copy_(std_t.to(device=self.input_std.device, dtype=self.input_std.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError("x must be a torch.Tensor.")
        if x.ndim < 1 or int(x.shape[-1]) != self.input_dim:
            raise ValueError(
                f"Expected x last dimension {self.input_dim}, got shape {tuple(x.shape)}."
            )
        h = (x - self.input_mean) / self.input_std if self.use_input_norm else x
        h = self.proj(h)
        if self.act is not None:
            h = self.act(h)
        return h

    def config_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "trunk_in_dim": self.trunk_in_dim,
            "use_input_norm": self.use_input_norm,
            "activation": self.activation,
        }

    @classmethod
    def from_config_dict(cls, payload: Mapping[str, Any]) -> InputAdapter:
        if not isinstance(payload, Mapping):
            raise ValueError("InputAdapter config payload must be a mapping.")
        for key in ("input_dim", "trunk_in_dim", "use_input_norm", "activation"):
            if key not in payload:
                raise ValueError(f"Missing required InputAdapter config field: {key!r}.")
        return cls(
            input_dim=payload["input_dim"],
            trunk_in_dim=payload["trunk_in_dim"],
            use_input_norm=payload["use_input_norm"],
            activation=payload["activation"],
        )


class OutputHead(nn.Module):
    """Thin single-layer domain output head attached to a ``CanonicalMLPTrunk``."""

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        *,
        task_type: str = "regression",
        use_target_norm: bool = False,
    ) -> None:
        super().__init__()
        self.latent_dim = _validate_positive_int(latent_dim, "latent_dim")
        self.output_dim = _validate_positive_int(output_dim, "output_dim")
        self.task_type = _validate_task_type(task_type, "task_type")
        self.use_target_norm = _validate_strict_bool(use_target_norm, "use_target_norm")
        if self.task_type == "classification" and self.use_target_norm:
            raise ValueError("use_target_norm=True is forbidden when task_type='classification'.")

        self.head = nn.Linear(self.latent_dim, self.output_dim)
        if self.use_target_norm:
            self.register_buffer("target_mean", torch.zeros(self.output_dim, dtype=torch.float32))
            self.register_buffer("target_std", torch.ones(self.output_dim, dtype=torch.float32))

    def set_target_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        if not self.use_target_norm:
            raise ValueError("Cannot set target stats when use_target_norm=False.")
        mean_t, std_t = _validate_stats_pair(mean, std, self.output_dim, "target")
        with torch.no_grad():
            self.target_mean.copy_(
                mean_t.to(device=self.target_mean.device, dtype=self.target_mean.dtype)
            )
            self.target_std.copy_(
                std_t.to(device=self.target_std.device, dtype=self.target_std.dtype)
            )

    def forward_normalized(self, z: torch.Tensor) -> torch.Tensor:
        if not isinstance(z, torch.Tensor):
            raise ValueError("z must be a torch.Tensor.")
        if z.ndim < 1 or int(z.shape[-1]) != self.latent_dim:
            raise ValueError(
                f"Expected z last dimension {self.latent_dim}, got shape {tuple(z.shape)}."
            )
        return self.head(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.forward_normalized(z)
        if self.use_target_norm:
            return out * self.target_std + self.target_mean
        return out

    def config_dict(self) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "output_dim": self.output_dim,
            "task_type": self.task_type,
            "use_target_norm": self.use_target_norm,
        }

    @classmethod
    def from_config_dict(cls, payload: Mapping[str, Any]) -> OutputHead:
        if not isinstance(payload, Mapping):
            raise ValueError("OutputHead config payload must be a mapping.")
        for key in ("latent_dim", "output_dim", "task_type", "use_target_norm"):
            if key not in payload:
                raise ValueError(f"Missing required OutputHead config field: {key!r}.")
        return cls(
            latent_dim=payload["latent_dim"],
            output_dim=payload["output_dim"],
            task_type=payload["task_type"],
            use_target_norm=payload["use_target_norm"],
        )


class CanonicalTrunkModel(nn.Module):
    """Composition of ``InputAdapter -> CanonicalMLPTrunk -> OutputHead``."""

    def __init__(
        self,
        input_adapter: InputAdapter,
        trunk: CanonicalMLPTrunk,
        output_head: OutputHead,
    ) -> None:
        super().__init__()
        if not isinstance(input_adapter, InputAdapter):
            raise ValueError("input_adapter must be an InputAdapter instance.")
        if not isinstance(trunk, CanonicalMLPTrunk):
            raise ValueError("trunk must be a CanonicalMLPTrunk instance.")
        if not isinstance(output_head, OutputHead):
            raise ValueError("output_head must be an OutputHead instance.")
        if input_adapter.trunk_in_dim != trunk.config.trunk_in_dim:
            raise ValueError(
                f"Dimension mismatch: input_adapter.trunk_in_dim ({input_adapter.trunk_in_dim}) "
                f"!= trunk.config.trunk_in_dim ({trunk.config.trunk_in_dim})."
            )
        if output_head.latent_dim != trunk.config.latent_dim:
            raise ValueError(
                f"Dimension mismatch: output_head.latent_dim ({output_head.latent_dim}) "
                f"!= trunk.config.latent_dim ({trunk.config.latent_dim})."
            )
        self.input_adapter = input_adapter
        self.trunk = trunk
        self.output_head = output_head

    def forward_with_features(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_in = self.input_adapter(x)
        z, feats = self.trunk.forward_with_features(h_in)
        out = self.output_head(z)
        return out, {"adapter": h_in, **feats}

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_head.forward_normalized(self.trunk(self.input_adapter(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_head(self.trunk(self.input_adapter(x)))

    def trunk_manifest(self) -> WeightManifest:
        return self.trunk.build_manifest()

    def pack_trunk_weights(self) -> np.ndarray:
        return self.trunk.pack_weights()

    def unpack_trunk_weights(self, flat_weights: np.ndarray) -> None:
        self.trunk.unpack_weights(flat_weights)


def save_canonical_trunk_safetensors(
    path: str | Path,
    trunk: CanonicalMLPTrunk,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a ``CanonicalMLPTrunk`` to a ``safetensors`` file with strict validation."""
    if not isinstance(trunk, CanonicalMLPTrunk):
        raise ValueError("trunk must be a CanonicalMLPTrunk instance.")
    user_meta_json = _validate_user_metadata(metadata)
    tensors = _prepare_safetensors_dict(trunk.state_dict(), "CanonicalMLPTrunk")
    sf_metadata = {
        "format": _TRUNK_SAFETENSORS_FORMAT,
        "trunk_config_json": trunk.config.to_json(),
        "user_metadata_json": user_meta_json,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(tensors, str(out_path), metadata=sf_metadata)
    return out_path


def load_canonical_trunk_safetensors(
    path: str | Path,
) -> tuple[CanonicalMLPTrunk, dict[str, Any]]:
    """Load a ``CanonicalMLPTrunk`` and its user metadata from a ``safetensors`` file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"CanonicalMLPTrunk safetensors file not found: {in_path}")
    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            raw_meta = handle.metadata()
            if not isinstance(raw_meta, Mapping):
                raise ValueError("Missing safetensors metadata header.")
            if raw_meta.get("format") != _TRUNK_SAFETENSORS_FORMAT:
                raise ValueError(
                    f"Invalid CanonicalMLPTrunk safetensors format: {raw_meta.get('format')!r}."
                )
            _require_exact_keys(
                raw_meta,
                {"format", "trunk_config_json", "user_metadata_json"},
                "CanonicalMLPTrunk metadata",
            )
            trunk_cfg = CanonicalTrunkConfig.from_json(raw_meta["trunk_config_json"])
            user_meta = _parse_json_object(raw_meta["user_metadata_json"], "user_metadata_json")
            trunk = CanonicalMLPTrunk(trunk_cfg)
            loaded_state = _load_validated_state_dict(
                handle, trunk.state_dict(), "CanonicalMLPTrunk"
            )
    except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Failed to load CanonicalMLPTrunk safetensors {in_path}: {exc}") from exc

    trunk.load_state_dict(loaded_state, strict=True)
    trunk.eval()
    return trunk, user_meta


def save_canonical_model_safetensors(
    path: str | Path,
    model: CanonicalTrunkModel,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a ``CanonicalTrunkModel`` to a ``safetensors`` file with strict validation."""
    if not isinstance(model, CanonicalTrunkModel):
        raise ValueError("model must be a CanonicalTrunkModel instance.")
    user_meta_json = _validate_user_metadata(metadata)
    tensors = _prepare_safetensors_dict(model.state_dict(), "CanonicalTrunkModel")
    sf_metadata = {
        "format": _MODEL_SAFETENSORS_FORMAT,
        "input_adapter_config_json": json.dumps(
            model.input_adapter.config_dict(), sort_keys=True, allow_nan=False
        ),
        "trunk_config_json": model.trunk.config.to_json(),
        "output_head_config_json": json.dumps(
            model.output_head.config_dict(), sort_keys=True, allow_nan=False
        ),
        "user_metadata_json": user_meta_json,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(tensors, str(out_path), metadata=sf_metadata)
    return out_path


def load_canonical_model_safetensors(
    path: str | Path,
) -> tuple[CanonicalTrunkModel, dict[str, Any]]:
    """Load a ``CanonicalTrunkModel`` and its user metadata from a ``safetensors`` file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"CanonicalTrunkModel safetensors file not found: {in_path}")
    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            raw_meta = handle.metadata()
            if not isinstance(raw_meta, Mapping):
                raise ValueError("Missing safetensors metadata header.")
            if raw_meta.get("format") != _MODEL_SAFETENSORS_FORMAT:
                raise ValueError(
                    f"Invalid CanonicalTrunkModel safetensors format: {raw_meta.get('format')!r}."
                )
            _require_exact_keys(
                raw_meta,
                {
                    "format",
                    "input_adapter_config_json",
                    "trunk_config_json",
                    "output_head_config_json",
                    "user_metadata_json",
                },
                "CanonicalTrunkModel metadata",
            )
            adapter_cfg = _parse_json_object(
                raw_meta["input_adapter_config_json"], "input_adapter_config_json"
            )
            trunk_cfg = CanonicalTrunkConfig.from_json(raw_meta["trunk_config_json"])
            head_cfg = _parse_json_object(
                raw_meta["output_head_config_json"], "output_head_config_json"
            )
            user_meta = _parse_json_object(raw_meta["user_metadata_json"], "user_metadata_json")

            input_adapter = InputAdapter.from_config_dict(adapter_cfg)
            trunk = CanonicalMLPTrunk(trunk_cfg)
            output_head = OutputHead.from_config_dict(head_cfg)
            model = CanonicalTrunkModel(input_adapter, trunk, output_head)

            strict_pos: set[str] = set()
            if input_adapter.use_input_norm:
                strict_pos.add("input_adapter.input_std")
            if output_head.use_target_norm:
                strict_pos.add("output_head.target_std")

            loaded_state = _load_validated_state_dict(
                handle,
                model.state_dict(),
                "CanonicalTrunkModel",
                strict_positive_keys=frozenset(strict_pos),
            )
    except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Failed to load CanonicalTrunkModel safetensors {in_path}: {exc}") from exc

    model.load_state_dict(loaded_state, strict=True)
    model.eval()
    return model, user_meta

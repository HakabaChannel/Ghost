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
from typing import Any

import numpy as np
import torch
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

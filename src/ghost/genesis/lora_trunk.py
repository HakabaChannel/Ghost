"""Shared frozen Transformer backbone with Fixed-Basis LoRA trunk (Phase U-3A).

Provides a domain-agnostic canonical Transformer backbone whose base weights and
row-orthogonal LoRA projection bases ``lora_A`` are deterministically constructed
and strictly frozen, leaving only compact ``lora_B`` matrices (and optional LoRA
biases) as trainable / weight-diffusion targets.

Invariants
----------
- Layer isolation (``INV-1``): standard library + ``numpy`` + ``torch`` +
  ``safetensors`` + ``ghost.genesis.weight_codec`` ONLY (ZERO ``ghost.worlds``,
  ``scipy``, or ``pickle`` imports).
- ZERO bare ``assert`` statements (all contract checks raise explicit exceptions).
- ZERO hardcoded domain names, fixed task dimensions, or task types.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.genesis.weight_codec import (
    InputAdapter,
    OutputHead,
    WeightManifest,
    build_weight_manifest,
    pack_model_weights,
    unpack_model_weights,
)

_ALLOWED_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
}
_DEFAULT_TARGET_SUFFIXES: tuple[str, ...] = (
    "qkv_proj",
    "out_proj",
    "ffn_1",
    "ffn_2",
    "latent_proj",
)
_LORA_TRUNK_SAFETENSORS_FORMAT = "ghost_fixed_basis_lora_trunk_safetensors_v1"
_LORA_TRUNK_METADATA_KEYS = frozenset(
    {
        "format",
        "lora_config_json",
        "backbone_fingerprint_sha256",
        "user_metadata_json",
    }
)
_ORTHO_TOL: float = 1e-4
_LAYER_SEED_STRIDE: int = 1009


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


def _validate_float(
    value: Any,
    name: str,
    *,
    strict_pos: bool = False,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float (got {value!r}).")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r}).")
    if strict_pos and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {fval}).")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {fval}).")
    return fval


def _validate_activation(value: Any, name: str = "activation") -> str:
    if not isinstance(value, str) or value not in _ALLOWED_ACTIVATIONS:
        raise ValueError(
            f"{name} must be one of {sorted(_ALLOWED_ACTIVATIONS)} (got {value!r})."
        )
    return value


def _make_activation(name: str) -> nn.Module:
    return _ALLOWED_ACTIVATIONS[name]()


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
        raise ValueError(
            f"metadata must be strictly JSON-serializable without NaN/Inf: {exc}"
        ) from exc


def _build_row_orthogonal_matrix(
    n_rows: int,
    n_cols: int,
    *,
    seed: int,
    label: str,
) -> np.ndarray:
    """Construct deterministic ``(n_rows, n_cols)`` float32 matrix ``M`` with ``M M^T = I``."""
    rows = _validate_positive_int(n_rows, f"{label}.n_rows")
    cols = _validate_positive_int(n_cols, f"{label}.n_cols")
    seed_val = _validate_int(seed, f"{label}.seed")
    if rows > cols:
        raise ValueError(
            f"{label}: n_rows ({rows}) must be <= n_cols ({cols}) for row-orthogonal construction."
        )

    rng = np.random.default_rng(seed_val)
    gaussian = rng.standard_normal((cols, rows)).astype(np.float64)
    q_mat, r_mat = np.linalg.qr(gaussian, mode="reduced")
    diag_r = np.diag(r_mat)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    m_f64 = (q_mat * signs[None, :]).T

    if not bool(np.all(np.isfinite(m_f64))):
        raise RuntimeError(f"{label}: QR decomposition produced non-finite values.")

    m_f32 = np.array(m_f64, dtype=np.float32, copy=True, order="C")
    gram_err = float(np.max(np.abs((m_f32 @ m_f32.T) - np.eye(rows, dtype=np.float32))))
    if not math.isfinite(gram_err) or gram_err >= _ORTHO_TOL:
        raise RuntimeError(
            f"{label}: failed M M^T = I check (max_abs_err={gram_err:.3e}, tol={_ORTHO_TOL:.1e})."
        )
    return m_f32


class FixedBasisLoRALinear(nn.Module):
    """Frozen ``nn.Linear`` augmented with a fixed row-orthogonal basis ``lora_A`` and learnable ``lora_B``.

    Computes::

        y = W_0 x + b_0 + (alpha / rank) * B (A x) [+ lora_bias]

    where ``W_0``, ``b_0``, and ``A in R^{rank x in_features}`` (``A A^T = I_rank``)
    are strictly frozen, and only ``B in R^{out_features x rank}`` (initialized to zero)
    and optional ``lora_bias`` are trainable.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        basis_seed: int,
        use_lora_bias: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError(f"base must be an nn.Linear instance (got {type(base).__name__}).")

        in_features = int(base.in_features)
        out_features = int(base.out_features)
        rank_val = _validate_positive_int(rank, "rank")
        if rank_val > in_features:
            raise ValueError(
                f"rank ({rank_val}) must be <= base.in_features ({in_features})."
            )
        alpha_val = _validate_float(alpha, "alpha", strict_pos=True)
        seed_val = _validate_int(basis_seed, "basis_seed")
        bias_flag = _validate_strict_bool(use_lora_bias, "use_lora_bias")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features: int = in_features
        self.out_features: int = out_features
        self.rank: int = rank_val
        self.alpha: float = alpha_val
        self.scaling: float = alpha_val / float(rank_val)
        self.basis_seed: int = seed_val
        self.use_lora_bias: bool = bias_flag

        a_f32 = _build_row_orthogonal_matrix(
            rank_val,
            in_features,
            seed=seed_val,
            label="FixedBasisLoRALinear.lora_A",
        )
        ref_device = base.weight.device
        ref_dtype = base.weight.dtype
        self.register_buffer(
            "lora_A",
            torch.from_numpy(a_f32).to(device=ref_device, dtype=ref_dtype),
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, rank_val), device=ref_device, dtype=ref_dtype)
        )
        if bias_flag:
            self.lora_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros((out_features,), device=ref_device, dtype=ref_dtype)
            )
        else:
            self.register_parameter("lora_bias", None)

    def reset_lora_weights(self) -> None:
        """Reset learnable LoRA parameters to exact zeros."""
        with torch.no_grad():
            self.lora_B.zero_()
            if self.lora_bias is not None:
                self.lora_bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise ValueError("x must be a torch.Tensor.")
        base_out = self.base(x)
        proj = F.linear(x, self.lora_A)
        delta = F.linear(proj, self.lora_B) * self.scaling
        if self.lora_bias is not None:
            delta = delta + self.lora_bias
        return base_out + delta


@dataclass(frozen=True)
class CanonicalBackboneConfig:
    """Frozen, domain-agnostic configuration for ``CanonicalTransformerBackbone``."""

    d_model: int = 64
    nhead: int = 4
    dim_feedforward: int = 192
    n_blocks: int = 3
    latent_dim: int = 32
    n_loops: int = 1
    activation: str = "gelu"
    base_init_scale: float = 1.0

    def __post_init__(self) -> None:
        d_model = _validate_positive_int(self.d_model, "d_model")
        nhead = _validate_positive_int(self.nhead, "nhead")
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        dim_ff = _validate_positive_int(self.dim_feedforward, "dim_feedforward")
        n_blocks = _validate_positive_int(self.n_blocks, "n_blocks")
        latent_dim = _validate_positive_int(self.latent_dim, "latent_dim")
        n_loops = _validate_positive_int(self.n_loops, "n_loops")
        act = _validate_activation(self.activation, "activation")
        base_init_scale = _validate_float(
            self.base_init_scale, "base_init_scale", strict_pos=True
        )

        object.__setattr__(self, "d_model", d_model)
        object.__setattr__(self, "nhead", nhead)
        object.__setattr__(self, "dim_feedforward", dim_ff)
        object.__setattr__(self, "n_blocks", n_blocks)
        object.__setattr__(self, "latent_dim", latent_dim)
        object.__setattr__(self, "n_loops", n_loops)
        object.__setattr__(self, "activation", act)
        object.__setattr__(self, "base_init_scale", base_init_scale)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "d_model": self.d_model,
            "nhead": self.nhead,
            "dim_feedforward": self.dim_feedforward,
            "n_blocks": self.n_blocks,
            "latent_dim": self.latent_dim,
            "n_loops": self.n_loops,
            "activation": self.activation,
        }
        if self.base_init_scale != 1.0:
            payload["base_init_scale"] = self.base_init_scale
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CanonicalBackboneConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("CanonicalBackboneConfig payload must be a mapping.")
        required = (
            "d_model",
            "nhead",
            "dim_feedforward",
            "n_blocks",
            "latent_dim",
            "n_loops",
            "activation",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required CanonicalBackboneConfig field: {key!r}.")
        return cls(
            d_model=payload["d_model"],
            nhead=payload["nhead"],
            dim_feedforward=payload["dim_feedforward"],
            n_blocks=payload["n_blocks"],
            latent_dim=payload["latent_dim"],
            n_loops=payload["n_loops"],
            activation=payload["activation"],
            base_init_scale=payload.get("base_init_scale", 1.0),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> CanonicalBackboneConfig:
        return cls.from_dict(_parse_json_object(raw_json, "CanonicalBackboneConfig"))


class _PreNormCausalTransformerBlock(nn.Module):
    """Single Pre-Norm causal Transformer block with explicit linear submodules for LoRA wrapping."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_1 = nn.Linear(d_model, dim_feedforward)
        self.act = _make_activation(activation)
        self.ffn_2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = h.shape
        h_norm = self.norm1(h)
        qkv = self.qkv_proj(h_norm)
        qkv = qkv.reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        h = h + self.out_proj(attn_out)

        ffn_out = self.ffn_2(self.act(self.ffn_1(self.norm2(h))))
        return h + ffn_out


class CanonicalTransformerBackbone(nn.Module):
    """Domain-agnostic Pre-Norm causal Transformer backbone supporting single-vector and sequence inputs."""

    def __init__(self, config: CanonicalBackboneConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, CanonicalBackboneConfig):
            raise ValueError("config must be a CanonicalBackboneConfig instance or None.")
        self._config = CanonicalBackboneConfig() if config is None else config

        self.blocks = nn.ModuleList(
            [
                _PreNormCausalTransformerBlock(
                    d_model=self._config.d_model,
                    nhead=self._config.nhead,
                    dim_feedforward=self._config.dim_feedforward,
                    activation=self._config.activation,
                )
                for _ in range(self._config.n_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(self._config.d_model)
        self.latent_proj = nn.Linear(self._config.d_model, self._config.latent_dim)
        self.latent_act = _make_activation(self._config.activation)
        self.latent_norm = nn.LayerNorm(self._config.latent_dim)

        if self._config.base_init_scale != 1.0:
            scale = self._config.base_init_scale
            with torch.no_grad():
                for block in self.blocks:
                    for linear_mod in (
                        block.qkv_proj,
                        block.out_proj,
                        block.ffn_1,
                        block.ffn_2,
                    ):
                        linear_mod.weight.mul_(scale)
                        if linear_mod.bias is not None:
                            linear_mod.bias.mul_(scale)
                self.latent_proj.weight.mul_(scale)
                if self.latent_proj.bias is not None:
                    self.latent_proj.bias.mul_(scale)

    @property
    def config(self) -> CanonicalBackboneConfig:
        return self._config

    def forward_with_features(
        self,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not isinstance(h_in, torch.Tensor):
            raise ValueError("h_in must be a torch.Tensor.")
        if h_in.ndim == 2:
            if int(h_in.shape[1]) != self._config.d_model:
                raise ValueError(
                    f"Expected h_in shape (B, {self._config.d_model}), got {tuple(h_in.shape)}."
                )
            h = h_in.unsqueeze(1)
        elif h_in.ndim == 3:
            if int(h_in.shape[1]) < 1 or int(h_in.shape[2]) != self._config.d_model:
                raise ValueError(
                    f"Expected h_in shape (B, L>=1, {self._config.d_model}), "
                    f"got {tuple(h_in.shape)}."
                )
            h = h_in
        else:
            raise ValueError(
                f"Expected 2D (B, d_model) or 3D (B, L, d_model) tensor, got shape {tuple(h_in.shape)}."
            )

        features: dict[str, torch.Tensor] = {}
        depth_step = 0
        for _ in range(self._config.n_loops):
            for block in self.blocks:
                h = block(h)
                depth_step += 1
                features[f"depth_step_{depth_step}"] = h[:, -1, :]

        h_final = self.final_norm(h)
        last_tok = h_final[:, -1, :]
        z = self.latent_norm(self.latent_act(self.latent_proj(last_tok)))
        features["latent"] = z
        return z, features

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        z, _ = self.forward_with_features(h_in)
        return z


class SequenceInputAdapter(nn.Module):
    """Domain-agnostic completely frozen orthogonal token embedding + sinusoidal positional adapter.

    Contains ZERO trainable parameters (all tensors are registered buffers).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        *,
        seed: int = 0,
        pos_scale: float = 0.25,
    ) -> None:
        super().__init__()
        vocab_val = _validate_positive_int(vocab_size, "vocab_size")
        d_val = _validate_positive_int(d_model, "d_model")
        max_len_val = _validate_positive_int(max_seq_len, "max_seq_len")
        seed_val = _validate_int(seed, "seed")
        scale_val = _validate_float(pos_scale, "pos_scale", min_value=0.0)
        if vocab_val > d_val:
            raise ValueError(
                f"vocab_size ({vocab_val}) must be <= d_model ({d_val}) for row-orthogonal embeddings."
            )

        self.vocab_size: int = vocab_val
        self.d_model: int = d_val
        self.max_seq_len: int = max_len_val
        self.seed: int = seed_val
        self.pos_scale: float = scale_val

        e_f32 = _build_row_orthogonal_matrix(
            vocab_val,
            d_val,
            seed=seed_val,
            label="SequenceInputAdapter.token_table",
        )
        self.register_buffer("token_table", torch.from_numpy(e_f32))

        positions = np.arange(max_len_val, dtype=np.float64)[:, None]
        n_even = (d_val + 1) // 2
        n_odd = d_val // 2
        div_terms = np.exp(
            -math.log(10000.0) * (2.0 * np.arange(n_even, dtype=np.float64)) / float(d_val)
        )
        pe = np.zeros((max_len_val, d_val), dtype=np.float64)
        pe[:, 0::2] = np.sin(positions * div_terms[None, :])
        if n_odd > 0:
            pe[:, 1::2] = np.cos(positions * div_terms[:n_odd][None, :])
        pe_f32 = np.array(pe, dtype=np.float32, copy=True, order="C")
        self.register_buffer("pos_encoding", torch.from_numpy(pe_f32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if not isinstance(tokens, torch.Tensor):
            raise ValueError("tokens must be a torch.Tensor.")
        if tokens.dtype == torch.bool or tokens.is_floating_point() or tokens.is_complex():
            raise ValueError(f"tokens must have integer dtype (got {tokens.dtype}).")
        if tokens.ndim != 2:
            raise ValueError(f"tokens must be 2D (B, L), got shape {tuple(tokens.shape)}.")
        seq_len = int(tokens.shape[1])
        if seq_len < 1 or seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} out of supported range [1, {self.max_seq_len}]."
            )
        tok_long = tokens.long()
        if bool((tok_long < 0).any().item()) or bool((tok_long >= self.vocab_size).any().item()):
            raise ValueError(f"Token indices must lie in [0, {self.vocab_size}).")
        emb = F.embedding(tok_long, self.token_table)
        return emb + self.pos_scale * self.pos_encoding[:seq_len].unsqueeze(0)

    def config_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "max_seq_len": self.max_seq_len,
            "seed": self.seed,
            "pos_scale": self.pos_scale,
        }

    @classmethod
    def from_config_dict(cls, payload: Mapping[str, Any]) -> SequenceInputAdapter:
        if not isinstance(payload, Mapping):
            raise ValueError("SequenceInputAdapter config payload must be a mapping.")
        for key in ("vocab_size", "d_model", "max_seq_len", "seed", "pos_scale"):
            if key not in payload:
                raise ValueError(f"Missing required SequenceInputAdapter config field: {key!r}.")
        return cls(
            vocab_size=payload["vocab_size"],
            d_model=payload["d_model"],
            max_seq_len=payload["max_seq_len"],
            seed=payload["seed"],
            pos_scale=payload["pos_scale"],
        )


@dataclass(frozen=True)
class FixedBasisLoRAConfig:
    """Frozen configuration for ``FixedBasisLoRATrunk``."""

    backbone_config: CanonicalBackboneConfig = field(default_factory=CanonicalBackboneConfig)
    rank: int = 16
    alpha: float = 16.0
    backbone_seed: int = 0
    basis_seed: int = 100
    target_linear_suffixes: tuple[str, ...] = _DEFAULT_TARGET_SUFFIXES
    use_lora_bias: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.backbone_config, CanonicalBackboneConfig):
            raise ValueError("backbone_config must be a CanonicalBackboneConfig instance.")
        rank = _validate_positive_int(self.rank, "rank")
        alpha = _validate_float(self.alpha, "alpha", strict_pos=True)
        backbone_seed = _validate_int(self.backbone_seed, "backbone_seed")
        basis_seed = _validate_int(self.basis_seed, "basis_seed")
        use_bias = _validate_strict_bool(self.use_lora_bias, "use_lora_bias")

        raw_suffixes = self.target_linear_suffixes
        if isinstance(raw_suffixes, (str, bytes, bytearray, Mapping)) or not isinstance(
            raw_suffixes, Sequence
        ):
            raise ValueError("target_linear_suffixes must be a non-empty sequence of strings.")
        suffixes = tuple(str(s) for s in raw_suffixes)
        if len(suffixes) == 0 or any(not s.strip() for s in suffixes):
            raise ValueError("target_linear_suffixes must contain non-empty strings.")
        if len(set(suffixes)) != len(suffixes):
            raise ValueError("target_linear_suffixes must not contain duplicates.")

        object.__setattr__(self, "rank", rank)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "backbone_seed", backbone_seed)
        object.__setattr__(self, "basis_seed", basis_seed)
        object.__setattr__(self, "target_linear_suffixes", suffixes)
        object.__setattr__(self, "use_lora_bias", use_bias)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone_config": self.backbone_config.to_dict(),
            "rank": self.rank,
            "alpha": self.alpha,
            "backbone_seed": self.backbone_seed,
            "basis_seed": self.basis_seed,
            "target_linear_suffixes": list(self.target_linear_suffixes),
            "use_lora_bias": self.use_lora_bias,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FixedBasisLoRAConfig:
        if not isinstance(payload, Mapping):
            raise ValueError("FixedBasisLoRAConfig payload must be a mapping.")
        required = (
            "backbone_config",
            "rank",
            "alpha",
            "backbone_seed",
            "basis_seed",
            "target_linear_suffixes",
            "use_lora_bias",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"Missing required FixedBasisLoRAConfig field: {key!r}.")
        return cls(
            backbone_config=CanonicalBackboneConfig.from_dict(payload["backbone_config"]),
            rank=payload["rank"],
            alpha=payload["alpha"],
            backbone_seed=payload["backbone_seed"],
            basis_seed=payload["basis_seed"],
            target_linear_suffixes=tuple(payload["target_linear_suffixes"]),
            use_lora_bias=payload["use_lora_bias"],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> FixedBasisLoRAConfig:
        return cls.from_dict(_parse_json_object(raw_json, "FixedBasisLoRAConfig"))


class FixedBasisLoRATrunk(nn.Module):
    """Frozen deterministic ``CanonicalTransformerBackbone`` wrapped with ``FixedBasisLoRALinear`` layers."""

    def __init__(self, config: FixedBasisLoRAConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, FixedBasisLoRAConfig):
            raise ValueError("config must be a FixedBasisLoRAConfig instance or None.")
        self._config = FixedBasisLoRAConfig() if config is None else config

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._config.backbone_seed)
            backbone = CanonicalTransformerBackbone(self._config.backbone_config)

        for param in backbone.parameters():
            param.requires_grad_(False)

        target_set = frozenset(self._config.target_linear_suffixes)
        targets: list[tuple[str, nn.Module, str, nn.Linear]] = []
        for full_name, module in backbone.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if "." in full_name:
                parent_path, leaf_name = full_name.rsplit(".", 1)
                parent_mod = backbone.get_submodule(parent_path)
            else:
                leaf_name = full_name
                parent_mod = backbone
            if leaf_name in target_set:
                targets.append((full_name, parent_mod, leaf_name, module))

        if len(targets) == 0:
            raise ValueError(
                f"No nn.Linear layers matched target_linear_suffixes={self._config.target_linear_suffixes!r}."
            )

        lora_names: list[str] = []
        for layer_idx, (full_name, parent_mod, leaf_name, linear_mod) in enumerate(targets):
            wrapped = FixedBasisLoRALinear(
                linear_mod,
                rank=self._config.rank,
                alpha=self._config.alpha,
                basis_seed=self._config.basis_seed + layer_idx * _LAYER_SEED_STRIDE,
                use_lora_bias=self._config.use_lora_bias,
            )
            setattr(parent_mod, leaf_name, wrapped)
            lora_names.append(f"backbone.{full_name}")

        self.backbone = backbone
        self._lora_layer_names: tuple[str, ...] = tuple(lora_names)
        self._trainable_param_names: tuple[str, ...] = tuple(
            name for name, param in self.named_parameters() if param.requires_grad
        )

    @property
    def config(self) -> FixedBasisLoRAConfig:
        return self._config

    @property
    def lora_layer_names(self) -> tuple[str, ...]:
        return self._lora_layer_names

    @property
    def trainable_param_names(self) -> tuple[str, ...]:
        return self._trainable_param_names

    def build_manifest(self) -> WeightManifest:
        return build_weight_manifest(self, param_names=self._trainable_param_names)

    def layer_group_slices(self) -> tuple[tuple[int, int], ...]:
        manifest = self.build_manifest()
        return tuple((spec.offset, spec.offset + spec.numel) for spec in manifest.specs)

    def pack_weights(self) -> np.ndarray:
        return pack_model_weights(self, self.build_manifest())

    def unpack_weights(self, flat_weights: np.ndarray) -> None:
        unpack_model_weights(self, flat_weights, self.build_manifest())

    def reset_lora_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, FixedBasisLoRALinear):
                mod.reset_lora_weights()

    def backbone_fingerprint_sha256(self) -> str:
        """Deterministic SHA-256 digest of config, frozen backbone weights, and fixed ``lora_A`` buffers."""
        hasher = hashlib.sha256()
        hasher.update(b"ghost_fixed_basis_lora_backbone_v1\n")
        hasher.update(self._config.to_json().encode("utf-8"))
        hasher.update(b"\nPARAMS\n")
        for name, param in sorted(self.named_parameters(), key=lambda kv: kv[0]):
            if param.requires_grad:
                continue
            arr = (
                param.detach()
                .cpu()
                .to(dtype=torch.float32)
                .contiguous()
                .numpy()
                .astype("<f4", copy=False)
            )
            hasher.update(name.encode("utf-8"))
            hasher.update(str(tuple(int(d) for d in arr.shape)).encode("utf-8"))
            hasher.update(arr.tobytes(order="C"))
        hasher.update(b"\nBUFFERS\n")
        for name, buf in sorted(self.named_buffers(), key=lambda kv: kv[0]):
            arr = (
                buf.detach()
                .cpu()
                .to(dtype=torch.float32)
                .contiguous()
                .numpy()
                .astype("<f4", copy=False)
            )
            hasher.update(name.encode("utf-8"))
            hasher.update(str(tuple(int(d) for d in arr.shape)).encode("utf-8"))
            hasher.update(arr.tobytes(order="C"))
        return hasher.hexdigest()

    def forward_with_features(
        self,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.backbone.forward_with_features(h_in)

    def forward(self, h_in: torch.Tensor) -> torch.Tensor:
        return self.backbone(h_in)


class LoRATrunkModel(nn.Module):
    """Composition of ``(InputAdapter | SequenceInputAdapter) -> FixedBasisLoRATrunk -> OutputHead``."""

    def __init__(
        self,
        input_adapter: InputAdapter | SequenceInputAdapter,
        trunk: FixedBasisLoRATrunk,
        output_head: OutputHead,
    ) -> None:
        super().__init__()
        if not isinstance(trunk, FixedBasisLoRATrunk):
            raise ValueError("trunk must be a FixedBasisLoRATrunk instance.")
        if not isinstance(output_head, OutputHead):
            raise ValueError("output_head must be an OutputHead instance.")

        d_model = trunk.config.backbone_config.d_model
        if isinstance(input_adapter, InputAdapter):
            if input_adapter.trunk_in_dim != d_model:
                raise ValueError(
                    f"Dimension mismatch: input_adapter.trunk_in_dim ({input_adapter.trunk_in_dim}) "
                    f"!= trunk d_model ({d_model})."
                )
        elif isinstance(input_adapter, SequenceInputAdapter):
            if input_adapter.d_model != d_model:
                raise ValueError(
                    f"Dimension mismatch: input_adapter.d_model ({input_adapter.d_model}) "
                    f"!= trunk d_model ({d_model})."
                )
        else:
            raise ValueError(
                "input_adapter must be an InputAdapter or SequenceInputAdapter instance."
            )

        latent_dim = trunk.config.backbone_config.latent_dim
        if output_head.latent_dim != latent_dim:
            raise ValueError(
                f"Dimension mismatch: output_head.latent_dim ({output_head.latent_dim}) "
                f"!= trunk latent_dim ({latent_dim})."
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

    def layer_group_slices(self) -> tuple[tuple[int, int], ...]:
        return self.trunk.layer_group_slices()

    def pack_trunk_weights(self) -> np.ndarray:
        return self.trunk.pack_weights()

    def unpack_trunk_weights(self, flat_weights: np.ndarray) -> None:
        self.trunk.unpack_weights(flat_weights)


def save_lora_trunk_safetensors(
    path: str | Path,
    trunk: FixedBasisLoRATrunk,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Serialize only the lightweight trainable LoRA parameters of ``trunk`` to ``safetensors``."""
    if not isinstance(trunk, FixedBasisLoRATrunk):
        raise ValueError("trunk must be a FixedBasisLoRATrunk instance.")
    user_meta_json = _validate_user_metadata(metadata)
    named_params = dict(trunk.named_parameters())

    tensors: dict[str, torch.Tensor] = {}
    for name in trunk.trainable_param_names:
        param = named_params[name]
        tensor = param.detach().cpu().contiguous().clone()
        if tensor.is_floating_point() or tensor.is_complex():
            if not bool(torch.all(torch.isfinite(tensor)).item()):
                raise ValueError(f"Trainable LoRA tensor {name!r} contains non-finite values.")
        tensors[name] = tensor

    sf_metadata = {
        "format": _LORA_TRUNK_SAFETENSORS_FORMAT,
        "lora_config_json": trunk.config.to_json(),
        "backbone_fingerprint_sha256": trunk.backbone_fingerprint_sha256(),
        "user_metadata_json": user_meta_json,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(tensors, str(out_path), metadata=sf_metadata)
    return out_path


def load_lora_trunk_safetensors(
    path: str | Path,
) -> tuple[FixedBasisLoRATrunk, dict[str, Any]]:
    """Reconstruct ``FixedBasisLoRATrunk`` from seed, verify backbone SHA-256, and load LoRA weights."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"FixedBasisLoRATrunk safetensors file not found: {in_path}")

    try:
        with safe_open(str(in_path), framework="pt", device="cpu") as handle:
            raw_meta = handle.metadata()
            if not isinstance(raw_meta, Mapping):
                raise ValueError("Missing safetensors metadata header.")
            if raw_meta.get("format") != _LORA_TRUNK_SAFETENSORS_FORMAT:
                raise ValueError(
                    f"Invalid FixedBasisLoRATrunk safetensors format: {raw_meta.get('format')!r}."
                )
            actual_meta_keys = set(raw_meta.keys())
            missing_meta = sorted(_LORA_TRUNK_METADATA_KEYS - actual_meta_keys)
            extra_meta = sorted(actual_meta_keys - _LORA_TRUNK_METADATA_KEYS)
            if missing_meta or extra_meta:
                raise ValueError(
                    f"FixedBasisLoRATrunk metadata key mismatch: "
                    f"missing={missing_meta}, extra={extra_meta}."
                )

            lora_cfg = FixedBasisLoRAConfig.from_json(raw_meta["lora_config_json"])
            user_meta = _parse_json_object(raw_meta["user_metadata_json"], "user_metadata_json")
            stored_fp = raw_meta["backbone_fingerprint_sha256"]
            if not isinstance(stored_fp, str) or len(stored_fp) != 64:
                raise ValueError(
                    f"Invalid backbone_fingerprint_sha256 header: {stored_fp!r}."
                )

            trunk = FixedBasisLoRATrunk(lora_cfg)
            reconstructed_fp = trunk.backbone_fingerprint_sha256()
            if reconstructed_fp != stored_fp:
                raise ValueError(
                    "Backbone fingerprint mismatch when loading FixedBasisLoRATrunk: "
                    f"expected {stored_fp!r}, reconstructed {reconstructed_fp!r}."
                )

            expected_keys = set(trunk.trainable_param_names)
            actual_keys = set(handle.keys())
            missing_keys = sorted(expected_keys - actual_keys)
            extra_keys = sorted(actual_keys - expected_keys)
            if missing_keys or extra_keys:
                raise ValueError(
                    f"FixedBasisLoRATrunk tensor key mismatch: "
                    f"missing={missing_keys}, extra={extra_keys}."
                )

            named_params = dict(trunk.named_parameters())
            loaded_tensors: dict[str, torch.Tensor] = {}
            for key in trunk.trainable_param_names:
                ref_param = named_params[key]
                tensor = handle.get_tensor(key)
                expected_shape = tuple(int(d) for d in ref_param.shape)
                actual_shape = tuple(int(d) for d in tensor.shape)
                if actual_shape != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {key!r}: expected {expected_shape}, got {actual_shape}."
                    )
                if tensor.dtype != ref_param.dtype:
                    raise ValueError(
                        f"Dtype mismatch for {key!r}: expected {ref_param.dtype}, got {tensor.dtype}."
                    )
                if tensor.is_floating_point() or tensor.is_complex():
                    if not bool(torch.all(torch.isfinite(tensor)).item()):
                        raise ValueError(f"Tensor {key!r} contains non-finite values.")
                loaded_tensors[key] = tensor.detach().cpu().contiguous().clone()
    except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(
            f"Failed to load FixedBasisLoRATrunk safetensors {in_path}: {exc}"
        ) from exc

    named_params = dict(trunk.named_parameters())
    with torch.no_grad():
        for key, tensor in loaded_tensors.items():
            param = named_params[key]
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))

    trunk.eval()
    return trunk, user_meta

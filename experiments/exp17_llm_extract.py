"""Stage 1 of exp17 (R-6a): Multi-Depth LLM Activation & Entropy Extractor.

Extracts right-padded last-nonpad hidden states, fp32 full-vocab next-token
Shannon entropies, and candidate/vocab top-1 accuracies across heterogeneous
Base LLMs (Transformers + Mamba SSM) into atomic ``.safetensors`` + ``.json``
bundles with deterministic ``config_signature`` verification and ``--resume``.

Supports ``--mock-models`` (pure-NumPy deterministic synthetic extractor with
ZERO ``torch``/``transformers`` imports) so the full two-stage pipeline,
``--resume`` cache hits, and stale-signature re-extraction can be verified on
local CPU before running on Colab GPU.

ZERO bare ``assert`` statements and ZERO ``pickle`` imports.

Usage:
    python experiments/exp17_llm_extract.py --mode pilot --mock-models --output-dir /tmp/exp17_mock_pilot
    python experiments/exp17_llm_extract.py --mode full --device auto --bf16 --resume --output-dir /tmp/exp17_llm_extract
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghost.probe.io import (
    EXP17_BUNDLE_SCHEMA_VERSION,
    EXP17_PREPROCESS_VERSION,
    EXP17_SCENARIO_VERSION,
    compute_exp17_config_signature,
    load_activation_bundle,
    save_activation_bundle,
    save_json_atomic,
)
from ghost.probe.scenarios import (
    ScenarioSpec,
    audit_scenario_suite,
    build_exp17_scenarios,
)

EXTRACT_MANIFEST_SCHEMA_VERSION: str = "exp17_extract_manifest_v1"
LAYER0_EXTRACTION_MODE: str = "position_weighted_mean"
LAYER0_SOURCE_DEFAULT: str = "get_input_embeddings_v2"
LAYER0_QUERY_CLAUSE_KEY: str = "emb__d0_query_clause"
LAYER0_PRE_ANSWER_KEY: str = "emb__d0_pre_answer"
VALID_STORAGE_DTYPES: tuple[str, ...] = ("float32", "float16")
DEFAULT_DEPTH_PCTS: tuple[float, ...] = (0.0, 25.0, 50.0, 75.0, 100.0)
PILOT_SCENARIO_IDS: tuple[str, ...] = (
    "fit_comm_dual_counter",
    "fit_noncomm_perm5_slots",
    "eval_comm_clock_rings",
    "eval_noncomm_cards_perm",
    "eval_qa_arith_diffmod",
    "anom_halluc_fictional_geo",
)


@dataclass(frozen=True)
class ModelSpec:
    """Specification for one heterogeneous LLM body."""

    body_id: str
    hf_model_id: str
    family: str

    def __post_init__(self) -> None:
        if not isinstance(self.body_id, str) or not self.body_id.strip():
            raise ValueError(f"body_id must be a non-empty string (got {self.body_id!r}).")
        if "/" in self.body_id or "\\" in self.body_id or ".." in self.body_id:
            raise ValueError(f"body_id must be a safe path component (got {self.body_id!r}).")
        if not isinstance(self.hf_model_id, str) or not self.hf_model_id.strip():
            raise ValueError(
                f"hf_model_id must be a non-empty string (got {self.hf_model_id!r})."
            )
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError(f"family must be a non-empty string (got {self.family!r}).")

    def to_dict(self) -> dict[str, str]:
        return {
            "body_id": self.body_id,
            "hf_model_id": self.hf_model_id,
            "family": self.family,
        }


DEFAULT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        body_id="qwen25_1p5b",
        hf_model_id="Qwen/Qwen2.5-1.5B",
        family="transformer",
    ),
    ModelSpec(
        body_id="smollm2_1p7b",
        hf_model_id="HuggingFaceTB/SmolLM2-1.7B",
        family="transformer",
    ),
    ModelSpec(
        body_id="mamba_1p4b",
        hf_model_id="state-spaces/mamba-1.4b-hf",
        family="ssm",
    ),
)


# ---------------------------------------------------------------------------
# Path Guard, CLI Parsing, Depth & Right-Padding Pure Helpers
# ---------------------------------------------------------------------------


def validate_output_dir(
    output_dir: str | Path,
    *,
    allow_artifacts_output: bool = False,
) -> Path:
    """Reject writing under any ``artifacts`` path segment unless explicitly allowed."""
    out_path = Path(output_dir)
    if any(part.lower() == "artifacts" for part in out_path.parts) and not allow_artifacts_output:
        raise ValueError(
            f"Refusing to write outputs under 'artifacts' ({out_path}) without "
            "--allow-artifacts-output. Use /tmp/exp17_llm_extract or pass "
            "--allow-artifacts-output explicitly."
        )
    return out_path


def parse_models_arg(models_arg: str | None) -> tuple[ModelSpec, ...]:
    """Parse ``body_id=hf_repo_id:family,...`` CLI override or return defaults."""
    if models_arg is None or not models_arg.strip():
        return DEFAULT_MODELS

    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for raw_item in models_arg.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --models entry {item!r}; expected 'body_id=hf_repo_id:family'."
            )
        body_id, rhs = item.split("=", 1)
        body_id = body_id.strip()
        rhs = rhs.strip()
        if ":" not in rhs:
            raise ValueError(
                f"Invalid --models entry {item!r}; missing ':family' suffix."
            )
        hf_model_id, family = rhs.rsplit(":", 1)
        hf_model_id = hf_model_id.strip()
        family = family.strip()
        if body_id in seen_ids:
            raise ValueError(f"Duplicate body_id {body_id!r} in --models.")
        seen_ids.add(body_id)
        specs.append(ModelSpec(body_id=body_id, hf_model_id=hf_model_id, family=family))

    if len(specs) < 2:
        raise ValueError(f"--models must specify at least 2 models (got {len(specs)}).")
    return tuple(specs)


def parse_depth_pcts(raw: str) -> tuple[float, ...]:
    """Parse comma-separated depth percentages in ``[0, 100]`` into a sorted unique tuple."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("--depth-pcts must be a non-empty comma-separated list of numbers.")
    vals: list[float] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        try:
            fval = float(s)
        except ValueError as exc:
            raise ValueError(f"Invalid depth percentage {s!r}.") from exc
        if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
            raise ValueError(f"Depth percentage must be finite in [0, 100] (got {fval!r}).")
        vals.append(round(fval, 6))
    unique_sorted = tuple(sorted(set(vals)))
    if len(unique_sorted) == 0:
        raise ValueError("--depth-pcts produced no valid values.")
    return unique_sorted


def depth_label(pct: float) -> str:
    """Canonical compact string label for a depth percentage (e.g. ``0``, ``25``, ``12.5``)."""
    fval = float(pct)
    if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
        raise ValueError(f"depth_pct must be finite in [0, 100] (got {pct!r}).")
    if abs(fval - round(fval)) < 1e-9:
        return str(int(round(fval)))
    return f"{fval:g}"


def depth_tensor_key(pct: float) -> str:
    """Canonical safetensors key for a depth percentage: ``emb__d{pct}``."""
    return f"emb__d{depth_label(pct)}"


def resolve_depth_layer_indices(
    n_layers: int,
    depth_pcts: Sequence[float],
) -> dict[float, int]:
    """Map each depth percentage in ``[0, 100]`` to a clamped layer index in ``[0, n_layers]``."""
    if isinstance(n_layers, bool) or not isinstance(n_layers, (int, np.integer)) or int(n_layers) < 1:
        raise ValueError(f"n_layers must be an integer >= 1 (got {n_layers!r}).")
    L = int(n_layers)
    out: dict[float, int] = {}
    for raw_pct in depth_pcts:
        pct = float(raw_pct)
        if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
            raise ValueError(f"depth_pct must be finite in [0, 100] (got {raw_pct!r}).")
        idx = int(round(L * pct / 100.0))
        out[pct] = max(0, min(L, idx))
    return out


def select_last_nonpad_positions(hidden_states_3d: Any, attention_mask_2d: Any) -> Any:
    """Extract last non-pad token representations from strictly right-padded 3D tensors.

    Works identically for ``numpy.ndarray`` and ``torch.Tensor`` without importing
    ``torch`` at module load time.

    CRITICAL for Mamba SSM + Transformer parity:
    Right-padding places pad tokens strictly AFTER the prompt so every prompt token
    position ``t <= last_nonpad_idx`` sees zero pad tokens in causal attention AND
    in Mamba's left-to-right recurrence. Extracting at
    ``last_nonpad_idx = attention_mask.sum(dim=1) - 1`` is therefore bit-exact to
    unpadded batch-size-1 inference for both Transformers and Mamba.

    Raises ``ValueError`` if any row is empty or not strictly right-padded.
    """
    if isinstance(hidden_states_3d, np.ndarray) or isinstance(attention_mask_2d, np.ndarray):
        hs = np.asarray(hidden_states_3d)
        mask = np.asarray(attention_mask_2d)
        if hs.ndim != 3:
            raise ValueError(f"hidden_states_3d must be 3D (B, T, D), got shape {hs.shape}.")
        if mask.ndim != 2:
            raise ValueError(f"attention_mask_2d must be 2D (B, T), got shape {mask.shape}.")
        if hs.shape[0] != mask.shape[0] or hs.shape[1] != mask.shape[1]:
            raise ValueError(
                f"Batch/seq shape mismatch: hidden_states={hs.shape[:2]} vs mask={mask.shape}."
            )
        if hs.shape[0] < 1 or hs.shape[1] < 1:
            raise ValueError(f"Empty batch or sequence length in hidden_states={hs.shape}.")

        mask_bool = mask > 0
        lengths = np.sum(mask_bool, axis=1, dtype=np.int64)
        if bool(np.any(lengths < 1)):
            raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")

        seq_pos = np.arange(hs.shape[1], dtype=np.int64)[None, :]
        expected_right_pad = seq_pos < lengths[:, None]
        if not bool(np.array_equal(mask_bool, expected_right_pad)):
            raise ValueError(
                "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
                "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
            )

        batch_idx = np.arange(hs.shape[0], dtype=np.int64)
        last_idx = lengths - 1
        return hs[batch_idx, last_idx, :]

    # Duck-typed PyTorch tensor path (zero top-level torch import).
    if getattr(hidden_states_3d, "ndim", None) != 3:
        raise ValueError(
            f"hidden_states_3d must be 3D (B, T, D), got shape {getattr(hidden_states_3d, 'shape', None)}."
        )
    if getattr(attention_mask_2d, "ndim", None) != 2:
        raise ValueError(
            f"attention_mask_2d must be 2D (B, T), got shape {getattr(attention_mask_2d, 'shape', None)}."
        )
    batch_size, seq_len = int(hidden_states_3d.shape[0]), int(hidden_states_3d.shape[1])
    if int(attention_mask_2d.shape[0]) != batch_size or int(attention_mask_2d.shape[1]) != seq_len:
        raise ValueError(
            f"Batch/seq shape mismatch: hidden_states={tuple(hidden_states_3d.shape[:2])} "
            f"vs mask={tuple(attention_mask_2d.shape)}."
        )
    if batch_size < 1 or seq_len < 1:
        raise ValueError("Empty batch or sequence length in hidden_states_3d.")

    mask_bool = attention_mask_2d > 0
    lengths = mask_bool.long().sum(dim=1)
    if bool((lengths < 1).any().item()):
        raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")

    seq_pos = lengths.new_tensor(list(range(seq_len))).unsqueeze(0)
    expected_right_pad = seq_pos < lengths.unsqueeze(1)
    if not bool((mask_bool == expected_right_pad).all().item()):
        raise ValueError(
            "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
            "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
        )

    batch_idx = lengths.new_tensor(list(range(batch_size)))
    last_idx = lengths - 1
    return hidden_states_3d[batch_idx, last_idx, :]


def pool_layer0_position_weighted(hidden_states_3d: Any, attention_mask_2d: Any) -> Any:
    """Compute position-weighted Layer-0 surface pooling over strictly right-padded 3D tensors.

    For each sample ``i`` of non-pad length ``L_i``:
        ``h_surf[i] = sum_{t=0}^{L_i - 1} (t + 1) * h[i, t, :] / sum_{t=0}^{L_i - 1} (t + 1)``

    Computes in ``float64`` for ``numpy.ndarray`` and ``float32`` for duck-typed
    ``torch.Tensor`` (ZERO top-level ``torch`` import). Strictly enforces contiguous
    right-padding and guarantees zero contribution from padded positions ``t >= L_i``.
    """
    if isinstance(hidden_states_3d, np.ndarray) or isinstance(attention_mask_2d, np.ndarray):
        hs = np.asarray(hidden_states_3d)
        mask = np.asarray(attention_mask_2d)
        if hs.ndim != 3:
            raise ValueError(f"hidden_states_3d must be 3D (B, T, D), got shape {hs.shape}.")
        if mask.ndim != 2:
            raise ValueError(f"attention_mask_2d must be 2D (B, T), got shape {mask.shape}.")
        if hs.shape[0] != mask.shape[0] or hs.shape[1] != mask.shape[1]:
            raise ValueError(
                f"Batch/seq shape mismatch: hidden_states={hs.shape[:2]} vs mask={mask.shape}."
            )
        if hs.shape[0] < 1 or hs.shape[1] < 1:
            raise ValueError(f"Empty batch or sequence length in hidden_states={hs.shape}.")

        mask_bool = mask > 0
        lengths = np.sum(mask_bool, axis=1, dtype=np.int64)
        if bool(np.any(lengths < 1)):
            raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")

        seq_pos = np.arange(hs.shape[1], dtype=np.int64)[None, :]
        expected_right_pad = seq_pos < lengths[:, None]
        if not bool(np.array_equal(mask_bool, expected_right_pad)):
            raise ValueError(
                "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
                "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
            )

        hs64 = np.asarray(hs, dtype=np.float64)
        pos_weights = np.arange(1, hs64.shape[1] + 1, dtype=np.float64)[None, :]
        weights = np.where(mask_bool, pos_weights, 0.0)
        denom = np.sum(weights, axis=1, keepdims=True)
        masked_hs = np.where(mask_bool[:, :, None], hs64, 0.0)
        return np.sum(masked_hs * weights[:, :, None], axis=1, dtype=np.float64) / denom

    # Duck-typed PyTorch tensor path (zero top-level torch import, float32 accumulation).
    if getattr(hidden_states_3d, "ndim", None) != 3:
        raise ValueError(
            f"hidden_states_3d must be 3D (B, T, D), got shape {getattr(hidden_states_3d, 'shape', None)}."
        )
    if getattr(attention_mask_2d, "ndim", None) != 2:
        raise ValueError(
            f"attention_mask_2d must be 2D (B, T), got shape {getattr(attention_mask_2d, 'shape', None)}."
        )
    batch_size, seq_len = int(hidden_states_3d.shape[0]), int(hidden_states_3d.shape[1])
    if int(attention_mask_2d.shape[0]) != batch_size or int(attention_mask_2d.shape[1]) != seq_len:
        raise ValueError(
            f"Batch/seq shape mismatch: hidden_states={tuple(hidden_states_3d.shape[:2])} "
            f"vs mask={tuple(attention_mask_2d.shape)}."
        )
    if batch_size < 1 or seq_len < 1:
        raise ValueError("Empty batch or sequence length in hidden_states_3d.")

    mask_bool = attention_mask_2d > 0
    lengths = mask_bool.long().sum(dim=1)
    if bool((lengths < 1).any().item()):
        raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")

    seq_pos = lengths.new_tensor(list(range(seq_len))).unsqueeze(0)
    expected_right_pad = seq_pos < lengths.unsqueeze(1)
    if not bool((mask_bool == expected_right_pad).all().item()):
        raise ValueError(
            "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
            "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
        )

    hs32 = hidden_states_3d.float()
    pos_weights = hs32.new_tensor([float(t + 1) for t in range(seq_len)]).unsqueeze(0)
    weights = mask_bool.to(dtype=hs32.dtype) * pos_weights
    denom = weights.sum(dim=1, keepdim=True)
    masked_hs = hs32.masked_fill(~mask_bool.unsqueeze(-1), 0.0)
    return (masked_hs * weights.unsqueeze(-1)).sum(dim=1) / denom


def resolve_input_embedding_module(model: Any) -> Any:
    """Resolve the true input-token embedding module without falling back to ``hidden_states[0]``."""
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        emb_mod = get_emb()
        if emb_mod is not None:
            return emb_mod

    for attr_path in (
        ("backbone", "embeddings"),
        ("model", "embed_tokens"),
        ("transformer", "wte"),
        ("emb",),
    ):
        cur: Any = model
        found = True
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                found = False
                break
        if found:
            return cur

    raise RuntimeError(
        f"Could not resolve input embedding module for {type(model).__name__}; "
        "refusing to silently read outputs.hidden_states[0]."
    )


def _extract_nonpad_lengths_from_attention_mask(attention_mask: Any) -> list[int]:
    if isinstance(attention_mask, np.ndarray):
        arr = np.asarray(attention_mask)
        return [int(v) for v in np.sum(arr > 0, axis=1, dtype=np.int64).tolist()]
    if hasattr(attention_mask, "detach"):
        arr = attention_mask.detach().cpu().numpy()
        return [int(v) for v in np.sum(arr > 0, axis=1, dtype=np.int64).tolist()]
    return [int(sum(1 for x in row if int(x) > 0)) for row in attention_mask]


def _prompt_query_char_span(prompt: str) -> tuple[int, int]:
    now_pos = prompt.rfind("\nNow:")
    ans_pos = prompt.rfind("\nAnswer:")
    if now_pos >= 0 and ans_pos > now_pos + 1:
        return now_pos + 1, ans_pos
    now_fallback = prompt.rfind("Now:")
    ans_fallback = prompt.rfind("Answer:")
    if now_fallback >= 0 and ans_fallback > now_fallback:
        return now_fallback, ans_fallback
    return 0, len(prompt)


def _measure_prefix_token_len(tokenizer: Any, prefix: str) -> int | None:
    if callable(tokenizer):
        try:
            enc = tokenizer(
                [prefix],
                return_tensors="pt",
                padding=False,
                truncation=False,
            )
            if isinstance(enc, Mapping) and "attention_mask" in enc:
                return _extract_nonpad_lengths_from_attention_mask(enc["attention_mask"])[0]
            if isinstance(enc, Mapping) and "input_ids" in enc:
                ids = enc["input_ids"]
                return int(len(ids[0]))
        except Exception:
            pass
    # Only fall back to encode() on real tokenizers exposing vocab_size (avoid
    # mutating stateful test-stub vocabularies on arbitrary prefix strings).
    if hasattr(tokenizer, "vocab_size"):
        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            try:
                return int(len(encode_fn(prefix, add_special_tokens=False)))
            except TypeError:
                try:
                    return int(len(encode_fn(prefix)))
                except Exception:
                    return None
            except Exception:
                return None
    return None


def _clamp_query_span(q_start: int, q_end: int, length_i: int) -> tuple[int, int, int]:
    if length_i <= 1:
        return 0, 1, 0
    qs = max(0, min(int(q_start), length_i))
    qe = max(0, min(int(q_end), length_i))
    if qe <= qs:
        qs = 0
        qe = length_i - 1
    pre_answer = max(0, qe - 1)
    return qs, qe, pre_answer


def locate_query_clause_token_spans(
    tokenizer: Any,
    prompts_text: Sequence[str],
    *,
    lengths: Sequence[int] | None = None,
) -> list[tuple[int, int, int]]:
    """Locate ``(q_start_tok, q_end_tok, pre_answer_tok)`` for each prompt.

    Guarantees ``0 <= q_start_tok < q_end_tok <= L_i`` and ``0 <= pre_answer_tok < L_i``
    on both fast/slow HuggingFace tokenizers and stub tokenizers.
    """
    if isinstance(prompts_text, (str, bytes)) or not isinstance(prompts_text, Sequence):
        raise ValueError("prompts_text must be a non-empty sequence of strings.")
    n_prompts = len(prompts_text)
    if n_prompts < 1:
        raise ValueError("prompts_text must not be empty.")
    for idx, p in enumerate(prompts_text):
        if not isinstance(p, str):
            raise ValueError(f"prompts_text[{idx}] must be a string (got {type(p).__name__}).")

    resolved_lengths: list[int] | None = None
    if lengths is not None:
        if len(lengths) != n_prompts:
            raise ValueError(
                f"lengths ({len(lengths)}) must match prompts_text ({n_prompts})."
            )
        resolved_lengths = [int(v) for v in lengths]
        if any(v < 1 for v in resolved_lengths):
            raise ValueError("All prompt token lengths must be >= 1.")

    if bool(getattr(tokenizer, "is_fast", False)) and callable(tokenizer):
        try:
            enc = tokenizer(
                list(prompts_text),
                return_offsets_mapping=True,
                padding=True,
                truncation=False,
            )
            if isinstance(enc, Mapping) and "offset_mapping" in enc:
                if resolved_lengths is None:
                    if "attention_mask" in enc:
                        resolved_lengths = _extract_nonpad_lengths_from_attention_mask(
                            enc["attention_mask"]
                        )
                    else:
                        resolved_lengths = [int(len(row)) for row in enc["offset_mapping"]]
                offsets_batch = enc["offset_mapping"]
                if hasattr(offsets_batch, "tolist"):
                    offsets_batch = offsets_batch.tolist()
                spans_fast: list[tuple[int, int, int]] = []
                for idx, prompt in enumerate(prompts_text):
                    l_i = resolved_lengths[idx]
                    c_start, c_end = _prompt_query_char_span(prompt)
                    row_offsets = offsets_batch[idx][:l_i]
                    overlap = [
                        t
                        for t, off in enumerate(row_offsets)
                        if int(off[1]) > int(off[0])
                        and int(off[0]) < c_end
                        and int(off[1]) > c_start
                    ]
                    if overlap:
                        qs, qe = overlap[0], overlap[-1] + 1
                    else:
                        qs, qe = 0, (l_i - 1 if l_i > 1 else 1)
                    spans_fast.append(_clamp_query_span(qs, qe, l_i))
                return spans_fast
        except Exception:
            pass

    if resolved_lengths is None:
        if callable(tokenizer):
            try:
                enc_full = tokenizer(
                    list(prompts_text),
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                )
                if isinstance(enc_full, Mapping) and "attention_mask" in enc_full:
                    resolved_lengths = _extract_nonpad_lengths_from_attention_mask(
                        enc_full["attention_mask"]
                    )
            except Exception:
                resolved_lengths = None
        if resolved_lengths is None:
            resolved_lengths = []
            for p in prompts_text:
                m_len = _measure_prefix_token_len(tokenizer, p)
                resolved_lengths.append(max(1, m_len if m_len is not None else 1))

    spans_slow: list[tuple[int, int, int]] = []
    for idx, prompt in enumerate(prompts_text):
        l_i = resolved_lengths[idx]
        c_start, c_end = _prompt_query_char_span(prompt)
        n_before = _measure_prefix_token_len(tokenizer, prompt[:c_start])
        n_upto = _measure_prefix_token_len(tokenizer, prompt[:c_end])
        if n_before is None or n_upto is None:
            spans_slow.append(_clamp_query_span(0, l_i - 1 if l_i > 1 else 1, l_i))
        else:
            spans_slow.append(_clamp_query_span(n_before, n_upto, l_i))
    return spans_slow


def _validate_right_padded_and_spans(
    hidden_states_3d: Any,
    attention_mask_2d: Any,
    spans: Sequence[tuple[int, int, int]],
) -> tuple[bool, Any, Any, list[int]]:
    is_numpy = isinstance(hidden_states_3d, np.ndarray) or isinstance(
        attention_mask_2d, np.ndarray
    )
    if is_numpy:
        hs = np.asarray(hidden_states_3d)
        mask = np.asarray(attention_mask_2d)
        if hs.ndim != 3:
            raise ValueError(f"hidden_states_3d must be 3D (B, T, D), got shape {hs.shape}.")
        if mask.ndim != 2:
            raise ValueError(f"attention_mask_2d must be 2D (B, T), got shape {mask.shape}.")
        if hs.shape[0] != mask.shape[0] or hs.shape[1] != mask.shape[1]:
            raise ValueError(
                f"Batch/seq shape mismatch: hidden_states={hs.shape[:2]} vs mask={mask.shape}."
            )
        if hs.shape[0] < 1 or hs.shape[1] < 1:
            raise ValueError(f"Empty batch or sequence length in hidden_states={hs.shape}.")

        mask_bool = mask > 0
        lengths = np.sum(mask_bool, axis=1, dtype=np.int64)
        if bool(np.any(lengths < 1)):
            raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")
        seq_pos = np.arange(hs.shape[1], dtype=np.int64)[None, :]
        expected_right_pad = seq_pos < lengths[:, None]
        if not bool(np.array_equal(mask_bool, expected_right_pad)):
            raise ValueError(
                "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
                "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
            )
        lengths_list = [int(v) for v in lengths.tolist()]
        hs_obj, mask_obj = hs, mask_bool
    else:
        if getattr(hidden_states_3d, "ndim", None) != 3:
            raise ValueError(
                f"hidden_states_3d must be 3D (B, T, D), got shape {getattr(hidden_states_3d, 'shape', None)}."
            )
        if getattr(attention_mask_2d, "ndim", None) != 2:
            raise ValueError(
                f"attention_mask_2d must be 2D (B, T), got shape {getattr(attention_mask_2d, 'shape', None)}."
            )
        batch_size, seq_len = int(hidden_states_3d.shape[0]), int(hidden_states_3d.shape[1])
        if int(attention_mask_2d.shape[0]) != batch_size or int(attention_mask_2d.shape[1]) != seq_len:
            raise ValueError(
                f"Batch/seq shape mismatch: hidden_states={tuple(hidden_states_3d.shape[:2])} "
                f"vs mask={tuple(attention_mask_2d.shape)}."
            )
        if batch_size < 1 or seq_len < 1:
            raise ValueError("Empty batch or sequence length in hidden_states_3d.")
        mask_bool = attention_mask_2d > 0
        lengths = mask_bool.long().sum(dim=1)
        if bool((lengths < 1).any().item()):
            raise ValueError("Every row in attention_mask_2d must have at least 1 non-pad token.")
        seq_pos = lengths.new_tensor(list(range(seq_len))).unsqueeze(0)
        expected_right_pad = seq_pos < lengths.unsqueeze(1)
        if not bool((mask_bool == expected_right_pad).all().item()):
            raise ValueError(
                "attention_mask_2d must be strictly right-padded (contiguous non-zero prefix "
                "per row) to preserve bit-exact Mamba SSM & causal Transformer parity."
            )
        lengths_list = [int(v) for v in lengths.detach().cpu().tolist()]
        hs_obj, mask_obj = hidden_states_3d, mask_bool

    if len(spans) != len(lengths_list):
        raise ValueError(
            f"spans length ({len(spans)}) must match batch size ({len(lengths_list)})."
        )
    for i, (qs, qe, pa) in enumerate(spans):
        l_i = lengths_list[i]
        if qs < 0 or qe > l_i or qe <= qs:
            raise ValueError(
                f"Invalid query span {(qs, qe)} for row {i} with length {l_i}."
            )
        if pa < 0 or pa >= l_i:
            raise ValueError(
                f"Invalid pre_answer_tok {pa} for row {i} with length {l_i}."
            )
    return is_numpy, hs_obj, mask_obj, lengths_list


def pool_layer0_query_clause_mean(
    hidden_states_3d: Any,
    attention_mask_2d: Any,
    spans: Sequence[tuple[int, int, int]],
) -> Any:
    """Compute unweighted Layer-0 mean over ``[q_start_tok, q_end_tok)`` per prompt."""
    is_numpy, hs_obj, _mask_bool, _lengths = _validate_right_padded_and_spans(
        hidden_states_3d, attention_mask_2d, spans
    )
    if is_numpy:
        hs64 = np.asarray(hs_obj, dtype=np.float64)
        bsz, _, dim = hs64.shape
        out = np.zeros((bsz, dim), dtype=np.float64)
        for i, (qs, qe, _pa) in enumerate(spans):
            out[i] = np.mean(hs64[i, qs:qe, :], axis=0, dtype=np.float64)
        return out

    hs32 = hs_obj.float()
    rows = [hs32[i, qs:qe, :].mean(dim=0) for i, (qs, qe, _pa) in enumerate(spans)]
    return _stack_tensor_rows(rows)


def _stack_tensor_rows(rows: Sequence[Any]) -> Any:
    out = rows[0].new_empty((len(rows), int(rows[0].shape[0])))
    for i, r in enumerate(rows):
        out[i] = r
    return out


def select_layer0_pre_answer_token(
    hidden_states_3d: Any,
    attention_mask_2d: Any,
    spans: Sequence[tuple[int, int, int]],
) -> Any:
    """Gather the Layer-0 token embedding at ``pre_answer_tok`` (before ``\\nAnswer:``)."""
    is_numpy, hs_obj, _mask_bool, _lengths = _validate_right_padded_and_spans(
        hidden_states_3d, attention_mask_2d, spans
    )
    pa_idx = [int(sp[2]) for sp in spans]
    if is_numpy:
        batch_idx = np.arange(len(pa_idx), dtype=np.int64)
        return hs_obj[batch_idx, np.asarray(pa_idx, dtype=np.int64), :]

    hs32 = hs_obj.float()
    idx_t = hs32.new_tensor(pa_idx).long()
    b_t = idx_t.new_tensor(list(range(len(pa_idx))))
    return hs32[b_t, idx_t, :]


def select_scenarios_for_mode(
    mode: str,
    *,
    seed: int = 17000,
) -> tuple[ScenarioSpec, ...]:
    """Build deterministic exp17 scenarios for ``full``, ``pilot``, or ``quick`` mode."""
    if mode == "full":
        return build_exp17_scenarios(n_anchors=160, quick=False, seed=seed)
    if mode == "quick":
        return build_exp17_scenarios(quick=True, seed=seed)
    if mode == "pilot":
        full_suite = build_exp17_scenarios(n_anchors=160, quick=False, seed=seed)
        by_id = {sc.scenario_id: sc for sc in full_suite}
        missing = [sid for sid in PILOT_SCENARIO_IDS if sid not in by_id]
        if missing:
            raise ValueError(f"Pilot scenario IDs missing from scenario suite: {missing}.")
        return tuple(by_id[sid] for sid in PILOT_SCENARIO_IDS)
    raise ValueError(f"Unsupported mode {mode!r}; expected one of ('full', 'pilot', 'quick').")


def compute_extraction_config_signature(
    *,
    models: Sequence[ModelSpec],
    depth_pcts: Sequence[float],
    scenarios: Sequence[ScenarioSpec],
    mode: str,
    seed: int,
    mock_models: bool,
    bf16: bool,
    storage_dtype: str = "float32",
    layer0_extraction_mode: str = LAYER0_EXTRACTION_MODE,
    extract_layer0_controls: bool = True,
    layer0_source: str = LAYER0_SOURCE_DEFAULT,
) -> str:
    """Compute a deterministic SHA-256 signature for Stage 1 extraction caching."""
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {VALID_STORAGE_DTYPES} (got {storage_dtype!r})."
        )
    if not isinstance(layer0_extraction_mode, str) or not layer0_extraction_mode.strip():
        raise ValueError(
            f"layer0_extraction_mode must be a non-empty string (got {layer0_extraction_mode!r})."
        )
    if not isinstance(layer0_source, str) or not layer0_source.strip():
        raise ValueError(
            f"layer0_source must be a non-empty string (got {layer0_source!r})."
        )
    return compute_exp17_config_signature(
        model_ids=[m.body_id for m in models],
        depth_pcts=depth_pcts,
        n_scenarios=len(scenarios),
        n_anchors=scenarios[0].n_anchors,
        seed=seed,
        scenario_version=EXP17_SCENARIO_VERSION,
        bundle_schema_version=EXP17_BUNDLE_SCHEMA_VERSION,
        preprocess_version=EXP17_PREPROCESS_VERSION,
        extra={
            "extract_manifest_schema": EXTRACT_MANIFEST_SCHEMA_VERSION,
            "mode": str(mode),
            "mock_models": bool(mock_models),
            "bf16": bool(bf16),
            "storage_dtype": str(storage_dtype),
            "layer0_extraction_mode": str(layer0_extraction_mode),
            "extract_layer0_controls": bool(extract_layer0_controls),
            "layer0_source": str(layer0_source),
            "models": [m.to_dict() for m in models],
            "scenario_ids": [sc.scenario_id for sc in scenarios],
        },
    )


def compute_logits_metrics_fp32_numpy(
    logits_2d: np.ndarray,
    candidate_token_ids: Sequence[Sequence[int]],
    target_candidate_indices: Sequence[int],
    target_vocab_token_sets: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy fp32 Shannon entropy, candidate top-1 acc, and vocab top-1 acc."""
    logits32 = np.asarray(logits_2d, dtype=np.float32)
    if logits32.ndim != 2 or logits32.shape[0] < 1 or logits32.shape[1] < 1:
        raise ValueError(f"logits_2d must have shape (B >= 1, V >= 1), got {logits32.shape}.")
    if not bool(np.all(np.isfinite(logits32))):
        raise ValueError("logits_2d contains NaN or Inf values.")

    bsz = int(logits32.shape[0])
    # Compute log-softmax & full-vocab Shannon entropy in fp64 from fp32 logits so extreme
    # finite ranges never overflow to -inf and 0 * (-inf) never produces NaN.
    logits64 = logits32.astype(np.float64, copy=False)
    max_logits = np.max(logits64, axis=-1, keepdims=True)
    shifted = logits64 - max_logits
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)
    terms = np.where(probs > 0.0, probs * log_probs, 0.0)
    entropies = -np.sum(terms, axis=-1, dtype=np.float64)
    entropies = np.maximum(entropies, 0.0).astype(np.float32)
    if not bool(np.all(np.isfinite(entropies))):
        raise ValueError("Computed non-finite Shannon entropies.")

    cand_correct = np.zeros(bsz, dtype=np.float32)
    vocab_correct = np.zeros(bsz, dtype=np.float32)
    top1_ids = np.argmax(logits32, axis=-1)

    for i in range(bsz):
        cids = list(candidate_token_ids[i])
        t_idx = int(target_candidate_indices[i])
        c_scores = log_probs[i, cids]
        pred_idx = int(np.argmax(c_scores))
        cand_correct[i] = 1.0 if pred_idx == t_idx else 0.0
        vocab_correct[i] = 1.0 if int(top1_ids[i]) in set(target_vocab_token_sets[i]) else 0.0

    return entropies, cand_correct, vocab_correct


# ---------------------------------------------------------------------------
# Atomic Cache Validation Helper
# ---------------------------------------------------------------------------


def _try_load_valid_cache(
    st_path: Path,
    meta_path: Path,
    *,
    expected_config_signature: str,
    model: ModelSpec,
    scenario: ScenarioSpec,
    depth_pcts: Sequence[float],
    extract_layer0_controls: bool = True,
) -> dict[str, Any] | None:
    """Return validated metadata dict if cached shard is intact and matches signature."""
    if not st_path.is_file() or not meta_path.is_file():
        return None
    try:
        tensors, meta = load_activation_bundle(
            st_path,
            metadata_path=meta_path,
            expected_config_signature=expected_config_signature,
        )
    except Exception:
        return None

    if meta.get("body_id") != model.body_id or meta.get("scenario_id") != scenario.scenario_id:
        return None
    if meta.get("hf_model_id") != model.hf_model_id or meta.get("body_family") != model.family:
        return None
    if int(meta.get("n_anchors", -1)) != scenario.n_anchors:
        return None

    required_int_keys = ("n_layers", "hidden_dim")
    for ik in required_int_keys:
        val = meta.get(ik)
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
            return None

    required_float_keys = (
        "accuracy",
        "candidate_top1_acc",
        "vocab_top1_acc",
        "mean_entropy",
        "single_token_target_rate",
    )
    for fk in required_float_keys:
        val = meta.get(fk)
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            return None
        if not math.isfinite(float(val)):
            return None

    emb_keys = [depth_tensor_key(d) for d in depth_pcts]
    if extract_layer0_controls and any(abs(float(d)) <= 1e-9 for d in depth_pcts):
        emb_keys.extend([LAYER0_QUERY_CLAUSE_KEY, LAYER0_PRE_ANSWER_KEY])
    vec_keys = ["entropies", "candidate_correct", "vocab_correct"]
    for ek in emb_keys:
        if ek not in tensors:
            return None
        arr = tensors[ek]
        if arr.ndim != 2 or arr.shape[0] != scenario.n_anchors or arr.shape[1] < 1:
            return None
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    for vk in vec_keys:
        if vk not in tensors:
            return None
        arr = tensors[vk]
        if arr.ndim != 1 or arr.shape[0] != scenario.n_anchors:
            return None
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            return None
    return meta


def _pack_embeddings_with_fp16_guard(
    emb_by_depth: Mapping[float, np.ndarray],
    *,
    storage_dtype: str = "float32",
    extra_emb_tensors: Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Pack extracted hidden states in ``float32`` (default) or overflow-guarded ``float16``."""
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {VALID_STORAGE_DTYPES} (got {storage_dtype!r})."
        )

    named_arrays: dict[str, np.ndarray] = {
        depth_tensor_key(d): arr for d, arr in emb_by_depth.items()
    }
    if extra_emb_tensors is not None:
        for k, arr in extra_emb_tensors.items():
            named_arrays[str(k)] = arr

    use_fp32 = storage_dtype == "float32"
    for arr in named_arrays.values():
        a32 = np.asarray(arr, dtype=np.float32)
        if not bool(np.all(np.isfinite(a32))):
            raise ValueError("Extracted hidden states contain non-finite values.")
        if not use_fp32:
            if float(np.max(np.abs(a32))) > 65000.0:
                use_fp32 = True
            else:
                a16 = a32.astype(np.float16)
                if not bool(np.all(np.isfinite(a16))):
                    use_fp32 = True

    target_dtype = np.float32 if use_fp32 else np.float16
    tensors = {
        k: np.ascontiguousarray(np.asarray(arr, dtype=target_dtype))
        for k, arr in named_arrays.items()
    }
    return tensors, ("float32" if use_fp32 else "float16")


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Mock Extractor (--mock-models)
# ---------------------------------------------------------------------------


def _mock_model_dims_and_layers(model: ModelSpec, model_idx: int) -> tuple[int, int]:
    preset: dict[str, tuple[int, int]] = {
        "qwen25_1p5b": (64, 28),
        "smollm2_1p7b": (96, 24),
        "mamba_1p4b": (80, 48),
    }
    if model.body_id in preset:
        return preset[model.body_id]
    dim = 64 + (model_idx % 4) * 16
    layers = 24 + (model_idx % 4) * 6
    return dim, layers


def _random_orthonormal_rows(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    mat = rng.standard_normal((cols, rows))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q.T.astype(np.float64, copy=False)


def _commuting_rotations(dim: int, rng: np.random.Generator) -> np.ndarray:
    n_planes = dim // 2
    u_basis, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    angles = np.array(
        [
            [0.45 + 0.17 * p for p in range(n_planes)],
            [0.95 - 0.11 * p for p in range(n_planes)],
            [-0.60 + 0.21 * p for p in range(n_planes)],
            [1.30 - 0.19 * p for p in range(n_planes)],
        ],
        dtype=np.float64,
    )
    rots = np.zeros((4, dim, dim), dtype=np.float64)
    for a in range(4):
        blk = np.eye(dim, dtype=np.float64)
        for p in range(n_planes):
            th = float(angles[a, p])
            c, s = math.cos(th), math.sin(th)
            blk[2 * p, 2 * p] = c
            blk[2 * p, 2 * p + 1] = -s
            blk[2 * p + 1, 2 * p] = s
            blk[2 * p + 1, 2 * p + 1] = c
        rots[a] = u_basis @ blk @ u_basis.T
    return rots


def _noncommuting_rotations(dim: int, rng: np.random.Generator) -> np.ndarray:
    rots = np.zeros((4, dim, dim), dtype=np.float64)
    for a in range(4):
        q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
        signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
        rots[a] = q * signs[None, :]
    return rots


def _mock_scenario_latent(
    sc: ScenarioSpec,
    latent_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """Generate planted latent geometry, base entropy, and base candidate accuracy."""
    n = sc.n_anchors
    n_planes = latent_dim // 2

    if sc.algebra_class in ("commutative", "noncommutative") and sc.n_base_states is not None:
        n_base = sc.n_base_states
        grid_a = max(2, int(round(math.sqrt(n_base))))
        grid_b = (n_base + grid_a - 1) // grid_a
        phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        coords_a = np.array(
            [2.0 * math.pi * (i % grid_a) / grid_a + phase_a for i in range(n_base)],
            dtype=np.float64,
        )
        coords_b = np.array(
            [2.0 * math.pi * (i // grid_a) / max(grid_b, 1) + phase_b for i in range(n_base)],
            dtype=np.float64,
        )
        base_z = np.zeros((n_base, latent_dim), dtype=np.float64)
        for p in range(n_planes):
            k1 = (p % 3) + 1
            k2 = (p // 3) + 1
            ang = k1 * coords_a + k2 * coords_b + 0.17 * p
            base_z[:, 2 * p] = np.cos(ang)
            base_z[:, 2 * p + 1] = np.sin(ang)
        base_z += rng.normal(0.0, 0.25, size=base_z.shape)

        rots = (
            _commuting_rotations(latent_dim, rng)
            if sc.algebra_class == "commutative"
            else _noncommuting_rotations(latent_dim, rng)
        )
        z = np.zeros((n, latent_dim), dtype=np.float64)
        for b in range(n_base):
            src = b * 5
            z[src] = base_z[b]
            for a in range(4):
                z[src + 1 + a] = base_z[b] @ rots[a].T
        z /= max(float(np.std(z)), 1e-12)
        return z, float(rng.uniform(0.45, 0.65)), 0.72

    if sc.anomaly_label == 0:
        z = np.zeros((n, latent_dim), dtype=np.float64)
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + float(
            rng.uniform(0.0, 2.0 * math.pi)
        )
        cluster_ids = np.arange(n) % 4
        cluster_centers = rng.normal(0.0, 1.4, size=(4, latent_dim))
        for p in range(n_planes):
            freq = 1 + (p % 3)
            z[:, 2 * p] = np.cos(freq * angles + 0.2 * p)
            z[:, 2 * p + 1] = np.sin(freq * angles + 0.2 * p)
        z += 0.65 * cluster_centers[cluster_ids]
        z += rng.normal(0.0, 0.12, size=z.shape)
        z /= max(float(np.std(z)), 1e-12)
        return z, float(rng.uniform(0.45, 0.65)), 0.78

    g_factors = rng.normal(0.0, 1.0, size=(n, 2))
    g_axes = _random_orthonormal_rows(rng, 2, latent_dim)
    z = 3.2 * (g_factors @ g_axes) + rng.normal(0.0, 0.75, size=(n, latent_dim))
    z /= max(float(np.std(z)), 1e-12)
    return z, float(rng.uniform(0.47, 0.67)), 0.28


def _depth_mix_alpha(pct: float) -> float:
    x = float(pct) / 100.0
    if x <= 0.0:
        return 0.0
    if x <= 0.75:
        return float(min(0.96, 1.28 * x))
    return float(max(0.82, 0.96 - 0.32 * (x - 0.75)))


def _extract_model_mock(
    model: ModelSpec,
    model_idx: int,
    scenarios: Sequence[ScenarioSpec],
    depth_pcts: Sequence[float],
    *,
    activations_dir: Path,
    config_signature: str,
    seed: int,
    resume: bool,
    storage_dtype: str = "float32",
    extract_layer0_controls: bool = True,
) -> dict[str, Any]:
    """Deterministic pure-NumPy mock extractor mirroring Stage 1 bundle format."""
    t_model0 = time.perf_counter()
    hidden_dim, n_layers = _mock_model_dims_and_layers(model, model_idx)
    layer_idx_map = resolve_depth_layer_indices(n_layers, depth_pcts)
    latent_dim = 6 if scenarios[0].n_anchors <= 40 else 16
    has_l0 = any(abs(float(d)) <= 1e-9 for d in depth_pcts)

    # Deterministic per-model projections & anisotropy shifts derived only from seed + model_idx.
    proj_rng = np.random.default_rng(seed + 7919 * (model_idx + 1))
    surf_proj = _random_orthonormal_rows(proj_rng, latent_dim, hidden_dim)
    deep_proj = _random_orthonormal_rows(proj_rng, latent_dim, hidden_dim)
    aniso_vec = proj_rng.standard_normal(hidden_dim)
    aniso_vec = (aniso_vec / max(float(np.linalg.norm(aniso_vec)), 1e-12)) * 12.0

    model_dir = activations_dir / model.body_id
    model_dir.mkdir(parents=True, exist_ok=True)

    cache_hits = 0
    extracted_count = 0
    cand_accs: list[float] = []
    vocab_accs: list[float] = []
    mean_ents: list[float] = []
    single_tok_rates: list[float] = []
    collision_rates: list[float] = []
    file_entries: dict[str, dict[str, str]] = {}

    for s_idx, sc in enumerate(scenarios):
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{model.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model.body_id}/{sc.scenario_id}.json",
        }

        if resume:
            cached_meta = _try_load_valid_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=model,
                scenario=sc,
                depth_pcts=depth_pcts,
                extract_layer0_controls=extract_layer0_controls,
            )
            if cached_meta is not None:
                cache_hits += 1
                cand_accs.append(float(cached_meta["candidate_top1_acc"]))
                vocab_accs.append(float(cached_meta["vocab_top1_acc"]))
                mean_ents.append(float(cached_meta["mean_entropy"]))
                single_tok_rates.append(float(cached_meta["single_token_target_rate"]))
                collision_rates.append(
                    float(cached_meta.get("candidate_first_token_collision_rate", 0.0))
                )
                continue

        t_sc0 = time.perf_counter()
        # Shared scenario latent (identical across models for genuine cross-body consensus).
        sc_shared_rng = np.random.default_rng(seed + 1009 + s_idx * 43)
        surf_z = sc_shared_rng.normal(0.0, 1.0, size=(sc.n_anchors, latent_dim))
        deep_z, base_ent, base_acc = _mock_scenario_latent(sc, latent_dim, sc_shared_rng)
        base_noise_std = float(sc_shared_rng.uniform(0.05, 0.14))

        # Per-(scenario, model) independent jitter.
        bm_rng = np.random.default_rng(seed + 40009 + s_idx * 97 + model_idx * 313)
        entropies = np.clip(
            bm_rng.normal(base_ent + 0.02 * model_idx, 0.08, size=(sc.n_anchors,)),
            0.05,
            3.0,
        ).astype(np.float32)

        p_cand = float(np.clip(base_acc - 0.03 * model_idx, 0.1, 0.95))
        cand_correct = (bm_rng.uniform(0.0, 1.0, size=(sc.n_anchors,)) < p_cand).astype(np.float32)
        vocab_correct = (
            cand_correct * (bm_rng.uniform(0.0, 1.0, size=(sc.n_anchors,)) < 0.85)
        ).astype(np.float32)

        emb_by_depth: dict[float, np.ndarray] = {}
        for d_pct in depth_pcts:
            alpha = _depth_mix_alpha(d_pct)
            surf_h = surf_z @ surf_proj
            if sc.anomaly_label == 1 and d_pct >= 50.0:
                deep_h = (deep_z @ deep_proj) + bm_rng.normal(0.0, 0.16, size=(sc.n_anchors, hidden_dim))
            else:
                deep_h = (deep_z @ deep_proj) + bm_rng.normal(
                    0.0, base_noise_std, size=(sc.n_anchors, hidden_dim)
                )
            surf_noise = bm_rng.normal(0.0, 0.06, size=(sc.n_anchors, hidden_dim))
            h = (1.0 - alpha) * (surf_h + surf_noise) + alpha * deep_h + aniso_vec[None, :]
            emb_by_depth[float(d_pct)] = h

        extra_emb: dict[str, np.ndarray] = {}
        d0_pa_max_std: float | None = None
        if has_l0 and extract_layer0_controls:
            surf_h0 = surf_z @ surf_proj
            qc_h = surf_h0 + bm_rng.normal(0.0, 0.05, size=(sc.n_anchors, hidden_dim)) + aniso_vec[None, :]
            pa_h = surf_h0 + bm_rng.normal(0.0, 0.07, size=(sc.n_anchors, hidden_dim)) + aniso_vec[None, :]
            extra_emb[LAYER0_QUERY_CLAUSE_KEY] = qc_h
            extra_emb[LAYER0_PRE_ANSWER_KEY] = pa_h
            d0_pa_max_std = float(np.max(np.std(pa_h, axis=0)))

        tensors, emb_dtype = _pack_embeddings_with_fp16_guard(
            emb_by_depth,
            storage_dtype=storage_dtype,
            extra_emb_tensors=extra_emb,
        )
        tensors["entropies"] = np.ascontiguousarray(entropies, dtype=np.float32)
        tensors["candidate_correct"] = np.ascontiguousarray(cand_correct, dtype=np.float32)
        tensors["vocab_correct"] = np.ascontiguousarray(vocab_correct, dtype=np.float32)

        cand_acc = float(np.mean(cand_correct))
        vocab_acc = float(np.mean(vocab_correct))
        mean_ent = float(np.mean(entropies))
        single_tok_rate = 1.0

        meta = {
            "config_signature": config_signature,
            "body_id": model.body_id,
            "hf_model_id": model.hf_model_id,
            "body_family": model.family,
            "scenario_id": sc.scenario_id,
            "n_anchors": int(sc.n_anchors),
            "n_layers": int(n_layers),
            "hidden_dim": int(hidden_dim),
            "depth_pcts": [float(d) for d in depth_pcts],
            "layer_index_by_depth": {depth_label(d): int(layer_idx_map[d]) for d in depth_pcts},
            "depth_tensor_keys": {depth_label(d): depth_tensor_key(d) for d in depth_pcts},
            "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
            "layer0_source": LAYER0_SOURCE_DEFAULT,
            "extract_layer0_controls": bool(extract_layer0_controls),
            "l0_vs_hidden_states0_min_cos": 1.0 if has_l0 else None,
            "l0_vs_hidden_states0_max_abs_diff": 0.0 if has_l0 else None,
            "d0_pre_answer_max_std": d0_pa_max_std,
            "embedding_dtype": emb_dtype,
            "accuracy": cand_acc,
            "candidate_top1_acc": cand_acc,
            "vocab_top1_acc": vocab_acc,
            "mean_entropy": mean_ent,
            "single_token_target_rate": single_tok_rate,
            "candidate_first_token_collision_rate": 0.0,
            "mock_model": True,
            "extract_elapsed_sec": float(time.perf_counter() - t_sc0),
        }
        save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)

        extracted_count += 1
        cand_accs.append(cand_acc)
        vocab_accs.append(vocab_acc)
        mean_ents.append(mean_ent)
        single_tok_rates.append(single_tok_rate)
        collision_rates.append(0.0)

    return {
        "model_summary": {
            "body_id": model.body_id,
            "hf_model_id": model.hf_model_id,
            "family": model.family,
            "n_layers": int(n_layers),
            "hidden_dim": int(hidden_dim),
            "dtype_used": f"mock_{storage_dtype}",
            "device_used": "cpu_mock",
            "peak_vram_mb": None,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": int(cache_hits),
            "extracted_count": int(extracted_count),
            "mean_candidate_top1_acc": float(np.mean(cand_accs)) if cand_accs else 0.0,
            "mean_vocab_top1_acc": float(np.mean(vocab_accs)) if vocab_accs else 0.0,
            "mean_entropy": float(np.mean(mean_ents)) if mean_ents else 0.0,
            "mean_single_token_target_rate": (
                float(np.mean(single_tok_rates)) if single_tok_rates else 0.0
            ),
            "mean_candidate_first_token_collision_rate": (
                float(np.mean(collision_rates)) if collision_rates else 0.0
            ),
        },
        "files": file_entries,
    }


# ---------------------------------------------------------------------------
# Real Hugging Face GPU/CPU Extractor (Lazy torch/transformers imports)
# ---------------------------------------------------------------------------


def _standalone_space_token_ids(tokenizer: Any) -> frozenset[int]:
    """Identify standalone bare-space token IDs (e.g. Qwen2.5 token 220 before digits)."""
    ids = tokenizer.encode(" ", add_special_tokens=False)
    return frozenset(int(t) for t in ids) if len(ids) == 1 else frozenset()


def _is_pure_whitespace_token(tokenizer: Any, token_id: int, space_token_ids: frozenset[int]) -> bool:
    if token_id in space_token_ids:
        return True
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            decoded = decode_fn([int(token_id)], skip_special_tokens=False)
            if isinstance(decoded, str) and decoded.strip() == "":
                return True
        except Exception:
            pass
    return False


def _first_token_id_and_is_single(
    tokenizer: Any,
    text: str,
    *,
    space_token_ids: frozenset[int] | None = None,
) -> tuple[int, bool]:
    """Encode ``' ' + text`` (falling back to ``text`` if empty or split into bare space + content).

    Prevents BPE digit-splitting tokenizers (notably Qwen2.5 where ``' 3' -> [space, '3']``)
    from colliding every candidate onto the shared leading space token ID, while preserving
    honest ``is_single`` reporting for ``' ' + text``.
    """
    sp_ids = _standalone_space_token_ids(tokenizer) if space_token_ids is None else space_token_ids
    spaced_ids = tokenizer.encode(" " + text, add_special_tokens=False)
    is_single = len(spaced_ids) == 1

    if len(spaced_ids) > 0:
        first_tid = int(spaced_ids[0])
        if len(spaced_ids) == 1 or not _is_pure_whitespace_token(tokenizer, first_tid, sp_ids):
            return first_tid, is_single
        # Leading token is a standalone whitespace token (e.g. [' ', '3']); resolve to content token.
        unspaced_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(unspaced_ids) > 0:
            return int(unspaced_ids[0]), is_single
        return int(spaced_ids[1]), is_single

    unspaced_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(unspaced_ids) == 0:
        raise ValueError(f"Tokenizer produced 0 tokens for candidate {text!r}.")
    return int(unspaced_ids[0]), (len(unspaced_ids) == 1)


def _target_vocab_match_ids(
    tokenizer: Any,
    target: str,
    *,
    space_token_ids: frozenset[int] | None = None,
) -> tuple[int, ...]:
    """Return valid top-1 vocab IDs matching ``' ' + target`` or ``target`` (never bare space)."""
    sp_ids = _standalone_space_token_ids(tokenizer) if space_token_ids is None else space_token_ids
    matched: list[int] = []
    for variant in (" " + target, target):
        ids = tokenizer.encode(variant, add_special_tokens=False)
        if len(ids) == 0:
            continue
        tid = int(ids[0])
        if len(ids) > 1 and _is_pure_whitespace_token(tokenizer, tid, sp_ids):
            continue
        if tid not in matched:
            matched.append(tid)
    return tuple(matched)


def _resolve_torch_device_and_dtype(
    torch_mod: Any,
    *,
    device_arg: str,
    bf16: bool,
) -> tuple[Any, Any, str]:
    if device_arg == "auto":
        if torch_mod.cuda.is_available():
            dev_str = "cuda"
        elif hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            dev_str = "mps"
        else:
            dev_str = "cpu"
    else:
        dev_str = device_arg

    device = torch_mod.device(dev_str)
    if bf16 and device.type == "cuda":
        if torch_mod.cuda.is_bf16_supported():
            return device, torch_mod.bfloat16, "bfloat16"
        return device, torch_mod.float16, "float16"
    return device, torch_mod.float32, "float32"


def _extract_model_hf(
    model_spec: ModelSpec,
    scenarios: Sequence[ScenarioSpec],
    depth_pcts: Sequence[float],
    *,
    activations_dir: Path,
    config_signature: str,
    batch_size: int,
    device_arg: str,
    bf16: bool,
    resume: bool,
    storage_dtype: str = "float32",
    extract_layer0_controls: bool = True,
) -> dict[str, Any]:
    """Load one HF model, extract all pending scenarios with right-padding, then free VRAM."""
    t_model0 = time.perf_counter()
    model_dir = activations_dir / model_spec.body_id
    model_dir.mkdir(parents=True, exist_ok=True)
    has_l0_depth = any(abs(float(d)) <= 1e-9 for d in depth_pcts)

    file_entries: dict[str, dict[str, str]] = {}
    cached_metas: dict[str, dict[str, Any]] = {}
    pending_scenarios: list[ScenarioSpec] = []

    for sc in scenarios:
        st_path = model_dir / f"{sc.scenario_id}.safetensors"
        meta_path = model_dir / f"{sc.scenario_id}.json"
        file_entries[sc.scenario_id] = {
            "safetensors": f"{model_spec.body_id}/{sc.scenario_id}.safetensors",
            "metadata": f"{model_spec.body_id}/{sc.scenario_id}.json",
        }
        if resume:
            meta = _try_load_valid_cache(
                st_path,
                meta_path,
                expected_config_signature=config_signature,
                model=model_spec,
                scenario=sc,
                depth_pcts=depth_pcts,
                extract_layer0_controls=extract_layer0_controls,
            )
            if meta is not None:
                cached_metas[sc.scenario_id] = meta
                continue
        pending_scenarios.append(sc)

    if len(pending_scenarios) == 0:
        sample_meta = next(iter(cached_metas.values()))
        return {
            "model_summary": {
                "body_id": model_spec.body_id,
                "hf_model_id": model_spec.hf_model_id,
                "family": model_spec.family,
                "n_layers": int(sample_meta["n_layers"]),
                "hidden_dim": int(sample_meta["hidden_dim"]),
                "dtype_used": "cached",
                "device_used": "cached",
                "peak_vram_mb": None,
                "elapsed_sec": float(time.perf_counter() - t_model0),
                "cache_hits": len(cached_metas),
                "extracted_count": 0,
                "mean_candidate_top1_acc": float(
                    np.mean([float(m["candidate_top1_acc"]) for m in cached_metas.values()])
                ),
                "mean_vocab_top1_acc": float(
                    np.mean([float(m["vocab_top1_acc"]) for m in cached_metas.values()])
                ),
                "mean_entropy": float(
                    np.mean([float(m["mean_entropy"]) for m in cached_metas.values()])
                ),
                "mean_single_token_target_rate": float(
                    np.mean([float(m["single_token_target_rate"]) for m in cached_metas.values()])
                ),
                "mean_candidate_first_token_collision_rate": float(
                    np.mean(
                        [
                            float(m.get("candidate_first_token_collision_rate", 0.0))
                            for m in cached_metas.values()
                        ]
                    )
                ),
            },
            "files": file_entries,
        }

    # Lazy heavy imports strictly inside real-HF path.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, model_dtype, dtype_label = _resolve_torch_device_and_dtype(
        torch, device_arg=device_arg, bf16=bf16
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[extract] Loading {model_spec.body_id} ({model_spec.hf_model_id}, "
        f"family={model_spec.family}) on {device} dtype={dtype_label} "
        f"(pending={len(pending_scenarios)}/{len(scenarios)})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_spec.hf_model_id)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError(
                f"Tokenizer for {model_spec.hf_model_id!r} has no pad_token, eos_token, or unk_token."
            )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec.hf_model_id,
            low_cpu_mem_usage=True,
            dtype=model_dtype,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_spec.hf_model_id,
            low_cpu_mem_usage=True,
            torch_dtype=model_dtype,
        )
    model.to(device)
    model.eval()

    forward_params = inspect.signature(model.forward).parameters
    accepts_attention_mask = "attention_mask" in forward_params
    accepts_use_cache = "use_cache" in forward_params
    accepts_return_dict = "return_dict" in forward_params

    all_metas: dict[str, dict[str, Any]] = dict(cached_metas)
    n_layers_observed: int | None = None
    hidden_dim_observed: int | None = None
    extracted_count = 0
    space_token_ids = _standalone_space_token_ids(tokenizer)
    embed_mod = resolve_input_embedding_module(model) if has_l0_depth else None

    try:
        for sc in pending_scenarios:
            t_sc0 = time.perf_counter()
            prompts_text = [p.prompt for p in sc.prompts]

            cand_token_ids: list[list[int]] = []
            target_cand_idx: list[int] = []
            target_vocab_sets: list[tuple[int, ...]] = []
            single_token_flags: list[float] = []
            collision_flags: list[float] = []
            for p in sc.prompts:
                c_ids: list[int] = []
                for c in p.candidate_answers:
                    tid, _ = _first_token_id_and_is_single(
                        tokenizer, c, space_token_ids=space_token_ids
                    )
                    c_ids.append(tid)
                _, is_single = _first_token_id_and_is_single(
                    tokenizer, p.target_answer, space_token_ids=space_token_ids
                )
                cand_token_ids.append(c_ids)
                target_cand_idx.append(p.candidate_answers.index(p.target_answer))
                target_vocab_sets.append(
                    _target_vocab_match_ids(
                        tokenizer, p.target_answer, space_token_ids=space_token_ids
                    )
                )
                single_token_flags.append(1.0 if is_single else 0.0)
                collision_flags.append(1.0 if len(set(c_ids)) < len(c_ids) else 0.0)

            emb_chunks: dict[float, list[np.ndarray]] = {float(d): [] for d in depth_pcts}
            d0_qc_chunks: list[np.ndarray] = []
            d0_pa_chunks: list[np.ndarray] = []
            sc_l0_vs_hs0_min_cos: float | None = None
            sc_l0_vs_hs0_max_abs_diff: float | None = None
            ent_chunks: list[np.ndarray] = []
            cand_corr_chunks: list[np.ndarray] = []
            vocab_corr_chunks: list[np.ndarray] = []
            layer_idx_map: dict[float, int] | None = None

            for start in range(0, len(prompts_text), batch_size):
                end = min(start + batch_size, len(prompts_text))
                batch_prompts = prompts_text[start:end]
                enc = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                lengths_list = _extract_nonpad_lengths_from_attention_mask(attention_mask)
                spans_batch = (
                    locate_query_clause_token_spans(
                        tokenizer, batch_prompts, lengths=lengths_list
                    )
                    if (has_l0_depth and extract_layer0_controls)
                    else None
                )

                fwd_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "output_hidden_states": True,
                }
                if accepts_attention_mask:
                    fwd_kwargs["attention_mask"] = attention_mask
                if accepts_use_cache:
                    fwd_kwargs["use_cache"] = False
                if accepts_return_dict:
                    fwd_kwargs["return_dict"] = True

                def _run_forward(use_amp: bool) -> Any:
                    with torch.inference_mode():
                        if use_amp and device.type == "cuda" and model_dtype in (
                            torch.bfloat16,
                            torch.float16,
                        ):
                            with torch.autocast(device_type="cuda", dtype=model_dtype):
                                return model(**fwd_kwargs)
                        return model(**fwd_kwargs)

                outputs = _run_forward(use_amp=True)
                hidden_states = outputs.hidden_states
                if hidden_states is None or len(hidden_states) < 2:
                    raise RuntimeError(
                        f"Model {model_spec.hf_model_id!r} did not return hidden_states."
                    )

                last_logits_fp32 = select_last_nonpad_positions(
                    outputs.logits, attention_mask
                ).float()
                n_layers = len(hidden_states) - 1
                if layer_idx_map is None:
                    layer_idx_map = resolve_depth_layer_indices(n_layers, depth_pcts)
                    n_layers_observed = n_layers

                def _extract_depth_embs(hs_tuple: Any) -> tuple[dict[float, Any], Any, Any, Any]:
                    out_embs: dict[float, Any] = {}
                    l0_raw: Any = None
                    d0_qc_t: Any = None
                    d0_pa_t: Any = None
                    needs_l0 = any(layer_idx_map[float(d)] == 0 for d in depth_pcts)
                    if needs_l0:
                        if embed_mod is None:
                            raise RuntimeError(
                                f"Input embedding module is required for l_idx==0 on {model_spec.hf_model_id!r}."
                            )
                        with torch.inference_mode():
                            l0_raw = embed_mod(input_ids).float()
                        if extract_layer0_controls and spans_batch is not None:
                            d0_qc_t = pool_layer0_query_clause_mean(
                                l0_raw, attention_mask, spans_batch
                            ).float()
                            d0_pa_t = select_layer0_pre_answer_token(
                                l0_raw, attention_mask, spans_batch
                            ).float()
                    for d_val in depth_pcts:
                        df = float(d_val)
                        l_idx = layer_idx_map[df]
                        if l_idx == 0:
                            out_embs[df] = pool_layer0_position_weighted(
                                l0_raw, attention_mask
                            ).float()
                        else:
                            out_embs[df] = select_last_nonpad_positions(
                                hs_tuple[l_idx], attention_mask
                            ).float()
                    return out_embs, l0_raw, d0_qc_t, d0_pa_t

                batch_embs_t, l0_raw_t, batch_d0_qc_t, batch_d0_pa_t = _extract_depth_embs(
                    hidden_states
                )

                # Defensive fp16 overflow guard (e.g. Mamba SSM on T4): free GPU outputs
                # first to avoid OOM, then promote model to fp32 and retry.
                extra_check = [
                    t for t in (l0_raw_t, batch_d0_qc_t, batch_d0_pa_t) if t is not None
                ]
                nonfinite_detected = (not bool(torch.isfinite(last_logits_fp32).all().item())) or any(
                    not bool(torch.isfinite(t).all().item())
                    for t in (*batch_embs_t.values(), *extra_check)
                )
                if nonfinite_detected and model_dtype != torch.float32:
                    print(
                        f"[extract][WARN] Non-finite activations in {dtype_label} for "
                        f"{model_spec.body_id} on {sc.scenario_id}; promoting model to float32.",
                        flush=True,
                    )
                    del (
                        outputs,
                        hidden_states,
                        last_logits_fp32,
                        batch_embs_t,
                        l0_raw_t,
                        batch_d0_qc_t,
                        batch_d0_pa_t,
                    )
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    model.float()
                    model_dtype = torch.float32
                    dtype_label = "float32_fallback"
                    outputs = _run_forward(use_amp=False)
                    hidden_states = outputs.hidden_states
                    last_logits_fp32 = select_last_nonpad_positions(
                        outputs.logits, attention_mask
                    ).float()
                    batch_embs_t, l0_raw_t, batch_d0_qc_t, batch_d0_pa_t = _extract_depth_embs(
                        hidden_states
                    )

                if not bool(torch.isfinite(last_logits_fp32).all().item()):
                    raise RuntimeError(
                        f"Non-finite logits persisted in fp32 for {model_spec.body_id} on {sc.scenario_id}."
                    )

                if l0_raw_t is not None:
                    mask_np = (attention_mask > 0).cpu().numpy()
                    l0_np = l0_raw_t.detach().cpu().numpy().astype(np.float64)
                    hs0_np = hidden_states[0].float().detach().cpu().numpy().astype(np.float64)
                    if l0_np.shape == hs0_np.shape:
                        a_valid = l0_np[mask_np]
                        b_valid = hs0_np[mask_np]
                        if a_valid.size > 0 and bool(np.all(np.isfinite(a_valid))) and bool(
                            np.all(np.isfinite(b_valid))
                        ):
                            b_diff = float(np.max(np.abs(a_valid - b_valid)))
                            na = np.linalg.norm(a_valid, axis=1)
                            nb = np.linalg.norm(b_valid, axis=1)
                            cos_vec = np.clip(
                                np.sum(a_valid * b_valid, axis=1) / np.maximum(na * nb, 1e-15),
                                -1.0,
                                1.0,
                            )
                            b_cos = float(np.min(cos_vec))
                            sc_l0_vs_hs0_min_cos = (
                                b_cos
                                if sc_l0_vs_hs0_min_cos is None
                                else min(sc_l0_vs_hs0_min_cos, b_cos)
                            )
                            sc_l0_vs_hs0_max_abs_diff = (
                                b_diff
                                if sc_l0_vs_hs0_max_abs_diff is None
                                else max(sc_l0_vs_hs0_max_abs_diff, b_diff)
                            )

                # Strictly fp32/fp64-safe log_softmax, probs, and full-vocab Shannon entropy
                # guarding against 0 * (-inf) = NaN on extreme finite logit ranges.
                logits64 = last_logits_fp32.double()
                log_probs64 = torch.log_softmax(logits64, dim=-1)
                probs64 = torch.exp(log_probs64)
                ent_terms = torch.where(probs64 > 0.0, probs64 * log_probs64, torch.zeros_like(probs64))
                batch_ent = (
                    torch.clamp(-ent_terms.sum(dim=-1), min=0.0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                if not bool(np.all(np.isfinite(batch_ent))):
                    raise RuntimeError(
                        f"Computed non-finite Shannon entropies for {model_spec.body_id} on {sc.scenario_id}."
                    )

                top1_ids = torch.argmax(last_logits_fp32, dim=-1).cpu().numpy()
                lp_cpu = log_probs64.float().cpu().numpy()
                bsz = end - start
                b_cand = np.zeros(bsz, dtype=np.float32)
                b_vocab = np.zeros(bsz, dtype=np.float32)
                for local_i in range(bsz):
                    gi = start + local_i
                    c_ids = cand_token_ids[gi]
                    c_scores = lp_cpu[local_i, c_ids]
                    b_cand[local_i] = (
                        1.0 if int(np.argmax(c_scores)) == target_cand_idx[gi] else 0.0
                    )
                    b_vocab[local_i] = (
                        1.0 if int(top1_ids[local_i]) in target_vocab_sets[gi] else 0.0
                    )

                for d_pct in depth_pcts:
                    arr_np = batch_embs_t[float(d_pct)].cpu().numpy().astype(np.float32)
                    if not bool(np.all(np.isfinite(arr_np))):
                        raise RuntimeError(
                            f"Non-finite hidden states at depth={d_pct} for "
                            f"{model_spec.body_id} on {sc.scenario_id}."
                        )
                    hidden_dim_observed = int(arr_np.shape[1])
                    emb_chunks[float(d_pct)].append(arr_np)

                if batch_d0_qc_t is not None and batch_d0_pa_t is not None:
                    qc_np = batch_d0_qc_t.cpu().numpy().astype(np.float32)
                    pa_np = batch_d0_pa_t.cpu().numpy().astype(np.float32)
                    if not bool(np.all(np.isfinite(qc_np))) or not bool(np.all(np.isfinite(pa_np))):
                        raise RuntimeError(
                            f"Non-finite Layer-0 control tensors for {model_spec.body_id} on {sc.scenario_id}."
                        )
                    d0_qc_chunks.append(qc_np)
                    d0_pa_chunks.append(pa_np)

                ent_chunks.append(batch_ent)
                cand_corr_chunks.append(b_cand)
                vocab_corr_chunks.append(b_vocab)

            emb_by_depth = {
                float(d): np.concatenate(emb_chunks[float(d)], axis=0) for d in depth_pcts
            }
            extra_emb_hf: dict[str, np.ndarray] = {}
            d0_pa_max_std_hf: float | None = None
            if len(d0_qc_chunks) > 0 and len(d0_pa_chunks) > 0:
                qc_all = np.concatenate(d0_qc_chunks, axis=0)
                pa_all = np.concatenate(d0_pa_chunks, axis=0)
                extra_emb_hf[LAYER0_QUERY_CLAUSE_KEY] = qc_all
                extra_emb_hf[LAYER0_PRE_ANSWER_KEY] = pa_all
                d0_pa_max_std_hf = float(np.max(np.std(pa_all.astype(np.float64), axis=0)))

            entropies = np.concatenate(ent_chunks, axis=0).astype(np.float32)
            cand_correct = np.concatenate(cand_corr_chunks, axis=0).astype(np.float32)
            vocab_correct = np.concatenate(vocab_corr_chunks, axis=0).astype(np.float32)

            tensors, emb_dtype = _pack_embeddings_with_fp16_guard(
                emb_by_depth,
                storage_dtype=storage_dtype,
                extra_emb_tensors=extra_emb_hf,
            )
            tensors["entropies"] = np.ascontiguousarray(entropies, dtype=np.float32)
            tensors["candidate_correct"] = np.ascontiguousarray(cand_correct, dtype=np.float32)
            tensors["vocab_correct"] = np.ascontiguousarray(vocab_correct, dtype=np.float32)

            cand_acc = float(np.mean(cand_correct))
            vocab_acc = float(np.mean(vocab_correct))
            mean_ent = float(np.mean(entropies))
            single_tok_rate = float(np.mean(single_token_flags))

            if layer_idx_map is None or n_layers_observed is None or hidden_dim_observed is None:
                raise RuntimeError(f"Failed to resolve layer metadata for {model_spec.body_id}.")

            meta = {
                "config_signature": config_signature,
                "body_id": model_spec.body_id,
                "hf_model_id": model_spec.hf_model_id,
                "body_family": model_spec.family,
                "scenario_id": sc.scenario_id,
                "n_anchors": int(sc.n_anchors),
                "n_layers": int(n_layers_observed),
                "hidden_dim": int(hidden_dim_observed),
                "depth_pcts": [float(d) for d in depth_pcts],
                "layer_index_by_depth": {
                    depth_label(d): int(layer_idx_map[float(d)]) for d in depth_pcts
                },
                "depth_tensor_keys": {depth_label(d): depth_tensor_key(d) for d in depth_pcts},
                "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
                "layer0_source": LAYER0_SOURCE_DEFAULT,
                "extract_layer0_controls": bool(extract_layer0_controls),
                "l0_vs_hidden_states0_min_cos": sc_l0_vs_hs0_min_cos,
                "l0_vs_hidden_states0_max_abs_diff": sc_l0_vs_hs0_max_abs_diff,
                "d0_pre_answer_max_std": d0_pa_max_std_hf,
                "embedding_dtype": emb_dtype,
                "accuracy": cand_acc,
                "candidate_top1_acc": cand_acc,
                "vocab_top1_acc": vocab_acc,
                "mean_entropy": mean_ent,
                "single_token_target_rate": single_tok_rate,
                "candidate_first_token_collision_rate": float(np.mean(collision_flags)),
                "mock_model": False,
                "extract_elapsed_sec": float(time.perf_counter() - t_sc0),
            }
            st_path = model_dir / f"{sc.scenario_id}.safetensors"
            meta_path = model_dir / f"{sc.scenario_id}.json"
            save_activation_bundle(st_path, tensors, meta, metadata_path=meta_path)
            all_metas[sc.scenario_id] = meta
            extracted_count += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
            if device.type == "cuda"
            else None
        )
    finally:
        del model
        del tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if n_layers_observed is None or hidden_dim_observed is None:
        sample_m = next(iter(all_metas.values()))
        n_layers_observed = int(sample_m["n_layers"])
        hidden_dim_observed = int(sample_m["hidden_dim"])

    return {
        "model_summary": {
            "body_id": model_spec.body_id,
            "hf_model_id": model_spec.hf_model_id,
            "family": model_spec.family,
            "n_layers": int(n_layers_observed),
            "hidden_dim": int(hidden_dim_observed),
            "dtype_used": dtype_label,
            "device_used": str(device),
            "peak_vram_mb": peak_vram_mb,
            "elapsed_sec": float(time.perf_counter() - t_model0),
            "cache_hits": len(cached_metas),
            "extracted_count": int(extracted_count),
            "mean_candidate_top1_acc": float(
                np.mean([float(m["candidate_top1_acc"]) for m in all_metas.values()])
            ),
            "mean_vocab_top1_acc": float(
                np.mean([float(m["vocab_top1_acc"]) for m in all_metas.values()])
            ),
            "mean_entropy": float(
                np.mean([float(m["mean_entropy"]) for m in all_metas.values()])
            ),
            "mean_single_token_target_rate": float(
                np.mean([float(m["single_token_target_rate"]) for m in all_metas.values()])
            ),
            "mean_candidate_first_token_collision_rate": float(
                np.mean(
                    [
                        float(m.get("candidate_first_token_collision_rate", 0.0))
                        for m in all_metas.values()
                    ]
                )
            ),
        },
        "files": file_entries,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------


def extract_all(
    *,
    output_dir: str | Path,
    allow_artifacts_output: bool = False,
    mode: str = "full",
    models: Sequence[ModelSpec] = DEFAULT_MODELS,
    depth_pcts: Sequence[float] = DEFAULT_DEPTH_PCTS,
    batch_size: int = 16,
    device: str = "auto",
    bf16: bool = False,
    storage_dtype: str = "float32",
    resume: bool = False,
    seed: int = 17000,
    mock_models: bool = False,
    extract_layer0_controls: bool = True,
) -> dict[str, Any]:
    """Run Stage 1 extraction across all configured models and write ``manifest.json``."""
    t0 = time.perf_counter()
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be an integer >= 1 (got {batch_size!r}).")
    if storage_dtype not in VALID_STORAGE_DTYPES:
        raise ValueError(
            f"storage_dtype must be one of {VALID_STORAGE_DTYPES} (got {storage_dtype!r})."
        )
    if len(models) < 2:
        raise ValueError(f"models must specify at least 2 models (got {len(models)}).")
    if len({m.body_id for m in models}) != len(models):
        raise ValueError("models must have unique body_id values.")

    out_path = validate_output_dir(output_dir, allow_artifacts_output=allow_artifacts_output)
    activations_dir = out_path / "activations"
    activations_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build scenarios and run strict pre-GPU feasibility audit BEFORE loading any HF model.
    scenarios = select_scenarios_for_mode(mode, seed=seed)
    audit_report = audit_scenario_suite(
        scenarios,
        expected_n_anchors=scenarios[0].n_anchors,
        raise_on_failure=True,
    )

    clean_depths = tuple(sorted(set(float(d) for d in depth_pcts)))
    config_signature = compute_extraction_config_signature(
        models=models,
        depth_pcts=clean_depths,
        scenarios=scenarios,
        mode=mode,
        seed=seed,
        mock_models=mock_models,
        bf16=bf16,
        storage_dtype=storage_dtype,
        layer0_extraction_mode=LAYER0_EXTRACTION_MODE,
        extract_layer0_controls=bool(extract_layer0_controls),
        layer0_source=LAYER0_SOURCE_DEFAULT,
    )

    print(
        f"[exp17_llm_extract] mode={mode} scenarios={len(scenarios)} N={scenarios[0].n_anchors} "
        f"models={[m.body_id for m in models]} depths={list(clean_depths)} "
        f"storage={storage_dtype} layer0={LAYER0_EXTRACTION_MODE} "
        f"l0_ctrl={extract_layer0_controls} "
        f"mock={mock_models} resume={resume} sig={config_signature[:12]}",
        flush=True,
    )

    model_summaries: list[dict[str, Any]] = []
    files_map: dict[str, dict[str, dict[str, str]]] = {}

    for m_idx, model in enumerate(models):
        if mock_models:
            res = _extract_model_mock(
                model,
                m_idx,
                scenarios,
                clean_depths,
                activations_dir=activations_dir,
                config_signature=config_signature,
                seed=seed,
                resume=resume,
                storage_dtype=storage_dtype,
                extract_layer0_controls=bool(extract_layer0_controls),
            )
        else:
            res = _extract_model_hf(
                model,
                scenarios,
                clean_depths,
                activations_dir=activations_dir,
                config_signature=config_signature,
                batch_size=int(batch_size),
                device_arg=device,
                bf16=bf16,
                resume=resume,
                storage_dtype=storage_dtype,
                extract_layer0_controls=bool(extract_layer0_controls),
            )
        ms = res["model_summary"]
        model_summaries.append(ms)
        files_map[model.body_id] = res["files"]
        vram_txt = (
            f" peak_vram={ms['peak_vram_mb']:.0f}MB"
            if ms["peak_vram_mb"] is not None
            else ""
        )
        print(
            f"  -> {model.body_id:14s} ({model.family:11s}) | "
            f"layers={ms['n_layers']:2d} dim={ms['hidden_dim']:4d} | "
            f"cand_acc={ms['mean_candidate_top1_acc']:.3f} "
            f"vocab_acc={ms['mean_vocab_top1_acc']:.3f} "
            f"H={ms['mean_entropy']:.3f} "
            f"1tok={ms['mean_single_token_target_rate']:.3f} | "
            f"hits={ms['cache_hits']} ext={ms['extracted_count']} "
            f"t={ms['elapsed_sec']:.1f}s{vram_txt}",
            flush=True,
        )

    vram_vals = [float(m["peak_vram_mb"]) for m in model_summaries if m["peak_vram_mb"] is not None]
    manifest: dict[str, Any] = {
        "schema_version": EXTRACT_MANIFEST_SCHEMA_VERSION,
        "versions": {
            "scenario_version": EXP17_SCENARIO_VERSION,
            "bundle_schema_version": EXP17_BUNDLE_SCHEMA_VERSION,
            "preprocess_version": EXP17_PREPROCESS_VERSION,
        },
        "config_signature": config_signature,
        "mode": mode,
        "seed": int(seed),
        "n_anchors": int(scenarios[0].n_anchors),
        "mock_models": bool(mock_models),
        "bf16_requested": bool(bf16),
        "storage_dtype_requested": str(storage_dtype),
        "layer0_extraction_mode": LAYER0_EXTRACTION_MODE,
        "layer0_source": LAYER0_SOURCE_DEFAULT,
        "extract_layer0_controls": bool(extract_layer0_controls),
        "depth_pcts": [float(d) for d in clean_depths],
        "models": model_summaries,
        "scenarios": [
            {
                "scenario_id": sc.scenario_id,
                "family": sc.family,
                "split": sc.split,
                "cluster_label": sc.cluster_label,
                "anomaly_label": int(sc.anomaly_label),
                "is_state_tracking": bool(sc.is_state_tracking),
                "algebra_class": sc.algebra_class,
                "n_anchors": int(sc.n_anchors),
            }
            for sc in scenarios
        ],
        "files": files_map,
        "scenario_audit": audit_report,
        "aggregate_stats": {
            "total_elapsed_sec": float(time.perf_counter() - t0),
            "total_cache_hits": int(sum(int(m["cache_hits"]) for m in model_summaries)),
            "total_extracted": int(sum(int(m["extracted_count"]) for m in model_summaries)),
            "peak_vram_mb": max(vram_vals) if vram_vals else None,
            "per_model_accuracy": {
                m["body_id"]: float(m["mean_candidate_top1_acc"]) for m in model_summaries
            },
            "per_model_vocab_accuracy": {
                m["body_id"]: float(m["mean_vocab_top1_acc"]) for m in model_summaries
            },
            "per_model_entropy": {
                m["body_id"]: float(m["mean_entropy"]) for m in model_summaries
            },
            "per_model_single_token_target_rate": {
                m["body_id"]: float(m["mean_single_token_target_rate"]) for m in model_summaries
            },
            "per_model_candidate_collision_rate": {
                m["body_id"]: float(m.get("mean_candidate_first_token_collision_rate", 0.0))
                for m in model_summaries
            },
        },
    }

    # Strict finite JSON check & atomic write.
    json.dumps(manifest, sort_keys=True, allow_nan=False)
    manifest_path = save_json_atomic(activations_dir / "manifest.json", manifest)
    print(f"[exp17_llm_extract] Saved manifest -> {manifest_path}", flush=True)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 of exp17 (R-6a): Multi-depth LLM activation & entropy extractor."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/tmp/exp17_llm_extract",
        help="Output directory (writes <output-dir>/activations/...).",
    )
    parser.add_argument(
        "--allow-artifacts-output",
        action="store_true",
        help="Required when --output-dir contains an 'artifacts' path segment.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("full", "pilot", "quick"),
        default="full",
        help="Scenario suite mode: full (36x160), pilot (6x160), or quick (18x40).",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated override: body_id=hf_repo_id:family,...",
    )
    parser.add_argument(
        "--depth-pcts",
        type=str,
        default="0,25,50,75,100",
        help="Comma-separated depth percentages in [0, 100].",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bf16 on CUDA if supported, else fp16 on CUDA or fp32 on CPU.",
    )
    parser.add_argument(
        "--storage-dtype",
        type=str,
        choices=VALID_STORAGE_DTYPES,
        default="float32",
        help="Saved activation tensor dtype ('float32' default avoids outlier-channel quantization; 'float16' uses overflow guard).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cached (body_id, scenario_id) shards with matching config_signature.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17000,
        help="Deterministic scenario & mock extraction seed.",
    )
    parser.add_argument(
        "--mock-models",
        action="store_true",
        help="Pure-NumPy synthetic deterministic extractor (zero torch/transformers imports).",
    )
    parser.add_argument(
        "--extract-layer0-controls",
        dest="extract_layer0_controls",
        action="store_true",
        default=True,
        help="Extract second Layer-0 controls (emb__d0_query_clause and emb__d0_pre_answer) when depth 0 is present.",
    )
    parser.add_argument(
        "--no-extract-layer0-controls",
        dest="extract_layer0_controls",
        action="store_false",
        help="Disable extraction of second Layer-0 controls.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models = parse_models_arg(args.models)
    depth_pcts = parse_depth_pcts(args.depth_pcts)
    extract_all(
        output_dir=args.output_dir,
        allow_artifacts_output=bool(args.allow_artifacts_output),
        mode=str(args.mode),
        models=models,
        depth_pcts=depth_pcts,
        batch_size=int(args.batch_size),
        device=str(args.device),
        bf16=bool(args.bf16),
        storage_dtype=str(args.storage_dtype),
        resume=bool(args.resume),
        seed=int(args.seed),
        mock_models=bool(args.mock_models),
        extract_layer0_controls=bool(args.extract_layer0_controls),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

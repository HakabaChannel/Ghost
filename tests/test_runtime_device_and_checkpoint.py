"""Tests for ghost.runtime device/bf16 guardrails and atomic safetensors checkpoints."""

from __future__ import annotations

import ast
import os
import random
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from ghost.runtime import (
    CHECKPOINT_SCHEMA_VERSION,
    ResolvedRuntime,
    RuntimePrecisionConfig,
    autocast_context,
    fp32_guard_context,
    inspect_training_checkpoint,
    is_bf16_supported,
    load_training_checkpoint,
    resolve_runtime,
    save_training_checkpoint,
    seed_runtime,
    to_fp32_cpu_numpy,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_DIR = _REPO_ROOT / "src" / "ghost" / "runtime"


class _TiedBNModel(nn.Module):
    """Test model combining BatchNorm1d, tied weights, int64 buffer, and bool buffer."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim, dim, bias=True)
        self.bn = nn.BatchNorm1d(dim)
        self.proj_out = nn.Linear(dim, dim, bias=False)
        # Tied weights share underlying storage (must not crash safetensors).
        self.proj_out.weight = self.proj_in.weight
        self.register_buffer("step_counter", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("mask_flag", torch.tensor([True, False, True, False], dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.proj_in(x))
        h = torch.tanh(h)
        return self.proj_out(h)


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------------------
# U25B-G1: Device resolution & bf16 precision guardrails
# ---------------------------------------------------------------------------


def test_runtime_precision_config_validation() -> None:
    cfg = RuntimePrecisionConfig(device="cuda:0", use_bf16=True, seed=123)
    assert cfg.device == "cuda:0"
    assert cfg.bf16_eval_fp32 is True

    with pytest.raises(ValueError):
        RuntimePrecisionConfig(device="tpu")
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(device="cuda:-1")
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(device="cuda:abc")
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(use_bf16=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(seed=-1)
    with pytest.raises(ValueError):
        RuntimePrecisionConfig(seed=2**32)
    with pytest.raises(ValueError):
        is_bf16_supported("rocm")


def test_resolve_runtime_cpu_and_fallbacks() -> None:
    rt_cpu = resolve_runtime(RuntimePrecisionConfig(device="cpu", use_bf16=False))
    assert rt_cpu.device == torch.device("cpu")
    assert rt_cpu.device_type == "cpu"
    assert rt_cpu.amp_enabled is False
    assert rt_cpu.amp_dtype is None
    assert rt_cpu.to_dict()["device_type"] == "cpu"

    # Mock unavailable CUDA / MPS
    with patch("torch.cuda.is_available", return_value=False), patch(
        "ghost.runtime.device._mps_available", return_value=False
    ):
        rt_auto = resolve_runtime(RuntimePrecisionConfig(device="auto"))
        assert rt_auto.device_type == "cpu"
        with pytest.raises(RuntimeError):
            resolve_runtime(RuntimePrecisionConfig(device="cuda"))
        with pytest.raises(RuntimeError):
            resolve_runtime(RuntimePrecisionConfig(device="cuda:0"))
        with pytest.raises(RuntimeError):
            resolve_runtime(RuntimePrecisionConfig(device="mps"))

    # Mock CUDA index out of range
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.device_count", return_value=1
    ):
        with pytest.raises(ValueError):
            resolve_runtime(RuntimePrecisionConfig(device="cuda:2"))

    # Mock unsupported bf16: require=True raises, require=False falls back safely
    with patch("ghost.runtime.device.is_bf16_supported", return_value=False):
        with pytest.raises(RuntimeError):
            resolve_runtime(
                RuntimePrecisionConfig(device="cpu", use_bf16=True, require_bf16_support=True)
            )
        rt_fb = resolve_runtime(
            RuntimePrecisionConfig(device="cpu", use_bf16=True, require_bf16_support=False)
        )
        assert rt_fb.amp_enabled is False
        assert rt_fb.amp_dtype is None
        assert isinstance(rt_fb.fallback_reason, str) and len(rt_fb.fallback_reason) > 0


def test_autocast_context_phase_guardrails() -> None:
    rt = ResolvedRuntime(
        device=torch.device("cpu"),
        device_type="cpu",
        amp_enabled=True,
        amp_dtype=torch.bfloat16,
        bf16_supported=True,
        bf16_eval_fp32=True,
        fallback_reason=None,
    )
    a = torch.randn(4, 4, dtype=torch.float32)
    b = torch.randn(4, 4, dtype=torch.float32)

    with autocast_context(rt, phase="train"):
        assert (a @ b).dtype == torch.bfloat16

    with autocast_context(rt, phase="eval"):
        assert (a @ b).dtype == torch.float32

    # Even if bf16_eval_fp32=False, sensitive phases MUST stay fp32.
    rt_eval_bf16 = ResolvedRuntime(
        device=torch.device("cpu"),
        device_type="cpu",
        amp_enabled=True,
        amp_dtype=torch.bfloat16,
        bf16_supported=True,
        bf16_eval_fp32=False,
        fallback_reason=None,
    )
    with autocast_context(rt_eval_bf16, phase="eval"):
        assert (a @ b).dtype == torch.bfloat16

    for phase in ("loss", "geometry", "svd", "procrustes", "ood", "spectral"):
        with autocast_context(rt_eval_bf16, phase=phase):
            assert (a @ b).dtype == torch.float32

    with pytest.raises(ValueError):
        autocast_context(rt, phase="invalid_phase")

    # fp32_guard_context overrides an outer bf16 autocast block
    with autocast_context(rt, phase="train"):
        assert (a @ b).dtype == torch.bfloat16
        with fp32_guard_context("cpu"):
            assert (a @ b).dtype == torch.float32


def test_to_fp32_cpu_numpy_and_seed_runtime() -> None:
    for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        t = torch.tensor([[1.0, -2.5], [3.0, 0.25]], dtype=dtype)
        arr = to_fp32_cpu_numpy(t, name="sample")
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float32
        assert arr.shape == (2, 2)

    with pytest.raises(ValueError):
        to_fp32_cpu_numpy(torch.tensor([1.0, float("nan")], dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        to_fp32_cpu_numpy(torch.tensor([1.0, float("inf")], dtype=torch.float32))

    # check_finite=False allows NaN through
    raw = to_fp32_cpu_numpy(torch.tensor([float("nan")]), check_finite=False)
    assert np.isnan(raw[0])

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        g1, r1 = seed_runtime(2025, deterministic=True)
        vals1 = (
            torch.rand(4, generator=g1),
            r1.random(4),
            random.random(),
            float(np.random.rand()),
            torch.rand(2),
        )
        g2, r2 = seed_runtime(2025, deterministic=True)
        vals2 = (
            torch.rand(4, generator=g2),
            r2.random(4),
            random.random(),
            float(np.random.rand()),
            torch.rand(2),
        )
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
    assert torch.equal(vals1[0], vals2[0])
    assert np.array_equal(vals1[1], vals2[1])
    assert vals1[2] == vals2[2]
    assert vals1[3] == vals2[3]
    assert torch.equal(vals1[4], vals2[4])


# ---------------------------------------------------------------------------
# U25B-G2: Single-file atomic safetensors checkpoint resume & edge cases
# ---------------------------------------------------------------------------


def _run_steps(
    model: _TiedBNModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    tgen: torch.Generator,
    nrng: np.random.Generator,
    n_steps: int,
) -> list[float]:
    losses: list[float] = []
    for _ in range(n_steps):
        x = torch.randn(6, 8, generator=tgen)
        noise = torch.from_numpy(nrng.standard_normal((6, 8)).astype(np.float32))
        _ = random.random()
        _ = np.random.rand()
        target = x + 0.1 * noise
        optimizer.zero_grad()
        pred = model(x)
        loss = nn.functional.mse_loss(pred, target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.step_counter.add_(1)
        losses.append(float(loss.item()))
    return losses


def test_checkpoint_resume_10_vs_5_plus_5_exact(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "resume_ckpt.safetensors"

    # Baseline: 10 uninterrupted steps
    tgen_ref, nrng_ref = seed_runtime(777)
    m_ref = _TiedBNModel(dim=8)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=1e-2)
    sch_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=10)
    losses_ref = _run_steps(m_ref, opt_ref, sch_ref, tgen_ref, nrng_ref, 10)
    next_t_ref = torch.rand(4, generator=tgen_ref)
    next_n_ref = nrng_ref.random(4)
    next_py_ref = random.random()
    next_np_global_ref = float(np.random.rand())
    next_torch_global_ref = torch.rand(4)

    # Interrupted: 5 steps -> save -> brand new instances -> load -> 5 steps
    tgen_a, nrng_a = seed_runtime(777)
    m_a = _TiedBNModel(dim=8)
    opt_a = torch.optim.AdamW(m_a.parameters(), lr=1e-2, weight_decay=1e-2)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=10)
    losses_a1 = _run_steps(m_a, opt_a, sch_a, tgen_a, nrng_a, 5)

    saved = save_training_checkpoint(
        ckpt_path,
        model=m_a,
        optimizer=opt_a,
        scheduler=sch_a,
        step=5,
        epoch=1,
        torch_generator=tgen_a,
        np_rng=nrng_a,
        capture_global_rng=True,
        extra_metadata={"tag": "u25b_test"},
    )
    assert saved == ckpt_path
    assert ckpt_path.is_file()

    # Inspect metadata without materializing tensors
    meta = inspect_training_checkpoint(ckpt_path)
    assert meta["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert meta["step"] == 5
    assert meta["epoch"] == 1
    assert meta["has_optimizer"] is True
    assert meta["has_scheduler"] is True
    assert meta["extra_metadata"] == {"tag": "u25b_test"}

    # Corrupt global RNGs before loading to prove restore truly overwrites them.
    seed_runtime(99999)
    tgen_b = torch.Generator(device="cpu").manual_seed(11111)
    nrng_b = np.random.default_rng(11111)
    m_b = _TiedBNModel(dim=8)
    opt_b = torch.optim.AdamW(m_b.parameters(), lr=5e-4, weight_decay=0.0)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=100)

    loaded = load_training_checkpoint(
        ckpt_path,
        model=m_b,
        optimizer=opt_b,
        scheduler=sch_b,
        map_location="cpu",
        torch_generator=tgen_b,
        np_rng=nrng_b,
        restore_global_rng=True,
    )
    assert loaded["step"] == 5
    assert loaded["skipped_cuda_rng"] is False

    # Integer/bool buffers preserved with exact dtype and value
    assert m_b.step_counter.dtype == torch.int64
    assert int(m_b.step_counter.item()) == 5
    assert m_b.mask_flag.dtype == torch.bool
    assert torch.equal(m_b.mask_flag, m_a.mask_flag)
    assert m_b.bn.num_batches_tracked.dtype == torch.int64
    assert int(m_b.bn.num_batches_tracked.item()) == 5

    losses_b2 = _run_steps(m_b, opt_b, sch_b, tgen_b, nrng_b, 5)
    assert max(abs(a - b) for a, b in zip(losses_ref, losses_a1 + losses_b2)) == 0.0

    # Compare model weights exactly
    sd_ref = _snapshot_state(m_ref)
    sd_b = _snapshot_state(m_b)
    assert set(sd_ref.keys()) == set(sd_b.keys())
    for key in sd_ref:
        assert sd_b[key].dtype == sd_ref[key].dtype
        if sd_ref[key].is_floating_point():
            assert float((sd_b[key] - sd_ref[key]).abs().max().item()) == 0.0
        else:
            assert torch.equal(sd_b[key], sd_ref[key])

    # Compare optimizer states exactly
    opt_sd_ref = opt_ref.state_dict()
    opt_sd_b = opt_b.state_dict()
    for pid, entry_ref in opt_sd_ref["state"].items():
        entry_b = opt_sd_b["state"][pid]
        for s_key, val_ref in entry_ref.items():
            val_b = entry_b[s_key]
            assert isinstance(val_b, torch.Tensor)
            assert float((val_b - val_ref).abs().max().item()) == 0.0

    # Compare scheduler LR and next RNG draws exactly
    assert sch_b.get_last_lr() == sch_ref.get_last_lr()
    assert float((torch.rand(4, generator=tgen_b) - next_t_ref).abs().max().item()) == 0.0
    assert float(np.max(np.abs(nrng_b.random(4) - next_n_ref))) == 0.0
    assert random.random() == next_py_ref
    assert float(np.random.rand()) == next_np_global_ref
    assert float((torch.rand(4) - next_torch_global_ref).abs().max().item()) == 0.0


def test_checkpoint_edge_cases(tmp_path: Path) -> None:
    model = _TiedBNModel(dim=4)
    good_path = tmp_path / "good.safetensors"
    save_training_checkpoint(good_path, model=model, step=1)
    good_bytes = good_path.read_bytes()

    # 1. NaN/Inf rejected before writing
    nan_model = _TiedBNModel(dim=4)
    with torch.no_grad():
        nan_model.proj_in.weight[0, 0] = float("nan")
    nan_path = tmp_path / "nan.safetensors"
    with pytest.raises(ValueError):
        save_training_checkpoint(nan_path, model=nan_model, step=1)
    assert not nan_path.exists()

    # 2. Atomic replace failure preserves existing checkpoint and leaves zero .tmp files
    with patch("os.replace", side_effect=OSError("simulated disconnect")):
        with pytest.raises(OSError):
            save_training_checkpoint(good_path, model=model, step=2)
    assert good_path.read_bytes() == good_bytes
    tmp_leftovers = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert tmp_leftovers == []

    # 3. Corrupted metadata / schema mismatch / key mismatch rejected with ValueError
    bad_meta_path = tmp_path / "bad_meta.safetensors"
    safetensors_save_file(
        {"model::dummy": torch.zeros(1)},
        str(bad_meta_path),
        metadata={"schema_version": "wrong.schema"},
    )
    with pytest.raises(ValueError):
        inspect_training_checkpoint(bad_meta_path)
    with pytest.raises(ValueError):
        load_training_checkpoint(bad_meta_path, model=model)

    wrong_model = _TiedBNModel(dim=4)
    wrong_model.register_buffer("extra_buf", torch.tensor(1))
    with pytest.raises(ValueError):
        load_training_checkpoint(good_path, model=wrong_model, strict_model=True)

    # 4. Non-finite JSON constant in metadata rejected
    with pytest.raises(ValueError):
        save_training_checkpoint(
            tmp_path / "bad_json.safetensors",
            model=model,
            step=1,
            extra_metadata={"bad": float("inf")},
        )

    # 5. Mocked CUDA RNG tensor in checkpoint is safely skipped on CPU host
    with safe_open(str(good_path), framework="pt", device="cpu") as handle:
        raw_meta = dict(handle.metadata() or {})
        raw_tensors = {k: handle.get_tensor(k) for k in handle.keys()}
    raw_tensors["rng::torch_cuda::0"] = torch.zeros(16, dtype=torch.uint8)
    cuda_ckpt_path = tmp_path / "with_cuda_rng.safetensors"
    safetensors_save_file(raw_tensors, str(cuda_ckpt_path), metadata=raw_meta)

    with patch("torch.cuda.is_available", return_value=False):
        res = load_training_checkpoint(cuda_ckpt_path, model=model, restore_global_rng=True)
    assert res["skipped_cuda_rng"] is True

    # 6. CPU-saved AdamW marks exp_avg/exp_avg_sq as "param" and 0-D step as "cpu"
    opt_check = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_check = model(torch.randn(4, 4)).pow(2).mean()
    loss_check.backward()
    opt_check.step()
    opt_ckpt = tmp_path / "opt_dev_kind.safetensors"
    save_training_checkpoint(opt_ckpt, model=model, optimizer=opt_check, step=1)
    with safe_open(str(opt_ckpt), framework="pt", device="cpu") as handle:
        import json as _json

        opt_meta = _json.loads(handle.metadata()["optimizer_meta_json"])
        for specs in opt_meta["state_tensor_specs"].values():
            assert specs["step"]["device_kind"] == "cpu"
            assert specs["exp_avg"]["device_kind"] == "param"
            assert specs["exp_avg_sq"]["device_kind"] == "param"

    # 7. float64 buffer round-trips without fp32 precision truncation
    f64_model = _TiedBNModel(dim=4)
    precise_val = torch.tensor([1.0 + 1e-12, -3.141592653589793], dtype=torch.float64)
    f64_model.register_buffer("precise_f64", precise_val.clone())
    f64_path = tmp_path / "f64.safetensors"
    save_training_checkpoint(f64_path, model=f64_model, step=1)
    f64_loaded = _TiedBNModel(dim=4)
    f64_loaded.register_buffer("precise_f64", torch.zeros(2, dtype=torch.float64))
    load_training_checkpoint(f64_path, model=f64_loaded)
    assert f64_loaded.precise_f64.dtype == torch.float64
    assert torch.equal(f64_loaded.precise_f64, precise_val)

    # 8. Malformed optimizer tensor spec missing 'tensor_key' raises ValueError (not KeyError)
    with safe_open(str(opt_ckpt), framework="pt", device="cpu") as handle:
        bad_opt_meta = dict(handle.metadata() or {})
        bad_opt_tensors = {k: handle.get_tensor(k) for k in handle.keys()}
    parsed_opt = _json.loads(bad_opt_meta["optimizer_meta_json"])
    first_pid = next(iter(parsed_opt["state_tensor_specs"]))
    parsed_opt["state_tensor_specs"][first_pid]["exp_avg"].pop("tensor_key")
    bad_opt_meta["optimizer_meta_json"] = _json.dumps(parsed_opt)
    bad_opt_path = tmp_path / "bad_opt_spec.safetensors"
    safetensors_save_file(bad_opt_tensors, str(bad_opt_path), metadata=bad_opt_meta)
    with pytest.raises(ValueError):
        load_training_checkpoint(bad_opt_path, model=model, optimizer=opt_check)


# ---------------------------------------------------------------------------
# Static AST boundary enforcement for src/ghost/runtime/*.py
# ---------------------------------------------------------------------------


def test_runtime_ast_boundaries() -> None:
    py_files = sorted(_RUNTIME_DIR.rglob("*.py"))
    assert len(py_files) >= 3

    forbidden_modules = ("pickle", "dill", "shelve", "marshal", "ghost.worlds", "ghost.viz", "scipy")
    forbidden_domains = ("pendulum", "lorenz", "modular", "maze")

    violations: list[str] = []
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                violations.append(f"{py_file.name}:L{node.lineno} bare assert")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == p or alias.name.startswith(p + ".")
                        for p in forbidden_modules
                    ):
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(p + ".") for p in forbidden_modules):
                    violations.append(f"{py_file.name}: from {mod} import ...")
            elif isinstance(node, ast.Attribute):
                if node.attr in ("save", "load") and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    violations.append(f"{py_file.name}:L{node.lineno} torch.{node.attr}")
                if node.attr == "weights_only":
                    violations.append(f"{py_file.name}:L{node.lineno} weights_only attr")
            elif isinstance(node, ast.keyword) and node.arg == "weights_only":
                violations.append(f"{py_file.name}:L{node.lineno} weights_only kwarg")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                if any(dom in low for dom in forbidden_domains):
                    violations.append(f"{py_file.name}:L{node.lineno} domain literal {node.value!r}")

    assert violations == [], f"AST violations in ghost.runtime: {violations}"

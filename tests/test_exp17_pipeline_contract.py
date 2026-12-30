"""Contract, AST isolation, right-padding, guard, resume/signature, notebook, and 2-stage E2E tests for exp17."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghost.probe.io import load_json_strict

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_extract.py"
MICROSCOPE_SCRIPT = REPO_ROOT / "experiments" / "exp17_llm_microscope.py"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "exp17_llm_microscope_colab.ipynb"
COLAB_RUNBOOK = REPO_ROOT / "docs" / "exp17_colab_runbook.md"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def extract_mod() -> Any:
    return _load_module(EXTRACT_SCRIPT, "exp17_llm_extract_testmod")


@pytest.fixture(scope="module")
def microscope_mod() -> Any:
    return _load_module(MICROSCOPE_SCRIPT, "exp17_llm_microscope_testmod")


# ---------------------------------------------------------------------------
# 1. Static AST Isolation, Zero Bare Asserts, Zero Pickle, Zero Torch in Stage 2
# ---------------------------------------------------------------------------


def _collect_imports(tree: ast.AST) -> list[str]:
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return mods


def test_exp17_scripts_ast_no_assert_no_pickle_and_stage2_zero_torch() -> None:
    for script_path in (EXTRACT_SCRIPT, MICROSCOPE_SCRIPT):
        src = script_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(script_path))

        bare_asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert len(bare_asserts) == 0, f"Found bare assert in {script_path.name}"

        all_imports = _collect_imports(tree)
        for mod in all_imports:
            root = mod.split(".")[0]
            assert root != "pickle", f"Forbidden pickle import in {script_path.name}"

    # Stage 2 microscope script must have ZERO torch or transformers imports anywhere.
    micro_tree = ast.parse(
        MICROSCOPE_SCRIPT.read_text(encoding="utf-8"), filename=str(MICROSCOPE_SCRIPT)
    )
    for mod in _collect_imports(micro_tree):
        root = mod.split(".")[0]
        assert root not in ("torch", "transformers"), (
            f"Stage 2 microscope script must not import {mod!r}"
        )

    # Stage 1 extractor must have ZERO top-level torch or transformers imports so --mock-models is pure NumPy.
    ext_tree = ast.parse(
        EXTRACT_SCRIPT.read_text(encoding="utf-8"), filename=str(EXTRACT_SCRIPT)
    )
    for stmt in ext_tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert alias.name.split(".")[0] not in ("torch", "transformers")
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            assert stmt.module.split(".")[0] not in ("torch", "transformers")


# ---------------------------------------------------------------------------
# 2. Right-Padding Last-Nonpad Extraction Parity & Validation
# ---------------------------------------------------------------------------


def test_select_last_nonpad_positions_bit_exact_and_rejects_left_pad(extract_mod: Any) -> None:
    rng = np.random.default_rng(42)
    lengths = [1, 3, 7, 12, 5]
    max_len = max(lengths)
    dim = 19

    # Build unpadded individual sequences and right-padded batch with poisoned pad slots.
    unpadded_last: list[np.ndarray] = []
    padded = np.full((len(lengths), max_len, dim), 99999.0, dtype=np.float32)
    mask = np.zeros((len(lengths), max_len), dtype=np.int64)

    for i, seq_len in enumerate(lengths):
        seq = rng.normal(0.0, 1.0, size=(seq_len, dim)).astype(np.float32)
        unpadded_last.append(seq[-1].copy())
        padded[i, :seq_len, :] = seq
        mask[i, :seq_len] = 1

    expected = np.stack(unpadded_last, axis=0)
    actual = extract_mod.select_last_nonpad_positions(padded, mask)
    assert actual.shape == (len(lengths), dim)
    assert np.array_equal(actual, expected)

    # Must strictly reject left-padding (corrupts Mamba SSM recurrence).
    left_mask = np.array([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.int64)
    hs_small = rng.normal(0.0, 1.0, size=(2, 4, 8)).astype(np.float32)
    with pytest.raises(ValueError, match="right-padded"):
        extract_mod.select_last_nonpad_positions(hs_small, left_mask)

    # Must strictly reject interior mask gaps.
    hole_mask = np.array([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="right-padded"):
        extract_mod.select_last_nonpad_positions(hs_small, hole_mask)

    # Must reject all-zero mask row.
    zero_mask = np.array([[0, 0, 0, 0], [1, 1, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="at least 1 non-pad token"):
        extract_mod.select_last_nonpad_positions(hs_small, zero_mask)

    # Must reject mismatched shapes.
    with pytest.raises(ValueError, match="shape mismatch"):
        extract_mod.select_last_nonpad_positions(hs_small, np.ones((2, 3), dtype=np.int64))

    # Also verify duck-typed PyTorch tensor path when torch is available.
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is not None:
        import torch

        padded_t = torch.from_numpy(padded)
        mask_t = torch.from_numpy(mask)
        actual_t = extract_mod.select_last_nonpad_positions(padded_t, mask_t)
        assert isinstance(actual_t, torch.Tensor)
        assert tuple(actual_t.shape) == (len(lengths), dim)
        assert np.array_equal(actual_t.numpy(), expected)

        with pytest.raises(ValueError, match="right-padded"):
            extract_mod.select_last_nonpad_positions(
                torch.from_numpy(hs_small), torch.from_numpy(left_mask)
            )


def test_depth_index_resolution_and_logits_entropy_fp32(extract_mod: Any) -> None:
    idx_28 = extract_mod.resolve_depth_layer_indices(28, (0.0, 25.0, 50.0, 75.0, 100.0))
    assert idx_28 == {0.0: 0, 25.0: 7, 50.0: 14, 75.0: 21, 100.0: 28}

    idx_48 = extract_mod.resolve_depth_layer_indices(48, (0.0, 25.0, 50.0, 75.0, 100.0))
    assert idx_48 == {0.0: 0, 25.0: 12, 50.0: 24, 75.0: 36, 100.0: 48}

    # Uniform logits -> entropy == log(V); peaked logits -> entropy ~ 0, top1 acc == 1.
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 20.0, -5.0, -5.0],
        ],
        dtype=np.float32,
    )
    ent, cand_acc, vocab_acc = extract_mod.compute_logits_metrics_fp32_numpy(
        logits,
        candidate_token_ids=[[0, 1], [0, 1]],
        target_candidate_indices=[0, 1],
        target_vocab_token_sets=[[2], [1]],
    )
    assert math.isclose(float(ent[0]), math.log(4.0), rel_tol=1e-5, abs_tol=1e-5)
    assert float(ent[1]) < 1e-4
    assert float(cand_acc[1]) == 1.0
    assert float(vocab_acc[0]) == 0.0
    assert float(vocab_acc[1]) == 1.0

    # Non-finite logits must raise.
    bad_logits = logits.copy()
    bad_logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        extract_mod.compute_logits_metrics_fp32_numpy(
            bad_logits,
            candidate_token_ids=[[0, 1], [0, 1]],
            target_candidate_indices=[0, 1],
            target_vocab_token_sets=[[0], [1]],
        )


def test_parse_models_arg_validation(extract_mod: Any) -> None:
    defaults = extract_mod.parse_models_arg(None)
    assert [m.body_id for m in defaults] == ["qwen25_1p5b", "smollm2_1p7b", "mamba_1p4b"]
    assert [m.family for m in defaults] == ["transformer", "transformer", "ssm"]

    custom = extract_mod.parse_models_arg("m1=Org/ModelA:transformer,m2=Org/ModelB:ssm")
    assert len(custom) == 2
    assert custom[0].hf_model_id == "Org/ModelA"
    assert custom[1].family == "ssm"

    with pytest.raises(ValueError, match="at least 2"):
        extract_mod.parse_models_arg("only_one=Org/ModelA:transformer")
    with pytest.raises(ValueError, match="Duplicate"):
        extract_mod.parse_models_arg("dup=Org/A:transformer,dup=Org/B:ssm")
    with pytest.raises(ValueError, match="missing ':family'"):
        extract_mod.parse_models_arg("a=Org/A,b=Org/B:ssm")


# ---------------------------------------------------------------------------
# 3. --allow-artifacts-output Guard Tests
# ---------------------------------------------------------------------------


def test_allow_artifacts_output_guard(extract_mod: Any, microscope_mod: Any, tmp_path: Path) -> None:
    guarded_paths = [
        Path("artifacts/exp17_test"),
        tmp_path / "artifacts" / "exp17_llm_microscope",
        Path("/content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope"),
    ]
    for mod in (extract_mod, microscope_mod):
        for p in guarded_paths:
            with pytest.raises(ValueError, match="allow-artifacts-output"):
                mod.validate_output_dir(p, allow_artifacts_output=False)
            allowed = mod.validate_output_dir(p, allow_artifacts_output=True)
            assert allowed == p

    # Non-artifacts temp dir succeeds without the flag.
    ok_dir = tmp_path / "safe_out"
    assert extract_mod.validate_output_dir(ok_dir, allow_artifacts_output=False) == ok_dir
    assert microscope_mod.validate_output_dir(ok_dir, allow_artifacts_output=False) == ok_dir

    # Subprocess CLI must also fail cleanly when targeting artifacts/ without flag.
    proc = subprocess.run(
        [
            sys.executable,
            str(EXTRACT_SCRIPT),
            "--mode",
            "pilot",
            "--mock-models",
            "--output-dir",
            str(tmp_path / "artifacts" / "should_fail"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "allow-artifacts-output" in (proc.stderr + proc.stdout)


# ---------------------------------------------------------------------------
# 4. Full Two-Stage Mock E2E: Pilot + --resume + Stale/Corrupt Invalidation
# ---------------------------------------------------------------------------


def test_two_stage_mock_pilot_resume_invalidation_and_ofat(
    extract_mod: Any,
    microscope_mod: Any,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "exp17_mock_pilot"

    # Stage 1 initial extraction (pilot: 6 scenarios x 3 models = 18 shards).
    manifest_1 = extract_mod.extract_all(
        output_dir=out_dir,
        mode="pilot",
        mock_models=True,
        seed=17000,
    )
    assert manifest_1["mode"] == "pilot"
    assert len(manifest_1["scenarios"]) == 6
    assert manifest_1["n_anchors"] == 160
    assert manifest_1["aggregate_stats"]["total_extracted"] == 18
    assert manifest_1["aggregate_stats"]["total_cache_hits"] == 0

    act_dir = out_dir / "activations"
    assert (act_dir / "manifest.json").is_file()

    # Stage 1 --resume: all 18 shards must be cache hits.
    manifest_2 = extract_mod.extract_all(
        output_dir=out_dir,
        mode="pilot",
        mock_models=True,
        seed=17000,
        resume=True,
    )
    assert manifest_2["config_signature"] == manifest_1["config_signature"]
    assert manifest_2["aggregate_stats"]["total_cache_hits"] == 18
    assert manifest_2["aggregate_stats"]["total_extracted"] == 0

    # Mutate config_signature in 1 shard JSON AND corrupt 1 shard .safetensors file.
    stale_meta_path = act_dir / "qwen25_1p5b" / "fit_comm_dual_counter.json"
    stale_meta = load_json_strict(stale_meta_path)
    stale_meta["config_signature"] = "0" * 64
    stale_meta_path.write_text(json.dumps(stale_meta, indent=2), encoding="utf-8")

    corrupt_st_path = act_dir / "mamba_1p4b" / "anom_halluc_fictional_geo.safetensors"
    corrupt_st_path.write_bytes(b"corrupted-not-safetensors")

    # Stage 1 --resume must keep the 16 intact shards and auto re-extract exactly the 2 bad shards.
    manifest_3 = extract_mod.extract_all(
        output_dir=out_dir,
        mode="pilot",
        mock_models=True,
        seed=17000,
        resume=True,
    )
    assert manifest_3["aggregate_stats"]["total_cache_hits"] == 16
    assert manifest_3["aggregate_stats"]["total_extracted"] == 2
    repaired_meta = load_json_strict(stale_meta_path)
    assert repaired_meta["config_signature"] == manifest_1["config_signature"]

    # Stage 2 pure-NumPy microscope on 6-scenario pilot with --run-ofat-preprocess.
    summary = microscope_mod.run_microscope_cli(
        activations_dir=act_dir,
        output_dir=out_dir,
        preprocess_method="mean_center",
        zero_row_policy="stabilize",
        knn_k=15,
        n_permutations=30,
        n_action_nulls=10,
        ood_n_null_rewires=10,
        run_ofat_preprocess=True,
    )
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    strict_loaded = load_json_strict(summary_path)
    assert strict_loaded["mode"] == "pilot"
    assert "pilot_diagnostics" in strict_loaded
    assert "commutator_contrast" in strict_loaded["pilot_diagnostics"]
    cc = strict_loaded["pilot_diagnostics"]["commutator_contrast"]
    assert cc["mean_noncomm_norm"] > cc["mean_comm_norm"]
    assert cc["commutator_norm_auroc"] == 1.0

    ofat = strict_loaded["ofat_preprocess_comparison"]
    assert ofat is not None
    assert set(ofat["conditions"].keys()) == {
        "mean_center__mask_on",
        "raw__mask_on",
        "abtt_r1__mask_on",
        "mean_center__mask_off",
    }
    assert all(strict_loaded["extraction_metadata"]["all_finite_by_body"].values())
    assert summary["runtime_sec"] > 0.0


# ---------------------------------------------------------------------------
# 5. Full Two-Stage Mock Quick Subprocess CLI E2E (Full Gates E17-G1..G5)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_two_stage_mock_quick_cli_subprocess_e2e(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17_mock_quick_cli"
    ext_proc = subprocess.run(
        [
            sys.executable,
            str(EXTRACT_SCRIPT),
            "--mode",
            "quick",
            "--mock-models",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ext_proc.returncode == 0, f"Stage 1 failed:\n{ext_proc.stdout}\n{ext_proc.stderr}"

    mic_proc = subprocess.run(
        [
            sys.executable,
            str(MICROSCOPE_SCRIPT),
            "--activations-dir",
            str(out_dir / "activations"),
            "--output-dir",
            str(out_dir),
            "--knn-k",
            "15",
            "--n-permutations",
            "40",
            "--n-action-nulls",
            "10",
            "--ood-n-null-rewires",
            "10",
            "--run-ofat-preprocess",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mic_proc.returncode == 0, f"Stage 2 failed:\n{mic_proc.stdout}\n{mic_proc.stderr}"

    summary = load_json_strict(out_dir / "summary.json")
    assert summary["mode"] == "quick"
    assert "gate_evaluation" in summary
    assert set(summary["gate_evaluation"]["gates"].keys()) == {
        "E17-G1",
        "E17-G2",
        "E17-G3",
        "E17-G4",
        "E17-G5",
    }
    assert summary["ofat_preprocess_comparison"] is not None
    assert summary["anomaly_summary"]["n_eval_anomaly"] == 6
    assert summary["anomaly_summary"]["n_eval_normal"] == 6
    assert summary["commutator_summary"]["commutator_norm_auroc"] is not None


# ---------------------------------------------------------------------------
# 6. Colab Notebook JSON & Runbook Structural Validation
# ---------------------------------------------------------------------------


def test_exp17_colab_notebook_and_runbook_structure() -> None:
    assert COLAB_NOTEBOOK.is_file(), f"Missing notebook: {COLAB_NOTEBOOK}"
    assert COLAB_RUNBOOK.is_file(), f"Missing runbook: {COLAB_RUNBOOK}"

    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 6

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 5, f"Expected 5 code cells, got {len(code_cells)}"

    all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    for token in (
        "HakabaChannel/Ghost.git",
        "transformers>=4.46",
        "accelerate>=0.34",
        "huggingface_hub>=0.25",
        "test_ghost_probe_contract.py",
        "test_exp17_pipeline_contract.py",
        "exp17_llm_extract.py",
        "exp17_llm_microscope.py",
        "--mode\", \"pilot\"",
        "--mode\", \"full\"",
        "--resume",
        "--run-ofat-preprocess",
        "--allow-artifacts-output",
        "exp17_llm_microscope_bundle.zip",
    ):
        assert token in all_code, f"Missing expected token {token!r} in Colab notebook"

    runbook_text = COLAB_RUNBOOK.read_text(encoding="utf-8")
    for token in (
        "Qwen/Qwen2.5-1.5B",
        "HuggingFaceTB/SmolLM2-1.7B",
        "state-spaces/mamba-1.4b-hf",
        "exp17_llm_extract.py",
        "exp17_llm_microscope.py",
        "--resume",
        "--allow-artifacts-output",
    ):
        assert token in runbook_text, f"Missing expected token {token!r} in Colab runbook"


# ---------------------------------------------------------------------------
# 7. Qwen2.5 Space-Split Tokenization, Extreme-Range Entropy, & Stubbed HF Path
# ---------------------------------------------------------------------------


def test_qwen25_space_split_digit_tokenization_and_extreme_logits_entropy(extract_mod: Any) -> None:
    class _QwenDigitStubTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == " ":
                return [220]
            if text.startswith(" ") and text[1:].isdigit():
                return [220, 15 + int(text[1:])]
            if text.isdigit():
                return [15 + int(text)]
            return [50 + (sum(ord(ch) for ch in text) % 100)]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            if ids == [220]:
                return " "
            if len(ids) == 1 and 15 <= ids[0] <= 24:
                return str(ids[0] - 15)
            return "tok"

    tok = _QwenDigitStubTokenizer()
    cands = ("0", "1", "2", "3", "4", "5", "6", "7")
    target = "3"

    c_ids = []
    for c in cands:
        tid, is_single = extract_mod._first_token_id_and_is_single(tok, c)
        assert is_single is False  # Honest diagnostic: " 3" is 2 tokens
        c_ids.append(tid)
    # Candidates must resolve to distinct digit tokens [15..22], NOT collide on space token 220.
    assert c_ids == [15, 16, 17, 18, 19, 20, 21, 22]

    # Bare space token 220 must NEVER be treated as a valid vocab top-1 match for "3".
    v_ids = extract_mod._target_vocab_match_ids(tok, target)
    assert 220 not in v_ids
    assert v_ids == (18,)

    logits = np.full((1, 256), -5.0, dtype=np.float32)
    logits[0, 220] = 12.0  # Model predicts bare space first
    logits[0, 18] = 8.0    # True digit "3" beats wrong digit "0"
    logits[0, 15] = 1.0
    ent, cand_acc, vocab_acc = extract_mod.compute_logits_metrics_fp32_numpy(
        logits, [c_ids], [cands.index(target)], [v_ids]
    )
    assert np.isfinite(ent[0]) and float(ent[0]) >= 0.0
    assert float(cand_acc[0]) == 1.0
    assert float(vocab_acc[0]) == 0.0

    # Extreme finite fp32 logit range must NOT produce 0 * (-inf) = NaN entropy.
    ovf_logits = np.array([[2e38, -2e38, 0.0]], dtype=np.float32)
    ovf_ent, _, _ = extract_mod.compute_logits_metrics_fp32_numpy(
        ovf_logits, [[0, 1]], [0], [[0]]
    )
    assert np.isfinite(ovf_ent[0]) and float(ovf_ent[0]) == 0.0


def test_extract_model_hf_stub_mamba_no_attn_mask_fp16_fallback_and_batch_parity(
    extract_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        pytest.skip("torch not installed")
    import types

    import torch
    from safetensors.numpy import load_file as st_load_file

    scenarios = extract_mod.select_scenarios_for_mode("pilot", seed=17000)[:1]
    sc = scenarios[0]

    class _StubTokenizer:
        def __init__(self) -> None:
            self.padding_side = "left"  # Extractor MUST override to "right"
            self.pad_token = None
            self.eos_token = "<eos>"
            self.unk_token = None
            self.pad_id = 0
            self._vocab: dict[str, int] = {}

        @classmethod
        def from_pretrained(cls, repo_id: str) -> "_StubTokenizer":
            return cls()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == " ":
                return [220]
            if text.startswith(" ") and text[1:].isdigit():
                return [220, 15 + int(text[1:])]
            if text.isdigit():
                return [15 + int(text)]
            if text not in self._vocab:
                self._vocab[text] = 40 + len(self._vocab)
            return [self._vocab[text]]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " " if ids == [220] else "x"

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = False,
        ) -> dict[str, torch.Tensor]:
            assert self.padding_side == "right"
            seqs: list[list[int]] = []
            for txt in texts:
                # Deterministic variable-length tokenizations (lengths 3..10), independent of batch position
                length = 3 + (len(txt) + sum(ord(ch) for ch in txt)) % 8
                toks = [1 + ((ord(ch) + j) % 50) for j, ch in enumerate(txt[:length])]
                seqs.append(toks)
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                attention_mask[i, : len(s)] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class _StubMambaCausalLM(torch.nn.Module):
        """Mamba-like causal recurrent model whose forward intentionally omits attention_mask."""

        def __init__(self, dtype: torch.dtype) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(256, 12)
            with torch.no_grad():
                g = torch.Generator().manual_seed(123)
                self.emb.weight.copy_(torch.randn(256, 12, generator=g))
            self.to(dtype)
            self.saw_nonfinite_trigger = False

        @classmethod
        def from_pretrained(
            cls, repo_id: str, *, low_cpu_mem_usage: bool = True, torch_dtype: Any = None, dtype: Any = None
        ) -> "_StubMambaCausalLM":
            dt = torch_dtype if torch_dtype is not None else (dtype if dtype is not None else torch.float32)
            return cls(dt)

        # Intentionally NO attention_mask parameter to verify inspect.signature guard.
        def forward(
            self,
            input_ids: torch.Tensor,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            x = self.emb(input_ids)  # (B, T, 12)
            # Causal cumulative sum (strictly left-to-right like Mamba SSM).
            h1 = torch.cumsum(x, dim=1) * 0.1
            h2 = torch.cumsum(h1, dim=1) * 0.1
            h3 = torch.cumsum(h2, dim=1) * 0.1
            h4 = torch.cumsum(h3, dim=1) * 0.1
            logits = torch.zeros(
                (input_ids.shape[0], input_ids.shape[1], 256),
                dtype=x.dtype,
                device=x.device,
            )
            logits[..., 15:23] = h4[..., :8]
            # Simulate fp16 overflow at extracted last-nonpad position to verify fp32 promotion!
            if x.dtype == torch.float16:
                self.saw_nonfinite_trigger = True
                logits[0, :, 0] = float("inf")
            return types.SimpleNamespace(
                logits=logits,
                hidden_states=(x, h1, h2, h3, h4),
            )

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _StubMambaCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = _StubTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # Force fp16 initially on CPU to exercise the fp16 -> fp32 promotion branch deterministically.
    monkeypatch.setattr(
        extract_mod,
        "_resolve_torch_device_and_dtype",
        lambda torch_mod, *, device_arg, bf16: (torch_mod.device("cpu"), torch_mod.float16, "float16"),
    )

    spec = extract_mod.ModelSpec("stub_mamba", "stub/mamba-test", "ssm")
    depths = (0.0, 50.0, 100.0)
    sig = "a" * 64

    act_batched = tmp_path / "batched"
    res_batched = extract_mod._extract_model_hf(
        spec,
        scenarios,
        depths,
        activations_dir=act_batched,
        config_signature=sig,
        batch_size=7,
        device_arg="cpu",
        bf16=True,
        resume=False,
    )
    assert res_batched["model_summary"]["dtype_used"] == "float32_fallback"
    assert res_batched["model_summary"]["mean_candidate_first_token_collision_rate"] == 0.0

    # Compare against batch_size=1 unpadded extraction (must match bit-for-bit!).
    act_single = tmp_path / "single"
    extract_mod._extract_model_hf(
        spec,
        scenarios,
        depths,
        activations_dir=act_single,
        config_signature=sig,
        batch_size=1,
        device_arg="cpu",
        bf16=True,
        resume=False,
    )

    t_b = st_load_file(str(act_batched / "stub_mamba" / f"{sc.scenario_id}.safetensors"))
    t_s = st_load_file(str(act_single / "stub_mamba" / f"{sc.scenario_id}.safetensors"))
    for key in ("emb__d0", "emb__d50", "emb__d100", "entropies", "candidate_correct", "vocab_correct"):
        assert np.allclose(t_b[key], t_s[key], atol=1e-5, rtol=1e-5), f"Batch parity mismatch on {key}"


# ---------------------------------------------------------------------------
# 8. Resume Corruption Hardening, Shard-Swap Integrity, Zero-Row Policy & No-L0
# ---------------------------------------------------------------------------


def test_resume_reextracts_missing_meta_key_and_wrong_tensor_ndim(
    extract_mod: Any,
    tmp_path: Path,
) -> None:
    from safetensors.numpy import load_file as st_load_file
    from safetensors.numpy import save_file as st_save_file

    out_dir = tmp_path / "exp17_resume_hardening"
    m1 = extract_mod.extract_all(output_dir=out_dir, mode="pilot", mock_models=True, seed=17000)
    act_dir = out_dir / "activations"

    # Corruption A: valid config_signature, but missing required 'candidate_top1_acc' key.
    meta_a = act_dir / "qwen25_1p5b" / "fit_comm_dual_counter.json"
    obj_a = load_json_strict(meta_a)
    del obj_a["candidate_top1_acc"]
    meta_a.write_text(json.dumps(obj_a, indent=2), encoding="utf-8")

    # Corruption B: valid config_signature, but emb__d0 truncated to 1D (N,) instead of 2D (N, D).
    st_b = act_dir / "smollm2_1p7b" / "eval_comm_clock_rings.safetensors"
    tensors_b = dict(st_load_file(str(st_b)))
    tensors_b["emb__d0"] = np.zeros((160,), dtype=np.float16)
    st_save_file(tensors_b, str(st_b))

    m2 = extract_mod.extract_all(
        output_dir=out_dir, mode="pilot", mock_models=True, seed=17000, resume=True
    )
    assert m2["config_signature"] == m1["config_signature"]
    assert m2["aggregate_stats"]["total_cache_hits"] == 16
    assert m2["aggregate_stats"]["total_extracted"] == 2
    assert "candidate_top1_acc" in load_json_strict(meta_a)
    assert st_load_file(str(st_b))["emb__d0"].ndim == 2


def test_stage2_rejects_swapped_shards_missing_atlas_zero_row_policy_and_no_layer0(
    extract_mod: Any,
    microscope_mod: Any,
    tmp_path: Path,
) -> None:
    from safetensors.numpy import load_file as st_load_file
    from safetensors.numpy import save_file as st_save_file

    # 1. Swapped shard detection (same config_signature, wrong body_id/scenario_id).
    swap_dir = tmp_path / "swap"
    extract_mod.extract_all(output_dir=swap_dir, mode="pilot", mock_models=True, seed=17000)
    act_swap = swap_dir / "activations"
    (act_swap / "mamba_1p4b" / "fit_comm_dual_counter.safetensors").write_bytes(
        (act_swap / "qwen25_1p5b" / "eval_comm_clock_rings.safetensors").read_bytes()
    )
    (act_swap / "mamba_1p4b" / "fit_comm_dual_counter.json").write_bytes(
        (act_swap / "qwen25_1p5b" / "eval_comm_clock_rings.json").read_bytes()
    )
    with pytest.raises(ValueError, match="body_id mismatch"):
        microscope_mod._load_stage1_activations(act_swap)

    # 2. Zero-row injection: raise vs stabilize + explicit missing --atlas-6w-json.
    zr_dir = tmp_path / "zero_row"
    extract_mod.extract_all(output_dir=zr_dir, mode="pilot", mock_models=True, seed=17000)
    st_zr = zr_dir / "activations" / "qwen25_1p5b" / "fit_comm_dual_counter.safetensors"
    tensors_zr = dict(st_load_file(str(st_zr)))
    emb = tensors_zr["emb__d75"].astype(np.float64)
    n = emb.shape[0]
    for i in range(1, n // 2):
        emb[n - i] = -emb[i]
    emb[0] = 0.0
    if n % 2 == 0:
        emb[n // 2] = 0.0
    tensors_zr["emb__d75"] = emb.astype(np.float32)
    st_save_file(tensors_zr, str(st_zr))

    with pytest.raises(FileNotFoundError, match="atlas-6w-json"):
        microscope_mod.run_microscope_cli(
            activations_dir=zr_dir / "activations",
            output_dir=zr_dir / "out_bad_atlas",
            atlas_6w_json=tmp_path / "does_not_exist.json",
            n_permutations=10,
            n_action_nulls=5,
            ood_n_null_rewires=5,
        )

    with pytest.raises(ValueError, match="near-zero norm"):
        microscope_mod.run_microscope_cli(
            activations_dir=zr_dir / "activations",
            output_dir=zr_dir / "out_raise",
            zero_row_policy="raise",
            n_permutations=10,
            n_action_nulls=5,
            ood_n_null_rewires=5,
        )

    res_stab = microscope_mod.run_microscope_cli(
        activations_dir=zr_dir / "activations",
        output_dir=zr_dir / "out_stab",
        zero_row_policy="stabilize",
        n_permutations=10,
        n_action_nulls=5,
        ood_n_null_rewires=5,
    )
    assert res_stab["zero_row_diagnostics"]["total_zero_rows_detected"] == 2
    assert res_stab["zero_row_diagnostics"]["total_zero_rows_stabilized"] == 2

    # 3. Stage 1 omitting depth 0 -> Stage 2 requires --no-layer0-mask and OFAT adapts cleanly.
    nol0_dir = tmp_path / "no_l0"
    extract_mod.extract_all(
        output_dir=nol0_dir,
        mode="pilot",
        depth_pcts=(25.0, 50.0, 75.0, 100.0),
        mock_models=True,
        seed=17000,
    )
    with pytest.raises(ValueError, match="--no-layer0-mask"):
        microscope_mod.run_microscope_cli(
            activations_dir=nol0_dir / "activations",
            output_dir=nol0_dir / "out_fail",
            n_permutations=10,
            n_action_nulls=5,
            ood_n_null_rewires=5,
        )

    res_nol0 = microscope_mod.run_microscope_cli(
        activations_dir=nol0_dir / "activations",
        output_dir=nol0_dir / "out_ok",
        apply_layer0_mask=False,
        run_ofat_preprocess=True,
        n_permutations=10,
        n_action_nulls=5,
        ood_n_null_rewires=5,
    )
    assert res_nol0["ofat_preprocess_comparison"]["has_layer0"] is False
    assert set(res_nol0["ofat_preprocess_comparison"]["conditions"].keys()) == {
        "mean_center__mask_off",
        "raw__mask_off",
        "abtt_r1__mask_off",
    }


# ---------------------------------------------------------------------------
# 9. Batch B.2 Regressions: Layer-0 Surface Pooling, S5 Tie-Break, Storage Dtype & OFAT
# ---------------------------------------------------------------------------


def test_pool_layer0_position_weighted_s5_permutation_tie_break_and_pad_invariance(
    extract_mod: Any,
) -> None:
    """Position-weighted Layer-0 pooling separates S5 permutations and ignores pad slots."""
    rng = np.random.default_rng(1234)
    vocab_emb = rng.normal(0.0, 1.0, size=(32, 16)).astype(np.float64)

    # Identical token multiset {1, 2, 3, 4, 5} in distinct orders (S5 permutation tie test).
    perms = [
        [1, 2, 3, 4, 5],
        [2, 1, 3, 4, 5],
        [1, 3, 2, 4, 5],
        [5, 4, 3, 2, 1],
        [3, 4, 5, 1, 2],
    ]
    # Add variable-length trailing pad slots poisoned with huge finite values AND NaN.
    max_len = 8
    hs_np = np.full((len(perms), max_len, 16), np.nan, dtype=np.float64)
    mask_np = np.zeros((len(perms), max_len), dtype=np.int64)
    for i, seq in enumerate(perms):
        hs_np[i, : len(seq), :] = vocab_emb[seq]
        mask_np[i, : len(seq)] = 1

    pooled = extract_mod.pool_layer0_position_weighted(hs_np, mask_np)
    assert pooled.shape == (len(perms), 16)
    assert pooled.dtype == np.float64
    assert bool(np.all(np.isfinite(pooled)))

    # Every pair of distinct S5 permutations MUST produce a strictly distinct pooled vector.
    for i in range(len(perms)):
        for j in range(i + 1, len(perms)):
            dist = float(np.linalg.norm(pooled[i] - pooled[j]))
            assert dist > 1e-4, f"Permutation tie collapse between {perms[i]} and {perms[j]}"

    # Compare against exact manual formula on unpadded batch_size=1 inputs.
    for i, seq in enumerate(perms):
        single = extract_mod.pool_layer0_position_weighted(
            vocab_emb[seq][None, :, :],
            np.ones((1, len(seq)), dtype=np.int64),
        )
        w = np.arange(1, len(seq) + 1, dtype=np.float64)
        manual = np.sum(vocab_emb[seq] * w[:, None], axis=0) / float(np.sum(w))
        assert np.allclose(pooled[i], single[0], atol=1e-12, rtol=1e-12)
        assert np.allclose(pooled[i], manual, atol=1e-12, rtol=1e-12)

    # Strictly rejects left-padding, interior gaps, and empty masks.
    hs_small = rng.normal(size=(2, 4, 8))
    with pytest.raises(ValueError, match="right-padded"):
        extract_mod.pool_layer0_position_weighted(hs_small, np.array([[0, 1, 1, 1], [1, 1, 1, 1]]))
    with pytest.raises(ValueError, match="right-padded"):
        extract_mod.pool_layer0_position_weighted(hs_small, np.array([[1, 0, 1, 0], [1, 1, 0, 0]]))
    with pytest.raises(ValueError, match="at least 1 non-pad token"):
        extract_mod.pool_layer0_position_weighted(hs_small, np.array([[0, 0, 0, 0], [1, 1, 0, 0]]))

    # Verify duck-typed PyTorch tensor path (float32 accumulation, pad-NaN-safe).
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is not None:
        import torch

        hs_t = torch.from_numpy(hs_np.astype(np.float32))
        mask_t = torch.from_numpy(mask_np)
        pooled_t = extract_mod.pool_layer0_position_weighted(hs_t, mask_t)
        assert isinstance(pooled_t, torch.Tensor)
        assert pooled_t.dtype == torch.float32
        assert bool(torch.isfinite(pooled_t).all().item())
        assert np.allclose(pooled_t.numpy(), pooled, atol=1e-5, rtol=1e-5)

        with pytest.raises(ValueError, match="right-padded"):
            extract_mod.pool_layer0_position_weighted(
                torch.from_numpy(hs_small.astype(np.float32)),
                torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long),
            )


def test_real_llm_constant_last_token_layer0_regression_stage1_to_stage2(
    extract_mod: Any,
    microscope_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mimic real RoPE/Mamba LLMs where hidden_states[0][:, last_nonpad, :] == wte[':'] is constant.

    Verifies:
    1. Raw last_nonpad at hidden_states[0] is strictly identical across all anchors.
    2. Stage 1 emb__d0 uses pool_layer0_position_weighted -> non-constant float32 tensor,
       matching batch_size=1 within atol=1e-5.
    3. Stage 2 runs end-to-end (including mean_center, raw, abtt_r1, Layer-0 mask ON/OFF OFAT)
       without triggering degenerate constant-matrix crash.
    """
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        pytest.skip("torch not installed")
    import types

    import torch
    from safetensors.numpy import load_file as st_load_file

    answer_colon_tid = 250  # Shared final token ID ("Answer:") on every prompt.

    class _ConstantEndStubTokenizer:
        def __init__(self) -> None:
            self.padding_side = "left"
            self.pad_token = None
            self.eos_token = "<eos>"
            self.unk_token = None
            self.pad_id = 0
            self._vocab: dict[str, int] = {}

        @classmethod
        def from_pretrained(cls, repo_id: str) -> "_ConstantEndStubTokenizer":
            return cls()

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == " ":
                return [249]
            if text not in self._vocab:
                self._vocab[text] = 200 + len(self._vocab)
            return [self._vocab[text]]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " " if ids == [249] else "w"

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = False,
        ) -> dict[str, torch.Tensor]:
            assert self.padding_side == "right"
            seqs: list[list[int]] = []
            for txt in texts:
                assert txt.endswith("Answer:")
                # Realistic word-level tokenization of the full prompt + IDENTICAL terminal token ID.
                body_words = txt[:-len("Answer:")].split()
                prefix = [
                    1 + (sum((k + 1) * ord(ch) for k, ch in enumerate(w)) % 190)
                    for w in body_words
                ]
                seqs.append(prefix + [answer_colon_tid])
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                attention_mask[i, : len(s)] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class _RoPEOrMambaStubCausalLM(torch.nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(256, 20)
            self.proj1 = torch.nn.Linear(20, 20, bias=False)
            self.proj2 = torch.nn.Linear(20, 20, bias=False)
            with torch.no_grad():
                g = torch.Generator().manual_seed(seed)
                self.emb.weight.copy_(torch.randn(256, 20, generator=g))
                self.proj1.weight.copy_(torch.randn(20, 20, generator=g) * 0.3)
                self.proj2.weight.copy_(torch.randn(20, 20, generator=g) * 0.3)

        @classmethod
        def from_pretrained(
            cls,
            repo_id: str,
            *,
            low_cpu_mem_usage: bool = True,
            dtype: Any = None,
        ) -> "_RoPEOrMambaStubCausalLM":
            # Intentionally accept ONLY `dtype=` (not `torch_dtype=`) to verify new primary order!
            seed_val = 101 if "model_a" in repo_id else 202
            return cls(seed_val)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> Any:
            # Layer 0: pure token embedding wte[x] -> last non-pad position is CONSTANT wte[250]!
            h0 = self.emb(input_ids)
            h1 = torch.cumsum(self.proj1(h0), dim=1) * 0.15
            h2 = torch.cumsum(torch.tanh(self.proj2(h1)), dim=1) * 0.15
            h3 = torch.cumsum(h2 + 0.2 * h1, dim=1) * 0.15
            h4 = torch.cumsum(torch.sin(h3) + h2, dim=1) * 0.15
            logits = torch.zeros(
                (input_ids.shape[0], input_ids.shape[1], 256),
                dtype=h0.dtype,
                device=h0.device,
            )
            logits[..., 200:220] = h4
            return types.SimpleNamespace(logits=logits, hidden_states=(h0, h1, h2, h3, h4))

    # Sanity check: prove hidden_states[0][:, last_nonpad, :] IS strictly constant across all prompts.
    pilot_scs = extract_mod.select_scenarios_for_mode("pilot", seed=17000)
    tok_check = _ConstantEndStubTokenizer()
    tok_check.padding_side = "right"
    enc_check = tok_check([p.prompt for p in pilot_scs[0].prompts[:16]], return_tensors="pt", padding=True)
    mod_check = _RoPEOrMambaStubCausalLM(101)
    with torch.inference_mode():
        out_check = mod_check(enc_check["input_ids"], output_hidden_states=True)
        raw_l0_last = extract_mod.select_last_nonpad_positions(
            out_check.hidden_states[0], enc_check["attention_mask"]
        ).numpy()
    assert float(np.max(np.abs(raw_l0_last - raw_l0_last[0:1]))) == 0.0

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _RoPEOrMambaStubCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = _ConstantEndStubTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(
        extract_mod,
        "_resolve_torch_device_and_dtype",
        lambda torch_mod, *, device_arg, bf16: (torch_mod.device("cpu"), torch_mod.float32, "float32"),
    )

    models = (
        extract_mod.ModelSpec("stub_tf", "stub/model_a", "transformer"),
        extract_mod.ModelSpec("stub_ssm", "stub/model_b", "ssm"),
    )
    out_batched = tmp_path / "const_l0_batched"
    manifest = extract_mod.extract_all(
        output_dir=out_batched,
        mode="pilot",
        models=models,
        depth_pcts=(0.0, 50.0, 100.0),
        batch_size=13,
        device="cpu",
        bf16=False,
        mock_models=False,
        seed=17000,
    )
    assert manifest["layer0_extraction_mode"] == "position_weighted_mean"
    assert manifest["storage_dtype_requested"] == "float32"

    # Compare batch_size=13 vs batch_size=1 on the first scenario (must match within atol=1e-5).
    out_single = tmp_path / "const_l0_single"
    extract_mod._extract_model_hf(
        models[0],
        pilot_scs[:1],
        (0.0, 50.0, 100.0),
        activations_dir=out_single / "activations",
        config_signature=manifest["config_signature"],
        batch_size=1,
        device_arg="cpu",
        bf16=False,
        resume=False,
        storage_dtype="float32",
    )
    sc0_id = pilot_scs[0].scenario_id
    t_b = st_load_file(str(out_batched / "activations" / "stub_tf" / f"{sc0_id}.safetensors"))
    t_s = st_load_file(str(out_single / "activations" / "stub_tf" / f"{sc0_id}.safetensors"))
    m_b = load_json_strict(out_batched / "activations" / "stub_tf" / f"{sc0_id}.json")
    assert m_b["layer0_extraction_mode"] == "position_weighted_mean"
    assert m_b["embedding_dtype"] == "float32"
    assert t_b["emb__d0"].dtype == np.float32
    assert float(np.std(t_b["emb__d0"], axis=0).max()) > 1e-3  # Strictly non-constant!
    for key in ("emb__d0", "emb__d50", "emb__d100"):
        assert np.allclose(t_b[key], t_s[key], atol=1e-5, rtol=1e-5)

    # Stage 2 MUST complete cleanly including OFAT (mean_center, raw, abtt_r1, Layer-0 mask ON/OFF).
    summary = microscope_mod.run_microscope_cli(
        activations_dir=out_batched / "activations",
        output_dir=out_batched,
        preprocess_method="mean_center",
        zero_row_policy="stabilize",
        knn_k=15,
        n_permutations=15,
        n_action_nulls=5,
        ood_n_null_rewires=5,
        run_ofat_preprocess=True,
    )
    assert summary["extraction_metadata"]["layer0_extraction_mode"] == "position_weighted_mean"
    assert summary["extraction_metadata"]["storage_dtype_requested"] == "float32"
    ofat = summary["ofat_preprocess_comparison"]
    assert ofat is not None
    assert set(ofat["conditions"].keys()) == {
        "mean_center__mask_on",
        "raw__mask_on",
        "abtt_r1__mask_on",
        "mean_center__mask_off",
    }


def test_extraction_config_signature_ofat_storage_dtype_and_layer0_mode(
    extract_mod: Any,
    tmp_path: Path,
) -> None:
    """Mutating storage_dtype or layer0_extraction_mode MUST mutate Stage 1 config_signature."""
    scenarios = extract_mod.select_scenarios_for_mode("pilot", seed=17000)
    models = extract_mod.DEFAULT_MODELS
    depths = extract_mod.DEFAULT_DEPTH_PCTS

    base_sig = extract_mod.compute_extraction_config_signature(
        models=models,
        depth_pcts=depths,
        scenarios=scenarios,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
        storage_dtype="float32",
        layer0_extraction_mode="position_weighted_mean",
    )
    sig_fp16 = extract_mod.compute_extraction_config_signature(
        models=models,
        depth_pcts=depths,
        scenarios=scenarios,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
        storage_dtype="float16",
        layer0_extraction_mode="position_weighted_mean",
    )
    sig_l0 = extract_mod.compute_extraction_config_signature(
        models=models,
        depth_pcts=depths,
        scenarios=scenarios,
        mode="pilot",
        seed=17000,
        mock_models=True,
        bf16=False,
        storage_dtype="float32",
        layer0_extraction_mode="last_nonpad",
    )
    assert sig_fp16 != base_sig
    assert sig_l0 != base_sig

    # Verify default mock extraction saves float32 and --storage-dtype float16 saves float16.
    from safetensors.numpy import load_file as st_load_file

    d32 = tmp_path / "st32"
    extract_mod.extract_all(output_dir=d32, mode="pilot", mock_models=True, seed=17000)
    t32 = st_load_file(str(d32 / "activations" / "qwen25_1p5b" / "fit_comm_dual_counter.safetensors"))
    assert t32["emb__d0"].dtype == np.float32

    d16 = tmp_path / "st16"
    extract_mod.extract_all(
        output_dir=d16, mode="pilot", mock_models=True, seed=17000, storage_dtype="float16"
    )
    t16 = st_load_file(str(d16 / "activations" / "qwen25_1p5b" / "fit_comm_dual_counter.safetensors"))
    assert t16["emb__d0"].dtype == np.float16

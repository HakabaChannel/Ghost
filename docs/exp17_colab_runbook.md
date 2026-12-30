# Project Ghost — R-6a (`exp17`) Colab GPU Runbook (`ghost-probe` Real Small OSS LLM Microscope)

This runbook covers pre-flight local CPU checks, Colab GPU two-stage execution (6-scenario real-LLM Mini-Pilot + full 36-scenario production run), Google Drive `--resume` recovery, artifact retrieval, and local pure-NumPy re-analysis for **R-6a (`exp17`)**.

---

## 1. Experiment Scope & Default Heterogeneous Base Models

`exp17` splits cleanly into two decoupled stages:

1. **Stage 1 (`experiments/exp17_llm_extract.py`)**: Colab GPU inference hook extractor. Loads **one** Hugging Face Base LLM at a time, runs right-padded batched inference across scenarios, extracts hidden states at depth percentages `0,25,50,75,100` using **position-weighted surface pooling** (`position_weighted_mean`, $w_t = t + 1$) at `depth = 0.0` (Layer-0) and strictly `last_nonpad_idx = attention_mask.sum(dim=1) - 1` (`last_nonpad`) at `depth > 0.0`, computes `fp32` full-vocab next-token Shannon entropy and candidate/vocab top-1 accuracies, saves atomic `.safetensors` (default `float32`, configurable via `--storage-dtype`) + `.json` shards per `(body_id, scenario_id)`, and frees VRAM before loading the next model.
2. **Stage 2 (`experiments/exp17_llm_microscope.py`)**: Pure-NumPy local CPU microscope CLI (ZERO `torch`/`transformers` imports). Runs Layer-0 surface-token masking, cross-family multi-body consensus, Axis-2 intrinsic topology, Self-Atlas OOD anomaly detection, action-typed cellular sheaf commutator probing, optional 6W Atlas auxiliary profiling, and OFAT preprocessing comparisons (`mean_center` vs `raw` vs `abtt_r1`, Layer-0 mask ON vs OFF).

### Default 3 Ungated Base Models (1B–2B, No Custom CUDA Kernels)

| `body_id` | Hugging Face Repo ID | Architecture Family | Peak VRAM (bf16/fp16) |
| --- | --- | --- | --- |
| `qwen25_1p5b` | `Qwen/Qwen2.5-1.5B` | `transformer` | ~3.5–4.0 GB |
| `smollm2_1p7b` | `HuggingFaceTB/SmolLM2-1.7B` | `transformer` | ~3.8–4.5 GB |
| `mamba_1p4b` | `state-spaces/mamba-1.4b-hf` | `ssm` | ~6.6 GB *(measured on Colab GPU; ~10 min for 36 scenarios on pure-PyTorch fallback)* |

- **Sequential Loading**: Only one model is resident on GPU at a time (`del model; gc.collect(); torch.cuda.empty_cache()`), so the entire extraction fits comfortably on Colab T4 (15 GB), L4 (24 GB), or A100 (40/80 GB).
- **Layer-0 Surface Pooling vs. Deep `last_nonpad` Invariant**:
  - `depth = 0.0` (Layer-0 token embedding output, zero Attention/SSM mixing) uses position-weighted surface pooling (`layer0_extraction_mode="position_weighted_mean"`, weights $w_t = t + 1$ over non-pad positions $t < L_i$, zero pad contribution). Because all prompts end with `"Answer:"`, taking `last_nonpad` at Layer-0 would yield an identical constant token vector across all anchors, while unweighted averaging collapses $S_5$ permutation ties; monotonic position weights resolve both while preserving a pure Layer-0 surface control.
  - `depth > 0.0` uses `select_last_nonpad_positions` (`last_nonpad_idx = attention_mask.sum(dim=1) - 1`). Right-padding (`tokenizer.padding_side = "right"`) places pad tokens strictly after the prompt so every position `<= last_nonpad_idx` is bit-exact to unpadded batch-size-1 inference for both causal Transformers and recurrent Mamba SSMs.
- **Precision & Storage Safety**: Passing `--bf16` uses `torch.bfloat16` on L4/A100 (`torch.cuda.is_bf16_supported()`) and falls back to `fp16` on T4 (or `fp32` on CPU). Logits, `log_softmax`, and Shannon entropy are **always** computed in `fp32`. Extracted hidden states are saved in **`float32` by default** (`--storage-dtype float32`, preventing outlier-channel quantization distortion before mean centering; `--storage-dtype float16` remains available with an automatic overflow guard). If `fp16` inference produces any non-finite activation (e.g., Mamba SSM overflow on T4), the extractor automatically promotes that model to `fp32` and retries cleanly.

### Scenario Suite Modes

| `--mode` | Scenarios | Anchors (`N`) | Total Prompts | Purpose |
| --- | --- | --- | --- | --- |
| `pilot` | 6 representative | 160 | 960 | Fast ~2-min real-LLM sanity check (Mamba finiteness, single-token rate, accuracy/entropy, OFAT preprocess, commutator contrast) |
| `quick` | 18 (2/family) | 40 | 720 | Fast full-gate dry run |
| `full` | 36 (4/family) | 160 | 5,760 | Production R-6a benchmark (`E17-G1..G5`) |

---

## 2. Pre-Flight Local CPU Checks (Before Colab)

Run contract tests and the pure-NumPy `--mock-models` two-stage pipeline locally before launching Colab GPU:

```bash
# Fast contract tests
pytest -q tests/test_ghost_probe_contract.py tests/test_exp17_pipeline_contract.py -m "not slow"

# Optional local CPU 2-stage mock check
python experiments/exp17_llm_extract.py --mode pilot --mock-models --output-dir /tmp/exp17_mock_pilot
python experiments/exp17_llm_microscope.py \
  --activations-dir /tmp/exp17_mock_pilot/activations \
  --run-ofat-preprocess \
  --output-dir /tmp/exp17_mock_pilot
```

Do **NOT** run real 1.5B–1.7B Hugging Face LLM extraction on local CPU.

---

## 3. Colab GPU Execution (`notebooks/exp17_llm_microscope_colab.ipynb`)

1. Open `notebooks/exp17_llm_microscope_colab.ipynb` in Google Colab and select a **GPU runtime** (L4 / A100 recommended for native `bf16`; T4 is supported via automatic `fp16`/`fp32` fallback).
2. **Cell 1 (Setup)**: Inspects GPU (`nvidia-smi`), clones/pulls `HakabaChannel/Ghost`, installs `pip install -q -e ".[all,dev]"` plus `transformers>=4.46`, `accelerate>=0.34`, `huggingface_hub>=0.25`, and prints versions + `bf16` support.
3. **Cell 2 (Google Drive Mount)**: Mounts `/content/drive` (`USE_DRIVE = True`) and sets:
   `FULL_OUTPUT_DIR = /content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope`
4. **Cell 3 (Contract Tests + 6-Scenario Real-LLM Mini-Pilot, ~2 min)**:
   Runs `pytest -q tests/test_ghost_probe_contract.py tests/test_exp17_pipeline_contract.py -m "not slow"`, then executes:
   ```bash
   python experiments/exp17_llm_extract.py \
     --mode pilot --device auto --bf16 --output-dir /tmp/exp17_colab_mini_pilot

   python experiments/exp17_llm_microscope.py \
     --activations-dir /tmp/exp17_colab_mini_pilot/activations \
     --run-ofat-preprocess \
     --output-dir /tmp/exp17_colab_mini_pilot
   ```
   Inspect Mamba finiteness (`all_finite_by_body`), `single_token_target_rates`, per-model accuracy/entropy, `mean_center` vs `raw` vs `abtt_r1` Layer-0-controlled consensus, and commutator contrast before proceeding to Cell 4.
5. **Cell 4 (Full 36-Scenario Production Extraction + Microscope Analysis)**:
   ```bash
   python experiments/exp17_llm_extract.py \
     --mode full --device auto --bf16 --resume --allow-artifacts-output \
     --output-dir /content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope

   python experiments/exp17_llm_microscope.py \
     --activations-dir /content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope/activations \
     --run-ofat-preprocess --allow-artifacts-output \
     --output-dir /content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope
   ```
   > **Note**: `--allow-artifacts-output` is required whenever `--output-dir` contains an `artifacts` path segment.
6. **Cell 5 (Gate Report & Zip Export)**:
   Prints `E17-G1..G5` gates, AUROC comparison (Self-Atlas / Axis-2 / Sheaf Commutator vs Linear CKA & Output Entropy), OFAT preprocessing table, and packages `exp17_llm_microscope_bundle.zip` (`summary.json` + `activations/`).

---

## 4. Drive `--resume` & `config_signature` Recovery Protocol

Each `(body_id, scenario_id)` shard is written atomically (`fsync` + `os.replace`) as:
- `<output_dir>/activations/<body_id>/<scenario_id>.safetensors`
- `<output_dir>/activations/<body_id>/<scenario_id>.json`

Every shard embeds a deterministic SHA-256 `config_signature` covering `scenario_version`, `bundle_schema_version`, `preprocess_version`, `mode`, `models`, `depth_pcts`, `scenario_ids`, `n_anchors`, `seed`, `mock_models`, `bf16`, `storage_dtype`, and `layer0_extraction_mode`.

**If Colab disconnects mid-run:**
1. Reconnect to a GPU runtime and run **Cell 1** and **Cell 2**.
2. Re-run **Cell 4** (`--resume`).
3. Valid shards matching `config_signature` are skipped automatically; missing, corrupted, or stale-signature shards are re-extracted cleanly.

---

## 5. Artifact Retrieval & Local Pure-NumPy Re-Analysis

After Cell 5 completes, download `exp17_llm_microscope_bundle.zip` and extract into local `artifacts/exp17_llm_microscope/`:

```bash
mkdir -p artifacts/exp17_llm_microscope
unzip -o ~/Downloads/exp17_llm_microscope_bundle.zip -d artifacts/exp17_llm_microscope
```

You can re-run any Stage 2 microscope ablation (e.g., `--preprocess-method abtt_r1`, `--knn-k 10`, `--zero-row-policy raise`) on local CPU in seconds without ever touching a GPU again:

```bash
python experiments/exp17_llm_microscope.py \
  --activations-dir artifacts/exp17_llm_microscope/activations \
  --preprocess-method mean_center \
  --run-ofat-preprocess \
  --output-dir /tmp/exp17_local_recheck
```

---

## 6. CLI Reference

### Stage 1: `experiments/exp17_llm_extract.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--output-dir` | `/tmp/exp17_llm_extract` | Output root (writes `<output-dir>/activations/...`) |
| `--allow-artifacts-output` | `False` | Required to write under any `artifacts/` path segment |
| `--mode` | `full` | `full` (36×160), `pilot` (6×160), or `quick` (18×40) |
| `--models` | 3 default 1B–2B models | Optional comma-separated `body_id=hf_repo_id:family` override |
| `--depth-pcts` | `0,25,50,75,100` | Comma-separated depth percentages in `[0, 100]` |
| `--batch-size` | `16` | Batched inference size (strictly right-padded) |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--bf16` | `False` | Use `bf16` on CUDA if supported, else `fp16` on CUDA / `fp32` on CPU (`fp32` logits always) |
| `--storage-dtype` | `float32` | Saved hidden-state precision: `float32` (default, outlier-safe) or `float16` (overflow-guarded) |
| `--resume` | `False` | Reuse valid `config_signature`-matched `.safetensors` + `.json` shards |
| `--seed` | `17000` | Deterministic scenario & mock extraction seed |
| `--mock-models` | `False` | Pure-NumPy synthetic deterministic extractor (zero `torch`/`transformers` imports) |

### Stage 2: `experiments/exp17_llm_microscope.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--activations-dir` | *(required)* | Path to Stage 1 `activations/` directory containing `manifest.json` |
| `--output-dir` | `/tmp/exp17_llm_microscope` | Output directory for `summary.json` |
| `--allow-artifacts-output` | `False` | Required to write under any `artifacts/` path segment |
| `--atlas-6w-json` | 6W Atlas if present | Optional read-only 6W Atlas JSON path (`none` to disable) |
| `--preprocess-method` | `mean_center` | `mean_center`, `raw`, or `abtt_r1` |
| `--zero-row-policy` | `stabilize` | `stabilize` (logs count of stabilized zero rows) or `raise` |
| `--knn-k` | `15` | Local kNN chart neighborhood size (`1 <= k < n_anchors`) |
| `--n-permutations` | `200` | Consensus calibration permutation count |
| `--n-action-nulls` | `25` | Action-label permutation null count for commutator probe |
| `--ood-n-null-rewires` | `25` | Rewired null count for Axis-2 intrinsic topology z-score |
| `--no-layer0-mask` | `False` | Disable Layer-0 edge masking (only if Stage 1 omitted depth `0`) |
| `--no-center-per-action` | `False` | Disable per-action group mean centering in the cellular sheaf commutator probe |
| `--run-ofat-preprocess` | `False` | Run `mean_center` vs `raw` vs `abtt_r1` and Layer-0 mask ON vs OFF comparison |
| `--strict-scenario-audit` / `--no-strict-scenario-audit` | auto | Enforced in `full`/`quick`; diagnostic-only in 6-scenario `pilot` mode |

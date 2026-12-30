# Project Ghost — `exp17d_sheaf_steer` Colab GPU Runbook

Operator guide for running **Active Cross-Architecture Orthogonal Sheaf Steering (`exp17d`)** across heterogeneous Base LLMs (Transformers + Mamba SSM): pre-flight local CPU checks, 4-scenario Colab Mini-Pilot Go/No-Go gate, full 16-scenario Drive `--resume` recovery, artifact retrieval, and local pure-NumPy Stage 2 re-analysis / `--render-only` re-visualization.

---

## 1. Architecture & Decoupled Two-Stage Pipeline

`exp17d` reuses the frozen `exp17` Stage 1 hidden-state shards (`activations/manifest.json`) to fit leakage-free cross-validated orthogonal sheaf operators and gauge alignments, then injects causal perturbations directly into live LLM forward passes:

1. **Stage 1 (`experiments/exp17d_sheaf_steer_run.py`)**: GPU causal intervention runner. Loads one Hugging Face Base LLM at a time (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`), verifies bit-exact hook parity at `delta_h = 0` (automatically falling back from tail-forward to full-model pre-hook if needed), runs **Mode A (1-step)**, **Mode A 2-Step Compositional Bonus**, and **Mode B (live action-prompt repair)**, and writes atomic per-`(body_id, scenario_id)` `.safetensors` + `.json` steering shards under `<output_dir>/steer_shards/`.
2. **Stage 2 (`experiments/exp17d_sheaf_steer_analyze.py`)**: Pure-NumPy local CPU analyzer (ZERO `torch`/`transformers`/`scipy`/`sklearn`/`pickle` imports). Validates `config_signature` across all steering shards, computes `aggregate_steer_shards(...)` and pre-registered gates `E17D-G1..G5`, writes atomic strict JSON `summary.json`, and renders 4 P-6 PNG figures plus standalone base64-embedded `report.html`.

### Scenario Modes

| `--mode` | Scenarios (`primary_state_normal`, `N=160`) | Purpose |
| --- | --- | --- |
| `quick` | 2 (`eval_noncomm_affine_mod9`, `eval_comm_clock_rings`) | Fast local CPU `--mock-models` smoke check (< 5s) |
| `pilot` | 4 representative (3 non-comm + 1 comm) | ~3-min Colab GPU real-LLM Mini-Pilot Go/No-Go gate |
| `full` | 16 (all `primary_state_normal`) | Full production steering evaluation (`E17D-G1..G5`) |

---

## 2. Pre-Flight Local CPU Checks (Before Colab)

Always validate contract tests and the 2-stage mock pipeline on local CPU before launching GPU execution:

```bash
# Fast contract tests (WSL venv)
pytest -q tests/test_ghost_sheaf_steer_contract.py tests/test_exp17d_pipeline_and_viewer_contract.py -m "not slow"

# Pure-NumPy 2-stage smoke run (never writes to artifacts/)
python experiments/exp17d_sheaf_steer_run.py \
  --mode quick --mock-models --output-dir /tmp/exp17d_mock_smoke

python experiments/exp17d_sheaf_steer_analyze.py \
  --shards-dir /tmp/exp17d_mock_smoke/steer_shards \
  --output-dir /tmp/exp17d_mock_smoke

# Verify strict read-only --render-only mode
python experiments/exp17d_sheaf_steer_analyze.py \
  --render-only --output-dir /tmp/exp17d_mock_smoke
```

Do **NOT** run real 1.5B–1.7B Hugging Face steering passes on local CPU.

---

## 3. Colab GPU Execution (`notebooks/exp17d_sheaf_steer_colab.ipynb`)

### Prerequisites
- Frozen `exp17` Stage 1 activations uploaded to Google Drive at:
  `/content/drive/MyDrive/Ghost/artifacts/exp17_llm_microscope/activations/` (containing `manifest.json` and per-body `.safetensors` / `.json` shards).
- Colab GPU runtime (L4 or A100 recommended for native `bf16`; T4 is supported via automatic `fp16`/`fp32` fallback).

### Step-by-Step Execution
1. **Cell 1 (Setup)**: Checks `nvidia-smi` / CUDA / `bf16`, clones or fast-forward pulls `HakabaChannel/Ghost` (`main`), and installs `pip install -q -e ".[all,dev]"` + `transformers>=4.46 accelerate>=0.34 huggingface_hub>=0.25`.
2. **Cell 2 (Google Drive Mount & Activations Check)**: Mounts `/content/drive`, confirms `EXP17_ACTIVATIONS_DIR / "manifest.json"` exists, and sets `FULL_OUTPUT_DIR = /content/drive/MyDrive/Ghost/artifacts/exp17d_sheaf_steer`.
3. **Cell 3 (Contract Tests + 4-Scenario Real-LLM Mini-Pilot Go/No-Go Gate, ~3 min)**:
   Runs contract tests, then executes Stage 1 (`--mode pilot --bf16`) and Stage 2 into `/tmp/exp17d_colab_mini_pilot`.
   **Inspect the Mini-Pilot Go/No-Go Check before running Cell 4:**
   - `max_hook_logit_abs_diff <= tol` (`1e-2` in bf16/fp16, `1e-4` in fp32)
   - `min_shard_cosine >= 0.999` (confirms exact layer/tokenizer parity with frozen `exp17` shards)
   - `used_fallback_hook_count` (0 confirms fast tail-forward passed bit-exact check; >0 is still valid if `max_hook_logit_abs_diff <= tol`)
   - `oracle_subspace_k8`: `margin_flip > 0` and `flip_target_cand_acc > no_intervention` (confirms steering inside `span(V_B_k)` causally moves target logits)
   - `E17D-G1` **PASS** (if `E17D-G1` fails, stop and diagnose hook/shard parity before spending full GPU time).
4. **Cell 4 (Full 16-Scenario Production Steering + Stage 2 Analysis)**:
   Runs with `--mode full --bf16 --resume --allow-artifacts-output` writing directly to Google Drive, then runs `exp17d_sheaf_steer_analyze.py` to generate `summary.json`, `01..04*.png`, and `report.html`.
5. **Cell 5 (Gate Report & Zip Export)**:
   Prints `E17D-G1..G5`, Mode A / 2-step / Mode B / Readout Stratification tables, and packages `exp17d_sheaf_steer_bundle.zip`.

---

## 4. Drive `--resume` & `config_signature` Recovery Protocol

Each `(body_id, scenario_id)` steering shard is saved atomically (`fsync` + `os.replace`) as:
- `<FULL_OUTPUT_DIR>/steer_shards/<body_id>/<scenario_id>.safetensors`
- `<FULL_OUTPUT_DIR>/steer_shards/<body_id>/<scenario_id>.json`

Every shard embeds a deterministic SHA-256 `config_signature` covering schema/analysis versions, `mode`, `models`, `scenario_ids`, `stalk_dim`, `alt_stalk_dim`, `n_cv_folds`, `alpha_grid`, `primary_alpha`, `include_two_step`, `mock_models`, `bf16`, `force_full_hook`, and `exp17_config_signature`.

**If Colab disconnects mid-run:**
1. Reconnect to a GPU runtime and run **Cell 1** and **Cell 2**.
2. Re-run **Cell 4** (`--resume`).
3. Valid shards matching `config_signature` are skipped automatically; incomplete or stale-signature shards are recomputed cleanly.

---

## 5. Artifact Retrieval & Local CPU Re-Analysis / `--render-only`

Download `exp17d_sheaf_steer_bundle.zip` from Google Drive and extract locally into `artifacts/exp17d_sheaf_steer/`:

```bash
mkdir -p artifacts/exp17d_sheaf_steer
unzip -o ~/Downloads/exp17d_sheaf_steer_bundle.zip -d artifacts/exp17d_sheaf_steer
```

### Local Pure-NumPy Stage 2 Re-Analysis (No GPU Required)
Re-aggregate frozen steering shards locally (e.g., to test an alternate base-readout threshold):

```bash
python experiments/exp17d_sheaf_steer_analyze.py \
  --shards-dir artifacts/exp17d_sheaf_steer/steer_shards \
  --high-base-readout-threshold 0.40 \
  --output-dir /tmp/exp17d_recheck_thr040
```

### Strict Read-Only `--render-only` Re-Visualization
Re-render all 4 PNGs and `report.html` from an existing `summary.json` without modifying `summary.json` (SHA-256 byte-identical):

```bash
python experiments/exp17d_sheaf_steer_analyze.py \
  --render-only \
  --allow-artifacts-output \
  --output-dir artifacts/exp17d_sheaf_steer
```

Or invoke the standalone P-6 viewer directly to render into a separate directory:

```bash
python -m ghost.viz.exp17d_sheaf_steer_viewer \
  --summary-json artifacts/exp17d_sheaf_steer/summary.json \
  --output-dir /tmp/exp17d_viz_preview \
  --render-only
```

---

## 6. CLI Reference

### Stage 1: `experiments/exp17d_sheaf_steer_run.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--exp17-activations-dir` | `None` | Path to frozen `exp17` activations directory containing `manifest.json` (required unless `--mock-models`) |
| `--output-dir` | `/tmp/exp17d_sheaf_steer` | Output root (writes `<output-dir>/steer_shards/...`) |
| `--allow-artifacts-output` | `False` | Required to write under any `artifacts/` path segment |
| `--mode` | `pilot` | `full` (16 primary), `pilot` (4), or `quick` (2) |
| `--models` | 3 default 1B–2B models | Optional comma-separated `body_id=hf_repo_id:family` override |
| `--stalk-dim` / `--alt-stalk-dim` | `8` / `16` | Primary and ablation stalk subspace dimensions |
| `--batch-size` | `16` | Right-padded batched inference size |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--bf16` | `False` | Use `bf16` on CUDA if supported, else `fp16` / `fp32` (`fp32` logits always) |
| `--resume` | `False` | Reuse valid `config_signature`-matched `.safetensors` + `.json` shards |
| `--no-two-step` | `False` | Disable Mode A 2-step compositional bonus |
| `--force-full-hook` | `False` | Force full-model forward pre-hook instead of tail-forward acceleration |
| `--mock-models` | `False` | Pure-NumPy synthetic deterministic runner (zero `torch`/`transformers` imports) |

### Stage 2: `experiments/exp17d_sheaf_steer_analyze.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--shards-dir` | `None` | Stage 1 `steer_shards/` dir (or parent containing `steer_shards/manifest.json`); required unless `--render-only` |
| `--output-dir` | *(required)* | Output directory for `summary.json`, 4 PNGs, and `report.html` |
| `--allow-artifacts-output` | `False` | Required to write under any `artifacts/` path segment |
| `--render-only` | `False` | Read `<output-dir>/summary.json` strictly read-only and render PNGs + `report.html` |
| `--no-render` | `False` | Skip rendering PNGs and `report.html` (write `summary.json` only) |
| `--high-base-readout-threshold` | `None` | Optional `[0, 1]` override for Stage 2 base-readout stratification |

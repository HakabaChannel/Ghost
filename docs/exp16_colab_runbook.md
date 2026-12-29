# Project Ghost — Batch 3B-B Colab GPU Runbook (`exp16_6world_lora_wd`)

This runbook covers Colab GPU execution, Google Drive `--resume` recovery, artifact retrieval, and post-retrieval local CPU Visual QA / `ghost-atlas-v1` packaging for **Batch 3B-B (`experiments/exp16_6world_lora_wd.py`)**.

---

## 1. Experiment Scope & Locked Pilot Recipe

`experiments/exp16_6world_lora_wd.py` scales Phase U-3.5 (`exp13_u35_anchored_rocket.py`) to all **6 universes**:

`("pendulum", "lorenz", "maze", "modular", "dyck", "group")`

- **Corpus**: 12 seeds (`0..11`) x 6 worlds = **72 corpus trunks** (`--quick`: 2 seeds x 6 = 12)
- **Held-out Targets**: 3 seeds (`100, 101, 102`) x 6 worlds = **18 target trunks** (`--quick`: 1 seed x 6 = 6)
- **World #6 (`group`) Locked Recipe (`d80_j3_scaled`)**:
  - `group_family="dihedral"`, `order_n=80`, `extra_rot_step=3`, `seq_len=16`, `n_classes=160`
  - `epochs=120` (`--quick`: `6`), `alpha=64.0`, `rank=32`, `base_init_scale=0.1`
  - `lr=0.004`, `batch_size=128`, `weight_decay=1e-4`
  - Full splits: `pool_size=9000`, `train=6400`, `probe_train=1600`, `eval=400`, `ghost_pool=160` (`dispersed_thinning_v2`)
  - Quick splits: `pool_size=1600`, `train=640`, `probe_train=160`, `eval=160`, `ghost_pool=80`

---

## 2. Pre-Flight Local CPU Checks (Before Colab)

Verify the contract tests and full 90-trunk CPU data feasibility locally before uploading/running on Colab:

```bash
pytest -q tests/test_exp16_6world_lora_wd_contract.py -m "not slow"
```

Do **NOT** run full 90-trunk training on local CPU.

---

## 3. Colab GPU Execution (`notebooks/exp16_6world_lora_wd_colab.ipynb`)

1. Open `notebooks/exp16_6world_lora_wd_colab.ipynb` in Google Colab and select a **GPU runtime** (L4 / A100 recommended for native `bf16`; T4 is supported via automatic `fp32` fallback).
2. **Cell 1 (Setup)**: Checks `nvidia-smi`, clones/updates `HakabaChannel/Ghost`, installs `pip install -q -e ".[all,dev]"`, and prints CUDA + `bf16` support.
3. **Cell 2 (Google Drive Mount)**: Mounts `/content/drive` (`USE_DRIVE = True`) and sets:
   `FULL_OUTPUT_DIR = /content/drive/MyDrive/Ghost/artifacts/exp16_6world_lora_wd`
4. **Cell 3 (Fast Contract & `--quick` Smoke)**:
   Runs `pytest -q tests/test_exp16_6world_lora_wd_contract.py -m "not slow"` followed by:
   ```bash
   python experiments/exp16_6world_lora_wd.py \
     --device auto \
     --bf16 \
     --quick \
     --output-dir /tmp/exp16_6world_lora_wd_colab_quick
   ```
5. **Cell 4 (Full 6W 90-Trunk Production Run)**:
   ```bash
   python experiments/exp16_6world_lora_wd.py \
     --device auto \
     --bf16 \
     --resume \
     --allow-artifacts-output \
     --output-dir /content/drive/MyDrive/Ghost/artifacts/exp16_6world_lora_wd
   ```
   > **Note**: `--allow-artifacts-output` is required whenever `--output-dir` contains an `artifacts` path segment (such as `/content/drive/MyDrive/Ghost/artifacts/...` or local `artifacts/...`).
6. **Cell 5 (Gate Report & Bundle Export)**:
   Prints `S3B-G1..G5` gate verdicts and Stage 1–3 tables, then packages `summary.json` and `models/` (`*.safetensors`, `*_meta.json`) into `exp16_6world_lora_wd_bundle.zip`. Set `INCLUDE_CHECKPOINTS = True` if you also want the 90 per-trunk `.safetensors` checkpoints inside the zip.

---

## 4. Drive `--resume` Recovery Protocol

Every trunk in Stage 1 and both Weight Diffusion models in Stage 2 are saved atomically (`fsync` + `os.replace`) with a deterministic SHA-256 `config_signature` embedding:
- `EXP16_SCHEMA_VERSION`
- `WORLD_CKPT_SCHEMA_VERSION` / `WD_CKPT_SCHEMA_VERSION`
- `GHOST_STATE_SAMPLING_VERSION` (`dispersed_thinning_v2`)
- `lora_config`, `use_bf16`, `quick`, and locked World #6 regime parameters

**If Colab disconnects mid-run:**
1. Reconnect to a GPU runtime and run **Cell 1** (setup) and **Cell 2** (Drive mount).
2. Re-run **Cell 4** (which passes `--resume --device auto --bf16 --allow-artifacts-output --output-dir "$FULL_OUTPUT_DIR"`).
3. Completed trunks under `<FULL_OUTPUT_DIR>/checkpoints/` and completed `v3 safetensors` WD models under `<FULL_OUTPUT_DIR>/models/` are restored without retraining. Any incomplete or stale-signature checkpoint is automatically retrained.

---

## 5. Artifact Retrieval to Local Workspace

After Cell 5 completes on Colab, download `exp16_6world_lora_wd_bundle.zip` (via Google Drive sync or `files.download`) and extract it into local `artifacts/exp16_6world_lora_wd/`:

```bash
mkdir -p artifacts/exp16_6world_lora_wd
unzip -o ~/Downloads/exp16_6world_lora_wd_bundle.zip -d artifacts/exp16_6world_lora_wd
```

Expected local layout after extraction:
- `artifacts/exp16_6world_lora_wd/summary.json`
- `artifacts/exp16_6world_lora_wd/models/wd_teacher_6w_anchored_harmonic.safetensors`
- `artifacts/exp16_6world_lora_wd/models/wd_teacher_6w_anchored_harmonic_meta.json`
- `artifacts/exp16_6world_lora_wd/models/wd_student_6w_anchored_harmonic_4step.safetensors`
- `artifacts/exp16_6world_lora_wd/models/wd_student_6w_anchored_harmonic_4step_meta.json`

Verify the retrieved `summary.json` gates locally:
```bash
python -c "import json; s=json.load(open('artifacts/exp16_6world_lora_wd/summary.json')); print(s['overall_status'], s['gates'])"
```

---

## 6. Post-Retrieval Visual QA & `ghost-atlas-v1` Packaging (Batch 3B-C)

Once `artifacts/exp16_6world_lora_wd/` is populated locally (and Batch 3B-C viewer/CLI modules are available), run local CPU Visual QA and `ghost-atlas-v1` package assembly:

```bash
# Visual QA figures + self-contained HTML report
python -m ghost.viz.w6_lora_wd_viewer \
  --summary-json artifacts/exp16_6world_lora_wd/summary.json \
  --output-dir artifacts/exp16_6world_lora_wd/report

# Assemble & validate ghost-atlas-v1 (< 500 MB)
python -m ghost.atlas.cli build \
  --exp15-dir artifacts/exp15_group_ood \
  --exp16-dir artifacts/exp16_6world_lora_wd \
  --output-dir artifacts/ghost-atlas-v1
```

---

## 7. CLI Reference (`experiments/exp16_6world_lora_wd.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--output-dir` | `/tmp/exp16_6world_lora_wd` | Output directory for `checkpoints/`, `models/`, and `summary.json` |
| `--allow-artifacts-output` | `False` | Required to write under any `artifacts/` path segment |
| `--quick` | `False` | Fast smoke mode (2 corpus seeds, 1 target seed, short epochs, 20 TTT steps) |
| `--device` | `auto` | Compute device (`auto`, `cpu`, `cuda`, `cuda:<idx>`, `mps`) |
| `--bf16` | `False` | Enable `bf16` autocast for training forward (`fp32` for eval/SVD/OOD/spectral) |
| `--resume` | `False` | Reuse valid `config_signature`-matched `.safetensors` + JSON checkpoints |
| `--workers` | `0` | CPU worker count (`0` = auto; forced to `1` on CUDA) |

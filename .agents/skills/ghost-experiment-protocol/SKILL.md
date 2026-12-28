---
name: ghost-experiment-protocol
description: >-
  Project Ghost consolidated experimental governance, causal/OOD verification,
  and visualization QA protocol. Use when designing, implementing, reviewing,
  or visualizing Project Ghost worlds, Genesis/Weight Diffusion experiments,
  or viewers (R-2 and beyond).
---

# Project Ghost — Consolidated Experiment & Viz Protocol

This skill consolidates Project Ghost's experimental governance (`R-1..R-7` and
R-1 lessons) into 6 compact rules. Keep rules lean: whenever a check can be
enforced mechanically in `pytest`, graduate it into tests instead of adding
prose here.

## 0. Hard Invariants & Environment

- **Layer Isolation (`INV-1`)**:
  - `src/ghost/core/`: Python stdlib + `numpy` + `ghost.core` only.
  - `src/ghost/viz/`: no `ghost.worlds`, `scipy`, `pickle`, or `torch` imports
    (enforce with AST tests).
- **Data & Serialization (`INV-2..6`)**:
  - Strictly aligned ascending `AnchorSet`, finite non-empty `GhostGraph`,
    immutable frozen core types, `safetensors` (never `pickle` or unsafe
    `torch.load`).
- **Privacy Boundary**: Never stage, commit, or push `private/`, `公開/`, or
  `artifacts/`.
- **Execution Environment (Windows host + WSL ext4 venv)**:
  - Run Python/tests via `wsl -e /home/owner/.venvs/ghost/bin/python` and
    `wsl -e /home/owner/.venvs/ghost/bin/pytest` (WSL ext4 venv avoids `/mnt/c`
    9P import overhead; keep source under `/mnt/c/dev/Ghost`).
  - **3-Tier Memory-Safe Test Cadence** (WSL VM has `~7.6 GiB RAM` on a 12-thread CPU; **NEVER use `-n auto`** because 12 concurrent PyTorch workers + CLI subprocesses exhaust RAM and trigger swap thrashing):
    - *Tier 1 — Iterative batches & targeted audits* (~25–35s, low RAM):
      run touched test file(s) plus the fast suite with capped workers:
      `wsl -e /home/owner/.venvs/ghost/bin/pytest -q -m "not slow" -n 3 --dist loadfile`.
    - *Tier 2 — Milestone close* (~2–5 min, low RAM):
      run Tier 1 **plus ONLY the active milestone's / touched modules' `@pytest.mark.slow` tests** using at most `-n 2` (or sequential without `-n` for a single heavy E2E file):
      `wsl -e /home/owner/.venvs/ghost/bin/pytest -q <active_slow_test_files> -m slow -n 2 --dist loadfile`.
    - *Tier 3 — Major release pre-tag only (`v0.7.0`, `v1.0.0`, etc.)*:
      run the full `@pytest.mark.slow` regression suite with capped concurrency (`-n 2` max, never `-n auto`) or offload to Colab/CI:
      `wsl -e /home/owner/.venvs/ghost/bin/pytest -q -m slow -n 2 --dist loadfile`.
    - Mark any new end-to-end `--quick` experiment test, heavy training loop,
      or CLI subprocess test (>10s) with `@pytest.mark.slow`.
    - `tests/conftest.py` automatically caps `OMP/MKL/OPENBLAS` threads, sets `MALLOC_ARENA_MAX=2` and `MPLBACKEND=Agg`, closes lingering matplotlib figures, and runs `gc.collect()` after slow tests / module boundaries.

## 1. Experimental Protocol (`P-1` to `P-5`)

### P-1: Pilot-First & Metric Sanity Gate
Before running a full multi-seed experiment on a new world or method, run a
lightweight pilot and verify:
- **Graph connectivity & pre-OOD parity**: report `n_cc`, `LCC` ratio,
  `isolated` ratio, and (for discrete/quotient worlds) `d0 / d1 / d2+` edge
  shares. Before claiming OOD distance on a new world, verify connectivity
  (`LCC=1.0`, `isolated=0.0`), mean degree parity, and edge-weight invariance
  (`Δ=0`) so graph-quality bugs are never mistaken for unknown-world OOD.
- **Weight scale balance & `norm_decoupled_group`**: log per-domain trunk/LoRA
  weight L2 norms before SVD/diffusion fitting. If cross-domain L2 ratio
  exceeds `2.0x`, do not run unnormalized joint SVD/WD (or global `coord_zscore`
  / plain `layer_group_rms`, which still collapse minority-domain SVD retention
  to ~10% and let large-norm domains hijack the unconditional prior); standardize
  on **`norm_decoupled_group`** (separating unit direction per layer group from
  log-norm before SVD/diffusion, restoring `dir_l2_ratio = 1.0x` and minority
  SVD retention).
- **Fixed-Basis LoRA `base_init_scale × rank` interference**: when using a
  shared frozen backbone with Fixed-Basis LoRA ($\Delta W = B A$, fixed $A$,
  diffused $B$), run a pilot grid over `base_init_scale` and `rank` before
  full training—an oversized frozen backbone init swamps fixed-rank LoRA SNR
  across heterogeneous worlds (verify balanced scale/rank such as
  `base_init_scale=0.1, rank=32`).
- **Oracle > Random sanity & `probe` vs `direct_metric` separation**: every
  metric chosen for a Go/Pivot gate must first satisfy
  `supervised_oracle > random_init` on that world. Whenever a trunk admits
  continuous latent-basis symmetry (e.g., $GL(r)$ rotational freedom across
  independently trained trunks), always report **basis-invariant frozen linear
  `probe`** separately from **reference-head `direct_metric`** plug-in scores—
  never conflate representation quality with basis-aligned plug-and-play
  transfer.

### P-2: Disjoint Splits & Anchor Overlap Audit
- Enforce strict disjointness across `train / probe_train / eval / ghost_pool`
  using `assert_disjoint_anchor_sets` (never bare `assert`).
- Keep high-density sculpting graphs separate from non-degenerate manifold
  evaluation graphs (`holdout_geo`).
- Record test-vs-corpus Ghost anchor overlap ratio in `summary.json` (design
  new worlds to achieve `0%` overlap whenever sample budgets allow).

### P-3: Symmetric Causal Controls & 2-Axis OOD Detection
- Never claim topology causality from isomorphic node-ID shuffling. Always run
  **Rewired Null** (degree-preserving and ER) and cross-world **Swapped**
  controls under symmetric optimization (`wd > 0` and `wd = 0` where relevant,
  reporting `speedup_vs_null`).
- Any OOD stabilization/gating mechanism must pass an **OFAT test confirming
  in-domain bit-invariance (`Δ = 0`)**.
- For unknown-world fault detection (R-2+), always evaluate **2 axes**:
  1. **OOD distance** from the known Atlas (`raw_rms_norm` / chart-gluing error
     and pure-binary local + global geodesic blocks). When expanding an Atlas
     ($N \to N+1$ worlds), use **cluster-independent scaling** (never global
     re-standardization) so adding a new world cannot drift existing cluster
     thresholds.
  2. **Intrinsic structural significance** against the graph's own Rewired Null
     using unbiased out-of-sample LOO (`ddof=1`), separating broken noise from
     a genuine unknown frontier world.
  - Always evaluate **GT reference graphs alongside learned Consensus Ghosts**
    to expose embedding-shortcut sensitivity in global geodesic features.

### P-4: Collapse, Phase-Transition & Reproducibility Telemetry
- Log `effective_rank`, collapse flags, initial/final trunk L2 norms, and loss
  terms for every condition.
- Use a unified hyperparameter config across compared architectures and persist
  implicit framework defaults (e.g., `AdamW` `betas`, `eps`, `weight_decay`)
  into `summary.json` (`allow_nan=False`).
- For phase-transition / Grokking runs, evaluate on a dense grid and report
  `t90`, `peak_val_acc`, and `min_post_t90_val_acc`.

### P-5: Numerical Robustness, Continuous Clamping & Wiring Tests
- Every new loss, conditioner, or OOD gate must ship with:
  1. Extreme-scale (`±1e2..±1e4`) `NaN/Inf` stability tests.
  2. One-Factor-At-a-Time (OFAT) wiring tests proving each config parameter
     measurably changes behavior.
  3. Serialization roundtrip verification (`max_abs_diff == 0.0` where exact).
- **High-dimensional continuous RMS CFG clamping**: in high-dimensional weight
  diffusion (e.g., 50k-dim LoRA vectors), never clamp CFG extrapolation deltas
  with discontinuous threshold gates or unscaled raw L2 clips (which introduce
  boundary jumps or saturate high-dim vectors). Use continuous RMS-scaled
  clamping (smoothly rescaling when `delta_rms > clip`) and verify both
  in-domain continuity (`w` sweep) and extreme-delta boundedness in tests.

## 2. Visualization & Report QA (`P-6`)

- Use `matplotlib.use("Agg")`, generate standalone base64-embedded `report.html`,
  and expose a read-only `--render-only` CLI option that never modifies
  `summary.json` or model checkpoints.
- Normalize signed zero (`-0.000` -> `0.000`) everywhere in plots and HTML.
- **Dynamic binding only (no hardcoded run numbers)**: bind all badges,
  annotations, captions, and caveats dynamically from `summary.json` (always
  treat `summary.json` as ground truth over any prose or prompt estimates).
  Enforce with a pytest test that renders a synthetic dummy JSON and asserts no
  hardcoded run metrics or world-specific failure strings leak into the output.
- Maintain backward compatibility with minimal/legacy `summary.json` schemas
  (tested in `pytest`).
- **Mandatory Visual QA**: inspect every generated PNG directly with
  `read_file` before sign-off; fix any overlapping labels, clipped boxes,
  occluded points, or undisclosed caveats (low 2D variance, reference-head
  dependency, overlapping fallback points).

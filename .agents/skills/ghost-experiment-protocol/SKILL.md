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
post-`exp15`/`exp17` lessons) into lean operational rules. Keep rules concise:
whenever a check can be enforced mechanically in `pytest`, graduate it into
tests instead of adding prose here.

## 0. Hard Invariants & Environment

- **Layer Isolation (`INV-1`)**:
  - `src/ghost/core/`: Python stdlib + `numpy` + `ghost.core` only.
  - `src/ghost/viz/`: no `ghost.worlds`, `scipy`, `pickle`, or `torch` imports
    (enforce with AST tests).
- **Data & Serialization (`INV-2..6`)**:
  - Strictly aligned ascending `AnchorSet`, finite non-empty `GhostGraph`,
    immutable frozen core types, `safetensors` (never `pickle` or unsafe
    `torch.load`).
- **Source-Verified Frozen Symbols**: Before writing experiment specs,
  orchestrator prompts, or downstream callers referencing frozen/core modules
  (`src/ghost/core/types.py`, `src/ghost/core/sheaf.py`,
  `src/ghost/eval/layer_selector.py`, `src/ghost/worlds/group/algebra.py`,
  `src/ghost/genesis/conditioning.py`, etc.), directly inspect the actual source
  file via `read_file` to verify exact module paths, symbol names, and
  parameter signatures—never rely on memory or summaries.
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
- **Graph connectivity, topology-preserving subsampling & pre-OOD parity**:
  report `n_cc`, `LCC` ratio, `isolated` ratio, and (for discrete/quotient
  worlds) `d0 / d1 / d2+` edge shares. When subsampling manifolds or Cayley
  graphs below $|G|$, **forbid contiguous BFS truncation** (legacy
  `_sample_connected_group_states` is fallback-only); require farthest-point
  dispersed thinning (`src/ghost/worlds/group/algebra.py::_sample_dispersed_connected_group_states`,
  `GHOST_STATE_SAMPLING_VERSION = "dispersed_thinning_v2"`) and pre-verify
  induced single-component connectivity (`n_cc == 1`) plus
  `src/ghost/genesis/conditioning.py::extract_ghost_geodesic_vector`
  (`geo_rad_diam_ratio >= 0.80` on cyclic/toroidal groups, tested in
  `tests/test_group_world_and_bodies.py::test_dispersed_thinning_geometric_contract`).
  Before claiming OOD distance on a new world, verify connectivity (`LCC=1.0`,
  `isolated=0.0`), mean degree parity, and edge-weight invariance (`Δ=0`) so
  graph-quality bugs are never mistaken for unknown-world OOD.
- **Pre-Colab CPU Data-Generation Feasibility Gate**: Before submitting any
  full GPU run, execute a label-free, training-free local CPU feasibility check
  across **ALL production world specs** (not only `--quick`) verifying exact
  unique-word pool capacity (e.g., DP word-count checks in
  `tests/test_exp15_group_ood_contract.py::test_exp15_world_specs_19_full_and_7_quick`),
  `0%` split/string overlap, and `100%` state/transition coverage.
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
- **Oracle > Random sanity, `probe` vs `direct_metric` & Black-Box vs White-Box separation**:
  every metric chosen for a Go/Pivot gate must first satisfy
  `supervised_oracle > random_init` on that world. Whenever a trunk admits
  continuous latent-basis symmetry (e.g., $GL(r)$ rotational freedom across
  independently trained trunks), always report **basis-invariant frozen linear
  `probe`** separately from **reference-head `direct_metric`** plug-in scores—
  never conflate representation quality with basis-aligned plug-and-play
  transfer. Similarly, on real models/data, never conflate black-box output
  metrics (`Accuracy`, `Entropy`) with white-box geometric metrics (`CtrlCAL`,
  `Self-Atlas OOD`, `StructZ`, commutator): confident correct outputs can still
  exhibit maximal internal OOD (e.g., false-premise counterfactuals), while
  low-accuracy base models can already encode strong internal geometry
  (`struct_z >> 3.0`).
- **Adversarial Mock (Real-World Distortion Injection) before real-model/data runs**:
  idealized random mocks pass code contracts while missing real-world
  degeneracies. Before full GPU/real-data runs, inject domain-specific
  distortions into mock fixtures and lock them in `pytest` (e.g., for LLMs:
  constant Layer-0 last-nonpad tokens on RoPE/SSM, constant lexical action
  offsets $c_{ac}-c_{ca}$, BPE space+digit multi-token splits/collisions; for
  real scientific data: constant/dead channels, baseline offsets, missingness,
  low-SNR jitter).
- **2-Stage Extract/Analyze Split & 10–15% Real Mini-Pilot Gate**: for external
  models or real datasets, split Stage 1 (frozen `float32 safetensors`
  extraction keyed by `config_signature`) from Stage 2 (pure local CPU
  re-analysis with zero-drift verification), and run a 10–15% real-data
  mini-pilot before full extraction to catch zero-rows, tokenization/format
  drift, and OOM/dtype bugs early.

### P-2: Disjoint Splits, Anchor Overlap & Control-Parity Audit
- Enforce strict disjointness across `train / probe_train / eval / ghost_pool`
  using `assert_disjoint_anchor_sets` (never bare `assert`).
- Keep high-density sculpting graphs separate from non-degenerate manifold
  evaluation graphs (`holdout_geo`).
- Record test-vs-corpus Ghost anchor overlap ratio in `summary.json` (design
  new worlds to achieve `0%` overlap whenever sample budgets allow).
- **Control-group meta-variable parity**: audit meta-variables across compared
  groups (candidate cardinality, prompt/sequence length, firing rate, sample
  density) before claiming baseline comparisons; imbalance lets simple baselines
  (e.g., output entropy) score spurious AUROCs via confounding. Log parity
  diagnostics and surface any remaining confound honestly in `summary.json` and
  reports.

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
- **Track G `ActionTypedGhostSheaf` `edge_cov == 1.0` Audit**: When building
  `src/ghost/core/sheaf.py::ActionTypedGhostSheaf` via
  `build_action_typed_transition_sheaf` for commutator norms or Mode 1 rollouts,
  enforce `transition_edge_coverage == 1.0` (`FiniteGroupParams(...,
  ensure_transition_cover=True)`). Missing transitions allow
  `_minimal_rotation_procrustes` null-complement completion to fabricate
  pseudo-non-commutativity on abelian groups.
- **Surface-Control Null (Input-Graph Masking) & Depth-Trajectory Audit**: on
  deep models and real scientific data, raw input proximity (e.g., LLM Layer-0
  surface tokens, temporal adjacency, background luminance) fabricates high
  shallow-layer agreement (`RawCAL` / `CKA` peaking at `depth=0%`). Always
  compute a surface-controlled alignment (`CtrlCAL`) that masks input/Layer-0
  edges across normalized depth trajectories (`0%..100%`)—using non-degenerate
  input pooling (e.g., position-weighted Layer-0 mean when the final token is
  constant)—and log `raw` vs `surface_controlled` OFAT ablations alongside.
  Specifically:
  - **True Layer-0 Embedding Verification**: extract `l_idx == 0` directly from
    `model.get_input_embeddings()` (never silently rely on `outputs.hidden_states[0]`,
    which is post-`layers[0]` in HF `MambaModel` vs pre-layer in Transformers)
    and log `l0_vs_hidden_states0` cosine/max-diff diagnostics.
  - **Layer-0 Pooling-Symmetry Ablation**: evaluate second Layer-0 controls
    (query-clause mean and pre-`"Answer:"` semantic token) alongside
    position-weighted pooling so deep-layer token focus cannot leak surface
    overlap into `E_novel`.
  - **Permutation Floor & Statistical Audit (`ghost-statistical-rigor`)**: use
    `n_permutations >= 2000` on depth trajectories and multi-test suites, and
    enforce `src/ghost/eval/stats_audit.py` checks (one-directional AUROC,
    95% bootstrap/paired-diff CIs, LOO/LOSO sensitivity, Holm/BH-FDR, `TRUE_PUSH`
    with `pure_zero_out`/`haar_random_gauge_null`, and $O(k)$ DOF support).
- **Unsupervised Layer Selection & Shallow-Layer Trap Isolation**: Keep
  `src/ghost/eval/layer_selector.py::select_best_ghost_layers` strictly
  unsupervised for all Go/Pivot gates (never cherry-picking `latent` post-hoc
  against GT), while logging `diagnostic_latent_only` (`diagnostic_latent_only_060`)
  alongside as an audit reference to expose Shallow-Layer Traps (e.g., on
  higher-derived-length or non-solvable groups).
- **Demoted Negative Control — Static Undirected kNN Smoothing (`exp17b` falsification)**:
  On discrete state-transition domains, do NOT use static undirected kNN graph
  smoothing (Harmonic Label Propagation or `I + λL` LOMO spectral smoothing) as
  a primary readout/projection engine; surface-controlled kNN edges link
  transition-adjacent states with *different* target labels (violating label
  homophily) and degrade readout monotonically with `λ`. Retain it strictly as
  a documented Negative Control.
- **Promoted Cross-Architecture Dynamics Standard (`exp17c` `STRONG_GO`)**:
  For real-model cross-architecture dynamics & zero-shot transfer, standardize
  on lexical-free State-to-State (`s2s`) orthogonal Sheaf operator transfer
  (`src/ghost/core/sheaf.py::{fit_orthogonal_gauge, conjugate_sheaf_operators,
  fit_action_sheaf_operators}`) profiled across normalized depth including
  `d75` (`0%..100%`). Always contrast against prompt-transition `u -> v` (where
  base-prompt overlap allows Layer-0 donors to confound transfer), enforce
  `min_train_edge_coverage_s2s == 1.0`, evaluate `non_returning_2step`
  (`u2 != u0`) as the primary 2-step horizon (isolating involutions), and run
  all symmetric causal controls (`unaligned_donor`, `rewired_action_null`,
  `shuffled_gauge_null`, `layer0_donor_transfer`).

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
- **Checkpoint `config_signature` Versioning**: Whenever data generation,
  subsampling, or checkpoint schemas change, bump version constants
  (`GHOST_STATE_SAMPLING_VERSION`, `WORLD_CKPT_SCHEMA_VERSION`), include them in
  `compute_world_config_signature`, and enforce an OFAT test
  (`tests/test_exp15_group_ood_contract.py::test_exp15_config_signature_ofat`)
  proving signature mutation so `--resume` automatically retrains stale
  checkpoints.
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

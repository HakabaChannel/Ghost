# Changelog

All notable milestones and releases of **Project Ghost** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions track [`pyproject.toml`](pyproject.toml). Detailed figures, causal control tables, and honest scope caveats live under [`docs/results/`](docs/results/README.md).

## [Unreleased]

### Changed & Audited (Phase 1+2 Statistical Rigor & Follow-Up Controls)
- **`exp17` Phase 2A Clean Layer-0 & Permutation Audit** ([Report](docs/results/exp17_llm_microscope.md)):
  - Re-audited permutation tests at `n_permutations = 2000` (`depth=50% p = 0.00050`, Holm `0.00250`, BH-FDR `0.00083`, replacing the `n=200` `0.00498` floor) and extracted true `get_input_embeddings()` (`emb__d0`, `emb__d0_query_clause`), proving `outputs.hidden_states[0]` on `mamba_1p4b` leaked Block-0 (`max_diff = 1.65625`, `min_cos = 0.3827` vs `0.0` on Qwen2.5/SmolLM2).
  - Both clean `pos_weighted` (`CtrlCAL@50% = 0.2698`) and `query_clause` (`0.2780`) preserve the 50% inverted-U consensus (`E17-G1/G2/G3 PASS`), while clean Layer-0 lowers `Self-Atlas OOD` from `0.7639` (`95% CI [0.5417, 0.9514]`, `GO 4/5`) to `0.6597` (`NO_GO 3/5`, behind `-Linear CKA = 0.7222`; paired difference non-significant in both). Added `eval_noncomm_turntable_d24` LOSO (`0.8333`) and explicit exploratory ADA labeling for `Sheaf Commutator` (`0.9844` on `anom_logic_corrupt`).
- **`exp17c` Rank/DOF, Shrinkage & Strict Rollout Audit** ([Report](docs/results/exp17b_17c_sheaf_transfer.md)):
  - Added `k=2..23` rank ablation vs `max_effective_rank = 23`, $O(k)$ DOF `support_ratio` (`k=4: 1.2591`, `k=8: 0.2698`, `k=16: 0.0630`), norm-preserving $R^2 \approx 2\cos - 1$ + scalar-shrinkage audit (`xarch 1s`: `-0.2573 → +0.0354`), strict `flip_only` / `unknown_dst_only` / `flip_and_unknown_dst` rollout slices, accurate *action-typed orthogonal transport* phrasing, and exploratory ADA labeling for `d75` / `k=8`.
- **`exp17d` Phase 2B Causal Controls & Two-Layer Readout Decomposition** ([Report](docs/results/exp17d_sheaf_steer.md), 4 refreshed PNGs in `docs/assets/exp17d_*.png`):
  - Replaced pre-reanalysis `HIGH_READOUT` / `oracle_subspace_k8` summary numbers with verified `pair_weighted` vs `target_shard` tables and `TRUE_PUSH` ($\Delta\ell_{\text{dst}} - \frac{1}{|C|-2}\sum_{c\notin\{\text{src},\text{dst}\}}\Delta\ell_c$) canceling Softmax $-\Delta\log Z$ spillover.
  - Added `pure_zero_out` (`ALL tp = -0.0265`, `HIGH tp = -0.1317` despite `+0.1266 / +0.4364` `margin_flip`), `haar_random_gauge_null` (`ALL pw tp = -0.0048`, `HIGH pw tp = -0.0557`), `k=8` vs `k=16` comparison, and `mamba_1p4b::eval_noncomm_affine_mod9` LOSO reversal disclosure.
  - Decomposed the `38/48` (`79.2%`) `LOW_READOUT` shards into **`24/48` (`50.0%`) commutative internal-computation limits** (`d75` Ridge `14.06%` vs Native `15.26%`) and **`14/48` (`29.2%`) non-commutative readout-bottleneck candidates** (`d75` Ridge `61.38%` vs `23.66%` / `23.44%` Native).

---

## [0.10.0] - 2026-12-30

### Added
- **`exp17d` Active Cross-Architecture Orthogonal Sheaf Steering on Real OSS LLMs (`PARTIAL_GO 2/5`)** ([Report](docs/results/exp17d_sheaf_steer.md), [Colab Runbook](docs/exp17d_colab_runbook.md)):
  - Added 2-stage active steering pipeline (`src/ghost/probe/sheaf_steer.py`, `experiments/exp17d_sheaf_steer_run.py`, `experiments/exp17d_sheaf_steer_analyze.py`), headless 4-figure viewer (`src/ghost/viz/exp17d_sheaf_steer_viewer.py`), Colab GPU notebook (`notebooks/exp17d_sheaf_steer_colab.ipynb`), and contract tests (`tests/test_ghost_sheaf_steer_contract.py`, `tests/test_exp17d_pipeline_and_viewer_contract.py`).
  - Added architecture-agnostic `resolve_aligned_injection_layer_index` to handle Hugging Face `modeling_mamba.py` post-block `hidden_states` indexing (`offset=+1` on `mamba_1p4b`), achieving `max_hook_logit_abs_diff = 0.0`, `min_shard_cosine = 0.99978`, and `1.11e-16` Colab-vs-local CPU re-analysis parity across all 48 GPU shards.
  - Pre-registered gates: **`E17D-G1/G2 PASS`**, `E17D-G3` `9/10` (`cross_arch_transfer mf=+0.1144` beats all 7 baselines including `self_sheaf`, misses only `shuffled_gauge_null` on `flip_acc` by `-0.0027`), `E17D-G5` `5/6` (`transformer_to_ssm` PASS & Fluency safe, misses `ssm_to_transformer` vs `shuffled_gauge_null` by `-0.0031`), `E17D-G4 FAIL` (`Mode B` live repair).
  - Readout stratification (`base_native_acc >= 0.50`, `n=10` vs `n=38`, $r=0.553$) revealed **8-dimensional causal localization** (`94.8%` of full Oracle Mode A steering and `+15.7 pt` Mode B Oracle repair), with zero-shot cross-architecture transfer beating `self_sheaf` and all nulls on 1-step & 2-step `TRUE_PUSH` in `HIGH_READOUT`, while `38/48` `LOW_READOUT` shards (`24/48` commutative internal-computation limits + `14/48` non-commutative readout-bottleneck candidates) diluted aggregate averages.
- **`exp17c` Cross-Architecture Zero-Shot Sheaf Operator Transfer & Latent Rollout Pilot (`STRONG_GO 4/5`)** ([Report](docs/results/exp17b_17c_sheaf_transfer.md)):
  - Added pure-NumPy local CPU engine (`src/ghost/probe/sheaf_transfer.py`), CLI runner (`experiments/exp17c_sheaf_transfer_pilot.py`), P-6 4-panel viewer (`src/ghost/viz/exp17c_sheaf_transfer_viewer.py`), and contract tests (`tests/test_ghost_sheaf_transfer_contract.py`, `tests/test_exp17c_pipeline_and_viewer_contract.py`).
  - Reusing the 108 frozen `exp17` shards (zero GPU), verified zero-shot Mamba ↔ Transformer orthogonal gauge conjugation ($\widehat{Q}_a = R Q_a^{(A)} R^\top$ fit strictly on static `train_base` states) on lexical-free State-to-State (`s2s`) transitions (`88.09%` 1-step retention, `77.64%` non-returning 2-step retention, `E17C-G1/G2/G4/G5 PASS`, `E17C-G3 FAIL` due to `u->v` base-prompt overlap) and end-to-end latent rollout decoding (`mamba_1p4b`: `19.8% → 35.0%`, commutative tasks: `11.5% → 27.5%`).
- **`exp17b` Ghost Projection CPU Pilot (`PARTIAL_GO 2/5`)** ([Report](docs/results/exp17b_17c_sheaf_transfer.md)):
  - Added `experiments/exp17b_ghost_projection_pilot.py`, `src/ghost/probe/projection.py`, `src/ghost/viz/exp17b_projection_viewer.py`, and contract tests; falsified static undirected kNN graph smoothing (`E17B-G3/G4 FAIL`) while identifying the exploratory `d75` readout peak (`0.3861`) and `u->v` normal-vs-corrupt operator generalization (`E17B-G5 PASS`, later exposed as lexical-overlap confounded by `exp17c` `E17C-G3 FAIL`).
- **Core Library Promotion (`ghost.core.sheaf`)**:
  - Promoted `fit_orthogonal_gauge`, `conjugate_sheaf_operators`, and `fit_action_sheaf_operators` into `src/ghost/core/sheaf.py` and exported them in `ghost.core.__all__` (re-exported by `ghost.probe.sheaf_transfer` for backwards compatibility).
- **Governance & Docs Sync**:
  - Demoted static undirected kNN smoothing to a documented Negative Control and standardized lexical-free `s2s` Sheaf transfer + `d75` profiling in `.agents/skills/ghost-experiment-protocol/SKILL.md`.
  - Modular documentation layout: split milestone results into [`docs/results/`](docs/results/README.md), added [`CHANGELOG.md`](CHANGELOG.md), and added [`CITATION.cff`](CITATION.cff) for GitHub/Zenodo citation metadata.

---

## [0.9.0] - 2026-12-30

### Added
- **`R-6a (exp17)` Real Small OSS LLM Representation Microscope (`GO 4/5`)** ([Report](docs/results/exp17_llm_microscope.md), [Colab Runbook](docs/exp17_colab_runbook.md)):
  - New `src/ghost/probe/` package (`microscope.py`, `layer_control.py`, `preprocess.py`, `commutator.py`, `scenarios.py`, `io.py`) and `src/ghost/viz/exp17_llm_microscope_viewer.py`.
  - Evaluated 3 heterogeneous real OSS LLMs (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across 36 scenarios × 160 unique prompts (`5,760` prompts, `108/108` `float32` shards).
  - Pre-registered gates `E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`: `depth=50% CtrlCAL=0.2673` (`CrossFam=0.2433`, `p=0.00498`), `Axis-2 struct_z=10.59`, `Self-Atlas OOD AUROC=0.7639 > CKA(bidir) 0.7222 > Entropy(bidir) 0.5833`, and clean separation on `anom_logic_corrupt` (`Self-Atlas 0.7083`, exploratory Commutator `0.9844`).

---

## [0.8.0] - 2026-12-29

### Added
- **`Step 3B (exp16)` 6-World LoRA Weight Diffusion & `ghost-atlas-v1` 4-Track Dataset (`PARTIAL 3/5`)** ([Report](docs/results/exp16_6world_lora_wd.md), [Colab Runbook](docs/exp16_colab_runbook.md)):
  - New `src/ghost/atlas/` dataset builder, validators, and CLI (`python -m ghost.atlas.cli build|verify`) producing verified `full_weights` `ghost-atlas-v1` (`65.01 MB < 500 MB`, `103` SHA-256 checksums, Apache Parquet + `90` GPU LoRA trunks + `2` `v3 safetensors` WD models).
  - Scaled `anchored_harmonic` LoRA-WD to all 6 universes (`90` trunks, Colab GPU `bf16` train / `fp32` eval): **23/24** Direct & **23/24** Probe causal wins, 4-step Reflow **107.6% (`24.02×`)**, 1-step Reflow **93.7% (`119.60×`)**, and **6/6** 2-Stage Rocket wins including World #6 $D_{80}$ (`0.022 → 0.301`).
  - Documented honest caveats on `S3B-G2` (Pendulum SVD retention `75.08% < 85%`) and `S3B-G4` (fixed 5W OOD decay yielding `0.3090 > 0.05` on 6W rewired controls while keeping `0.0` in-domain bit-invariance).

---

## [0.7.0] - 2026-12-29 *(milestone docs sync)*

### Added
- **`World #6 (exp15)` Non-Abelian Finite Groups & 6W Zero-Drift Atlas (`PASS 5/5`)** ([Report](docs/results/exp15_world6_groups.md)):
  - Added 19 finite group worlds ($D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$) with `dispersed_thinning_v2`; 5W→6W closure (`3/3` holdouts, `Δ = 0.0000` threshold drift, `38/38` broken-noise rejection, `37.07×` Axis-1 speedup).
  - Separated undirected-isomorphic Cayley graphs ($D_{80}$ vs $\mathbb{Z}_{80} \times \mathbb{Z}_2$) by **`2.33 × 10^13×`** via `ActionTypedGhostSheaf` commutator norm and achieved `1.000` 0-backprop Mode 1 accuracy across 6 group families.
- **`Track G Phase G-0.5 (exp14)` Direct-on-Ghost Execution Substrate (`PASS 4/4`)** ([Report](docs/results/exp14_direct_ghost_exec.md)):
  - Added `src/ghost/core/sheaf.py` (`ActionTypedGhostSheaf`) and `src/ghost/substrate/` (`SheafHopfieldSubstrate`, `GeometricAttachmentBoundary`).
  - Mode 1 0-backprop won **15/15** across 5 universes; Mode 2 beat Vanilla Transformer **5/5** at `0.73×–1.87×` CPU latency.
- **`Phase U-3.5 (exp13)` Anchored Harmonic Heads & 2-Stage Rocket (`PASS 6/6`)** ([Report](docs/results/exp12_13_lora_wd_rocket.md)):
  - Resolved the $GL(32)$ rotational gauge gap (`-0.2997 → +0.5375` Direct plug-in, **20/20** Direct & **20/20** Probe wins), 1-step Reflow (`1.69 ms`, `112.69×`, `98.5%`), and **5/5** Track 2B supervised TTT wins.

---

## [0.6.0] - 2026-12-27

### Added
- **`Phase U-3 (exp12)` 5-World Unified Fixed-Basis LoRA Weight Diffusion & 1-Step Reflow (`PARTIAL 4/5`)** ([Report](docs/results/exp12_13_lora_wd_rocket.md)):
  - Shared frozen `CanonicalTransformerBackbone` + `FixedBasisLoRATrunk` (`rank=32`, `50,176` params, `v3 safetensors` exact roundtrip `0.0`), **20/20** causal probe wins across 5 incompatible worlds, `norm_decoupled_group` SVD fix (`9.94% → 91.09%`), and 1-step Reflow (`1.58 ms`, `109.50×`, `96.03%`).
- **`R-2 World #4–#5 (exp10 / exp10b / exp11)` & `Phase U-2.5` Zero-Drift 2-Axis OOD & Runtime** ([Report](docs/results/phase1_to_5_foundations.md)):
  - Expanded Atlas to Branching Maze (`exp10`) and Dyck-$k$ / DFA (`exp11`, `54/54` bodies, depth transition `ρ = +0.900`).
  - Added `src/ghost/runtime/` (`--device auto --bf16 --resume`, atomic `.safetensors`), cluster-independent OOD scaling (`Δ = 0.0000`), `33.95×–35.10×` Axis-1 fast filter, and Cauchy M-estimator Axis-2 stabilization (`136.13 → 1.30`, `76/76` broken-noise rejection).

---

## [0.5.0] - 2026-12-22

### Added
- **`Phase 5A / R-1 (exp09)` Unified 3-World MLP Weight Diffusion & OOD Decay Gate** ([Report](docs/results/phase1_to_5_foundations.md)):
  - Unified Pendulum ($L$), Lorenz ($\rho$), and Modular $\mathbb{Z}_{59}$ via `CanonicalMLPTrunk` (`14,496` params) with two-stage Hungarian alignment, `safetensors` serialization, and `cond_ood_decay_scale` in-domain bit-invariance (`Δ = 0.0000`).

---

## [0.4.0] - 2026-12-22

### Added
- **Phases 1–4 (`exp01`–`exp08`) Public Foundation Release** ([Report](docs/results/phase1_to_5_foundations.md)):
  - Pure Python + NumPy `src/ghost/core/` with permutation-null calibrated cross-modal consensus Ghosts (`exp01` Pendulum, `exp02` Lorenz).
  - Continuous-regime 0-grad Rectified Flow Weight Diffusion (`exp05`–`exp06`).
  - Modular Addition $\mathbb{Z}_{59}$ Grokking phase transition (`exp07`) and LOMO Zero-Label Instant Grokking (`exp08`: 0-step frozen probe `95.50% / 100.00%` and `wd = 0.0` Grokking in `300 / 100` steps).

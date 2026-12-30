# Project Ghost

**Aristotelian Local-Neighborhood Consensus Manifolds ("Ghosts") & Labelless Cross-Modal Reverse Projection ("Genesis")**

[![Release: v0.9.0](https://img.shields.io/badge/release-v0.9.0-blueviolet.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Tests: 502 fast passing](https://img.shields.io/badge/tests-502%20fast%20passing-brightgreen.svg)](tests/)
[![Runtime: CPU + Colab GPU](https://img.shields.io/badge/runtime-CPU%20%2B%20Colab%20GPU%20(bf16)-orange.svg)](#quickstart-cpu--colab-gpu)
[![Open exp17 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp17_llm_microscope_colab.ipynb)
[![Open exp16 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp16_6world_lora_wd_colab.ipynb)

**Project Ghost** is an independent research codebase testing the **Aristotelian Representation Hypothesis** (Gröger et al., ICML 2026): when heterogeneous neural networks ("**Bodies**") learn the same underlying domain through completely different input modalities and architectures, do they converge on a shared **local-neighborhood manifold** ("**Ghost**")—and can that Ghost be **transplanted back** into another architecture **without labels**?

Across **6 structurally distinct universes** (Nonlinear Pendulum $S^1$, Chaotic Lorenz Attractor, Discrete Modular Addition $\mathbb{Z}_{59}$, Branching Maze Shortest-Path, Hierarchical Dyck-$k$ / DFA Grammars, and Non-Abelian Finite Groups $D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$), Project Ghost demonstrates:
1. **Cross-Modal Consensus Ghosts** calibrated against permutation nulls (`src/ghost/core/` — pure Python + NumPy, zero ML framework dependencies).
2. **Zero-Label Instant Grokking (Phase 4 / M8C-3)**: Transplanting a Leave-One-Modality-Out (LOMO) 3-view Consensus Ghost into a stuck memorizing network (`weight_decay = 0.0`) yields **95.5% (MLP)** and **100.0% (Transformer)** 0-step frozen linear probe accuracy—and triggers Grokking **without weight decay** in 100–300 fine-tuning steps.
3. **Zero-Drift 2-Axis OOD Frontier Detection (`3W → 4W → 5W → 6W`)**: Cluster-independent scaling expands the Atlas to **World #6 (19 group worlds)** with **zero threshold drift (`Δ = 0.0000`)**, **37.07×** mean Axis-1 speedup, **38/38** broken-noise rejection, and Cauchy M-estimator stabilization (`136.13 → 1.30`).
4. **Anchored Fixed-Basis LoRA Weight Diffusion & 2-Stage Rocket (`v0.7.0` / Phase U-3.5, `PASS 6/6`)**: Replacing free heads with `anchored_harmonic` + shape-ratio scaling eliminates the $GL(32)$ rotational gauge gap (**`-0.2997 → +0.5375`** 5W direct plug-in, **20/20** direct & **20/20** probe causal wins), distills via Reflow to **1-step (`1.69 ms`, `112.69×`, `98.5%`)**, and drives Track 2B supervised TTT wins across **5/5** universes (**Modular `0.262 → 0.930`, Dyck `0.019 → 0.521`, Maze `0.812 → 0.945`**).
5. **Direct-on-Ghost Execution & Non-Abelian Sheaf Separation (`Track G Phase G-0.5` & `World #6`, `PASS 4/4` & `PASS 5/5`)**: Lifting Ghosts into `ActionTypedGhostSheaf` (`src/ghost/core/sheaf.py` + `src/ghost/substrate/`) enables **0-backprop Mode 1** execution (**15/15** wins across 5 universes; **1.000** across 6 group families), beats **Vanilla Transformer 5/5** in Mode 2 at **`0.73×–1.87×` CPU latency**, and separates undirected-isomorphic Cayley graphs (`gt_axis1_ood_diff = 0.0`) by **`2.33 × 10^13×`** via sheaf commutator norm.
6. **`ghost-atlas-v1` 4-Track Benchmark & 6W LoRA-WD (`v0.8.0` / Track A Step 3B, `exp16` Colab GPU `PARTIAL 3/5`)**: Standardizes all 6 universes into `src/ghost/atlas/` (`65.01 MB < 500 MB`, `provenance_mode=full_weights`, Apache Parquet + `90` GPU-trained LoRA trunks + `2` `v3 safetensors` WD models, strict non-leaking `description_1line` boundary) and scales `anchored_harmonic` LoRA-WD to all 6 universes (**23/24** direct & **23/24** probe causal wins, 4-step Reflow **107.6% / 24.02×**, 1-step Reflow **93.7% / 119.60×**, and **6/6** 2-Stage Rocket wins including World #6 $D_{80}$ `0.022 → 0.301`).
7. **`R-6a (exp17)` Real Small OSS LLM Representation Microscope (`ghost-probe`, `GO 4/5`)**: Applies the Layer-0 surface-controlled depth-trajectory microscope, Axis-2 `struct_z`, Self-Atlas Axis-1 OOD, and `ActionTypedGhostSheaf` commutator probes to 3 heterogeneous real OSS LLMs (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`; `36×160=5,760` unique prompts, `108/108` `float32` shards). Pre-registered gate verdict **`GO` (`4/5 PASS`: `E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`)**: `depth=50% CtrlCAL=0.2673` (`CrossFam=0.2433`, `p=0.00498`), `Axis-2 struct_z=10.59`, `Self-Atlas OOD AUROC=0.7639 > CKA(bidir) 0.7222 > Entropy(bidir) 0.5833`, and logic-corruption separation where CKA (`0.3333`) and Entropy (`0.5208`) collapse while Self-Atlas (`0.7083`) and exploratory Commutator (`0.9844`) separate.

---

## Highlight Result: `R-6a (exp17)` Real Small OSS LLM Representation Microscope (`GO 4/5`)

In [`experiments/exp17_llm_microscope.py`](experiments/exp17_llm_microscope.py) ([Viewer](src/ghost/viz/exp17_llm_microscope_viewer.py)), we connect Project Ghost's null-calibrated consensus microscope directly to **3 heterogeneous real OSS LLMs** (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across **36 scenarios × 160 unique prompts (`5,760` prompts, `108/108` `float32` activation shards, `0` zero rows, `0.0%` overlap, `min_edge_coverage=1.0`)**, evaluated across normalized depth (`0% / 25% / 50% / 75% / 100%`) with Layer-0 surface-edge masking.

![exp17 Depth-Step Consensus Trajectory and OFAT Preprocessing Comparison](docs/assets/exp17_depth_trajectory_and_ofat.png)

![exp17 Anomaly Detection Subfamily AUROC and Self-Atlas OOD Space](docs/assets/exp17_anomaly_subfamily_and_self_atlas.png)

![exp17 Action-Typed Sheaf Commutator Norm and Logic Corruption Diagnostics](docs/assets/exp17_sheaf_commutator_and_logic_corrupt.png)

![exp17 Model Telemetry, Pre-Registered Gates, Axis-2 StructZ and Auxiliary 6W Profile](docs/assets/exp17_model_telemetry_gates_and_6w_profile.png)

### Verified Results (`3` OSS LLMs, `108/108` `float32` shards, `E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`)

- **Depth Trajectory & Layer-0 Masking (`E17-G1/G2 PASS`)**: After masking Layer-0 surface-token edges, cross-architecture consensus peaks at **`depth=50%`**: **`CtrlCAL=0.2673`** (`CrossFam=0.2433`, `SameFam=0.3152`, `Ret=0.383`, `p=0.00498`, `RawCAL=0.5236`). OFAT preprocessing at `depth=50%` confirms `mean_center__mask_on` (`0.2344`) > `raw__mask_on` (`0.2208`) > `abtt_r1__mask_on` (`0.2076`), vs `mask_off` (`0.4730`).
- **Intrinsic Structural Significance (`E17-G3 PASS`)**: Mean `eval_normal` Axis-2 `struct_z` reaches **`10.59`** (`10.5858 >= 3.0`), with every scenario family strictly above the `3.0` rewired-null threshold (`9.25–14.01`).
- **Anomaly Separation over Baselines (`E17-G5 PASS`)**: Fit strictly on `fit_normal`, **Self-Atlas OOD Ratio** achieves overall **`AUROC=0.7639`** (`>= 0.75`), beating **`-Linear CKA` / `CKA(bidir)` (`0.7222`)** and **`Entropy(bidir)` (`0.5833`)**. On **`anom_logic_corrupt`** (subtle rule-corruption), baseline `CKA` (`0.3333`) and `Entropy` (`0.5208`) collapse while **Self-Atlas OOD (`0.7083`)** and **exploratory Sheaf Commutator (`0.9844` vs normal state)** separate cleanly.
- **Auxiliary 6W Atlas Profile (reference only, zero-drift re-aggregation `max_abs_diff = 5.773e-15`)**: `eval_anomaly = 4.879`, `eval_normal = 4.846`, `fit_normal = 4.918`; closest 6W clusters: `modular: 22`, `group: 13`, `lorenz: 1`. Logged strictly as an auxiliary profile, not as a Go/No-Go gate.
- **Honest Boundary (`E17-G4 FAIL`)**: `ActionTypedGhostSheaf` commutator norm achieves **`0.7031 < 0.75`** (`eval_only = 0.5625`), though mean `noncomm` (`2.7762`) exceeds `comm` (`2.4623`) consistently across all 3 models. Baseline `Entropy` reaches **`0.9375`** due to candidate-count confounding across commutative vs noncommutative prompts, compounded by 6-bit XOR task difficulty and the `eval_noncomm_affine_mod9` outlier.

---

## Highlight Result 0: 6-World LoRA-WD, 1–4 Step Reflow, 2-Stage Rocket & `ghost-atlas-v1` (`v0.8.0` / `exp16`, `PARTIAL 3/5`)

In [`experiments/exp16_6world_lora_wd.py`](experiments/exp16_6world_lora_wd.py) ([Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp16_6world_lora_wd_colab.ipynb), [Runbook](docs/exp16_colab_runbook.md)), following CPU pilot calibration ([`exp16_w6wd_pilot.py`](experiments/exp16_w6wd_pilot.py), `472.4s`, locking World #6 `d80_j3_scaled`), we train **90 canonical LoRA trunks** (`72` corpus + `18` held-out targets, `50,176` params, `anchored_harmonic` heads) across all **6 universes** on Colab GPU (`cuda`, `bf16` train / `fp32` eval, `4510.8s`) and package the verified `full_weights` **`ghost-atlas-v1`** 4-track dataset (`65.01 MB < 500 MB`, `103` SHA-256 checksums, `src/ghost/atlas/`).

![Stage 1 6-World Corpus and Cross-World LoRA L2 Scale Asymmetry](docs/assets/exp16_w6_corpus_and_interpolation.png)

![Stage 2 Joint 6W SVD Retention and 24-Control Causal Evaluation](docs/assets/exp16_6w_svd_and_causal_controls.png)

![Stage 2 Reflow 1-4 Step Pareto Frontier and OOD Decay OFAT](docs/assets/exp16_reflow_pareto_and_ood_ofat.png)

![Stage 3 6-World 2-Stage Rocket Track 2B Curves and Track 2A Sculpting](docs/assets/exp16_6w_two_stage_rocket_curves.png)

### Verified Results (`90` trunks, Colab GPU `bf16` train / `fp32` eval, `4510.8s`, `S3B-G1/G3/G5 PASS`, `S3B-G2/G4 FAIL`)

- **Stage 1 & 2B Causal Evaluation (`S3B-G1 PASS`)**: All 6 universes train cleanly (World #6 $D_{80}$ corpus Direct **`0.7246`**, Probe **`0.3185`** = `13.8×` random `0.0231`, Oracle `0.7900`). In 0-grad causal evaluation across 24 controls, `matched` achieves **`23/24` Direct wins** (`6W mean = 0.4560`: Pendulum `0.9977`, Lorenz `0.8010`, Maze `0.7651`, Modular `0.1503`, Dyck `0.0148`, Group `0.0069`) and **`23/24` Probe wins** (`6W mean = 0.5352`), with `0.0` frozen-backbone diff and `0.0` `v3 safetensors` roundtrip diff.
- **Reflow 1–4 Step Distillation (`S3B-G3 PASS`)**: Against the 40-step Teacher (`205.46 ms`, Direct `0.4560`, Probe `0.5352`), **4-step Reflow** reaches **`107.6%` Direct (`0.4904`, `24.02×` pure-ODE speedup)**, **2-step** reaches **`103.2%` (`0.4704`, `48.36×`)**, and **1-step** reaches **`93.7%` (`0.4274`, `119.60×`)** with exact same-seed reproducibility (`0.0`).
- **6-World 2-Stage Rocket (`S3B-G5 PASS`)**: Track 2A anchor OFAT cuts regression Direct drop by **`93.6%`** (`0.837 → 0.053`, frozen diff `0.0`). Track 2B (100-step supervised TTT from `reflow_4step_matched`) beats both matched-L2 random and rewired controls across **`6/6` universes**: **Pendulum `0.996 → 0.999`**, **Lorenz `0.943 → 0.999`**, **Maze `0.840 → 0.953`** (`+0.1127`), **Modular `0.073 → 0.322`** (`+0.2493`), **Dyck `0.025 → 0.664`** (`+0.6393`; 1-step `0.78`), and **World #6 Group $D_{80}$ `0.022 → 0.301`** (`+0.2792`, vs Matched-L2 random `+0.2642`, vs Rewired-Deg `+0.0650`).
- **Honest Gate Caveats (`S3B-G2 FAIL`, `S3B-G4 FAIL`)**:
  - **`S3B-G2`**: `norm_decoupled_group` eliminates the `9.45×` cross-world raw LoRA L2 spread (`dir_l2_ratio = 1.0000×`) and outperforms `coord_zscore` on every metric (`mean SVD retention 95.11% vs 75.22%`, `5/6` worlds `95.6%–100.0%`), but minimum per-domain retention on Pendulum (`75.08%`, vs `39.43%` under `coord_zscore`) fell below the pre-registered `85%` threshold—while Pendulum 0-grad generation still achieved `0.9977` Direct / `0.9999` Probe.
  - **`S3B-G4`**: `cond_ood_decay_scale` OFAT achieved exact **`0.0` in-domain bit-invariance across `6/6` worlds**, but the fixed 5W-calibrated decay parameters (`threshold=2.5, decay_scale=1.5`) yielded `mean_rewired_ood_gate = 0.3090` (`> 0.05` threshold) under the wider 6W conditioning spread (`raw_rms = 3.61–4.56`), flagging adaptive per-cluster OOD decay scaling for future work.
- **4-Track Dataset Package (`src/ghost/atlas/` & `python -m ghost.atlas.cli`)**: Assembled and verified `artifacts/ghost-atlas-v1/` (`provenance_mode = "full_weights"`, **`65.01 MB < 500 MB`**, `103` SHA-256 checksums, `90` Track 2 GPU trunks + `2` WD models + `90` Track 3 inverse pairs + `129` `GhostGraph`s + `268` `BodyRegistry` + `68` Track 4 OOD cases + `2954` `worlds.parquet` rows); ready for upload to `HakabaChannel/ghost-atlas-v1`.

---

## Highlight Result 1: World #6 Non-Abelian Finite Groups & 6W Atlas (`v0.7.0` / `exp15`, `PASS 5/5`)

In [`experiments/exp15_group_ood_and_exec.py`](experiments/exp15_group_ood_and_exec.py) ([Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp15_group_ood_colab.ipynb)), we expand Project Ghost to **World #6 (Non-Abelian Finite Groups)** across **19 unique group worlds** (`12` $D_{80}/D_{83}/D_{85}/D_{86}$ corpus × 3 seeds, `3` unseen holdouts $D_{82}/D_{88}/D_{91}$, `2` diameter-ladder $D_{80}$ worlds, and `2` solvability contrast worlds $S_4 \times \mathbb{Z}_7$ and $S_5$) using topology-preserving Farthest-Point subsampling (`GHOST_STATE_SAMPLING_VERSION = "dispersed_thinning_v2"`, `0.0%` string overlap, `15/15` $D_n$ target worlds passing).

![Dual-Track Verification: Track G Mode 1, Commutator Separation, and Track A Harmonic + Atlas v1](docs/assets/exp15_dual_track_g_commutator_and_a_harmonic.png)

![Cayley Diameter Ladder and Solvability Contrast (D80 vs S4xZ7 vs S5)](docs/assets/exp15_diameter_ladder_and_solvability.png)

![World #6 Heterogeneous 3-Body Accuracy and Consensus Ghost Audit](docs/assets/exp15_group_bodies_and_consensus.png)

![5-World to 6-World Atlas Expansion, Fault Closure and Broken-Noise Rejection](docs/assets/exp15_five_to_six_world_fault_closure.png)

### Verified Results (`19` group worlds, Colab GPU `bf16` train / `fp32` eval, `1915.34s`, `PASS 5/5`)

- **5W → 6W Zero-Drift Atlas Closure (`W6B-G2`)**: The 5W Atlas detects **12/12** corpus and **3/3** unseen holdouts as `unknown_frontier`; adding the 6th `group` cluster closes **3/3** holdouts (`holdout_d82: 1.924 → 0.436`, `holdout_d88: 2.469 → 0.623`, `holdout_d91: 2.117 → 0.568`) with **`0.0000`** existing-cluster threshold drift, **`0.0000`** roundtrip diff, **38/38** Broken Noise rejection, and **`37.07×`** mean Axis-1 speedup (`min = 21.36×`).
- **Undirected Isomorphism Control & `2.33 × 10^13×` Commutator Separation (`W6B-G3`)**: `dihedral_n80_std` ($D_{80}$) and `abelian_prism_n80_std` ($\mathbb{Z}_{80} \times \mathbb{Z}_2$) have **identical** undirected Cayley distance matrices (`gt_axis1_ood_diff = 0.0` at `2.5765`), yet `ActionTypedGhostSheaf` commutator norms separate them by **`2.33 × 10^13×`** (**`17.8885`** vs **`7.683e-13`**), and Track G Mode 1 achieves **`1.000` (100% 0-backprop exact accuracy)** across all 6 group families with `transition_edge_coverage == 1.0`.
- **Non-Solvable $S_5$ Collapse & Shallow-Layer Trap (`Section 2`)**: On non-solvable **$S_5$** (`contrast_symmetric_s5_s42`), causal 4-layer `GroupTransformerBody` collapses to **`11.25%`** (`0.1125`) while `GroupGRUBody` reaches **`94.75%`** (`0.9475`) and `GroupPairCNNBody` reaches **`58.75%`** (`0.5875`)—and Track G Mode 1 executes $S_5$ at **`1.000`**. Moreover, unsupervised `select_best_ghost_layers` exhibits a **Shallow-Layer Trap** on $S_4 \times \mathbb{Z}_7$ (`consensus@0.60 = 0.0260` vs `diagnostic_latent_only@0.60 = 0.1011`) and $S_5$ (`0.0014` vs `0.0722`), while beating `max(Raw)` and `max(Null)` in **18/19** worlds.
- **Track A & `ghost-atlas-v1` (`W6B-G4`)**: Track A `anchored_harmonic` lifts `d80_j3_s42` (`direct_acc: 0.0125 → 0.2550`, `effective_rank: 2.57 → 11.93`), and `ghost-atlas-v1` validates **`40,094` transition records** across all 19 worlds with **100%** exact group multiplication match.

---

## Highlight Result 2: Direct-on-Ghost Execution Substrate (`Track G Phase G-0.5` / `exp14`, `PASS 4/4`)

In [`experiments/exp14_g0_direct_ghost_exec.py`](experiments/exp14_g0_direct_ghost_exec.py), we test whether an `ActionTypedGhostSheaf` + `SheafHopfieldSubstrate` (`src/ghost/substrate/`) can **execute tasks directly on the Ghost** without backprop through the substrate:

![Phase G-0.5 Mode 1 Pure 0-Backprop Direct-on-Ghost Execution](docs/assets/exp14_mode1_causal_breakthrough.png)

![Phase G-0.5 Mode 2 Frozen Substrate vs Vanilla Transformer and OFAT Audits](docs/assets/exp14_mode2_causal_and_tf.png)

![Phase G-0.5 Batched CPU Latency Gate and Thin Boundary Parameter Footprint](docs/assets/exp14_latency_and_params.png)

| World (Metric) | Mode 1 (0-Backprop) | Mode 1 Controls (`raw` / `rw_deg` / `swap`) | Mode 2 (Frozen Substrate) | Vanilla Transformer | CPU Latency (`Ghost / TF`) | Boundary Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pendulum** (`r2`) | **`0.8999`** (3/3) | `0.8412` / `0.0644` / `-0.5892` | **`0.8896`** (3/3) | `0.8385` | `1.39×` (`1.25 / 0.90 ms`) | `2.4%` (`1,085 / 45,248`) |
| **Lorenz** (`r2`) | **`0.8262`** (3/3) | `0.5613` / `-0.8265` / `-0.8377` | **`0.8647`** (3/3) | `0.7980` | `1.45×` (`1.24 / 0.86 ms`) | `2.4%` (`1,085 / 45,248`) |
| **Maze** (`r2`) | **`0.7348`** (3/3) | `0.3009` / `-0.1392` / `-0.0772` | **`0.8217`** (3/3) | `0.6184` | `1.87×` (`1.27 / 0.68 ms`) | `2.1%` (`1,133 / 54,464`) |
| **Modular $\mathbb{Z}_{59}$** (`acc`) | **`1.0000`** (3/3) | `0.0000` / `0.0300` / `0.0180` | **`0.7420`** (3/3) | `0.1840` | **`0.73×`** (`0.72 / 0.99 ms`) | `17.6%` (`12,827 / 72,928`) |
| **Dyck-2** (`exact_match`) | **`0.8111`** (3/3) | `0.2422` / `0.0022` / `0.0089` | **`0.6000`** (3/3) | `0.4489` | `1.17×` (`2.07 / 1.77 ms`) | `91.2%` (`66,560 / 72,960`) |
| **Summary** | **15/15 causal wins** | Scalar diff `+0.982` (Mod), `+0.804` (Dyck) | **15/15 causal, 5/5 > TF** | — | **`0.73×–1.87×`** (mean `1.32×`) | `safetensors` diff `0.0` |

- **OFAT Audits**: Geometric attachment boundaries (`GeometricAttachmentBoundary`) suppress input bypass vs legacy MLP boundaries across all 3 continuous/graph worlds, and frozen Hopfield associative readout lifts Mode 2 direct scores by **`+0.128`** on Modular (`0.614 → 0.742`) and **`+0.398`** on Dyck (`0.202 → 0.600`).

---

## Highlight Result 3: Anchored Harmonic Heads & 2-Stage Rocket (`Phase U-3.5` / `exp13`, `PASS 6/6`)

In [`experiments/exp13_u35_anchored_rocket.py`](experiments/exp13_u35_anchored_rocket.py) ([Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp13_u35_anchored_rocket_colab.ipynb)), we resolve the $GL(32)$ rotational gauge gap identified in `exp12` by freezing an `anchored_harmonic` output head with the shape-ratio scaling rule (`2.0 if output_dim > latent_dim else 1.0`, so `modular` uses `2.0` and others `1.0`) and testing a **2-stage rocket** (Reflow init → labelless sculpting or 100-step supervised TTT):

![Phase U-3.5 0-Grad Direct Plug-In Causal Control and Reflow 1-4 Step Pareto](docs/assets/exp13_causal_direct_and_reflow_pareto.png)

![Phase U-3.5 Stage 4 Track 2B Supervised Rocket Curves](docs/assets/exp13_track2b_supervised_rocket_curves.png)

- **0-Grad Direct Plug-In & Head Basis OFAT (`U35B-G3`)**: `anchored_harmonic` wins **20/20** on Direct plug-in **and** **20/20** on Probe, raising 5W matched `direct_metric` from **`-0.2997` (`exp12` free head) → `+0.5375`** (`ofat_free_head: -0.3885 (7/20)`, `ofat_anchored_qr: +0.5093 (18/20, Modular Solo 0.098)`, `ofat_anchored_harmonic: +0.5032 (20/20, Modular Solo 0.999)`).
- **Reflow 1–4 Step Distillation (`U35B-G4`)**: Relative to the 40-step teacher (`190.82 ms`, Direct `0.5375`, Probe `0.6209`), **1-step Reflow** runs in **`1.69 ms` (`112.69×` pure-ODE speedup)** at **`98.5%` Direct (`0.5295`) / `98.2%` Probe (`0.6100`)**, **2-step** hits **`6.01 ms` (`31.73×`)** at **`104.2%` Direct (`0.5601`)**, and **4-step** hits **`15.23 ms` (`12.53×`)** at **`109.4%` Direct (`0.5879`)**.
- **2-Stage Rocket (`U35B-G5 / G6`)**: In **Track 2A** (labelless sculpting), setting `latent_anchor_weight = 2.0` cuts regression Direct drop by **`90.5%`** (`0.7768 → 0.0740`, 5W drift RMS `1.019 → 0.393`) while improving Modular Direct (`+0.038`) / Probe (`+0.058`) and Dyck Probe (`+0.198`). In **Track 2B** (`100`-step supervised TTT from `reflow_4step_matched`), the Rocket beats matched-L2 random and rewired controls in **5/5** universes: **Modular `0.262 → 0.930`** (`F_top5: 0.128 → 0.472`), **Dyck `0.019 → 0.521`**, **Maze `0.812 → 0.945`**, **Lorenz `0.910 → 0.996`**, **Pendulum `0.992 → 0.999`**.

---

## Highlight Result 4: 5-World Unified Fixed-Basis LoRA Weight Diffusion & 1-Step Reflow (`v0.6.0` / Phase U-3)

In [`experiments/exp12_u3_5world_wd.py`](experiments/exp12_u3_5world_wd.py) ([Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp12_u3_5world_wd_colab.ipynb)), we unify all **5 structurally incompatible worlds**—continuous integrable (**Pendulum**), chaotic (**Lorenz**), discrete abelian group (**Modular** $\mathbb{Z}_{59}$), branching graph (**Maze**), and hierarchical stack grammar (**Dyck-2**)—into a **single Weight Diffusion model** over a shared frozen `CanonicalTransformerBackbone` (`d_model=64, n_blocks=3, latent_dim=32, base_init_scale=0.1`) and fixed-orthogonal-basis `FixedBasisLoRATrunk` ($\Delta W = B A$, fixed $A$, diffused $B$; `rank=32`, `50,176` params across 13 layer groups, 90-D Ghost conditioning, `v3 safetensors` exact roundtrip `max_abs_diff = 0.0`).

![5-World 0-Grad Causal Evaluation and Probe vs Direct OutputHead Gap](docs/assets/exp12_five_world_causal_and_gap.jpg)

![Raw LoRA Scale Balance and norm_decoupled_group OFAT](docs/assets/exp12_norm_decoupled_ofat.jpg)

![Reflow Distillation Pareto Frontier and Per-Universe Retention](docs/assets/exp12_reflow_pareto_and_retention.jpg)

### Verified Results (`60-trunk` 5-world corpus + `15` held-out targets, Colab GPU `bf16` train / `fp32` eval)

#### 1. 6-Condition 0-Grad Causal Evaluation (`20/20` causal wins across 5 worlds × 4 controls)

| World (Primary Metric) | **`matched` (0-grad)** | `random_init` | `swapped` | `rewired_deg` | `rewired_er` | `supervised_oracle` | Causal Wins | Direct Ref Head\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pendulum** (`probe_r2`) | **`0.9993`** | `0.9972` | `0.9956` | `0.9975` | `0.9985` | `1.0000` | **4/4** | `-0.203` |
| **Lorenz** (`probe_r2`) | **`0.9829`** | `0.943` | `0.902` | `0.974` | `0.981` | `1.000` | **4/4** | `-0.491` |
| **Maze** (`probe_r2`) | **`0.8507`** (`96.7%` of Oracle) | `0.361` | `0.165` | `0.285` | `0.215` | `0.880` | **4/4** | `-0.825` |
| **Modular $\mathbb{Z}_{59}$** (`probe_acc`) | **`0.1065`** | `0.000` | `0.018` | `0.010` | `0.008` | `0.991 ± 0.007` | **4/4** | `0.017` |
| **Dyck-2** (`probe_exact_match`) | **`0.1791`** | `0.023` | `0.046` | `0.051` | `0.057` | `0.975 ± 0.006` | **4/4** | `0.003` |
| **5-World Mean** | **`0.6237`** | — | — | — | — | — | **20/20** | **`-0.2997`** |

#### 2. OFAT-1 Normalization Ablation (fixing `3.94×` cross-world raw LoRA L2 imbalance) & Reflow Distillation

| Ablation / Distillation Model | Key Metric / Latency | Result | Takeaway |
| :--- | :--- | :---: | :--- |
| OFAT-1: `coord_zscore` | `dir_L2_ratio = 3.73×` / Min SVD Ret | `9.94%` / Mean Probe `0.5129` | Large-norm domains (Maze `3.85×`, Dyck `3.94×`) collapse Pendulum SVD to `10%`. |
| OFAT-1: `layer_group_rms` | `dir_L2_ratio = 3.92×` / Min SVD Ret | `10.1%` / Mean Probe `0.520` | Group RMS alone still leaves cross-universe direction imbalance (`3.92×`). |
| **OFAT-1: `norm_decoupled_group`** | **`dir_L2_ratio = 1.00×` / Min SVD Ret** | **`91.09%` / Mean Probe `0.6237`** | Separating unit direction and log-norm per layer group resolves minority SVD collapse. |
| Reflow Teacher (40-step, `NFE=158`, CFG) | Pure-ODE Latency: `173.45 ms` (`1.0×`) | Mean Probe `0.6237` (`100.0%`) | Baseline continuous-time Rectified Flow with continuous RMS-clamped CFG (`w=1.2`). |
| **Reflow 4-step Student (`NFE=7`)** | **`8.74 ms` (`19.85×`)** | **`0.6301` (`101.02%`)** | Exceeds the 40-step CFG teacher (Modular `146%`, Dyck `111%` vs teacher). |
| **Reflow 2-step Student (`NFE=3`)** | **`4.36 ms` (`39.79×`)** | **`0.6242` (`100.08%`)** | Matches teacher accuracy at nearly 40× pure-ODE speedup. |
| **Reflow 1-step Student (`NFE=1`)** | **`1.58 ms` (`109.50×`)** | **`0.5989` (`96.03%`)** | Single-pass 0-grad LoRA synthesis across 5 worlds in **1.58 ms**. |

> **Scientific Honesty & Scope Caveats (Phase U-3 / `exp12`)**
> - **Pre-registered mechanical gate verdict: `PARTIAL (4/5)`**: `U3B-G1 / G3 / G4 / G5` PASS (`20/20` causal wins, OFAT OOD in-domain bit-invariance `max |Δ| = 0.0000`, continuous RMS-clamped CFG, `v3 safetensors` exact roundtrip `max_abs_diff = 0.0`, Reflow retention). **`U3B-G2` FAILs** on corpus-quality thresholds due to Modular Fourier concentration (`mean_f_top5 = 0.5473`) and Maze cross-seed variance (`corpus probe_r2 = 0.8251 ± 0.0483`).
> - **\*`probe` vs `direct_metric` $GL(32)$ rotational gauge gap**: While generated 0-grad LoRA trunks encode valid, causally separated representations (5W frozen linear probe `0.6237`), plugging them directly into an unaligned reference `OutputHead` yields `-0.2997` because independently trained trunks carry unconstrained $GL(32)$ latent-basis rotations. Next milestone (**Phase U-3.5**) tests **anchored fixed-head training** (eliminating $GL(32)$ drift for true plug-and-play) and a **2-stage rocket** (1–4 step Reflow initialization + lightweight TTT / Graph Sculpting for Modular & Dyck).
> - Additional OFAT diagnostics (Clamped CFG sweep & OOD gate attenuation) are archived in [`docs/assets/exp12_cfg_and_ood_ofat.jpg`](docs/assets/exp12_cfg_and_ood_ofat.jpg).

---

## Highlight Result 5: Zero-Label Instant Grokking (Phase 4 / M8C-3)

In [`experiments/exp08_instant_grokking.py`](experiments/exp08_instant_grokking.py) ([Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp08_instant_grokking_colab.ipynb)), we take a student network stuck in pure memorization on modular addition $(a + b) \bmod 59$ (`train_acc = 100%`, `val_acc ≈ 0–6%`, `weight_decay = 0.0`). We extract a 3-view Consensus Ghost from **other architectures only** (Leave-One-Modality-Out: e.g., 2× One-Hot MLP + Binary MLP → Transformer, or 2× Transformer + Binary MLP → One-Hot MLP) on **1,600 unlabeled anchors** strictly disjoint from both `train` (1,392) and `holdout_val` (489).

We then sculpt only the student's upstream representation using **Soft-Normalized Cosine contrastive graph sculpting** (`soft_norm_c = 0.5`, `wd = 2.0`, `betas = (0.9, 0.98)`, **zero labels, zero teacher logits**), and evaluate:
1. **0-Step Frozen Linear Probe** on unseen `holdout_val`.
2. **Continuation Fine-Tuning** with both `wd > 0` and **`wd = 0.0`**, controlled against a **degree-preserving Rewired Null Ghost** subjected to the exact same sculpting optimizer and L2 norm shrinkage.

![Instant Grokking Curves](docs/assets/exp08_instant_grokking_curves.png)

![Frozen Probe and Speedup Controls](docs/assets/exp08_frozen_probe_and_speedup.png)

### Verified Results (`p = 59`, `student_seed = 101`, unified hyperparameters across both architectures)

#### Exp A: Target Student = One-Hot MLP *(Teachers: 2× Transformer + Binary MLP)*
0-Step Frozen Linear Probe: Memorizing `0.00%` | Rewired Null `0.61%` | **Real Ghost `95.50%`**

| Condition | `T90` (steps) | Speedup vs Van | Speedup vs Null | Final Val Acc | Min Post-`T90` | `F_top5` | `S1_cal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_wd_pos` (`wd > 0`) | 4500 | 1.00x | 0.67x | 99.39% | 90.59% | 0.7730 | 0.1376 |
| `vanilla_wd_zero` (`wd = 0`) | — | — | — | 0.00% | — | 0.3362 | -0.0005 |
| `ghost_sculpt_finetune_wdpos` | **200** | **22.50x** | **15.00x** | 99.39% | 70.55% | 0.8333 | 0.0793 |
| **`ghost_sculpt_finetune_wd0`** (`wd = 0`) | **300** | **15.00x** | **10.00x** | **94.48%** | **89.37%** | 0.7192 | **0.1536** |
| `rewired_deg_null_sculpt_finetune` (`wd > 0`) | 3000 | 1.50x | 1.00x | 99.59% | 98.98% | 0.9909 | 0.1666 |
| `rewired_deg_null_sculpt_finetune_wd0` (`wd = 0`) | — | — | — | **0.20%** | — | 0.3115 | -0.0018 |

#### Exp B: Target Student = Transformer *(Teachers: 2× One-Hot MLP + Binary MLP)*
0-Step Frozen Linear Probe: Memorizing `6.54%` | Rewired Null `1.02%` | **Real Ghost `100.00%`**

| Condition | `T90` (steps) | Speedup vs Van | Speedup vs Null | Final Val Acc | Min Post-`T90` | `F_top5` | `S1_cal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_wd_pos` (`wd > 0`) | 4250 | 1.00x | 0.94x | 100.00% | 97.96% | 0.9881 | 0.1274 |
| `vanilla_wd_zero` (`wd = 0`) | — | — | — | 14.72% | — | 0.2501 | 0.0129 |
| `ghost_sculpt_finetune_wdpos` | **100** | **42.50x** | **40.00x** | 100.00% | 34.76% | 0.9818 | 0.1287 |
| **`ghost_sculpt_finetune_wd0`** (`wd = 0`) | **100** | **42.50x** | **40.00x** | **100.00%** | **99.59%** | 0.9477 | **0.1299** |
| `rewired_deg_null_sculpt_finetune` (`wd > 0`) | 4000 | 1.06x | 1.00x | 100.00% | 97.96% | 0.9914 | 0.1274 |
| `rewired_deg_null_sculpt_finetune_wd0` (`wd = 0`) | — | — | — | **8.18%** | — | 0.2470 | 0.0059 |

> **Scientific Honesty & Scope Caveats (M8C-3)**
> - **Not a total-FLOP wall-clock speedup**: Sculpting runs 3,000 unlabeled epochs (~75–104s on CPU) using pre-trained cross-modal teachers. The scientific finding is **0-label cross-modal manifold crystallization** and **weight-decay-free spectral sparsification** (e.g., Transformer effective Fourier frequencies collapse from `27.36` to `3.09` without `wd` during fine-tuning, eliminating post-`T90` slingshot drops: `99.59%` vs `34.76%`).
> - **Quotient-equivalence vs $S^1$ resolution**: At high anchor density (`n_genesis = 1600, k_genesis = 25`), over `99.9%` of Ghost edges link residue-equivalent pairs `(a+b) ≡ (a'+b') (mod 59)`, making the sculpting Ghost a labelless quotient-equivalence graph. Non-degenerate $S^1$ circle geometry is evaluated separately on a sparse holdout probe (`holdout_geo = 240, k_geo = 15`).
> - **Scale**: These are controlled causal PoC experiments on toy benchmarks ($\mathbb{Z}_{59}$, 2D/3D dynamical systems, synthetic mazes, Dyck-$k$ grammars), not frontier-scale LLMs.

---

## Highlight Result 6: Zero-Drift 2-Axis OOD Frontier Detection (R-2 World #4–#5 & Phase U-2.5)

Adding new worlds to a Ghost Atlas requires distinguishing **genuine unknown topologies (Q-II Unknown Frontier)** from **broken/rewired noise (Q-III Broken Noise)** without drifting existing world thresholds. Using `TwoAxisOODDetector` (`score_axis1()` fast filter + `score_axis2()` unbiased LOO rewired-null significance + `scaling_mode="cluster_independent"`), we expanded from 3 worlds → **World #4 (Maze, `exp10`)** → **World #5 (Dyck-$k$/DFA, `exp11`)**:

![4-World to 5-World Atlas Expansion, Fault Closure and Zero-Drift Verification](docs/assets/exp11_four_to_five_world_fault_closure.png)

- **Zero-drift expansion (`3W → 4W → 5W`)**: Adding Maze and Dyck clusters induces **`max |Δ| = 0.0000`** drift on existing cluster thresholds and retains **6/6 (100%)** known 3W holdouts while closing deep unseen Dyck frontier holdouts (`holdout_dyck_k2_d8: 1.489 → 0.469`, `holdout_dyck_k3_d6: 1.324 → 0.496`).
- **Separated Axis-1 fast filter**: `score_axis1()` achieves **`33.95×–35.10×`** mean latency reduction over full 2-axis evaluation.
- **Depth phase transition (`exp11`)**: Across `D = 4..8`, 3-body consensus Ghosts (Transformer / GRU / PairCNN, `54/54` passing `min exact_match = 0.9325`) transition monotonically from known (`D=4,5`: `0.810, 0.871`) to unknown frontier (`D=6,7,8`: `1.302, 1.010, 1.688`, **`Spearman ρ = +0.900`**).
- **Axis-2 quantization fix (`Batch U2.5-C`)**: The single broken-noise leak visible in Panel A (`known_3w_modular_4__degree_preserving`, `struct_z = 136.13` caused by integer diameter `3` vs `4` across 25 nulls) was resolved via a Cauchy/Lorentzian M-estimator (`axis2_cauchy_scale = 1.5`), compressing the leak **`136.13 → 1.30`** (`104×`) with **76/76 (100%)** local broken-noise rejection and **38/38 (100%)** real-structure retention (minimum `z = 15.10`).

---

## Highlight Result 7: Unified 3-World MLP Weight Diffusion & OOD Gate (Phase 5A / R-1)

Prior to the Phase U-3 Fixed-Basis LoRA architecture, [`experiments/exp09_unified_3world_wd.py`](experiments/exp09_unified_3world_wd.py) established our first cross-domain unification across Pendulum ($L$), Lorenz ($\rho$), and Modular $\mathbb{Z}_{59}$ using a fixed-shape `CanonicalMLPTrunk(128, (64, 64), 32)` (14,496 params), two-stage Hungarian weight alignment (`max_fwd_diff = 1.22e-4`), and `safetensors` serialization (`max_abs_diff = 0.0`).

![Unified 3-World Causal Comparison](docs/assets/exp09_three_world_causal_comparison.png)

![Condition PCA and Aligned Weight SVD Manifolds](docs/assets/exp09_condition_and_weight_manifolds.png)

- Beat Rewired/Swapped/Random on `frozen_probe` and `holdout_R² / F_top5` across all 3 worlds (Pendulum `probe_R²=0.9999, holdout_R²=0.8719`; Lorenz `0.9997 / 0.7023`; Modular `probe_acc=0.2855, F_top5=0.7326`), passing **10/11** pre-registered gates (`PARTIAL_OR_PIVOT_REVIEW`: `lorenz.ref_ghost` was non-monotonic even for `supervised_oracle`).
- Established the `cond_ood_decay_scale` OFAT invariant: in-domain bit-invariance (`Δ = 0.0000`) with full OOD attenuation (`ood_gate = 0.0000`) on Rewired Nulls (`raw_rms = 8.44–9.35`).

---

## Full Phase 1–6 (`v0.7.0`) Progression

![Three-World Ghost Atlas](docs/assets/exp07_three_world_atlas.png)

| Phase | Experiment Script | World & Modalities | Key Verified Finding |
| :--- | :--- | :--- | :--- |
| **Phase 1** | [`exp01_pendulum_ghost.py`](experiments/exp01_pendulum_ghost.py) | Nonlinear Pendulum ($S^1$) — Numeric MLP, Vision CNN, History 1D-CNN | Permutation-null calibrated alignment rises `0.2167 → 0.6317`; consensus Ghost reaches GT Precision `67.2%` / F1 `0.475`. |
| **Phase 2** | [`exp02_lorenz_ghost.py`](experiments/exp02_lorenz_ghost.py) | Chaotic Lorenz Attractor — Numeric MLP, Vision CNN, History 1D-CNN | Calibrated alignment `0.4482 → 0.5612`; consensus Ghost GT Precision `92.4%` / F1 `0.573`; builds 2-world `GhostAtlas`. |
| **Phase 3** | [`exp05_weight_diffusion.py`](experiments/exp05_weight_diffusion.py), [`exp06_continuous_weight_diffusion.py`](experiments/exp06_continuous_weight_diffusion.py) | Continuous Pendulum ($L$) & Lorenz ($\rho$) Regimes | Rectified Flow Weight Diffusion generates MLP weights in **~0.2s (0-grad)** on unseen regimes (`lorenz_rho32`: matched `ref_ghost_cal = 0.5988, R² = 0.9994` vs Rewired Null `0.3801, R² = 0.9955`). |
| **Phase 4A** | [`exp07_grokking_ghost.py`](experiments/exp07_grokking_ghost.py) | Modular Addition $\mathbb{Z}_{59}$ — One-Hot MLP, Binary MLP, Transformer | Cross-modal Ghost emerges specifically at Grokking (`mem 0.0064 → grok 0.0695`), recovering the $S^1$ circle at Precision `85.8%`. |
| **Phase 4B** | [`exp08_instant_grokking.py`](experiments/exp08_instant_grokking.py) | Modular Addition $\mathbb{Z}_{59}$ — LOMO 3-View Teacher → Stuck Student | **0-step frozen probe `95.50% / 100.00%`** (vs Null `0.61% / 1.02%`) and **`wd = 0.0` Grokking** in `300 / 100` steps (`15.0× / 42.5×`). |
| **Phase 5A / R-1** | [`exp09_unified_3world_wd.py`](experiments/exp09_unified_3world_wd.py) | Unified 3 Worlds (Pendulum + Lorenz + $\mathbb{Z}_{59}$) — `CanonicalMLPTrunk` | Single Weight Diffusion beats Rewired/Swapped/Random on `frozen_probe` & `holdout_R² / F_top5` across all 3 worlds (`10/11` gates; OOD decay `Δ = 0.0000` in-domain). |
| **R-2 World #4** | [`exp10_maze_ood_and_4world.py`](experiments/exp10_maze_ood_and_4world.py) | Branching Maze Shortest-Path (3 bodies) + 4-World OOD / WD | 12/12 consensus beats `max(Raw)` & `max(Null)`; unseen `holdout_tree` 0-grad `probe_R² = 0.8531`; diagnosed L2 asymmetry & global-scaling drift. |
| **Phase U-2.5** | [`exp10b_u25_ood_audit.py`](experiments/exp10b_u25_ood_audit.py) | OOD Axis Separation, `src/ghost/runtime/`, Cauchy Axis-2 | Axis-1 **`33.95×`** speedup; cluster-independent scaling **`Δ = 0.0`**; `bf16` + atomic `.safetensors` resume (`max_abs_diff = 0.0`); Cauchy Axis-2 `76/76` BN rejection. |
| **R-2 World #5** | [`exp11_dyck_ood.py`](experiments/exp11_dyck_ood.py) | Dyck-$k$ & DFA Grammars — Transformer, GRU, PairCNN | 54/54 bodies passing (`min exact_match = 0.9325`); depth phase transition `ρ = +0.900`; 4W→5W fault closure with `Δ = 0.0` existing-cluster drift. |
| **Phase U-3** | [`exp12_u3_5world_wd.py`](experiments/exp12_u3_5world_wd.py) | Unified 5 Worlds — Frozen Backbone + `FixedBasisLoRATrunk` (`rank=32`) | **5 worlds × 4 controls = `20/20` causal wins**; `norm_decoupled_group` lifts SVD retention **`9.94% → 91.09%`**; Reflow 1-step **`1.58 ms` (`109.50×`, `96.03%`)** / 4-step **`101.02%`** (`PARTIAL 4/5`). |
| **Phase U-3.5** | [`exp13_u35_anchored_rocket.py`](experiments/exp13_u35_anchored_rocket.py) | Unified 5 Worlds — `anchored_harmonic` Head + 2-Stage Rocket | **`PASS 6/6`**: Direct **`20/20`** & Probe **`20/20`** (`-0.2997 → +0.5375`); Reflow 1-step **`1.69 ms` (`112.69×`, `98.5%`)**; Track 2A drift drop `-90.5%`; Track 2B **`5/5`** (`Modular 0.930`, `Dyck 0.521`, `Maze 0.945`). |
| **Track G G-0.5** | [`exp14_g0_direct_ghost_exec.py`](experiments/exp14_g0_direct_ghost_exec.py) | Direct-on-Ghost Execution (`ActionTypedGhostSheaf` + `SheafHopfieldSubstrate`) | **`PASS 4/4`**: Mode 1 0-backprop **`15/15`** (`Modular 1.000`, `Dyck 0.811`); Mode 2 **`15/15` & `5/5` > Vanilla TF** (`0.73×–1.87×` CPU latency, `safetensors` diff `0.0`). |
| **World #6** | [`exp15_group_ood_and_exec.py`](experiments/exp15_group_ood_and_exec.py) | Non-Abelian Finite Groups ($D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$, 19 worlds) | **`PASS 5/5`**: 5W→6W closure (`3/3` HO, `Δ=0.0`, `38/38` BN, `37.07×`); **`2.33 × 10^13×`** commutator ratio on undirected-isomorphic Cayley graphs; Mode 1 `1.000` (6 families); `40,094` `ghost-atlas-v1` records. |
| **Step 3B (`v0.8.0`)** | [`exp16_w6wd_pilot.py`](experiments/exp16_w6wd_pilot.py), [`exp16_6world_lora_wd.py`](experiments/exp16_6world_lora_wd.py), `src/ghost/atlas/` | 6-World `anchored_harmonic` LoRA-WD (`90` trunks) + `ghost-atlas-v1` 4-Track Package | **`PARTIAL 3/5` (`S3B-G1/G3/G5 PASS`, Colab GPU `4510.8s`)**: Direct **`23/24`** (`0.4560`), Probe **`23/24`** (`0.5352`); Reflow 4s **`107.6%` (`24.02×`)** / 1s **`93.7%` (`119.60×`)**; 2-Stage Rocket **`6/6`** (Group $D_{80}$ `0.022→0.301`); `full_weights` **`ghost-atlas-v1` (`65.01 MB`, `103` checksums, verified)**. Caveats: `S3B-G2` Pendulum SVD `75.08%` (`<85%`), `S3B-G4` rewired OOD gate `0.3090` (`>0.05`, in-domain `Δ=0.0`). |

---

## Quickstart (CPU & Colab GPU)

All unit/contract tests and `--quick` experiments run locally on a standard CPU; full multi-world training (`exp11`, `exp12`, `exp13`, `exp15`) also supports automatic `--device auto --bf16 --resume` with atomic `.safetensors` checkpoints on Colab GPU.

```bash
# 1. Clone and install (core + PyTorch bodies + safetensors + matplotlib viz + pytest-xdist)
git clone https://github.com/HakabaChannel/Ghost.git
cd Ghost
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[all,dev]"

# 2. Memory-Safe 3-Tier Verification Suite (470 fast / 502 total tests)
# IMPORTANT: NEVER use `-n auto` on ~8 GiB RAM / WSL setups (spawning full-core PyTorch workers exhausts RAM).
pytest -q -m "not slow" -n 3 --dist loadfile   # Tier 1: Fast contract, math, AST & viewer loop (470 tests)
pytest -q -m "slow" -n 2 --dist loadfile       # Tier 2: Slow E2E / --quick experiment tests (32 tests)

# 3. Fast CPU verification of key experiments
python experiments/exp08_instant_grokking.py --quick
python experiments/exp13_u35_anchored_rocket.py --quick
python experiments/exp14_g0_direct_ghost_exec.py --quick
python experiments/exp15_group_ood_and_exec.py --quick

# 4. Full World #6 + Dual-Track run (Colab GPU recommended, atomic resume)
python experiments/exp15_group_ood_and_exec.py --device auto --bf16 --resume --output-dir artifacts/exp15_group_ood

# 5. Read-only re-rendering of PNGs + report.html from an existing summary.json
python experiments/exp15_group_ood_and_exec.py --render-only --output-dir artifacts/exp15_group_ood
python -m ghost.viz.w6_lora_wd_viewer --summary-json artifacts/exp16_6world_lora_wd/summary.json --out-dir artifacts/exp16_6world_lora_wd/report --render-only

# 6. Build and verify ghost-atlas-v1 (< 500 MB 4-track Parquet + safetensors package)
python -m ghost.atlas.cli build --output-dir artifacts/ghost-atlas-v1
python -m ghost.atlas.cli verify --atlas-dir artifacts/ghost-atlas-v1
```

Colab 1-click notebooks are provided in [`notebooks/`](notebooks/):
- [`exp16_6world_lora_wd_colab.ipynb`](notebooks/exp16_6world_lora_wd_colab.ipynb) — Step 3B 6-World Harmonic Anchored LoRA-WD, 1–4 Step Reflow & 2-Stage Rocket (Colab GPU runbook: [`docs/exp16_colab_runbook.md`](docs/exp16_colab_runbook.md))
- [`exp15_group_ood_colab.ipynb`](notebooks/exp15_group_ood_colab.ipynb) — World #6 Non-Abelian Finite Groups, 5W→6W Atlas Closure & Dual-Track Verification
- [`exp13_u35_anchored_rocket_colab.ipynb`](notebooks/exp13_u35_anchored_rocket_colab.ipynb) — Phase U-3.5 Anchored Harmonic Heads, 1–4 Step Reflow & 2-Stage Rocket
- [`exp12_u3_5world_wd_colab.ipynb`](notebooks/exp12_u3_5world_wd_colab.ipynb) — Phase U-3 5-World Fixed-Basis LoRA Weight Diffusion & Reflow
- [`exp11_dyck_ood_colab.ipynb`](notebooks/exp11_dyck_ood_colab.ipynb) — R-2 World #5 Dyck-$k$ / DFA 4W→5W OOD Expansion
- [`exp08_instant_grokking_colab.ipynb`](notebooks/exp08_instant_grokking_colab.ipynb) — Phase 4B Zero-Label Instant Grokking (CPU)

---

## Repository Architecture

```text
src/ghost/
├── core/       # Pure Python + NumPy ONLY (INV-1: zero torch/sklearn/downstream imports; includes ActionTypedGhostSheaf)
│   ├── types.py             # Frozen data contracts (AnchorSet, LocalChart, GhostGraph, GhostAtlas, BodySpec)
│   ├── knn.py               # k-NN local neighborhood chart extraction
│   ├── null_calibration.py  # Permutation-null calibration removing width/depth bias
│   ├── consensus.py         # Reliability-weighted calibrated consensus Ghost & GhostAtlas builder
│   └── sheaf.py             # Pure NumPy Action-Typed Ghost Sheaf, Householder lifts & commutator probes
├── atlas/      # ghost-atlas-v1 4-track Parquet + safetensors + JSON dataset builder, strict validators & CLI
├── worlds/     # 6 Worlds: Pendulum (S^1), Lorenz (chaos), Modular (Z_p), Maze (tree/loops), Dyck-k / DFA, Finite Groups (D_n/S_4/S_5/S_4×Z_7)
├── bodies/     # Numeric/One-Hot/Binary MLP, Vision/1D/Pair CNN, GRU, Transformer (across all 6 worlds)
├── eval/       # Spectral/geodesic fingerprints, layer selector, Pareto, 2-Axis OOD detector (Cauchy + cluster-independent)
├── genesis/    # Soft-Normalized Cosine sculpting, Rewired Nulls, CanonicalMLPTrunk, FixedBasisLoRATrunk, anchored_harmonic heads, v3 safetensors WD + Reflow
├── substrate/  # Track G Direct-on-Ghost execution: ActionTypedSheafExecutor, SheafHopfieldSubstrate, GeometricAttachmentBoundary, GhostSubstrateTrunkModel
├── runtime/    # Device resolution (--device auto), bf16 precision guardrails (fp32 geometry/SVD/OOD), atomic .safetensors resume
└── viz/        # Reproducible PNG plots & single-file HTML report generators (strictly isolated from torch/worlds; incl. w6_lora_wd_viewer)
experiments/    # Reproducible end-to-end experiment scripts (exp01 .. exp16)
notebooks/      # 1-click Google Colab notebooks (exp08, exp11, exp12, exp13, exp15, exp16)
docs/           # Architecture invariants, upgrade/research roadmaps, Colab runbook, and curated figures
tests/          # 502 pytest tests (470 fast / 32 slow; AST INV-1 isolation, OFAT wiring, extreme-scale finite checks, and viewer QA)
```

Core design invariants (detailed in [`docs/architecture.md`](docs/architecture.md)):
- **`INV-1` Strict Layer Isolation**: `src/ghost/core/` depends solely on the Python stdlib and `numpy`; `src/ghost/viz/` never imports `torch`, `scipy`, `pickle`, or `ghost.worlds` (enforced via AST static analysis in `tests/`).
- **`INV-4` Mandatory Null Calibration**: Raw global similarity (e.g., uncalibrated CKA) is never used to claim Ghost convergence; permutation-null statistics are required fields on `GhostGraph`.
- **Rewired-Null Causal Controls & 2-Axis OOD**: Because random node permutation is a graph isomorphism, causal reverse-projection claims are always tested against degree-preserving edge-rewired nulls (`src/ghost/genesis/null_graphs.py`), and unknown worlds are separated from broken noise via 2-axis OOD + Cauchy-stabilized intrinsic significance.

---

## 日本語ガイド / Japanese Research Notes

Project Ghost の全フェーズ（v0.8.0 / Step 3B・World #6 & Phase G-0.5）の詳細な実験記録・設計判断・考察は、以下のドキュメントおよび note 連載記事で公開しています。

- **全体ロードマップ・現在地**: [`docs/roadmap.md`](docs/roadmap.md)
- **修正・アプデロードマップ（Phase U-1 〜 U-3 完了ログ）**: [`docs/upgrade_roadmap.md`](docs/upgrade_roadmap.md)
- **研究長期ロードマップ（Ghost Atlas・合成・3 層審判仮設計）**: [`docs/research_longterm_roadmap.md`](docs/research_longterm_roadmap.md)
- **アーキテクチャ不変条件・実験ガバナンス規則 (`R-1..R-7`)**: [`docs/architecture.md`](docs/architecture.md)
- **逆射影 (`genesis/`) 設計ドキュメント**: [`src/ghost/genesis/README.md`](src/ghost/genesis/README.md)
- **長期構想メモ（横軸×縦軸・未知トポロジー探索）**: [`docs/future_vision_ghost_exploration.md`](docs/future_vision_ghost_exploration.md)

### note 連載（全 6 回・Phase 1〜4）
1. [記事 1（Phase 1 前編）: 非線形単振り子における 3 モダリティ Ghost 抽出](https://note.com/rrsnaka0112/n/n3830af5715b8)
2. [記事 2（Phase 1 後編 / M4.5）: 密度バイアス自己反証と置換ヌル校正の監査](https://note.com/rrsnaka0112/n/n8118d908e22c)
3. [記事 3（Phase 2）: ローレンツ・ストレンジアトラクタ検証と 2 宇宙比較](https://note.com/rrsnaka0112/n/n41086afe6556)
4. [記事 4（Phase 3 完全版 / M7A〜M7C-3）: ラベルレス逆射影と連続物理パラメータ 0 勾配 Weight Diffusion](https://note.com/rrsnaka0112/n/nee347911a48b)
5. [記事 5（Phase 4 前編 / M8A〜M8B）: 離散モジュラー算術 $\mathbb{Z}_{59}$ における Grokking 相転移と $S^1$ Ghost](https://note.com/rrsnaka0112/n/n7931bcc803a9)
6. [記事 6（Phase 4 後編 / M8C）: 厳格 LOMO・完全ラベルレス彫刻による 0-Step 瞬時汎化と `wd = 0` Grokking](https://note.com/rrsnaka0112/n/n363e7ff460c4)

---

## Citation & License

Released under the [MIT License](LICENSE). Theoretical foundation: Gröger et al., *"The Aristotelian Representation Hypothesis"* (ICML 2026). If you build on Project Ghost, please cite this repository.

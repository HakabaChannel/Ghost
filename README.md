# Project Ghost

**Aristotelian Local-Neighborhood Consensus Manifolds ("Ghosts") & Labelless Cross-Modal Reverse Projection ("Genesis")**

[![Release: v0.6.0](https://img.shields.io/badge/release-v0.6.0-blueviolet.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Tests: 368 passing](https://img.shields.io/badge/tests-368%20passing-brightgreen.svg)](tests/)
[![Runtime: CPU + Colab GPU](https://img.shields.io/badge/runtime-CPU%20%2B%20Colab%20GPU%20(bf16)-orange.svg)](#quickstart-cpu--colab-gpu)
[![Open exp12 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp12_u3_5world_wd_colab.ipynb)

**Project Ghost** is an independent research codebase testing the **Aristotelian Representation Hypothesis** (Gröger et al., ICML 2026): when heterogeneous neural networks ("**Bodies**") learn the same underlying domain through completely different input modalities and architectures, do they converge on a shared **local-neighborhood manifold** ("**Ghost**")—and can that Ghost be **transplanted back** into another architecture **without labels**?

Across **5 structurally distinct worlds** (Nonlinear Pendulum $S^1$, Chaotic Lorenz Attractor, Discrete Modular Addition $\mathbb{Z}_{59}$, Branching Maze Shortest-Path, and Hierarchical Dyck-$k$ / DFA Grammars), Project Ghost demonstrates:
1. **Cross-Modal Consensus Ghosts** calibrated against permutation nulls (`src/ghost/core/` — pure Python + NumPy, zero ML framework dependencies).
2. **Zero-Label Instant Grokking (Phase 4 / M8C-3)**: Transplanting a Leave-One-Modality-Out (LOMO) 3-view Consensus Ghost into a stuck memorizing network (`weight_decay = 0.0`) yields **95.5% (MLP)** and **100.0% (Transformer)** 0-step frozen linear probe accuracy—and triggers Grokking **without weight decay** in 100–300 fine-tuning steps.
3. **Zero-Drift 2-Axis OOD Frontier Detection (R-2 World #4–#5 / Phase U-2.5)**: Cluster-independent scaling expands a 3-world Atlas to 5 worlds with **zero threshold drift (`Δ = 0.0000`)**, **33.95×–35.10×** fast Axis-1 filtering, Dyck depth phase transition (`Spearman ρ = +0.900`), and Cauchy M-estimator stabilization on Axis-2 integer-diameter quantization (`136.13 → 1.30`, `76/76` broken-noise rejection).
4. **5-World Unified Fixed-Basis LoRA Weight Diffusion & 1-Step Reflow (`v0.6.0` / Phase U-3)**: A single frozen `CanonicalTransformerBackbone` + `FixedBasisLoRATrunk` (`rank = 32`, `50,176` params) + `norm_decoupled_group` diffusion model wins **20/20 causal controls across all 5 worlds**, lifts minority-world SVD retention from **9.94% → 91.09%**, and distills via Reflow to **1-step (`1.58 ms`, `109.50×` pure-ODE speedup, `96.03%` retention)** and **4-step (`101.02%` retention, exceeding the 40-step teacher)**.

---

## Highlight Result 1: 5-World Unified Fixed-Basis LoRA Weight Diffusion & 1-Step Reflow (`v0.6.0` / Phase U-3)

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

## Highlight Result 2: Zero-Label Instant Grokking (Phase 4 / M8C-3)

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

## Highlight Result 3: Zero-Drift 2-Axis OOD Frontier Detection (R-2 World #4–#5 & Phase U-2.5)

Adding new worlds to a Ghost Atlas requires distinguishing **genuine unknown topologies (Q-II Unknown Frontier)** from **broken/rewired noise (Q-III Broken Noise)** without drifting existing world thresholds. Using `TwoAxisOODDetector` (`score_axis1()` fast filter + `score_axis2()` unbiased LOO rewired-null significance + `scaling_mode="cluster_independent"`), we expanded from 3 worlds → **World #4 (Maze, `exp10`)** → **World #5 (Dyck-$k$/DFA, `exp11`)**:

![4-World to 5-World Atlas Expansion, Fault Closure and Zero-Drift Verification](docs/assets/exp11_four_to_five_world_fault_closure.png)

- **Zero-drift expansion (`3W → 4W → 5W`)**: Adding Maze and Dyck clusters induces **`max |Δ| = 0.0000`** drift on existing cluster thresholds and retains **6/6 (100%)** known 3W holdouts while closing deep unseen Dyck frontier holdouts (`holdout_dyck_k2_d8: 1.489 → 0.469`, `holdout_dyck_k3_d6: 1.324 → 0.496`).
- **Separated Axis-1 fast filter**: `score_axis1()` achieves **`33.95×–35.10×`** mean latency reduction over full 2-axis evaluation.
- **Depth phase transition (`exp11`)**: Across `D = 4..8`, 3-body consensus Ghosts (Transformer / GRU / PairCNN, `54/54` passing `min exact_match = 0.9325`) transition monotonically from known (`D=4,5`: `0.810, 0.871`) to unknown frontier (`D=6,7,8`: `1.302, 1.010, 1.688`, **`Spearman ρ = +0.900`**).
- **Axis-2 quantization fix (`Batch U2.5-C`)**: The single broken-noise leak visible in Panel A (`known_3w_modular_4__degree_preserving`, `struct_z = 136.13` caused by integer diameter `3` vs `4` across 25 nulls) was resolved via a Cauchy/Lorentzian M-estimator (`axis2_cauchy_scale = 1.5`), compressing the leak **`136.13 → 1.30`** (`104×`) with **76/76 (100%)** local broken-noise rejection and **38/38 (100%)** real-structure retention (minimum `z = 15.10`).

---

## Highlight Result 4: Unified 3-World MLP Weight Diffusion & OOD Gate (Phase 5A / R-1)

Prior to the Phase U-3 Fixed-Basis LoRA architecture, [`experiments/exp09_unified_3world_wd.py`](experiments/exp09_unified_3world_wd.py) established our first cross-domain unification across Pendulum ($L$), Lorenz ($\rho$), and Modular $\mathbb{Z}_{59}$ using a fixed-shape `CanonicalMLPTrunk(128, (64, 64), 32)` (14,496 params), two-stage Hungarian weight alignment (`max_fwd_diff = 1.22e-4`), and `safetensors` serialization (`max_abs_diff = 0.0`).

![Unified 3-World Causal Comparison](docs/assets/exp09_three_world_causal_comparison.png)

![Condition PCA and Aligned Weight SVD Manifolds](docs/assets/exp09_condition_and_weight_manifolds.png)

- Beat Rewired/Swapped/Random on `frozen_probe` and `holdout_R² / F_top5` across all 3 worlds (Pendulum `probe_R²=0.9999, holdout_R²=0.8719`; Lorenz `0.9997 / 0.7023`; Modular `probe_acc=0.2855, F_top5=0.7326`), passing **10/11** pre-registered gates (`PARTIAL_OR_PIVOT_REVIEW`: `lorenz.ref_ghost` was non-monotonic even for `supervised_oracle`).
- Established the `cond_ood_decay_scale` OFAT invariant: in-domain bit-invariance (`Δ = 0.0000`) with full OOD attenuation (`ood_gate = 0.0000`) on Rewired Nulls (`raw_rms = 8.44–9.35`).

---

## Full Phase 1–5 (`v0.6.0`) Progression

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

---

## Quickstart (CPU & Colab GPU)

All unit/contract tests and `--quick` experiments run locally on a standard CPU; full multi-world training (`exp11`, `exp12`) also supports automatic `--device auto --bf16 --resume` with atomic `.safetensors` checkpoints on Colab GPU.

```bash
# 1. Clone and install (core + PyTorch bodies + safetensors + matplotlib viz + pytest-xdist)
git clone https://github.com/HakabaChannel/Ghost.git
cd Ghost
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[all,dev]"

# 2. 2-Tier Verification Suite (368 tests total)
pytest -q -m "not slow" -n auto --dist loadfile   # Fast contract, math, AST & viewer loop
pytest -q -n auto --dist loadfile                 # Full suite (368 passed, including slow E2E)

# 3. Fast CPU verification of key experiments
python experiments/exp08_instant_grokking.py --quick
python experiments/exp11_dyck_ood.py --quick
python experiments/exp12_u3_5world_wd.py --quick

# 4. Full Phase U-3 5-World LoRA Weight Diffusion + Reflow (GPU recommended, atomic resume)
python experiments/exp12_u3_5world_wd.py --device auto --bf16 --resume --output-dir artifacts/exp12_u3_5world_wd

# 5. Read-only re-rendering of PNGs + report.html from an existing summary.json
python experiments/exp12_u3_5world_wd.py --render-only --output-dir artifacts/exp12_u3_5world_wd
```

Colab 1-click notebooks are provided in [`notebooks/`](notebooks/):
- [`exp12_u3_5world_wd_colab.ipynb`](notebooks/exp12_u3_5world_wd_colab.ipynb) — Phase U-3 5-World Fixed-Basis LoRA Weight Diffusion & Reflow
- [`exp11_dyck_ood_colab.ipynb`](notebooks/exp11_dyck_ood_colab.ipynb) — R-2 World #5 Dyck-$k$ / DFA 4W→5W OOD Expansion
- [`exp08_instant_grokking_colab.ipynb`](notebooks/exp08_instant_grokking_colab.ipynb) — Phase 4B Zero-Label Instant Grokking (CPU)

---

## Repository Architecture

```text
src/ghost/
├── core/       # Pure Python + NumPy ONLY (INV-1: zero torch/sklearn/downstream imports)
│   ├── types.py             # Frozen data contracts (AnchorSet, LocalChart, GhostGraph, GhostAtlas, BodySpec)
│   ├── knn.py               # k-NN local neighborhood chart extraction
│   ├── null_calibration.py  # Permutation-null calibration removing width/depth bias
│   └── consensus.py         # Reliability-weighted calibrated consensus Ghost & GhostAtlas builder
├── worlds/     # 5 Worlds: Pendulum (S^1), Lorenz (chaos), Modular (Z_p), Maze (tree/loops), Dyck-k / DFA
├── bodies/     # Numeric/One-Hot/Binary MLP, Vision/1D/Pair CNN, GRU, Transformer
├── eval/       # Spectral/geodesic fingerprints, layer selector, Pareto, 2-Axis OOD detector (Cauchy + cluster-independent)
├── genesis/    # Soft-Normalized Cosine sculpting, Rewired Nulls, CanonicalMLPTrunk, FixedBasisLoRATrunk, v3 safetensors WD + Reflow
├── runtime/    # Device resolution (--device auto), bf16 precision guardrails (fp32 geometry/SVD/OOD), atomic .safetensors resume
└── viz/        # Reproducible PNG plots & single-file HTML report generators (strictly isolated from torch/worlds)
experiments/    # Reproducible end-to-end experiment scripts (exp01 .. exp12)
notebooks/      # 1-click Google Colab notebooks (exp08, exp11, exp12)
docs/           # Architecture invariants, upgrade/research roadmaps, and curated figures
tests/          # 368 pytest tests (including AST INV-1 isolation, OFAT wiring, extreme-scale finite checks, and viewer QA)
```

Core design invariants (detailed in [`docs/architecture.md`](docs/architecture.md)):
- **`INV-1` Strict Layer Isolation**: `src/ghost/core/` depends solely on the Python stdlib and `numpy`; `src/ghost/viz/` never imports `torch`, `scipy`, `pickle`, or `ghost.worlds` (enforced via AST static analysis in `tests/`).
- **`INV-4` Mandatory Null Calibration**: Raw global similarity (e.g., uncalibrated CKA) is never used to claim Ghost convergence; permutation-null statistics are required fields on `GhostGraph`.
- **Rewired-Null Causal Controls & 2-Axis OOD**: Because random node permutation is a graph isomorphism, causal reverse-projection claims are always tested against degree-preserving edge-rewired nulls (`src/ghost/genesis/null_graphs.py`), and unknown worlds are separated from broken noise via 2-axis OOD + Cauchy-stabilized intrinsic significance.

---

## 日本語ガイド / Japanese Research Notes

Project Ghost の全フェーズ（Phase 1〜5 / U-3）の詳細な実験記録・設計判断・考察は、以下のドキュメントおよび note 連載記事で公開しています。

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

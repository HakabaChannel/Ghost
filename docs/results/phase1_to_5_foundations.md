# `Phase 1–5 (exp01–exp11)` Foundations: Consensus Ghosts, Instant Grokking, 3W MLP-WD & Zero-Drift 2-Axis OOD

[← Back to Results Index](README.md) · [Main README](../../README.md) · [exp08 Colab](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp08_instant_grokking_colab.ipynb) · [exp11 Colab](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp11_dyck_ood_colab.ipynb)

![Three-World Ghost Atlas](../assets/exp07_three_world_atlas.png)

---

## Zero-Label Instant Grokking (Phase 4 / M8C-3)

In [`experiments/exp08_instant_grokking.py`](../../experiments/exp08_instant_grokking.py), we take a student network stuck in pure memorization on modular addition $(a + b) \bmod 59$ (`train_acc = 100%`, `val_acc ≈ 0–6%`, `weight_decay = 0.0`). We extract a 3-view Consensus Ghost from **other architectures only** (Leave-One-Modality-Out: e.g., 2× One-Hot MLP + Binary MLP → Transformer, or 2× Transformer + Binary MLP → One-Hot MLP) on **1,600 unlabeled anchors** strictly disjoint from both `train` (1,392) and `holdout_val` (489).

We then sculpt only the student's upstream representation using **Soft-Normalized Cosine contrastive graph sculpting** (`soft_norm_c = 0.5`, `wd = 2.0`, `betas = (0.9, 0.98)`, **zero labels, zero teacher logits**), and evaluate:
1. **0-Step Frozen Linear Probe** on unseen `holdout_val`.
2. **Continuation Fine-Tuning** with both `wd > 0` and **`wd = 0.0`**, controlled against a **degree-preserving Rewired Null Ghost** subjected to the exact same sculpting optimizer and L2 norm shrinkage.

![Instant Grokking Curves](../assets/exp08_instant_grokking_curves.png)

![Frozen Probe and Speedup Controls](../assets/exp08_frozen_probe_and_speedup.png)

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

## Zero-Drift 2-Axis OOD Frontier Detection (R-2 World #4–#5 & Phase U-2.5)

Adding new worlds to a Ghost Atlas requires distinguishing **genuine unknown topologies (Q-II Unknown Frontier)** from **broken/rewired noise (Q-III Broken Noise)** without drifting existing world thresholds. Using `TwoAxisOODDetector` (`score_axis1()` fast filter + `score_axis2()` unbiased LOO rewired-null significance + `scaling_mode="cluster_independent"`), we expanded from 3 worlds → **World #4 (Maze, [`exp10`](../../experiments/exp10_maze_ood_and_4world.py))** → **World #5 (Dyck-$k$/DFA, [`exp11`](../../experiments/exp11_dyck_ood.py))**:

![4-World to 5-World Atlas Expansion, Fault Closure and Zero-Drift Verification](../assets/exp11_four_to_five_world_fault_closure.png)

- **Zero-drift expansion (`3W → 4W → 5W`)**: Adding Maze and Dyck clusters induces **`max |Δ| = 0.0000`** drift on existing cluster thresholds and retains **6/6 (100%)** known 3W holdouts while closing deep unseen Dyck frontier holdouts (`holdout_dyck_k2_d8: 1.489 → 0.469`, `holdout_dyck_k3_d6: 1.324 → 0.496`).
- **Separated Axis-1 fast filter**: `score_axis1()` achieves **`33.95×–35.10×`** mean latency reduction over full 2-axis evaluation.
- **Depth phase transition (`exp11`)**: Across `D = 4..8`, 3-body consensus Ghosts (Transformer / GRU / PairCNN, `54/54` passing `min exact_match = 0.9325`) transition monotonically from known (`D=4,5`: `0.810, 0.871`) to unknown frontier (`D=6,7,8`: `1.302, 1.010, 1.688`, **`Spearman ρ = +0.900`**).
- **Axis-2 quantization fix (`Batch U2.5-C` / [`exp10b`](../../experiments/exp10b_u25_ood_audit.py))**: The single broken-noise leak visible in Panel A (`known_3w_modular_4__degree_preserving`, `struct_z = 136.13` caused by integer diameter `3` vs `4` across 25 nulls) was resolved via a Cauchy/Lorentzian M-estimator (`axis2_cauchy_scale = 1.5`), compressing the leak **`136.13 → 1.30`** (`104×`) with **76/76 (100%)** local broken-noise rejection and **38/38 (100%)** real-structure retention (minimum `z = 15.10`).

---

## Unified 3-World MLP Weight Diffusion & OOD Gate (Phase 5A / R-1)

Prior to the Phase U-3 Fixed-Basis LoRA architecture, [`experiments/exp09_unified_3world_wd.py`](../../experiments/exp09_unified_3world_wd.py) established our first cross-domain unification across Pendulum ($L$), Lorenz ($\rho$), and Modular $\mathbb{Z}_{59}$ using a fixed-shape `CanonicalMLPTrunk(128, (64, 64), 32)` (14,496 params), two-stage Hungarian weight alignment (`max_fwd_diff = 1.22e-4`), and `safetensors` serialization (`max_abs_diff = 0.0`).

![Unified 3-World Causal Comparison](../assets/exp09_three_world_causal_comparison.png)

![Condition PCA and Aligned Weight SVD Manifolds](../assets/exp09_condition_and_weight_manifolds.png)

- Beat Rewired/Swapped/Random on `frozen_probe` and `holdout_R² / F_top5` across all 3 worlds (Pendulum `probe_R²=0.9999, holdout_R²=0.8719`; Lorenz `0.9997 / 0.7023`; Modular `probe_acc=0.2855, F_top5=0.7326`), passing **10/11** pre-registered gates (`PARTIAL_OR_PIVOT_REVIEW`: `lorenz.ref_ghost` was non-monotonic even for `supervised_oracle`).
- Established the `cond_ood_decay_scale` OFAT invariant: in-domain bit-invariance (`Δ = 0.0000`) with full OOD attenuation (`ood_gate = 0.0000`) on Rewired Nulls (`raw_rms = 8.44–9.35`).

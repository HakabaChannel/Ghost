# `Phase U-3 & U-3.5 (exp12 / exp13)` 5-World Fixed-Basis LoRA-WD, Anchored Harmonic Heads & 2-Stage Rocket

[← Back to Results Index](README.md) · [Main README](../../README.md) · [exp13 Colab](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp13_u35_anchored_rocket_colab.ipynb) · [exp12 Colab](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp12_u3_5world_wd_colab.ipynb)

---

## Phase U-3.5: Anchored Harmonic Heads & 2-Stage Rocket (`PASS 6/6`)

In [`experiments/exp13_u35_anchored_rocket.py`](../../experiments/exp13_u35_anchored_rocket.py), we resolve the $GL(32)$ rotational gauge gap identified in `exp12` by freezing an `anchored_harmonic` output head with the shape-ratio scaling rule (`2.0 if output_dim > latent_dim else 1.0`, so `modular` uses `2.0` and others `1.0`) and testing a **2-stage rocket** (Reflow init → labelless sculpting or 100-step supervised TTT):

![Phase U-3.5 0-Grad Direct Plug-In Causal Control and Reflow 1-4 Step Pareto](../assets/exp13_causal_direct_and_reflow_pareto.png)

![Phase U-3.5 Stage 4 Track 2B Supervised Rocket Curves](../assets/exp13_track2b_supervised_rocket_curves.png)

- **0-Grad Direct Plug-In & Head Basis OFAT (`U35B-G3`)**: `anchored_harmonic` wins **20/20** on Direct plug-in **and** **20/20** on Probe, raising 5W matched `direct_metric` from **`-0.2997` (`exp12` free head) → `+0.5375`** (`ofat_free_head: -0.3885 (7/20)`, `ofat_anchored_qr: +0.5093 (18/20, Modular Solo 0.098)`, `ofat_anchored_harmonic: +0.5032 (20/20, Modular Solo 0.999)`).
- **Reflow 1–4 Step Distillation (`U35B-G4`)**: Relative to the 40-step teacher (`190.82 ms`, Direct `0.5375`, Probe `0.6209`), **1-step Reflow** runs in **`1.69 ms` (`112.69×` pure-ODE speedup)** at **`98.5%` Direct (`0.5295`) / `98.2%` Probe (`0.6100`)**, **2-step** hits **`6.01 ms` (`31.73×`)** at **`104.2%` Direct (`0.5601`)**, and **4-step** hits **`15.23 ms` (`12.53×`)** at **`109.4%` Direct (`0.5879`)**.
- **2-Stage Rocket (`U35B-G5 / G6`)**: In **Track 2A** (labelless sculpting), setting `latent_anchor_weight = 2.0` cuts regression Direct drop by **`90.5%`** (`0.7768 → 0.0740`, 5W drift RMS `1.019 → 0.393`) while improving Modular Direct (`+0.038`) / Probe (`+0.058`) and Dyck Probe (`+0.198`). In **Track 2B** (`100`-step supervised TTT from `reflow_4step_matched`), the Rocket beats matched-L2 random and rewired controls in **5/5** universes: **Modular `0.262 → 0.930`** (`F_top5: 0.128 → 0.472`), **Dyck `0.019 → 0.521`**, **Maze `0.812 → 0.945`**, **Lorenz `0.910 → 0.996`**, **Pendulum `0.992 → 0.999`**.

---

## Phase U-3: 5-World Unified Fixed-Basis LoRA Weight Diffusion & 1-Step Reflow (`v0.6.0`)

In [`experiments/exp12_u3_5world_wd.py`](../../experiments/exp12_u3_5world_wd.py), we unify all **5 structurally incompatible worlds**—continuous integrable (**Pendulum**), chaotic (**Lorenz**), discrete abelian group (**Modular** $\mathbb{Z}_{59}$), branching graph (**Maze**), and hierarchical stack grammar (**Dyck-2**)—into a **single Weight Diffusion model** over a shared frozen `CanonicalTransformerBackbone` (`d_model=64, n_blocks=3, latent_dim=32, base_init_scale=0.1`) and fixed-orthogonal-basis `FixedBasisLoRATrunk` ($\Delta W = B A$, fixed $A$, diffused $B$; `rank=32`, `50,176` params across 13 layer groups, 90-D Ghost conditioning, `v3 safetensors` exact roundtrip `max_abs_diff = 0.0`).

![5-World 0-Grad Causal Evaluation and Probe vs Direct OutputHead Gap](../assets/exp12_five_world_causal_and_gap.jpg)

![Raw LoRA Scale Balance and norm_decoupled_group OFAT](../assets/exp12_norm_decoupled_ofat.jpg)

![Reflow Distillation Pareto Frontier and Per-Universe Retention](../assets/exp12_reflow_pareto_and_retention.jpg)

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
> - **\*`probe` vs `direct_metric` $GL(32)$ rotational gauge gap**: While generated 0-grad LoRA trunks encode valid, causally separated representations (5W frozen linear probe `0.6237`), plugging them directly into an unaligned reference `OutputHead` yields `-0.2997` because independently trained trunks carry unconstrained $GL(32)$ latent-basis rotations. Resolved in **Phase U-3.5** above via `anchored_harmonic` fixed heads (`-0.2997 → +0.5375`).
> - Additional OFAT diagnostics (Clamped CFG sweep & OOD gate attenuation) are archived in [`docs/assets/exp12_cfg_and_ood_ofat.jpg`](../assets/exp12_cfg_and_ood_ofat.jpg).

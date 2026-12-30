# `exp17b` & `exp17c` — Real-LLM Ghost Readout Falsification & Zero-Shot Cross-Architecture Sheaf Transfer (`STRONG_GO 4/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [`exp17` Microscope Report](exp17_llm_microscope.md)

Reusing the **108 frozen Stage 1 `float32` activation shards** from [`exp17`](exp17_llm_microscope.md) (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf` × `36` scenarios, **zero additional GPU runs**, pure-NumPy local CPU), we test how internal geometric structure ("background radiation") in heterogeneous LLMs can be read out and transferred across architectures—specifically contrasting **static undirected kNN graph smoothing (`exp17b`, falsified)** against **lexical-free orthogonal Sheaf operator transfer (`exp17c`, `STRONG_GO 4/5`)**.

---

## 1. `exp17b` — Static kNN Smoothing Falsification & Sheaf Discovery (`PARTIAL_GO 2/5`)

Script: [`experiments/exp17b_ghost_projection_pilot.py`](../../experiments/exp17b_ghost_projection_pilot.py) · Engine: [`src/ghost/probe/projection.py`](../../src/ghost/probe/projection.py) · Viewer: [`src/ghost/viz/exp17b_projection_viewer.py`](../../src/ghost/viz/exp17b_projection_viewer.py)

![exp17b Depth Readout Gap Across Pools and Bodies](../assets/exp17b_pillar1_depth_readout_gap.png)

![exp17b Pillar 4 Sheaf Action Generalization and E17B-G1..G5 Gates](../assets/exp17b_pillar4_sheaf_and_gates.png)

### Key Verified Results (`primary_state_normal`, `n = 16`, `0.0%` GroupKFold overlap, `runtime = 103.10 s`)

| Pillar / Gate | Metric | Observed | Pre-Registered Outcome |
| :--- | :--- | ---: | :---: |
| **Hygiene (`E17B-G1`)** | `max_group_overlap_ratio` / `min_edge_cov` | `0.0000` / `1.0000` | **PASS** |
| **Pillar 1 (`E17B-G2`)** | Ridge CV at pre-registered `d50` vs Native / `d0` (Peak at **`d75`**) | `d50 = 0.3254` (`+0.0969` vs Native `0.2285`, `+0.0855` vs `d0 0.2398`); **`d75 = 0.3861`** (`+0.1576` vs Native, `+0.1462` vs `d0`) | **FAIL** (`< 0.10` at `d50`) |
| **Pillar 2 (`E17B-G3`)** | Pure-Ghost Controlled Harmonic vs Rewired Null / Layer-0 | `0.1660` vs Null `0.1759` / Layer-0 `0.2691` (Inductive `0.1410`) | **FAIL** (Falsified) |
| **Pillar 3 (`E17B-G4`)** | Cross-Arch LOMO Spectral Smoothing (`I + λL`, `λ = 1.0`) | `0.2655` < Unprojected `0.3254` (monotonically degrades `0.3254 → 0.1965` over `λ = 0..4`) | **FAIL** (Falsified) |
| **Pillar 4 (`E17B-G5`)** | Action-Centered Orthogonal Sheaf Generalization (`u -> v`) | Normal **`0.9148`** (`NN Top-1 = 0.6530`, $R^2 = 0.7980$) > Null `0.8554` > Trans `0.8334` > Raw `-0.4244`; Corrupt **`0.4321`** (**AUROC = `1.0000`**) | **PASS** |

- **Scientific Lesson (Demotion of Static kNN Smoothing)**: On discrete state-transition domains, surface-controlled undirected kNN edges link transition-adjacent states carrying *different* target answers, violating label homophily and leaving up to `70.6%` isolated fallback nodes. Both Harmonic Label Propagation and `I + λL` LOMO smoothing are formally demoted to **Negative Controls**. Meanwhile, linear readout peaks at **`d75`** (reaching **`63.2%`** vs Native `30.4%` on `noncommutative` state tracking), and action-typed orthogonal Sheaf operators $Q_a$ achieve **AUROC = `1.0000`** normal-vs-corrupt separation.

---

## 2. `exp17c` — Zero-Shot Cross-Architecture Sheaf Operator Transfer (`STRONG_GO 4/5`)

Script: [`experiments/exp17c_sheaf_transfer_pilot.py`](../../experiments/exp17c_sheaf_transfer_pilot.py) · Core Primitives: [`src/ghost/core/sheaf.py`](../../src/ghost/core/sheaf.py) · Engine: [`src/ghost/probe/sheaf_transfer.py`](../../src/ghost/probe/sheaf_transfer.py) · Viewer: [`src/ghost/viz/exp17c_sheaf_transfer_viewer.py`](../../src/ghost/viz/exp17c_sheaf_transfer_viewer.py)

To eliminate prompt-transition (`u -> v`) lexical overlap completely, `exp17c` extracts **lexical-free State-to-State (`s2s`)** edges (`Op: none → Op: none`, `min_train_edge_coverage_s2s == 1.0` across all 4 GroupKFold splits of all 16 `primary_state_normal` scenarios) and evaluates **zero-shot cross-architecture orthogonal gauge conjugation**:

$$\widehat{Q}_a^{(A \to B)} = R_{A \to B}\, Q_a^{(A)}\, R_{A \to B}^\top$$

where $R_{A \to B} \in O(k)$ is fit **strictly on static `train_base` states** (seeing **zero target transitions**).

![exp17c Pillar 1 Lexical-Free s2s Rollout and Depth Trajectory](../assets/exp17c_pillar1_s2s_and_uv_dynamics.png)

![exp17c Pillar 2 Zero-Shot Cross-Architecture Sheaf Transfer](../assets/exp17c_pillar2_cross_arch_sheaf_transfer.png)

![exp17c Pillar 3 End-to-End Latent Sheaf Rollout Decoding](../assets/exp17c_pillar3_sheaf_rollout_decoding.png)

![exp17c Algebraic Stratification and Pre-Registered Gate Scorecard](../assets/exp17c_depth_algebra_and_gates.png)

### Verified Cross-Architecture Transfer Table (`d75%`, `primary_state_normal`, `n = 16`, `runtime = 277.28 s`)

| Pair Group (`n`) | Track | Target Self | Transfer $\widehat{Q}_a$ | Retention vs Self | Unaligned Donor | Rewired Null | Shuffled Gauge | Layer-0 Donor | Static Gauge Align (Test) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cross_family` (4, Mamba ↔ TF)** | `u -> v` | `0.9359` | `0.7291` | `77.90%` | `0.7183` | `0.7263` | `0.7252` | `0.8397` | `0.7148` |
| **`cross_family` (4, Mamba ↔ TF)** | **`s2s` 1-step** | `0.4173` | **`0.3676`** | **`88.09%`** | `0.1955` | `0.1065` | `0.1546` | `0.3368` | `0.7148` |
| **`cross_family` (4, Mamba ↔ TF)** | **`s2s` 2-step (NR)** | `0.3326` | **`0.2582`** | **`77.64%`** | `0.0863` | `0.0736` | `0.0545` | `0.2227` | `0.7148` |
| `same_family` (2, Qwen ↔ SmolLM) | `s2s` 1-step / 2-step (NR) | `0.4224` / `0.3343` | `0.3925` / `0.2862` | `92.92%` / `85.60%` | `0.2080` / `0.1041` | `0.0961` / `0.0578` | `0.1399` / `0.0538` | `0.3121` / `0.1819` | `0.8466` |

### End-to-End Latent Rollout Task Decoding (`d75%`, Strictly Unseen $u_0 \in \text{test}$)

| Slice | Horizon | Self Sheaf | Cross-Arch Transfer | Identity (No Rollout) | Rewired Null | Layer-0 Self / Trf | Native LLM | In-Fold Stalk UB* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`n = 16`)** | **1-step** | **`0.3495`** | **`0.3385`** | `0.2928` | `0.2229` | `0.3243` / `0.3006` | `0.2828` | `0.6648` |
| **Overall (`n = 16`)** | **2-step (NR)** | **`0.3069`** | **`0.2709`** | `0.2225` | `0.2248` | `0.2816` / `0.2752` | `0.2731` | `0.6700` |
| **`mamba_1p4b` (`ssm`)** | 1-step | **`0.3599`** | **`0.3496`** | `0.3066` | `0.2274` | — | `0.1978` | `0.6767` |
| `qwen25_1p5b` (`transformer`) | 1-step | `0.3465` | `0.3288` | `0.2863` | `0.2168` | — | `0.3650` | `0.6648` |
| `smollm2_1p7b` (`transformer`) | 1-step | `0.3422` | `0.3370` | `0.2855` | `0.2244` | — | `0.2856` | `0.6530` |
| `commutative` (`n = 8`) | 1-step | `0.2745` | **`0.2749`** | `0.2556` | `0.2286` | — | `0.1152` | `0.4001` |
| `noncommutative` (`n = 8`) | 1-step | **`0.4245`** | `0.4020` | `0.3299` | `0.2171` | — | `0.4503` | `0.9295` |

*\*Note: `oracle_direct_stalk_ridge_acc` (`In-Fold Stalk UB`) decodes destination stalk vectors $z_b[u_1]$ directly (which can overlap training base states for destinations $u_1 \in \text{train}$), whereas every rollout method (`Self Sheaf`, `Cross-Arch Transfer`, `Identity`, `Rewired Null`, `Layer-0`) starts strictly from held-out $u_0 \in \text{test}$ and never inspects destination activations.*

### Pre-Registered Gate Evaluation (`E17C-G1..G5` → **`STRONG_GO 4/5`**)

| Gate | Name | Status | Summary |
| :--- | :--- | :---: | :--- |
| `E17C-G1` | `leakage_and_coverage_hygiene` | **PASS** | `overlap = 0.0000`, `min_edge_cov(s2s/uv) = 1.0000 / 1.0000`, `n_prim = 16`, `all_finite = True` |
| `E17C-G2` | `s2s_lexical_free_1step_and_2step` | **PASS** | `s2s 1s = 0.4190` > `id 0.3478`, `null 0.0999`, `d0 0.3903`; `s2s 2s(NR) = 0.3331` > `id 0.1071`, `null 0.0739` |
| `E17C-G3` | `cross_arch_sheaf_transfer_uv` | **FAIL** | `uv_transfer = 0.7291` (`ret = 77.9% < 85%`) and `layer0_donor = 0.8397 > 0.7291` due to base-prompt lexical overlap |
| `E17C-G4` | `cross_arch_s2s_transfer_and_2step` | **PASS** | `s2s 1s = 0.3676` (`88.1%` ret) & `2s(NR) = 0.2582` (`77.6%` ret) beat `unaligned`, `rewired_null`, `shuffled_gauge`, and `layer0_donor` |
| `E17C-G5` | `sheaf_rollout_task_decoding` | **PASS** | `self = 0.3495` (`+0.1266` vs null) & `xarch_trf = 0.3385` (`+0.1156` vs null) beat `identity`, `rewired_null`, `layer0`, and `native = 0.2828` |

### Honest Scope Caveats
1. **Why `E17C-G3` Fails While `E17C-G4` Passes**: On prompt-transition (`u -> v`) shards, even after per-action centering, source and destination prompts share the exact base-state text prefix, inflating `Layer-0 Donor` (`0.8397`) above `d75` transfer (`0.7291`). Lexical-free `s2s` removes that confound cleanly (`G4 PASS`).
2. **Directional Alignment vs. Exact Norm Reconstruction**: In `s2s` 8D stalk space, pure orthogonal operators recover strong directional transport (`0.4190` 1-step cosine, peaking at `0.585–0.601` cross-arch on `dihedral_compass` / `register_shift`), but `s2s` NN Top-1 (`0.1582`) and $R^2$ (`-0.1692`) show that unscaled orthogonal rotations do not yet capture per-state radial norms or higher-order residuals.
3. **Commutator Noise Floor**: `s2s` commutator Frobenius norms (`comm = 0.7375` vs `noncomm = 0.7429`) are dominated by finite-sample 8D SVD projection noise and do not separate abelian from non-abelian domains on their own.
4. **Library Promotion**: Following `STRONG_GO`, `fit_orthogonal_gauge`, `conjugate_sheaf_operators`, and `fit_action_sheaf_operators` are promoted into [`src/ghost/core/sheaf.py`](../../src/ghost/core/sheaf.py) (exported via `ghost.core`).

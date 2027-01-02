# `exp17b` & `exp17c` — Real-LLM Ghost Readout Falsification & Zero-Shot Cross-Architecture Action-Typed Orthogonal Transfer (`STRONG_GO 4/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [`exp17` Microscope Report](exp17_llm_microscope.md)

Reusing the **108 frozen Stage 1 `float32` activation shards** from [`exp17`](exp17_llm_microscope.md) (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf` × `36` scenarios, **zero additional GPU runs**, pure-NumPy local CPU), we test how internal geometric structure in heterogeneous LLMs can be read out and transported across architectures—contrasting **static undirected kNN graph smoothing (`exp17b`, falsified)** against **lexical-free action-typed orthogonal transport (`exp17c`, `STRONG_GO 4/5`)**.

> **Terminology & Exploratory Scope Note**: Mathematically, `exp17c` instantiates **action-typed orthogonal transport / a discrete $O(k)$-connection** $(Q_a \in O(k), R \in O(k))$ inspired by cellular sheaves (without fitting full cellular sheaf cohomology $H^0, H^1$). The `d75` readout depth and `k = 8` stalk dimension were selected and evaluated on the same 108 frozen `seed=17000` shards and are therefore **exploratory (Adaptive Data Analysis, ADA)** findings awaiting independent held-out scenario/seed confirmation.

---

## 1. `exp17b` — Static kNN Smoothing Falsification & Readout Peak (`PARTIAL_GO 2/5`)

Script: [`experiments/exp17b_ghost_projection_pilot.py`](../../experiments/exp17b_ghost_projection_pilot.py) · Engine: [`src/ghost/probe/projection.py`](../../src/ghost/probe/projection.py) · Viewer: [`src/ghost/viz/exp17b_projection_viewer.py`](../../src/ghost/viz/exp17b_projection_viewer.py)

![exp17b Depth Readout Gap Across Pools and Bodies](../assets/exp17b_pillar1_depth_readout_gap.png)

![exp17b Pillar 4 Sheaf Action Generalization and E17B-G1..G5 Gates](../assets/exp17b_pillar4_sheaf_and_gates.png)

### Key Verified Results (`primary_state_normal`, `n = 16`, `0.0%` GroupKFold overlap, `runtime = 103.10 s`)

| Pillar / Gate | Metric | Observed | Pre-Registered Outcome |
| :--- | :--- | ---: | :---: |
| **Hygiene (`E17B-G1`)** | `max_group_overlap_ratio` / `min_edge_cov` | `0.0000` / `1.0000` | **PASS** |
| **Pillar 1 (`E17B-G2`)** | Ridge CV at pre-registered `d50` vs Native / `d0` (Exploratory peak at **`d75`**) | `d50 = 0.3254` (`+0.0969` vs Native `0.2285`, `+0.0855` vs `d0 0.2398`); **`d75 = 0.3861`** (`+0.1576` vs Native, `+0.1462` vs `d0`) | **FAIL** (`< 0.10` at `d50`) |
| **Pillar 2 (`E17B-G3`)** | Pure-Ghost Controlled Harmonic vs Rewired Null / Layer-0 | `0.1660` vs Null `0.1759` / Layer-0 `0.2691` (Inductive `0.1410`) | **FAIL** (Falsified) |
| **Pillar 3 (`E17B-G4`)** | Cross-Arch LOMO Spectral Smoothing (`I + λL`, `λ = 1.0`) | `0.2655` < Unprojected `0.3254` (monotonically degrades `0.3254 → 0.1965` over `λ = 0..4`) | **FAIL** (Falsified) |
| **Pillar 4 (`E17B-G5`)** | Action-Centered Orthogonal Transport (`u -> v` prompt transitions) | Normal `0.9148` vs Corrupt `0.4321` (**later exposed as lexical-overlap confounded in `exp17c` `E17C-G3 FAIL`**) | **PASS** *(Confounded by `u -> v` overlap)* |

- **Scientific Lesson (Demotion of Static kNN Smoothing & Discovery of `u -> v` Confound)**: On discrete state-transition domains, surface-controlled undirected kNN edges link transition-adjacent states carrying *different* target answers, violating label homophily and leaving up to `70.6%` isolated fallback nodes. Both Harmonic Label Propagation and `I + λL` LOMO smoothing are formally demoted to **Negative Controls**. Linear readout peaks at **`d75`** (`63.15%` Ridge vs `30.44%` Native on `noncommutative`, `14.06%` vs `15.26%` on `commutative`). Furthermore, the `E17B-G5` `u -> v` `AUROC = 1.0000` result is **not** independent positive proof: `exp17c` subsequently showed that `u -> v` prompt transitions leak shared base-prompt prefixes (`E17C-G3 FAIL`).

---

## 2. `exp17c` — Zero-Shot Cross-Architecture Action-Typed Orthogonal Transfer (`STRONG_GO 4/5`)

Script: [`experiments/exp17c_sheaf_transfer_pilot.py`](../../experiments/exp17c_sheaf_transfer_pilot.py) · Core Primitives: [`src/ghost/core/sheaf.py`](../../src/ghost/core/sheaf.py) · Engine: [`src/ghost/probe/sheaf_transfer.py`](../../src/ghost/probe/sheaf_transfer.py) · Viewer: [`src/ghost/viz/exp17c_sheaf_transfer_viewer.py`](../../src/ghost/viz/exp17c_sheaf_transfer_viewer.py)

To eliminate prompt-transition (`u -> v`) lexical overlap completely, `exp17c` extracts **lexical-free State-to-State (`s2s`)** edges (`Op: none → Op: none`, `min_train_edge_coverage_s2s == 1.0` across all 4 GroupKFold splits of all 16 `primary_state_normal` scenarios) and evaluates **zero-shot cross-architecture orthogonal gauge conjugation**:

$$\widehat{Q}_a^{(A \to B)} = R_{A \to B}\, Q_a^{(A)}\, R_{A \to B}^\top$$

where $R_{A \to B} \in O(k)$ is fit **strictly on static `train_base` states** (seeing **zero target transitions**).

![exp17c Pillar 1 Lexical-Free s2s Rollout and Depth Trajectory](../assets/exp17c_pillar1_s2s_and_uv_dynamics.png)

![exp17c Pillar 2 Zero-Shot Cross-Architecture Sheaf Transfer](../assets/exp17c_pillar2_cross_arch_sheaf_transfer.png)

![exp17c Pillar 3 End-to-End Latent Sheaf Rollout Decoding](../assets/exp17c_pillar3_sheaf_rollout_decoding.png)

![exp17c Algebraic Stratification and Pre-Registered Gate Scorecard](../assets/exp17c_depth_algebra_and_gates.png)

### Verified Cross-Architecture Transfer Table (`d75%`, `primary_state_normal`, `n = 16`, `k = 8`, `runtime = 277.28 s`)

| Pair Group (`n`) | Track | Target Self | Transfer $\widehat{Q}_a$ | Retention vs Self | Unaligned Donor | Rewired Null | Shuffled Gauge | Layer-0 Donor | Static Gauge Align (Test) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cross_family` (4, Mamba ↔ TF)** | `u -> v` | `0.9359` | `0.7291` | `77.90%` | `0.7183` | `0.7263` | `0.7252` | **`0.8397`** | `0.7148` |
| **`cross_family` (4, Mamba ↔ TF)** | **`s2s` 1-step** | `0.4173` | **`0.3676`** | **`88.09%`** | `0.1955` | `0.1065` | `0.1546` | `0.3368` | `0.7148` |
| **`cross_family` (4, Mamba ↔ TF)** | **`s2s` 2-step (NR)** | `0.3326` | **`0.2582`** | **`77.64%`** | `0.0863` | `0.0736` | `0.0545` | `0.2227` | `0.7148` |
| `same_family` (2, Qwen ↔ SmolLM) | `s2s` 1-step / 2-step (NR) | `0.4224` / `0.3343` | `0.3925` / `0.2862` | `92.92%` / `85.60%` | `0.2080` / `0.1041` | `0.0961` / `0.0578` | `0.1399` / `0.0538` | `0.3121` / `0.1819` | `0.8466` |

---

## 3. Rank Ablation, $O(k)$ DOF Support Audit & $R^2 \approx 2\cos - 1$ Shrinkage Analysis

Phase 1+2 statistical auditing (`statistical_audit` in `summary.json`) quantifies the exact trade-off between captured subspace variance (EVR) and sample support in the `O(k)` Procrustes fit (`max_effective_rank = 23` in 4-fold CV of 32 base states; `31` overall; `mean_train_s2s_edges_per_action = 7.5547`, `min = 2.0`, `max = 18.0`):

| Rank $k$ | $k / 23$ | $O(k)$ DOF $\frac{k(k-1)}{2}$ | `support_ratio` ($\frac{7.5547}{\text{DOF}}$) | Underdet? | `EVR_mean` (Mamb / Qwen / Smol) | 1s `self_cos` / `dec` | 1s `xarch_cos` / `dec` / $R^2$ | `ret_1s` | 2s `self_cos` / `dec` | 2s `xarch_cos` / `dec` / $R^2$ | `ret_2s` |
| ---: | ---: | ---: | ---: | :---: | :--- | :--- | :--- | ---: | :--- | :--- | ---: |
| **2** | `0.087` | `1` | `7.5547` | `False` | `0.5743` (`0.496 / 0.633 / 0.594`) | `0.4171` / `0.0597` | `0.3334` / `0.0558` / `-0.2543` | `0.7992` | `0.2949` / `0.0516` | `0.1774` / `0.0472` / `-0.6066` | `0.6017` |
| **4** | `0.174` | `6` | **`1.2591`** | `False` | `0.7780` (`0.723 / 0.819 / 0.792`) | `0.3985` / `0.1027` | `0.3081` / `0.0723` / `-0.3438` | `0.7731` | `0.2975` / `0.0836` | `0.2121` / `0.0585` / `-0.5301` | `0.7129` |
| **8** | `0.348` | `28` | **`0.2698`** | `True` | `0.9241` (`0.903 / 0.942 / 0.928`) | `0.4173` / `0.1584` | `0.3676` / `0.1268` / `-0.2573` | `0.8809` | `0.3326` / `0.1363` | `0.2582` / `0.0943` / `-0.4778` | `0.7764` |
| **16** | `0.696` | `120` | **`0.0630`** | `True` | `0.9892` (`0.987 / 0.992 / 0.989`) | `0.4322` / `0.2008` | `0.4146` / `0.1835` / `-0.1807` | `0.9591` | `0.3513` / `0.2043` | `0.3090` / `0.1654` / `-0.4083` | `0.8797` |
| **23** | `1.000` | `253` | **`0.0299`** | `True` | `1.0000` (`1.000 / 1.000 / 1.000`) | `0.4350` / `0.2089` | `0.4205` / `0.1863` / `-0.1705` | `0.9666` | `0.3475` / `0.2126` | `0.3125` / `0.1722` / `-0.4075` | `0.8994` |

- **Norm-Preserving $R^2 \approx 2\cos - 1$ Identity & Scalar Shrinkage**:
  Because orthogonal maps preserve vector norms ($\|Q z\| = \|z\|$), unscaled predictions obey the exact geometric identity $R^2 \approx 2\cos - 1$ (`self 1s`: $\cos = 0.4190 \implies 2\cos-1 = -0.1620$ vs `unshrunk_R2 = -0.1692`; `xarch 1s`: $\cos = 0.3676 \implies 2\cos-1 = -0.2648$ vs `unshrunk_R2 = -0.2573`). Applying a single scalar shrinkage $\hat{y} = \alpha \widehat{Q}_a z$ leaves cosine similarity invariant (`max_abs_diff <= 2.2e-16`) while lifting $R^2$ toward $\cos^2$:
  - `cross_arch_transfer` 1-step (`k=8`): `mean_alpha = 0.6704`, $R^2$: `-0.2573 → +0.0354` (`+0.2927` gain, `shrunk_R2 > 0`); 2-step: `mean_alpha = 0.5790`, `-0.4778 → -0.0530` (`+0.4248` gain).
  - `self` 1-step (`k=8`): `mean_alpha = 0.8332`, `-0.1692 → -0.0153` (`+0.1539` gain); 2-step: `mean_alpha = 0.7409`, `-0.3495 → -0.0872` (`+0.2623` gain).

---

## 4. End-to-End Latent Rollout Task Decoding & Strict Slices (`d75%`, Unseen $u_0 \in \text{test}$)

### Aggregate & Per-Body Rollout (`all_s2s_edges` / `at_analysis_depth`)

| Slice | Horizon | Self Sheaf | Cross-Arch Transfer | Identity (No Rollout) | Rewired Null | Layer-0 Self / Trf | Native LLM | In-Fold Stalk UB* |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Overall (`n = 16`)** | **1-step** | **`0.3495`** | **`0.3385`** | `0.2928` | `0.2229` | `0.3243` / `0.3006` | `0.2828` | `0.6648` |
| **Overall (`n = 16`)** | **2-step (NR)** | **`0.3069`** | **`0.2709`** | `0.2225` | `0.2248` | `0.2816` / `0.2752` | `0.2731` | `0.6700` |
| **`mamba_1p4b` (`ssm`)** | 1-step | **`0.3599`** | **`0.3496`** | `0.3066` | `0.2274` | — | `0.1978` | `0.6767` |
| `qwen25_1p5b` (`transformer`) | 1-step | `0.3465` | `0.3288` | `0.2863` | `0.2168` | — | `0.3650` | `0.6648` |
| `smollm2_1p7b` (`transformer`) | 1-step | `0.3422` | `0.3370` | `0.2855` | `0.2244` | — | `0.2856` | `0.6530` |

### Strict Edge Slices (`pillar3_rollout_decoding.strict_slices` vs `all_s2s_edges`)

To separate true state transitions from identity-like self-loops and destination-memorization overlap (`u_1 ∈ train`), the audit decomposes rollout accuracy across strict slices:

| Slice (`pillar3_rollout_decoding`) | Algebra / Step | $n_{\text{eval}}$ ($n_{\text{uniq}}$) | Native | Oracle Ridge | Self Sheaf | Cross-Arch | Identity | Rewired Null |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_s2s_edges` | `comm` / 1s | `1404` (`468`) | `0.1132` | `0.4131` | `0.2764` | `0.2767` | `0.2543` | `0.2269` |
| `all_s2s_edges` | `comm` / 2s | `2232` (`744`) | `0.1183` | `0.3947` | `0.2375` | `0.2280` | `0.2025` | `0.2109` |
| `all_s2s_edges` | `noncomm` / 1s | `1182` (`394`) | `0.4179` | `0.9069` | `0.4459` | `0.4167` | `0.3519` | `0.2211` |
| `all_s2s_edges` | `noncomm` / 2s | `1551` (`517`) | `0.3501` | `0.9117` | `0.3623` | `0.3085` | `0.1966` | `0.2215` |
| `flip_only` *(answer changed)* | `comm` / 1s | `1272` (`424`) | `0.1195` | `0.3923` | `0.2689` | `0.2630` | `0.2406` | `0.2247` |
| `flip_only` | `comm` / 2s | `2001` (`667`) | `0.1199` | `0.3988` | `0.2419` | `0.2336` | `0.2009` | `0.2169` |
| `flip_only` | `noncomm` / 1s | `756` (`252`) | `0.4074` | `0.9299` | `0.3294` | `0.3168` | `0.0966` | `0.1744` |
| `flip_only` | `noncomm` / 2s | `1287` (`429`) | `0.3543` | `0.9285` | `0.3528` | `0.3034` | `0.0800` | `0.2182` |
| `unknown_dst_only` *(held-out $u_1$)* | `comm` / 1s | `336` (`112`) | `0.1161` | `0.1369` | `0.1012` | `0.0997` | `0.1161` | `0.1336` |
| `unknown_dst_only` | `comm` / 2s | `501` (`167`) | `0.1238` | `0.1058` | `0.0978` | `0.1058` | `0.0918` | `0.0996` |
| `unknown_dst_only` | `noncomm` / 1s | `294` (`98`) | `0.4388` | `0.7585` | `0.4082` | `0.3878` | `0.3469` | `0.2258` |
| `unknown_dst_only` | `noncomm` / 2s | `336` (`112`) | `0.3333` | `0.7530` | `0.2381` | `0.2143` | `0.1964` | `0.1644` |
| `flip_and_unknown_dst` *(strictest)* | `comm` / 1s | `306` (`102`) | `0.1242` | `0.1078` | `0.0784` | `0.0686` | `0.0850` | `0.1103` |
| `flip_and_unknown_dst` | `comm` / 2s | `441` (`147`) | `0.1361` | `0.1043` | `0.1020` | `0.1134` | `0.0884` | `0.1077` |
| `flip_and_unknown_dst` | `noncomm` / 1s | `171` (`57`) | `0.3216` | `0.7661` | `0.2690` | `0.2778` | `0.0936` | `0.1667` |
| `flip_and_unknown_dst` | `noncomm` / 2s | `276` (`92`) | `0.3152` | `0.7826` | `0.2391` | `0.2337` | `0.0688` | `0.1617` |

*\*Note: `oracle_direct_stalk_ridge_acc` (`Oracle Ridge`) decodes destination stalk vectors $z_b[u_1]$ directly, whereas every rollout method starts strictly from held-out $u_0 \in \text{test}$. On `noncomm` `flip_only` and `flip_and_unknown_dst`, `Cross-Arch` beats `Identity` by `+22.0 pt` (`0.3168` vs `0.0966`) and `+18.4 pt` (`0.2778` vs `0.0936`) at 1-step, while `comm` `unknown_dst_only` collapses near chance (`0.0686–0.1369`) across all methods because the linear probe itself fails to generalize to unseen commutative state labels.*

---

## 5. Pre-Registered Gate Evaluation (`E17C-G1..G5` → **`STRONG_GO 4/5`**)

| Gate | Name | Status | Summary |
| :--- | :--- | :---: | :--- |
| `E17C-G1` | `leakage_and_coverage_hygiene` | **PASS** | `overlap = 0.0000`, `min_edge_cov(s2s/uv) = 1.0000 / 1.0000`, `n_prim = 16`, `all_finite = True` |
| `E17C-G2` | `s2s_lexical_free_1step_and_2step` | **PASS** | `s2s 1s = 0.4190` > `id 0.3478`, `null 0.0999`, `d0 0.3903`; `s2s 2s(NR) = 0.3331` > `id 0.1071`, `null 0.0739` |
| `E17C-G3` | `cross_arch_sheaf_transfer_uv` | **FAIL** | `uv_transfer = 0.7291` (`ret = 77.9% < 85%`) and `layer0_donor = 0.8397 > 0.7291` due to base-prompt lexical overlap |
| `E17C-G4` | `cross_arch_s2s_transfer_and_2step` | **PASS** | `s2s 1s = 0.3676` (`88.1%` ret) & `2s(NR) = 0.2582` (`77.6%` ret) beat `unaligned`, `rewired_null`, `shuffled_gauge`, and `layer0_donor` |
| `E17C-G5` | `sheaf_rollout_task_decoding` | **PASS** | `self = 0.3495` (`+0.1266` vs null) & `xarch_trf = 0.3385` (`+0.1156` vs null) beat `identity`, `rewired_null`, `layer0`, and `native = 0.2828` |

### Honest Scope Caveats
1. **Why `E17C-G3` Fails While `E17C-G4` Passes**: On prompt-transition (`u -> v`) shards, source and destination prompts share the exact base-state text prefix, inflating `Layer-0 Donor` (`0.8397`) above `d75` transfer (`0.7291`). Lexical-free `s2s` eliminates that confound (`G4 PASS`).
2. **DOF Underdetermination vs. Captured Variance**: At `k = 8`, `O(8)` has `28` DOFs vs `7.55` mean training edges/action (`support_ratio = 0.2698`), making higher ranks (`k = 16`, `support_ratio = 0.0630`) increasingly underdetermined even though EVR rises (`0.9241 → 0.9892`).
3. **Commutator Noise Floor**: `s2s` commutator Frobenius norms (`comm = 0.7375` vs `noncomm = 0.7429`) are dominated by finite-sample 8D SVD projection noise and do not separate abelian from non-abelian domains on their own.
4. **Library Promotion**: Following `STRONG_GO`, `fit_orthogonal_gauge`, `conjugate_sheaf_operators`, and `fit_action_sheaf_operators` are promoted into [`src/ghost/core/sheaf.py`](../../src/ghost/core/sheaf.py) (exported via `ghost.core`).

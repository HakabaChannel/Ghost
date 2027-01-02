# `exp17d` — Active Cross-Architecture Action-Typed Orthogonal Steering on Real OSS LLMs (`PARTIAL_GO 2/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [`exp17b–17c` Transfer Report](exp17b_17c_sheaf_transfer.md) · [Colab Runbook](../exp17d_colab_runbook.md)

Building directly on the zero-shot cross-architecture action-typed orthogonal transport ($Q_a \in O(k), R \in O(k)$) verified in [`exp17c`](exp17b_17c_sheaf_transfer.md), `exp17d` moves from passive representation analysis to **active causal forward-pass intervention** at normalized depth `d75%` inside 3 heterogeneous real small OSS Base LLMs (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across all **16 `primary_state_normal` state-tracking scenarios** (`48` GPU shards, `2,586` `s2s` edges, `2,028` flip edges, `3,783` non-returning 2-step paths).

- **Scripts & Engine**: [`src/ghost/probe/sheaf_steer.py`](../../src/ghost/probe/sheaf_steer.py) · Stage 1 GPU runner [`experiments/exp17d_sheaf_steer_run.py`](../../experiments/exp17d_sheaf_steer_run.py) · Stage 2 pure-CPU analyzer [`experiments/exp17d_sheaf_steer_analyze.py`](../../experiments/exp17d_sheaf_steer_analyze.py) · Viewer [`src/ghost/viz/exp17d_sheaf_steer_viewer.py`](../../src/ghost/viz/exp17d_sheaf_steer_viewer.py) · Notebook [`notebooks/exp17d_sheaf_steer_colab.ipynb`](../../notebooks/exp17d_sheaf_steer_colab.ipynb).
- **Hook Architecture Alignment**: Auto-aligned injection via `resolve_aligned_injection_layer_index` resolves Hugging Face `modeling_mamba.py`'s post-block `hidden_states` indexing (`mamba_1p4b`: `layers[36] → layers[37]`, `offset = +1`; `qwen25_1p5b`: `layers[21]`, `offset = 0`; `smollm2_1p7b`: `layers[18]`, `offset = 0`), achieving **`max_hook_logit_abs_diff = 0.0`**, **`min_shard_cosine = 0.99978`**, `0` fallback shards, and **`1.11e-16`** Colab-vs-local CPU re-analysis parity.
- **Exploratory ADA Note**: `d75%`, `k = 8` vs `k = 16`, and the `base_native_acc >= 0.50` readout stratification were selected/analyzed on the reused `seed=17000` scenario pool and are **exploratory (Adaptive Data Analysis, ADA)** until confirmed on independent held-out scenarios/seeds.

---

## 1. Figures (Phase 2B Follow-Up Re-Analysis on 48 GPU Shards)

![exp17d Mode A Causal State Steering](../assets/exp17d_mode_a_causal_steering.png)

![exp17d Mode B Live Action-Prompt Repair](../assets/exp17d_mode_b_live_repair.png)

![exp17d Dose-Response Alpha Sweep and Readout Stratification](../assets/exp17d_alpha_sweep_and_readout_stratification.png)

![exp17d Bidirectional Parity, Hook Fidelity, and Pre-Registered Gate Scorecard](../assets/exp17d_hygiene_and_gates.png)

---

## 2. Pre-Registered Gate Evaluation (`E17D-G1..G5` → **`PARTIAL_GO 2/5`**, `n_scientific_gates_passed = 1`)

All thresholds were locked prior to the full GPU run and are reported verbatim without post-hoc relaxation.

| Gate | Name | Status | Checks | Key Verified Values |
| :--- | :--- | :---: | :---: | :--- |
| `E17D-G1` | `hook_fidelity_and_hygiene` | **PASS** | `9/9` | `max_hook_diff = 0.0`, `min_shard_cos = 0.99978`, `overlap = 0.0`, `edge_cov = 1.0`, `oracle_subspace_k8 mf = +0.3016` (`acc = 0.1912 > base 0.1271`) |
| `E17D-G2` | `mode_a_self_sheaf_causal_steering` | **PASS** | `7/7` | `self_sheaf mf = +0.1126` (`acc = 0.1385`) beats `rewired_null (+0.0759 / 0.1384)`, `layer0 (+0.1030)`, `random (+0.0002 / 0.1346)`, `no_interv (0.0 / 0.1271)` |
| `E17D-G3` | `mode_a_cross_arch_zero_shot_steering` | **FAIL** | `9/10` | `cross_arch_transfer mf = +0.1144` beats **all 7 pre-registered baselines** (and `self_sheaf +0.1126`); fails only `xarch_beats_shuffled_gauge_acc` (`0.1438` vs `0.1465`, `-0.0027`) |
| `E17D-G4` | `mode_b_live_action_repair` | **FAIL** | `2/9` | `base = 0.2057`, `mean_shift = 0.1886 (lpg = -0.1157)`, `self_repair = 0.1881 (-0.1248)`, `xarch_repair = 0.1826 (-0.1755)`, `oracle_full = 0.2258 (-0.0256)` |
| `E17D-G5` | `cross_arch_bidirectional_and_fluency_safety` | **FAIL** | `5/6` | `transformer_to_ssm` **PASS** (`mf = +0.1093`, `tp = +0.0231` beats all nulls); Fluency safe (`dEnt = 0.0695 / 0.3775 <= 1.50`); fails `ssm_to_transformer` (`mf = +0.1195` vs `shuffled_gauge +0.1226`, `-0.0031`) |

---

## 3. Phase 2B Causal Confound Controls (`TRUE_PUSH`, `Pure Zero-Out`, `Haar Random`, `k=8` vs `k=16`)

### Why `TRUE_PUSH` Cancels Softmax $-\Delta \log Z$ Spillover

In `margin_flip = Δlogp(dst) - Δlogp(src)`, any intervention that merely erases the source state ($\Delta z = -z_u$, i.e., **`pure_zero_out`**) decreases $\log p(\text{src})$ strongly (`-Δlogp(src) ≈ +0.126` overall, `+0.475` in `HIGH_READOUT`), which raises the Softmax partition residual $-\Delta \log Z$ (`softmax_spillover`) across *all* other candidates equally without selectively pushing the true destination! To isolate genuine destination-selective transport, we report **`TRUE_PUSH`** alongside `margin_flip` (`mf`), `softmax_spillover` (`sp`), and `target_logprob_gain` (`dlp`):

$$\mathrm{TRUE\_PUSH} = \Delta \ell_{\text{dst}} - \frac{1}{|C|-2}\sum_{c \notin \{\text{src},\text{dst}\}} \Delta \ell_c$$

where $\Delta \ell_c$ is the raw pre-Softmax logit shift for candidate $c$. We also report **`haar_random_gauge_null`** (uniform $R \sim \mathrm{Haar}(O(k))$, removing shuffled-pair Procrustes top-PC alignment bias) and distinguish **`pair_weighted`** (mean over directed donor→target pairs, used in `E17D-G3/G5`) vs **`target_shard`** (equal weight per target shard) aggregations.

### Mode A `ALL` Shards (`n = 48`, `alpha = 1.0`, `pair_weighted` vs `target_shard`)

| Condition | `pw mf` / `ts mf` | `pw tp` / `ts tp` | `pw sp` / `ts sp` | `pw dlp` / `ts dlp` | `pw acc` / `ts acc` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oracle_full` | `+0.3210` / `+0.3210` | **`+0.1694`** / `+0.1694` | `+0.0173` / `+0.0173` | `+0.1109` / `+0.1109` | `0.1961` / `0.1961` |
| `oracle_subspace_k16` | `+0.3125` / `+0.3125` | `+0.1662` / `+0.1662` | `+0.0160` / `+0.0160` | `+0.1084` / `+0.1084` | `0.1926` / `0.1926` |
| `oracle_subspace_k8` (`8D`) | `+0.3016` / `+0.3016` | `+0.1626` / `+0.1626` | `+0.0129` / `+0.0129` | `+0.1048` / `+0.1048` | `0.1912` / `0.1912` |
| **`cross_arch_transfer` (`k=8`)** | `+0.1144` / `+0.1161` | **`+0.0092`** / `+0.0045` | `+0.0313` / `+0.0379` | `+0.0042` / `+0.0076` | `0.1438` / `0.1413` |
| **`cross_arch_transfer_k16`** | `+0.1052` / `+0.1064` | **`+0.0134`** / `+0.0110` | `+0.0301` / `+0.0351` | `+0.0122` / `+0.0154` | `0.1404` / `0.1383` |
| `self_sheaf` (`k=8`) | `+0.1126` / `+0.1126` | `-0.0009` / `-0.0009` | `+0.0402` / `+0.0402` | `+0.0047` / `+0.0047` | `0.1385` / `0.1385` |
| `self_sheaf_k16` | `+0.1126` / `+0.1126` | `+0.0060` / `+0.0060` | `+0.0391` / `+0.0391` | `+0.0104` / `+0.0104` | `0.1443` / `0.1443` |
| `layer0_donor_transfer` | `+0.1030` / `+0.1093` | `+0.0072` / `+0.0054` | `+0.0316` / `+0.0383` | `+0.0022` / `+0.0067` | `0.1388` / `0.1387` |
| `shuffled_gauge_null` | `+0.1077` / `+0.1127` | `-0.0001` / `-0.0015` | `+0.0354` / `+0.0419` | `+0.0019` / `+0.0048` | `0.1465` / `0.1429` |
| `haar_random_gauge_null` | `+0.0951` / `+0.0987` | **`-0.0048`** / **`-0.0082`** | `+0.0353` / `+0.0419` | `+0.0012` / `+0.0031` | `0.1394` / `0.1389` |
| `unaligned_donor` | `+0.1005` / `+0.1064` | `-0.0151` / `-0.0181` | `+0.0351` / `+0.0428` | `-0.0090` / `-0.0062` | `0.1454` / `0.1438` |
| `rewired_action_null` | `+0.0759` / `+0.0759` | `-0.0188` / `-0.0188` | `+0.0334` / `+0.0334` | `-0.0169` / `-0.0169` | `0.1384` / `0.1384` |
| **`pure_zero_out`** *(erasure only)* | **`+0.1266`** / `+0.1266` | **`-0.0265`** / **`-0.0265`** | **`+0.0763`** / `+0.0763` | `+0.0004` / `+0.0004` | `0.1435` / `0.1435` |
| `norm_matched_random` | `+0.0002` / `+0.0002` | `-0.0074` / `-0.0074` | `-0.0163` / `-0.0163` | `-0.0218` / `-0.0218` | `0.1346` / `0.1346` |

- **Directional & Same-Family Breakdown (`pair_weighted`)**:
  - `transformer_to_ssm`: `cross_arch_transfer` achieves **`mf = +0.1093`**, **`tp = +0.0231`** (beating `self_sheaf +0.0008`, `haar_random +0.0055`, `shuffled_gauge +0.0043`, `pure_zero_out -0.0142`, `rewired_null -0.0060`).
  - `ssm_to_transformer`: `cross_arch_transfer` achieves `mf = +0.1195`, `tp = -0.0048` (still beating `haar_random -0.0151`, `pure_zero_out -0.0326`, `rewired_null -0.0252`, `unaligned -0.0240`, though trailing `shuffled_gauge +0.1226` on `mf` and `self_sheaf -0.0017` on `tp`).
  - `same_family` (`Qwen2.5 ↔ SmolLM2`): `cross_arch_transfer` achieves `mf = +0.1301`, `tp = +0.0002`, `acc = 0.1411` (`self_sheaf mf = +0.1269, tp = -0.0017`).

---

## 4. Readout Stratification & Two-Layer `LOW_READOUT` Decomposition

Stratifying all 48 shards by **`base_native_acc >= 0.50`** (Pearson $r = 0.553$, Spearman $\rho = 0.511$ for Mode A `xarch mf`) separates the 10 readout-capable shards (`HIGH_READOUT`) from the 38 `LOW_READOUT` shards (`HIGH_READOUT`: `Qwen2.5 = 5`, `SmolLM2 = 4`, `Mamba = 1`).

### A. Verified `HIGH_READOUT (n = 10)` vs. `LOW_READOUT (n = 38)` Mode A (`1-Step` & `2-Step`)

| Condition (`Mode A 1-Step`) | `HIGH_READOUT` `pw mf` / `ts mf` | `HIGH_READOUT` `pw tp` / `ts tp` | `HIGH_READOUT` `pw dlp` / `ts dlp` | `HIGH_READOUT` `pw acc` / `ts acc` | `LOW_READOUT` `pw mf` / `pw tp` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oracle_full` | `+1.1142` / `+1.1142` | `+0.5998` / `+0.5998` | `+0.4105` / `+0.4105` | `0.3371` / `0.3371` | `+0.1122` / `+0.0561` |
| `oracle_subspace_k16` | `+1.1056` / `+1.1056` | `+0.6008` / `+0.6008` | `+0.4085` / `+0.4085` | `0.3234` / `0.3234` | `+0.1037` / `+0.0519` |
| **`oracle_subspace_k8`** (`94.8%` of full `mf`) | `+1.0562` / `+1.0562` | `+0.5790` / `+0.5790` | `+0.3936` / `+0.3936` | `0.3136` / `0.3136` | `+0.1031` / `+0.0530` |
| **`cross_arch_transfer` (`k=8`)** | **`+0.4810`** / `+0.3762` | **`+0.0232`** / `-0.0103` | `+0.0036` / `+0.0127` | `0.1244` / `0.1231` | `+0.0383` / `+0.0062` |
| **`cross_arch_transfer_k16`** | `+0.4570` / `+0.3612` | **`+0.0666`** / **`+0.0340`** | **`+0.0553`** / **`+0.0523`** | `0.1183` / `0.1163` | `+0.0322` / `+0.0023` |
| `self_sheaf` (`k=8`) | `+0.3551` / `+0.3551` | `-0.0246` / `-0.0246` | `+0.0029` / `+0.0029` | `0.1020` / `0.1020` | `+0.0488` / `+0.0054` |
| `self_sheaf_k16` | `+0.3743` / `+0.3743` | `+0.0088` / `+0.0088` | `+0.0285` / `+0.0285` | `0.1259` / `0.1259` | `+0.0438` / `+0.0053` |
| `shuffled_gauge_null` | `+0.4332` / `+0.3577` | `-0.0336` / `-0.0346` | `-0.0195` / `-0.0035` | `0.1203` / `0.1220` | `+0.0401` / `+0.0069` |
| `haar_random_gauge_null` | `+0.4031` / `+0.3235` | `-0.0557` / `-0.0595` | `-0.0164` / `-0.0061` | `0.0837` / `0.0920` | `+0.0312` / `+0.0058` |
| `rewired_action_null` | `+0.2439` / `+0.2439` | `-0.0910` / `-0.0910` | `-0.0730` / `-0.0730` | `0.1076` / `0.1076` | `+0.0317` / `+0.0002` |
| `pure_zero_out` *(sp = `+0.2524`)* | `+0.4364` / `+0.4364` | **`-0.1317`** / `-0.1317` | `-0.0381` / `-0.0381` | `0.1123` / `0.1123` | `+0.0451` / `+0.0012` |

| Condition (`Mode A 2-Step`, `HIGH_READOUT`) | `pw mf` / `ts mf` | `pw tp` / `ts tp` | `pw dlp` / `ts dlp` | `pw acc` / `ts acc` |
| :--- | :---: | :---: | :---: | :---: |
| `oracle_full` | `+1.2310` / `+1.2310` | `+0.6935` / `+0.6935` | `+0.6496` / `+0.6496` | `0.3904` / `0.3904` |
| `oracle_subspace_k8` | `+1.1669` / `+1.1669` | `+0.6672` / `+0.6672` | `+0.6223` / `+0.6223` | `0.3557` / `0.3557` |
| **`cross_arch_transfer_2step`** | **`+0.6057`** / **`+0.5066`** | **`+0.0352`** / **`+0.0237`** | **`+0.1163`** / **`+0.1139`** | **`0.1804`** / **`0.1862`** |
| `self_2step` | `+0.5070` / `+0.5070` | `+0.0211` / `+0.0211` | `+0.1112` / `+0.1112` | `0.1363` / `0.1363` |
| `haar_random_gauge_null_2step` | `+0.5234` / `+0.4262` | `+0.0123` / `-0.0019` | `+0.0914` / `+0.0821` | `0.1561` / `0.1604` |
| `shuffled_gauge_null_2step` | `+0.5510` / `+0.4727` | `-0.0334` / `-0.0337` | `+0.0668` / `+0.0715` | `0.1136` / `0.1168` |
| `rewired_action_null_2step` | `+0.4663` / `+0.4663` | `-0.0100` / `-0.0100` | `+0.0727` / `+0.0727` | `0.1540` / `0.1540` |
| `pure_zero_out` | `+0.5005` / `+0.5005` | `-0.0340` / `-0.0340` | `+0.1132` / `+0.1132` | `0.1715` / `0.1715` |

### B. Mode B Live Action-Prompt Repair by Readout Regime

| Mode B Condition | `HIGH_READOUT (n = 10)` `pw acc / lpg / tp` (`ts acc / lpg / tp`) | `LOW_READOUT (n = 38)` `pw acc / lpg / tp` |
| :--- | :---: | :---: |
| `no_intervention` | `0.3345 / +0.0000 / +0.0000` | `0.1718 / +0.0000 / +0.0000` |
| **`oracle_subspace_repair` (`8D`)** | **`0.4919 (+15.7 pt) / +0.2886 / +0.4809`** | `0.1539 / -0.1078 / +0.0019` |
| `oracle_full_repair` | `0.4867 (+15.2 pt) / +0.2784 / +0.4624` | `0.1571 / -0.1056 / +0.0030` |
| `cross_arch_transfer_repair` | `0.3249 / -0.1610 / -0.0784` (`0.3288 / -0.0929 / -0.1079`) | `0.1531 / -0.1785 / -0.0439` |
| `self_sheaf_repair` | `0.3315 / -0.1003 / -0.1173` | `0.1504 / -0.1313 / -0.0452` |

### C. Two-Layer Decomposition of the `38/48` (`79.2%`) `LOW_READOUT` Shards (`readout_decomposition_summary.json`)

Cross-referencing `exp17d` shards with `exp17b` `d75` Ridge probes shows that **`38/48` `LOW_READOUT` is NOT a single monolithic "readout bottleneck"**:

| Stratum | Count (% of 48) | `exp17b d75` Ridge Acc | `exp17b` / `exp17d` Native Acc | `oracle_full` `tp` | `xarch` `ts tp` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HIGH_READOUT` (`noncomm`)** | **`10 / 48` (`20.8%`)** | `65.62%` | `39.94%` / `77.81%` | `+0.5998` | `-0.0103` *(pw `+0.0232`)* | Active internal state + functional downstream readout |
| **`LOW_READOUT` — Commutative** | **`24 / 48` (`50.0%`)** | **`14.06%`** | `15.26%` / `12.50%` | `+0.0481` | `+0.0048` | **Internal-computation limit** (even linear probe fails at `d75`) |
| **`LOW_READOUT` — Non-Commutative** | **`14 / 48` (`29.2%`)** | **`61.38%`** | `23.66%` / `23.44%` | `+0.0698` | `+0.0146` | **Readout-bottleneck candidates** (internal state linearly decodable, `lm_head` readout closed) |
| *(Reference: all `24` noncomm shards)* | `24 / 48` (`50.0%`) | `63.15%` | `30.44%` / `46.09%` | `+0.2906` | `+0.0042` | — |

---

## 5. Honest Scope Caveats, `k=8` vs `k=16` Trade-Off & LOSO Sensitivity

1. **8-Dimensional Causal Localization Confirmed**: Within `HIGH_READOUT`, an **8-dimensional stalk subspace** captures **`94.8%`** of full-dimensional Oracle steering (`+1.0562` vs `+1.1142`) and **`+15.7 pt`** of Mode B action-prompt repair (`33.45% → 49.19%`).
2. **`k=8` vs `k=16` Underdetermination Trade-Off**: Moving from `k=8` (`28` DOFs, `support_ratio = 0.2698`) to `k=16` (`120` DOFs, `support_ratio = 0.0630`) raises captured EVR (`0.924 → 0.989`) and boosts `HIGH_READOUT` `cross_arch_transfer` `true_push` (`+0.0232 → +0.0666` `pw`; `-0.0103 → +0.0340` `ts`) and `dlp` (`+0.0036 → +0.0553` `pw`). However, severe $O(16)$ underdetermination degrades zero-shot `margin_flip` (`+0.1144 → +0.1052` `ALL`, `+0.4810 → +0.4570` `HIGH pw`) and every `LOW_READOUT` metric (`tp +0.0062 → +0.0023`).
3. **LOSO Sensitivity (`eval_noncomm_affine_mod9` & `fit_noncomm_perm5_slots`)**: Across `all_scenarios` (`16` scenarios, `48` shards), `xarch_minus_self_margin_flip` (`+0.0035`) has `any_sign_flip = False` (`min_loo = +0.0002`), whereas `xarch_minus_self_true_push` (`+0.0054`) flips sign when dropping `fit_noncomm_perm5_slots` (`any_sign_flip = True`, `min_loo = -0.0022`). Across `low_readout_scenarios` (`15` scenarios, `38` shards), `xarch_minus_self_true_push` (`+0.0030`) has `any_sign_flip = False` (`min_loo = +0.0018`, `max_loo = +0.0043`), while `xarch_minus_self_margin_flip` (`-0.0012`) has `any_sign_flip = True`. Within `HIGH_READOUT` (`n=10`), `mamba_1p4b::eval_noncomm_affine_mod9` is the sole Mamba shard; dropping it in LOSO flips `xarch` vs `self_sheaf` (`excl_xarch mf = +0.2481` vs `excl_self mf = +0.2717`; `xarch_minus_self_true_push`: `+0.0143 → -0.0116`, `xarch tp`: `-0.0103 → -0.0514`). Meanwhile, `xarch` still outperforms `pure_zero_out` (`-0.1317`) and `haar_random_gauge_null` (`-0.0557`) in `TRUE_PUSH`.
4. **Why Mode B Live Repair Failed (`E17D-G4 FAIL`)**: Single-token `d75` linear orthogonal transport (`~0.42` 1-step cosine from `exp17c`) leaves residual errors that conflict with action-prompt KV-cache context in the final 25% of layers, and in `LOW_READOUT` even `oracle_full_repair` degrades accuracy (`17.18% → 15.71%`).

# `exp17d` — Active Cross-Architecture Orthogonal Sheaf Steering on Real OSS LLMs (`PARTIAL_GO 2/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [`exp17b–17c` Transfer Report](exp17b_17c_sheaf_transfer.md) · [Colab Runbook](../exp17d_colab_runbook.md)

Building directly on the zero-shot cross-architecture Sheaf operator transfer verified in [`exp17c`](exp17b_17c_sheaf_transfer.md), `exp17d` moves from passive representation analysis to **active causal forward-pass intervention** at normalized depth `d75%` inside 3 heterogeneous real small OSS Base LLMs (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across all **16 `primary_state_normal` state-tracking scenarios** (`48` GPU shards, `2,586` `s2s` edges, `2,028` flip edges, `3,783` non-returning 2-step paths).

- **Scripts & Engine**: [`src/ghost/probe/sheaf_steer.py`](../../src/ghost/probe/sheaf_steer.py) · Stage 1 GPU runner [`experiments/exp17d_sheaf_steer_run.py`](../../experiments/exp17d_sheaf_steer_run.py) · Stage 2 pure-CPU analyzer [`experiments/exp17d_sheaf_steer_analyze.py`](../../experiments/exp17d_sheaf_steer_analyze.py) · Viewer [`src/ghost/viz/exp17d_sheaf_steer_viewer.py`](../../src/ghost/viz/exp17d_sheaf_steer_viewer.py) · Notebook [`notebooks/exp17d_sheaf_steer_colab.ipynb`](../../notebooks/exp17d_sheaf_steer_colab.ipynb).
- **Hook Architecture Alignment**: Auto-aligned injection via `resolve_aligned_injection_layer_index` automatically resolves Hugging Face `modeling_mamba.py`'s post-block `hidden_states` indexing (`mamba_1p4b`: `layers[36] → layers[37]`, `offset = +1`; `qwen25_1p5b`: `layers[21]`, `offset = 0`; `smollm2_1p7b`: `layers[18]`, `offset = 0`), achieving **`max_hook_logit_abs_diff = 0.0`**, **`min_shard_cosine = 0.99978`**, `0` fallback shards, and **`1.11e-16`** Colab-vs-local CPU re-analysis parity.

---

## 1. Figures (Real-LLM 48-Shard Production Run)

![exp17d Mode A Causal State Steering](../assets/exp17d_mode_a_causal_steering.png)

![exp17d Mode B Live Action-Prompt Repair](../assets/exp17d_mode_b_live_repair.png)

![exp17d Dose-Response Alpha Sweep and Readout Stratification](../assets/exp17d_alpha_sweep_and_readout_stratification.png)

![exp17d Bidirectional Parity, Hook Fidelity, and Pre-Registered Gate Scorecard](../assets/exp17d_hygiene_and_gates.png)

---

## 2. Pre-Registered Gate Evaluation (`E17D-G1..G5` → **`PARTIAL_GO 2/5`**)

All thresholds were locked prior to the full GPU run and are reported verbatim without post-hoc relaxation.

| Gate | Name | Status | Checks | Key Verified Values |
| :--- | :--- | :---: | :---: | :--- |
| `E17D-G1` | `hook_fidelity_and_hygiene` | **PASS** | `9/9` | `max_hook_diff = 0.0`, `min_shard_cos = 0.99978`, `overlap = 0.0`, `edge_cov = 1.0`, `oracle_subspace_k8 mf = +0.3016` (`acc = 0.1912 > base 0.1271`) |
| `E17D-G2` | `mode_a_self_sheaf_causal_steering` | **PASS** | `7/7` | `self_sheaf mf = +0.1126` (`acc = 0.1385`) beats `rewired_null (+0.0759 / 0.1384)`, `layer0 (+0.1030)`, `random (+0.0002 / 0.1346)`, `no_interv (0.0 / 0.1271)` |
| `E17D-G3` | `mode_a_cross_arch_zero_shot_steering` | **FAIL** | `9/10` | `cross_arch_transfer mf = +0.1144` beats **all 7 baselines** (and `self_sheaf +0.1126`); fails only `xarch_beats_shuffled_gauge_acc` (`0.1438` vs `0.1465`, `-0.0027`) |
| `E17D-G4` | `mode_b_live_action_repair` | **FAIL** | `2/9` | `base = 0.2057`, `mean_shift = 0.1886 (lpg = -0.1157)`, `self_repair = 0.1881 (-0.1248)`, `xarch_repair = 0.1826 (-0.1755)`, `oracle_full = 0.2258 (-0.0256)` |
| `E17D-G5` | `cross_arch_bidirectional_and_fluency_safety` | **FAIL** | `5/6` | `transformer_to_ssm` **PASS** (`+0.1093` beats all nulls); Fluency safe (`dEnt = 0.0695 / 0.3775 <= 1.50`); fails only `ssm_to_transformer` (`+0.1195` vs `shuffled_gauge +0.1226`, `-0.0031`) |

---

## 3. Overall Aggregate Results (`48` Shards, Primary `alpha = 1.0`, `k = 8`)

### Mode A — Counterfactual Base-State Steering (`1-Step` & `2-Step Compositional Bonus`)

| Condition (`cross_family` donor aggregate) | 1-Step `margin_flip` | 1-Step `flip_acc` | 1-Step `dEnt` | 2-Step `margin_flip` | 2-Step `flip_acc` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `oracle_full` | `+0.3210` | `0.1961` | `0.0816` | — | — |
| `oracle_subspace_k8` (`8D` only) | `+0.3016` | `0.1912` | `0.0740` | `+0.3023` | `0.1881` |
| **`cross_arch_transfer`** | **`+0.1144`** | `0.1438` | `0.0695` | `+0.1291` | **`0.1398`** |
| `self_sheaf` | `+0.1126` | `0.1385` | `0.0755` | **`+0.1361`** | `0.1329` |
| `shuffled_gauge_null` | `+0.1077` | `0.1465` | `0.0726` | `+0.1193` | `0.1342` |
| `layer0_donor_transfer` | `+0.1030` | `0.1388` | `0.0660` | — | — |
| `unaligned_donor` | `+0.1005` | `0.1454` | `0.0713` | — | — |
| `rewired_action_null` | `+0.0759` | `0.1384` | `0.0741` | `+0.1228` | `0.1336` |
| `norm_matched_random` | `+0.0002` | `0.1346` | `0.0705` | — | — |
| `no_intervention` | `+0.0000` | `0.1271` | `0.0000` | — | — |

*(On `same_family` Transformer pairs `Qwen2.5 <-> SmolLM2`, `cross_arch_transfer` achieves `mf = +0.1301`, `flip_acc = 0.1411`, beating `self_sheaf +0.1269` and every null control.)*

---

## 4. Diagnostic Mechanism Analysis: Readout Bottleneck & Push-vs-Erase Decomposition

Stratifying all 48 shards by the pre-registered **`base_native_acc >= 0.50`** readout threshold (Pearson $r = 0.553$, Spearman $\rho = 0.511$) and decomposing `margin_flip = Δlogp(dst) - Δlogp(src)` reveals **why overall averages narrowly missed `G3`/`G5` and why Mode B failed `G4`**:

### A. Readout-Capable Regime (`base_acc >= 0.50`, `n = 10` Shards) vs. Closed-Readout Regime (`n = 38` Shards)

| Mode A Condition | `HIGH_READOUT (n=10)` 1s `mf` | `HIGH` 1s `Δlogp(dst)` | `HIGH` 1s `flip_acc` | `HIGH` 2s `mf` / `Δlogp(dst)` / `acc` | `LOW_READOUT (n=38)` 1s `mf` / `flip_acc` |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `oracle_full` | `+1.1142` | `+0.6780` | `0.3371` | — | `+0.1122` / `0.1590` |
| **`oracle_subspace_k8`** | **`+1.0562`** (`94.8%` of full) | **`+0.6432`** | `0.3136` | `+0.9731` / `+0.6223` / `0.4168` | `+0.1031` / `0.1590` |
| **`cross_arch_transfer`** | **`+0.3939`** | **`+0.1270`** | **`0.1249`** | **`+0.4385` / `+0.1178` / `0.2459`** | `+0.0475` / `0.1476` |
| `self_sheaf` | `+0.3551` | `+0.1145` | `0.1020` | `+0.4297` / `+0.1112` / `0.2128` | `+0.0488` / `0.1481` |
| `shuffled_gauge_null` | `+0.3288` | `+0.0845` | `0.1146` | `+0.3666` / `+0.0628` / `0.2132` | `+0.0467` / `0.1514` |
| `unaligned_donor` | `+0.3315` | `+0.0764` | `0.1051` | — | `+0.0432` / `0.1458` |
| `layer0_donor_transfer` | `+0.3329` | `+0.0990` | `0.1021` | — | `+0.0359` / `0.1482` |
| `rewired_action_null` | `+0.2439` | `+0.0217` | `0.1076` | `+0.3869` / `+0.0727` / `0.2102` | `+0.0317` / `0.1465` |
| `norm_matched_random` | `+0.0109` | `-0.0244` | `0.0684` | `+0.0363` / `-0.0673` / `0.1999` | `-0.0027` / `0.1521` |

### B. Mode B Live Action-Prompt Repair by Readout Regime

| Mode B Condition | `HIGH_READOUT (n = 10)` `acc` / `lpg` | `LOW_READOUT (n = 38)` `acc` / `lpg` |
| :--- | :---: | :---: |
| `no_intervention` | `0.3345` / `+0.0000` | `0.1718` / `+0.0000` |
| **`oracle_subspace_repair` (`8D` only)** | **`0.4919` (`+15.7 pt`) / `+0.2886`** | `0.1539` / `-0.1078` |
| `oracle_full_repair` | `0.4867` (`+15.2 pt`) / `+0.2784` | `0.1571` / `-0.1056` |
| `cross_arch_transfer_repair` | `0.3324` / `-0.0874` | `0.1481` / `-0.1304` |
| `self_sheaf_repair` | `0.3315` / `-0.1003` | `0.1504` / `-0.1313` |

---

## 5. Honest Scope Caveats & Scientific Takeaways

1. **8-Dimensional Causal Localization Confirmed**: Whenever the model's downstream readout circuit (`d75 → lm_head`) is functional (`HIGH_READOUT`, `n = 10`), steering within an **8-dimensional stalk subspace** captures **`94.8%`** of full-dimensional Oracle causal steering (`+1.0562` vs `+1.1142` in Mode A) and **`+15.7 pt`** of Mode B action-prompt repair (`33.5% → 49.2%`, exceeding full-dimensional Oracle `48.7%`).
2. **Readout-Circuit Dilution Explains Narrow `G3` / `G5` Misses**: In `38/48` (`79%`) shards of 1.4B–1.7B Base LLMs, even full-dimensional Oracle injection moves `flip_acc` by only `+1.5 pt` (`0.1436 → 0.1590`), diluting the aggregate average. Within `HIGH_READOUT`, zero-shot cross-architecture transfer beats `self_sheaf` and every null control on both 1-step (`+0.3939`, `Δlogp(dst) = +0.1270`, `acc = 0.1249`) and 2-step composition (`+0.4385`, `Δlogp(dst) = +0.1178`, `acc = 0.2459`).
3. **Why `shuffled_gauge_null` Scored High on `margin_flip`**: Because $\Delta z = (Q - I) z_u$ always includes the source-erasure term $-z_u$, even mis-rotated orthogonal matrices strongly suppress $\log p(\text{src})$ (`-Δlogp(src) ≈ +0.24`), inflating `margin_flip`. Pure destination push $\Delta \log p(\text{dst})$ cleanly separates gauge-aligned `cross_arch_transfer` (`+0.1270` 1s / `+0.1178` 2s) from `shuffled_gauge_null` (`+0.0845` / `+0.0628`) and `rewired_action_null` (`+0.0217` / `+0.0727`).
4. **Why Mode B Live Repair Failed (`E17D-G4 FAIL`)**: Single-token `d75` linear orthogonal Sheaf transport (~`0.42` 1-step cosine from `exp17c`) leaves residual errors that conflict with action-prompt KV-cache context in the final 25% of layers (`dEnt = 0.35`, `5×` Mode A), and in `LOW_READOUT` shards even `oracle_full_repair` degrades accuracy (`17.2% → 15.7%`). Achieving positive zero-shot live repair requires both stronger multi-token/non-linear action operators and models with an active readout head (e.g., Instruct / larger models or a dedicated readout projection).

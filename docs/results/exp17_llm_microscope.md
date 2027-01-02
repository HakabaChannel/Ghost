# `R-6a (exp17)` Real Small OSS LLM Representation Microscope (`v0.9.0`, `GO 4/5` Orig / `NO_GO 3/5` Clean Layer-0)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp17_llm_microscope_colab.ipynb) · [Colab Runbook](../exp17_colab_runbook.md)

In [`experiments/exp17_llm_microscope.py`](../../experiments/exp17_llm_microscope.py) ([Viewer](../../src/ghost/viz/exp17_llm_microscope_viewer.py), [`src/ghost/probe/`](../../src/ghost/probe/)), we connect Project Ghost's null-calibrated consensus microscope directly to **3 heterogeneous real OSS LLMs** (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across **36 scenarios × 160 unique prompts (`5,760` prompts, `108/108` `float32` activation shards, `0` zero rows, `0.0%` overlap, `min_edge_coverage=1.0`)**, evaluated across normalized depth (`0% / 25% / 50% / 75% / 100%`) with Layer-0 surface-edge masking.

Following the initial `v0.9.0` run (`GO 4/5` on `outputs.hidden_states[0]`), a **Phase 1+2 statistical audit & clean Layer-0 follow-up** (`exp17_phase2_followup`) extracted true input embeddings via `get_input_embeddings()` (`emb__d0` and `emb__d0_query_clause`), increased the permutation budget (`n_permutations = 2000`), and audited all anomaly detectors with one-directional exact Mann-Whitney U tests, 10,000 stratified bootstrap CIs, paired AUROC differences, and Leave-One-Scenario-Out (LOSO) sensitivity.

---

## 1. Curated Figures

![exp17 Depth-Step Consensus Trajectory and OFAT Preprocessing Comparison](../assets/exp17_depth_trajectory_and_ofat.png)

![exp17 Anomaly Detection Subfamily AUROC and Self-Atlas OOD Space](../assets/exp17_anomaly_subfamily_and_self_atlas.png)

![exp17 Action-Typed Sheaf Commutator Norm and Logic Corruption Diagnostics](../assets/exp17_sheaf_commutator_and_logic_corrupt.png)

![exp17 Model Telemetry, Pre-Registered Gates, Axis-2 StructZ and Auxiliary 6W Profile](../assets/exp17_model_telemetry_gates_and_6w_profile.png)

---

## 2. Verified Depth Trajectory & Clean Layer-0 Audit (`E17-G1/G2/G3 PASS`)

1. **Layer-0 Indexing Discovery (`mamba_1p4b` vs Transformers)**:
   On `Qwen2.5-1.5B` and `SmolLM2-1.7B`, `outputs.hidden_states[0]` matches `get_input_embeddings()` identically (`max_abs_diff = 0.0`, `min_cos = 1.0`). On `mamba_1p4b` (`modeling_mamba.py`), `outputs.hidden_states[0]` is already **post-Block-0** (`max_abs_diff = 1.65625`, `min_cos = 0.3827` vs true `emb__d0`).
2. **Consensus Peak & Pooling Symmetry (`n_permutations = 2000`)**:
   Replacing Mamba's leaked `outputs.hidden_states[0]` with true `get_input_embeddings()` **preserves and slightly strengthens** the inverted-U consensus peak at **`depth=50%`**:

| Layer-0 Extraction Variant | `CtrlCAL@50%` | `CrossFam` | `SameFam` | `NovelEdgeRet` | Perm $p_{\text{raw}}$ (`n=2000`) | `Holm` / `BH-FDR` | Mean `eval_normal` `StructZ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original** (`outputs.hidden_states[0]`) | `0.2673` | `0.2433` | `0.3152` | `0.3833` | `0.00050`* | `0.00250` / `0.00083` | `10.5858` |
| **Clean `pos_weighted`** (`emb__d0`) | **`0.2698`** | `0.2471` | `0.3152` | `0.3792` | `0.00050` | `0.00250` / `0.00083` | `11.0801` |
| **Clean `query_clause`** (`emb__d0_query_clause`) | **`0.2780`** | `0.2640` | `0.3059` | `0.3959` | `0.00050` | `0.00250` / `0.00083` | `11.9772` |
| `pre_answer` (`emb__d0_pre_answer`) | — | — | — | — | — | — | *(0.0 variance, skipped)* |

*\*Note: The initial `v0.9.0` log reported `p = 0.00498` from `n_permutations = 200` (`1/201` floor); re-auditing at `n_permutations = 2000` clears the floor to `p = 0.00050` (`1/2001`), with `12/12` normal scenarios significant after Holm and BH-FDR correction.*

- **OFAT Preprocessing (`depth=50%`)**: `mean_center__mask_on` (`0.2344`) > `raw__mask_on` (`0.2208`) > `abtt_r1__mask_on` (`0.2076`), vs unmasked `mask_off` (`0.4730`).
- **Intrinsic Structural Significance (`E17-G3 PASS`)**: Every `eval_normal` subfamily (`n=4` each, `ddof=1`) sits well above the `3.0` rewired-null threshold (`eval_comm_state`: `10.01 ± 2.33`; `eval_noncomm_state`: `10.38 ± 2.42`; `eval_qa_arith`: `11.37 ± 2.68`), matching `fit_normal` (`normal_comm_state`: `9.25 ± 1.19`; `normal_noncomm_state`: `11.75 ± 1.50`; `normal_qa_arith`: `10.84 ± 2.36`).
- **Auxiliary 6W Atlas Profile** (reference only, zero-drift re-aggregation `max_abs_diff = 5.773e-15`): `eval_anomaly = 4.879`, `eval_normal = 4.846`, `fit_normal = 4.918`; closest 6W clusters: `modular: 22`, `group: 13`, `lorenz: 1`.

---

## 3. Anomaly Detection Audit & Clean Layer-0 Reversal (`E17-G5` Original `PASS` → Clean `FAIL`)

All AUROCs below are **strictly one-directional** exact Mann-Whitney U (`12 eval_normal` vs `12 eval_anomaly`, `n_boot = 10000` stratified bootstrap; **no** bidirectional `max(AUC, 1 - AUC)` flipping). Note that `Output Entropy` here measures **single-step next-token output entropy** ($\mathcal{H}(p(y_t \mid x))$), which is distinct from multi-sample *Semantic Entropy* (Farquhar et al., *Nature* 2024).

| Variant | Gate `E17-G5` | `Self-Atlas OOD` AUROC `[95% CI]` ($p_{\text{gt}}$) | `-Linear CKA` AUROC `[95% CI]` ($p_{\text{gt}}$) | `+Output Entropy` AUROC `[95% CI]` ($p_{\text{gt}}$) | Paired Diff `OOD - (-CKA)` `[95% CI]` ($p_{\le 0}$) | `anom_logic_corrupt` OOD (`n=4`) |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| **Original** (`hidden_states[0]`) | `PASS` (`GO 4/5`) | `0.7639` `[0.5417, 0.9514]` ($p=0.0142$) | `0.7222` `[0.4931, 0.9167]` ($p=0.0342$) | `0.5833` `[0.3403, 0.8125]` ($p=0.2569$) | `+0.0417` `[-0.2361, +0.3125]` ($p=0.3887$, **ns**) | `0.7083` ($p=0.1308$) |
| **Clean `pos_weighted`** (`emb__d0`) | **`FAIL`** (`NO_GO 3/5`) | **`0.6597`** `[0.4236, 0.8752]` ($p=0.0989$) | `0.7222` `[0.4931, 0.9167]` ($p=0.0342$) | `0.5833` `[0.3403, 0.8125]` ($p=0.2569$) | `-0.0625` `[-0.3333, +0.2083]` ($p=0.6941$, **ns**) | **`0.5208`** ($p=0.4764$) |
| **Clean `query_clause`** (`emb__d0`) | **`FAIL`** (`NO_GO 3/5`) | **`0.6597`** `[0.4167, 0.9167]` ($p=0.0989$) | `0.7222` `[0.4931, 0.9167]` ($p=0.0342$) | `0.5833` `[0.3403, 0.8125]` ($p=0.2569$) | `-0.0625` `[-0.3194, +0.1806]` ($p=0.6542$, **ns**) | **`0.4792`** ($p=0.5692$) |

- **Non-Significance vs. Linear CKA & Statistical Power**: Even in the original run, `-Linear CKA`'s 95% CI (`[0.4931, 0.9167]`) crosses `0.50`, and the paired AUROC difference `Self-Atlas - (-CKA) = +0.0417 [-0.2361, +0.3125]` ($p = 0.3887$) and `Self-Atlas - Entropy = +0.1806 [-0.0903, +0.4514]` ($p = 0.1025$) are **not statistically significant**. At $n=12$ vs $12$, one-sided exact power to detect `AUROC = 0.75` is `68.05%` (`< 80%`).
- **LOSO Sensitivity (`eval_noncomm_turntable_d24`)**: Among `eval_normal` scenarios, `eval_noncomm_turntable_d24` is a sharp OOD outlier (`1.9766` orig / `1.8278` clean `pos_weighted`). Dropping it in LOSO raises original `Self-Atlas OOD` from `0.7639` to **`0.8333`** (`95% CI [0.6439, 0.9773]`, $p = 0.0028$).
- **Clean Layer-0 `anom_logic_corrupt` Autopsy**:
  Removing Mamba's Layer-0 block-0 leak caused **all 4 `anom_logic_corrupt` scenarios** to drop in `self_atlas_ood_ratio` under `pos_weighted` (`-0.0668` to `-0.0895`: `compass_scramble 1.1069 → 1.0201`, `perm_scramble 0.7944 → 0.7049`, `grid_scramble 0.6171 → 0.5503`, `counter_scramble 0.5156 → 0.4287`), plus counterfactual drops (`anom_cf_geo_false_premise 1.6279 → 1.3804`, `anom_cf_rule_paradox 0.6404 → 0.5235`), while `eval_normal` `eval_qa_factual_alphabet` rose (`1.0644 → 1.2786` / `1.5103`). Consequently, `counter_scramble` (`pos_weighted`) and `grid_scramble` (`query_clause`) ranked **24/24 (dead last)** among all 24 eval scenarios.
  - **Root Cause**: Static distance-based `Self-Atlas` inspects Layer-0-masked kNN manifold distances, which remain inside normal clusters when corrupted rules preserve syntax and local token topology (`CKA = 0.899–0.983`, `StructZ = 7.64–12.87`). In contrast, path-dependent transition curvature (**action-typed commutator norm**) explodes across all 4 `anom_logic_corrupt` scenarios (`3.3476–4.6082`; `mamba_1p4b`: `1.3000 → 1.5681 → 3.7464`), separating rule corruption from normal state worlds at **`AUROC = 0.9844`** ($p = 0.00083$ two-sided) — explicitly labeled an **exploratory (Adaptive Data Analysis, ADA)** finding on the reused `seed=17000` frozen shards pending independent held-out confirmation.

---

## 4. Honest Boundary (`E17-G4 FAIL`: Commutative vs. Non-Commutative State Separation)

- Across the 16 state-tracking scenarios (`8 comm` vs `8 noncomm`), commutator norm achieves one-directional **`AUROC = 0.7031`** (`95% CI [0.4063, 0.9375]`, $p = 0.0974$; `eval_only = 0.5625`), falling below the `0.75` gate (`E17-G4 FAIL`).
- Mean `noncomm` commutator norm (`2.7762`, `ddof=1` std `0.6244`) exceeds `comm` (`2.4623`, `ddof=1` std `0.4622`) consistently across all 3 bodies, while baseline `-Output Entropy` reaches `0.9375` (`95% CI [0.7656, 1.0000]`) due to candidate-count confounding between commutative and non-commutative prompts (compounded by 6-bit XOR task difficulty and the `eval_noncomm_affine_mod9` outlier).

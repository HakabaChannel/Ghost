# `R-6a (exp17)` Real Small OSS LLM Representation Microscope (`v0.9.0`, `GO 4/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp17_llm_microscope_colab.ipynb) · [Colab Runbook](../exp17_colab_runbook.md)

In [`experiments/exp17_llm_microscope.py`](../../experiments/exp17_llm_microscope.py) ([Viewer](../../src/ghost/viz/exp17_llm_microscope_viewer.py), [`src/ghost/probe/`](../../src/ghost/probe/)), we connect Project Ghost's null-calibrated consensus microscope directly to **3 heterogeneous real OSS LLMs** (`Qwen/Qwen2.5-1.5B`, `HuggingFaceTB/SmolLM2-1.7B`, `state-spaces/mamba-1.4b-hf`) across **36 scenarios × 160 unique prompts (`5,760` prompts, `108/108` `float32` activation shards, `0` zero rows, `0.0%` overlap, `min_edge_coverage=1.0`)**, evaluated across normalized depth (`0% / 25% / 50% / 75% / 100%`) with Layer-0 surface-edge masking.

## Curated Figures

![exp17 Depth-Step Consensus Trajectory and OFAT Preprocessing Comparison](../assets/exp17_depth_trajectory_and_ofat.png)

![exp17 Anomaly Detection Subfamily AUROC and Self-Atlas OOD Space](../assets/exp17_anomaly_subfamily_and_self_atlas.png)

![exp17 Action-Typed Sheaf Commutator Norm and Logic Corruption Diagnostics](../assets/exp17_sheaf_commutator_and_logic_corrupt.png)

![exp17 Model Telemetry, Pre-Registered Gates, Axis-2 StructZ and Auxiliary 6W Profile](../assets/exp17_model_telemetry_gates_and_6w_profile.png)

## Verified Results (`3` OSS LLMs, `108/108` `float32` shards, `E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`)

- **Depth Trajectory & Layer-0 Masking (`E17-G1/G2 PASS`)**: After masking Layer-0 surface-token edges, cross-architecture consensus peaks at **`depth=50%`**: **`CtrlCAL=0.2673`** (`CrossFam=0.2433`, `SameFam=0.3152`, `Ret=0.383`, `p=0.00498`, `RawCAL=0.5236`). OFAT preprocessing at `depth=50%` confirms `mean_center__mask_on` (`0.2344`) > `raw__mask_on` (`0.2208`) > `abtt_r1__mask_on` (`0.2076`), vs `mask_off` (`0.4730`).
- **Intrinsic Structural Significance (`E17-G3 PASS`)**: Mean `eval_normal` Axis-2 `struct_z` reaches **`10.59`** (`10.5858 >= 3.0`), with every scenario family strictly above the `3.0` rewired-null threshold (`9.25–14.01`).
- **Anomaly Separation over Baselines (`E17-G5 PASS`)**: Fit strictly on `fit_normal`, **Self-Atlas OOD Ratio** achieves overall **`AUROC=0.7639`** (`>= 0.75`), beating **`-Linear CKA` / `CKA(bidir)` (`0.7222`)** and **`Entropy(bidir)` (`0.5833`)**. On **`anom_logic_corrupt`** (subtle rule-corruption), baseline `CKA` (`0.3333`) and `Entropy` (`0.5208`) collapse while **Self-Atlas OOD (`0.7083`)** and **exploratory Sheaf Commutator (`0.9844` vs normal state)** separate cleanly.
- **Auxiliary 6W Atlas Profile (reference only, zero-drift re-aggregation `max_abs_diff = 5.773e-15`)**: `eval_anomaly = 4.879`, `eval_normal = 4.846`, `fit_normal = 4.918`; closest 6W clusters: `modular: 22`, `group: 13`, `lorenz: 1`. Logged strictly as an auxiliary profile, not as a Go/No-Go gate.
- **Honest Boundary (`E17-G4 FAIL`)**: `ActionTypedGhostSheaf` commutator norm achieves **`0.7031 < 0.75`** (`eval_only = 0.5625`), though mean `noncomm` (`2.7762`) exceeds `comm` (`2.4623`) consistently across all 3 models. Baseline `Entropy` reaches **`0.9375`** due to candidate-count confounding across commutative vs noncommutative prompts, compounded by 6-bit XOR task difficulty and the `eval_noncomm_affine_mod9` outlier.

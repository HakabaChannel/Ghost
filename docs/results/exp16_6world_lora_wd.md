# `Step 3B (exp16)` 6-World LoRA-WD, 1–4 Step Reflow, 2-Stage Rocket & `ghost-atlas-v1` (`v0.8.0`, `PARTIAL 3/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp16_6world_lora_wd_colab.ipynb) · [Colab Runbook](../exp16_colab_runbook.md)

In [`experiments/exp16_6world_lora_wd.py`](../../experiments/exp16_6world_lora_wd.py), following CPU pilot calibration ([`exp16_w6wd_pilot.py`](../../experiments/exp16_w6wd_pilot.py), `472.4s`, locking World #6 `d80_j3_scaled`), we train **90 canonical LoRA trunks** (`72` corpus + `18` held-out targets, `50,176` params, `anchored_harmonic` heads) across all **6 universes** on Colab GPU (`cuda`, `bf16` train / `fp32` eval, `4510.8s`) and package the verified `full_weights` **`ghost-atlas-v1`** 4-track dataset (`65.01 MB < 500 MB`, `103` SHA-256 checksums, [`src/ghost/atlas/`](../../src/ghost/atlas/)).

## Curated Figures

![Stage 1 6-World Corpus and Cross-World LoRA L2 Scale Asymmetry](../assets/exp16_w6_corpus_and_interpolation.png)

![Stage 2 Joint 6W SVD Retention and 24-Control Causal Evaluation](../assets/exp16_6w_svd_and_causal_controls.png)

![Stage 2 Reflow 1-4 Step Pareto Frontier and OOD Decay OFAT](../assets/exp16_reflow_pareto_and_ood_ofat.png)

![Stage 3 6-World 2-Stage Rocket Track 2B Curves and Track 2A Sculpting](../assets/exp16_6w_two_stage_rocket_curves.png)

## Verified Results (`90` trunks, Colab GPU `bf16` train / `fp32` eval, `4510.8s`, `S3B-G1/G3/G5 PASS`, `S3B-G2/G4 FAIL`)

- **Stage 1 & 2B Causal Evaluation (`S3B-G1 PASS`)**: All 6 universes train cleanly (World #6 $D_{80}$ corpus Direct **`0.7246`**, Probe **`0.3185`** = `13.8×` random `0.0231`, Oracle `0.7900`). In 0-grad causal evaluation across 24 controls, `matched` achieves **`23/24` Direct wins** (`6W mean = 0.4560`: Pendulum `0.9977`, Lorenz `0.8010`, Maze `0.7651`, Modular `0.1503`, Dyck `0.0148`, Group `0.0069`) and **`23/24` Probe wins** (`6W mean = 0.5352`), with `0.0` frozen-backbone diff and `0.0` `v3 safetensors` roundtrip diff.
- **Reflow 1–4 Step Distillation (`S3B-G3 PASS`)**: Against the 40-step Teacher (`205.46 ms`, Direct `0.4560`, Probe `0.5352`), **4-step Reflow** reaches **`107.6%` Direct (`0.4904`, `24.02×` pure-ODE speedup)**, **2-step** reaches **`103.2%` (`0.4704`, `48.36×`)**, and **1-step** reaches **`93.7%` (`0.4274`, `119.60×`)** with exact same-seed reproducibility (`0.0`).
- **6-World 2-Stage Rocket (`S3B-G5 PASS`)**: Track 2A anchor OFAT cuts regression Direct drop by **`93.6%`** (`0.837 → 0.053`, frozen diff `0.0`). Track 2B (100-step supervised TTT from `reflow_4step_matched`) beats both matched-L2 random and rewired controls across **`6/6` universes**: **Pendulum `0.996 → 0.999`**, **Lorenz `0.943 → 0.999`**, **Maze `0.840 → 0.953`** (`+0.1127`), **Modular `0.073 → 0.322`** (`+0.2493`), **Dyck `0.025 → 0.664`** (`+0.6393`; 1-step `0.78`), and **World #6 Group $D_{80}$ `0.022 → 0.301`** (`+0.2792`, vs Matched-L2 random `+0.2642`, vs Rewired-Deg `+0.0650`).
- **Honest Gate Caveats (`S3B-G2 FAIL`, `S3B-G4 FAIL`)**:
  - **`S3B-G2`**: `norm_decoupled_group` eliminates the `9.45×` cross-world raw LoRA L2 spread (`dir_l2_ratio = 1.0000×`) and outperforms `coord_zscore` on every metric (`mean SVD retention 95.11% vs 75.22%`, `5/6` worlds `95.6%–100.0%`), but minimum per-domain retention on Pendulum (`75.08%`, vs `39.43%` under `coord_zscore`) fell below the pre-registered `85%` threshold—while Pendulum 0-grad generation still achieved `0.9977` Direct / `0.9999` Probe.
  - **`S3B-G4`**: `cond_ood_decay_scale` OFAT achieved exact **`0.0` in-domain bit-invariance across `6/6` worlds**, but the fixed 5W-calibrated decay parameters (`threshold=2.5, decay_scale=1.5`) yielded `mean_rewired_ood_gate = 0.3090` (`> 0.05` threshold) under the wider 6W conditioning spread (`raw_rms = 3.61–4.56`), flagging adaptive per-cluster OOD decay scaling for future work.
- **4-Track Dataset Package (`src/ghost/atlas/` & `python -m ghost.atlas.cli`)**: Assembled and verified `artifacts/ghost-atlas-v1/` (`provenance_mode = "full_weights"`, **`65.01 MB < 500 MB`**, `103` SHA-256 checksums, `90` Track 2 GPU trunks + `2` WD models + `90` Track 3 inverse pairs + `129` `GhostGraph`s + `268` `BodyRegistry` + `68` Track 4 OOD cases + `2954` `worlds.parquet` rows); ready for upload to `HakabaChannel/ghost-atlas-v1`.

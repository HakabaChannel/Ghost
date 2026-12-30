# `World #6 (exp15)` Non-Abelian Finite Groups & 6W Atlas (`v0.7.0`, `PASS 5/5`)

[← Back to Results Index](README.md) · [Main README](../../README.md) · [Colab Notebook](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp15_group_ood_colab.ipynb)

In [`experiments/exp15_group_ood_and_exec.py`](../../experiments/exp15_group_ood_and_exec.py), we expand Project Ghost to **World #6 (Non-Abelian Finite Groups)** across **19 unique group worlds** (`12` $D_{80}/D_{83}/D_{85}/D_{86}$ corpus × 3 seeds, `3` unseen holdouts $D_{82}/D_{88}/D_{91}$, `2` diameter-ladder $D_{80}$ worlds, and `2` solvability contrast worlds $S_4 \times \mathbb{Z}_7$ and $S_5$) using topology-preserving Farthest-Point subsampling (`GHOST_STATE_SAMPLING_VERSION = "dispersed_thinning_v2"`, `0.0%` string overlap, `15/15` $D_n$ target worlds passing).

## Curated Figures

![Dual-Track Verification: Track G Mode 1, Commutator Separation, and Track A Harmonic + Atlas v1](../assets/exp15_dual_track_g_commutator_and_a_harmonic.png)

![Cayley Diameter Ladder and Solvability Contrast (D80 vs S4xZ7 vs S5)](../assets/exp15_diameter_ladder_and_solvability.png)

![World #6 Heterogeneous 3-Body Accuracy and Consensus Ghost Audit](../assets/exp15_group_bodies_and_consensus.png)

![5-World to 6-World Atlas Expansion, Fault Closure and Broken-Noise Rejection](../assets/exp15_five_to_six_world_fault_closure.png)

## Verified Results (`19` group worlds, Colab GPU `bf16` train / `fp32` eval, `1915.34s`, `PASS 5/5`)

- **5W → 6W Zero-Drift Atlas Closure (`W6B-G2`)**: The 5W Atlas detects **12/12** corpus and **3/3** unseen holdouts as `unknown_frontier`; adding the 6th `group` cluster closes **3/3** holdouts (`holdout_d82: 1.924 → 0.436`, `holdout_d88: 2.469 → 0.623`, `holdout_d91: 2.117 → 0.568`) with **`0.0000`** existing-cluster threshold drift, **`0.0000`** roundtrip diff, **38/38** Broken Noise rejection, and **`37.07×`** mean Axis-1 speedup (`min = 21.36×`).
- **Undirected Isomorphism Control & `2.33 × 10^13×` Commutator Separation (`W6B-G3`)**: `dihedral_n80_std` ($D_{80}$) and `abelian_prism_n80_std` ($\mathbb{Z}_{80} \times \mathbb{Z}_2$) have **identical** undirected Cayley distance matrices (`gt_axis1_ood_diff = 0.0` at `2.5765`), yet `ActionTypedGhostSheaf` commutator norms separate them by **`2.33 × 10^13×`** (**`17.8885`** vs **`7.683e-13`**), and Track G Mode 1 achieves **`1.000` (100% 0-backprop exact accuracy)** across all 6 group families with `transition_edge_coverage == 1.0`.
- **Non-Solvable $S_5$ Collapse & Shallow-Layer Trap (`Section 2`)**: On non-solvable **$S_5$** (`contrast_symmetric_s5_s42`), causal 4-layer `GroupTransformerBody` collapses to **`11.25%`** (`0.1125`) while `GroupGRUBody` reaches **`94.75%`** (`0.9475`) and `GroupPairCNNBody` reaches **`58.75%`** (`0.5875`)—and Track G Mode 1 executes $S_5$ at **`1.000`**. Moreover, unsupervised `select_best_ghost_layers` exhibits a **Shallow-Layer Trap** on $S_4 \times \mathbb{Z}_7$ (`consensus@0.60 = 0.0260` vs `diagnostic_latent_only@0.60 = 0.1011`) and $S_5$ (`0.0014` vs `0.0722`), while beating `max(Raw)` and `max(Null)` in **18/19** worlds.
- **Track A & `ghost-atlas-v1` (`W6B-G4`)**: Track A `anchored_harmonic` lifts `d80_j3_s42` (`direct_acc: 0.0125 → 0.2550`, `effective_rank: 2.57 → 11.93`), and `ghost-atlas-v1` validates **`40,094` transition records** across all 19 worlds with **100%** exact group multiplication match.

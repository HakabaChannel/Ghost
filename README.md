# Project Ghost

**Aristotelian Local-Neighborhood Consensus Manifolds ("Ghosts") & Labelless Cross-Modal Reverse Projection ("Genesis")**

[![Release: v0.10.0](https://img.shields.io/badge/release-v0.10.0-blueviolet.svg)](CHANGELOG.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25892839.svg)](https://doi.org/10.5281/zenodo.25892839)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Citation: CFF](https://img.shields.io/badge/citation-CITATION.cff-informational.svg)](CITATION.cff)
[![Runtime: CPU + Colab GPU](https://img.shields.io/badge/runtime-CPU%20%2B%20Colab%20GPU%20(bf16)-orange.svg)](#quickstart-cpu--colab-gpu)
[![Open exp17 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp17_llm_microscope_colab.ipynb)
[![Open exp16 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp16_6world_lora_wd_colab.ipynb)

**Project Ghost** is an independent research codebase testing the **Aristotelian Representation Hypothesis** (Gröger et al., ICML 2026): when heterogeneous neural networks ("**Bodies**") learn the same underlying domain through completely different input modalities and architectures, do they converge on a shared **local-neighborhood manifold** ("**Ghost**")—and can that Ghost be **transplanted back** into another architecture **without labels**?

Across **6 structurally distinct synthetic universes** (Pendulum $S^1$, Chaotic Lorenz, Modular Addition $\mathbb{Z}_{59}$, Branching Maze, Dyck-$k$ / DFA Grammars, and Non-Abelian Finite Groups $D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$) and **3 real small OSS LLMs** (`Qwen2.5-1.5B`, `SmolLM2-1.7B`, `mamba-1.4b-hf`), Project Ghost provides a pure-NumPy calibrated core (`src/ghost/core/`), a 4-track benchmark package (`ghost-atlas-v1`), 0-grad LoRA Weight Diffusion + 1-step Reflow, direct-on-Ghost sheaf execution, and a Layer-0 surface-controlled LLM representation microscope (`src/ghost/probe/`).

---

## Latest Updates

- **2026-12-30 (`v0.10.0`)** — **`exp17d` Real-LLM Active Orthogonal Steering & Phase 2B Audit (`PARTIAL_GO 2/5`)**: Bit-exact `d75%` forward-pass steering across 3 OSS LLMs (`48` GPU shards, `cos=0.99978`, `G1/G2 PASS`, `G3` `9/10`, `G5` `5/6`, `G4` Mode B FAIL). Proves **8D causal localization** (`94.8%` of full Oracle), isolates destination-selective **`TRUE_PUSH`** vs `pure_zero_out` Softmax spillover (`tp=-0.0265`) and `haar_random` (`-0.0048`), compares `k=8` vs `k=16`, and decomposes `38/48` `LOW_READOUT` into **`50.0%` (`24/48`) commutative internal limits** (`14.06%`) + **`29.2%` (`14/48`) non-commutative readout-bottleneck candidates** (`61.38%` vs `23.4%`). → [Full Report](docs/results/exp17d_sheaf_steer.md)
- **2026-12-30 (`v0.10.0`)** — **`exp17b`–`exp17c` Real-LLM Zero-Shot Cross-Architecture Orthogonal Transport (`STRONG_GO 4/5`)**: Pure-CPU analysis on the 108 frozen `exp17` shards falsifies static kNN smoothing (`exp17b`), promotes action-typed orthogonal transport (`fit_orthogonal_gauge` / `conjugate_sheaf_operators`) to `ghost.core.sheaf`, and achieves **Mamba ↔ Transformer** zero-shot lexical-free `s2s` transfer (**`88.1%` 1-step / `77.6%` 2-step retention**) + latent rollout task decoding (**Mamba `19.8% → 35.0%`**), audited across `k=2..23` DOF, $R^2 \approx 2\cos - 1$ shrinkage, and strict `flip_only`/`unknown_dst_only` slices. → [Full Report](docs/results/exp17b_17c_sheaf_transfer.md)
- **2026-12-30 (`v0.9.0`)** — **`R-6a (exp17)` Real Small OSS LLM Representation Microscope (`GO 4/5` Orig / `NO_GO 3/5` Clean Layer-0)**: Cross-architecture consensus peaks at `depth=50%` (`CtrlCAL=0.2673` orig, `0.2698` clean `pos_weighted`, `0.2780` `query_clause`, `p=0.00050` at `n_perm=2000`), `StructZ=10.59`, `Self-Atlas OOD=0.7639` orig (vs `0.6597` clean `emb__d0`; paired diff vs `-CKA 0.7222` ns), and exploratory rule-corruption `Commutator=0.9844` (ADA). → [Full Report](docs/results/exp17_llm_microscope.md)
- **2026-12-29 (`v0.8.0`)** — **`Step 3B (exp16)` 6-World LoRA-WD & `ghost-atlas-v1` (`PARTIAL 3/5`)**: 90 GPU-trained `anchored_harmonic` LoRA trunks (`23/24` causal wins), 1–4 step Reflow (`119.6×` / `24.0×`), **6/6** 2-Stage Rocket wins, and verified `full_weights` `ghost-atlas-v1` (`65.01 MB`). → [Full Report](docs/results/exp16_6world_lora_wd.md)
- **2026-12-22–29 (`v0.4.0–v0.7.0`)** — Foundations, Zero-Label Instant Grokking (`exp08`), Zero-Drift 2-Axis OOD (`exp10–11`), Anchored LoRA-WD (`exp12–13`), Direct-on-Ghost Execution (`exp14`), and World #6 Non-Abelian Groups (`exp15`). → [Full Changelog](CHANGELOG.md)

---

## Featured Result: `exp17c` Zero-Shot Mamba ↔ Transformer Sheaf Operator Transfer (`STRONG_GO 4/5`)

Reusing the **108 frozen Stage 1 `float32` activation shards** from [`exp17`](docs/results/exp17_llm_microscope.md) on local CPU (zero additional GPU runs), [`experiments/exp17c_sheaf_transfer_pilot.py`](experiments/exp17c_sheaf_transfer_pilot.py) ([Full Report](docs/results/exp17b_17c_sheaf_transfer.md)) fits orthogonal action Sheaf operators $Q_a^{(A)}$ on a donor LLM and transports them zero-shot to a different architecture via $\widehat{Q}_a^{(A \to B)} = R_{A \to B}\, Q_a^{(A)}\, R_{A \to B}^\top$, where $R_{A \to B}$ sees **only static base states (zero target transitions)**.

![exp17c Zero-Shot Cross-Architecture Sheaf Transfer](docs/assets/exp17c_pillar2_cross_arch_sheaf_transfer.png)

![exp17c End-to-End Latent Sheaf Rollout Task Decoding](docs/assets/exp17c_pillar3_sheaf_rollout_decoding.png)

- **Lexical-Free Zero-Shot Cross-Architecture Transfer (`E17C-G1/G2/G4 PASS`)**: Across all 16 normal state-tracking scenarios (`0.0%` GroupKFold overlap, `100%` train-edge coverage), Mamba ↔ Transformer transfer achieves **`88.09%` 1-step retention** (`0.3676` vs Unaligned `0.1955`, Shuffled Gauge `0.1546`, Rewired Null `0.1065`, Layer-0 `0.3368`) and **`77.64%` non-returning 2-step ($Q_b Q_a$) retention** (`0.2582` vs Null `0.0736`, Shuffled `0.0545`).
- **End-to-End Latent Rollout Decoding (`E17C-G5 PASS`)**: Rolling unseen `d75` base states forward via $\widehat{Q}_a$ without running the action prompt lifts **`mamba_1p4b` from `19.8%` native output to `35.0%` (`+15.2 pt`)** (`Self Sheaf: 36.0%`), and doubles accuracy on `commutative` tasks (`11.5% → 27.5%`).
- **Honest Boundary (`E17C-G3 FAIL` & `exp17b` Falsification)**: Prompt-transition (`u -> v`) transfer fails `G3` (`77.9% < 85%`, `Layer-0 Donor = 0.8397 > 0.7291`) due to base-prompt lexical overlap—demonstrating why lexical-free `s2s` is essential. Static undirected kNN smoothing (`exp17b`) was also falsified and demoted to a Negative Control. See the [full `exp17b–17c` report](docs/results/exp17b_17c_sheaf_transfer.md) for all 6 figures and tables.

---

## Verified Milestone Overview

Detailed figures, causal control tables, and honest scope caveats for every phase are archived in [`docs/results/`](docs/results/README.md).

| Milestone | Scope | Gate / Status | Key Verified Result | Detailed Report |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 1–2** (`exp01–02`) | Pendulum ($S^1$), Lorenz Chaos | Verified | Null-calibrated cross-modal consensus Ghosts (GT Precision `67.2%` / `92.4%`) | [Phase 1–5](docs/results/phase1_to_5_foundations.md) |
| **Phase 3–4** (`exp05–08`) | Continuous WD & Modular $\mathbb{Z}_{59}$ Grokking | Verified | LOMO Zero-Label Instant Grokking: **95.5% / 100.0%** 0-step frozen probe; **`wd=0.0`** Grokking in `300 / 100` steps (`15× / 42.5×`) | [Instant Grokking](docs/results/phase1_to_5_foundations.md#zero-label-instant-grokking-phase-4--m8c-3) |
| **Phase 5A / R-2 / U-2.5** (`exp09–11`) | 3W MLP-WD, Maze, Dyck-$k$/DFA, 2-Axis OOD | Verified | Zero-drift `3W→4W→5W` expansion (`Δ=0.0`), **`33.95×–35.10×`** Axis-1 filter, Cauchy Axis-2 (`76/76` BN rejection) | [OOD & 3W WD](docs/results/phase1_to_5_foundations.md#zero-drift-2-axis-ood-frontier-detection-r-2-world-45--phase-u-25) |
| **Phase U-3 / U-3.5** (`exp12–13`) | 5W Fixed-Basis LoRA-WD + Anchored Rocket | `PASS 6/6` | `anchored_harmonic` fixes $GL(32)$ gap (`-0.2997 → +0.5375`, **20/20** Direct & Probe); 1-step Reflow **`1.69 ms` (`112.7×`)**; Track 2B **5/5** | [exp12–13 Report](docs/results/exp12_13_lora_wd_rocket.md) |
| **Track G G-0.5** (`exp14`) | Direct-on-Ghost Sheaf Execution | `PASS 4/4` | Mode 1 0-backprop **15/15** (`Mod 1.000`, `Dyck 0.811`); Mode 2 **5/5 > Vanilla TF** (`0.73×–1.87×` CPU latency) | [exp14 Report](docs/results/exp14_direct_ghost_exec.md) |
| **World #6** (`exp15`) | Non-Abelian Finite Groups (19 worlds) | `PASS 5/5` | 5W→6W closure (`Δ=0.0`, `38/38` BN, `37.07×`); **`2.33 × 10^13×`** commutator separation on undirected-isomorphic Cayley graphs | [exp15 Report](docs/results/exp15_world6_groups.md) |
| **Step 3B** (`exp16`, `v0.8.0`) | 6W LoRA-WD (`90` trunks) + `ghost-atlas-v1` | `PARTIAL 3/5` | **23/24** Direct & Probe; 4-step Reflow `107.6%` (`24×`); **6/6** 2-Stage Rocket; `full_weights` `ghost-atlas-v1` (`65.01 MB`) | [exp16 Report](docs/results/exp16_6world_lora_wd.md) |
| **R-6a** (`exp17`, `v0.9.0`) | 3 Real Small OSS LLMs (`5,760` prompts) | `GO 4/5` *(Orig)* / `NO_GO 3/5` *(Clean L0)* | `depth=50% CtrlCAL=0.2673` (`pos_weighted=0.2698`, `query_clause=0.2780`, `p=0.00050`), `struct_z=10.59`, `Self-Atlas=0.7639` orig vs `0.6597` clean (vs `-CKA 0.7222` ns) | [exp17 Report](docs/results/exp17_llm_microscope.md) |
| **`exp17b`–`17c`** | Real-LLM Orthogonal Transport (`108` shards, CPU) | `STRONG_GO 4/5` | Static kNN falsified (`exp17b`); Mamba ↔ TF zero-shot `s2s` transfer (**`88.1%` 1s / `77.6%` 2s**), Mamba rollout **`19.8% → 35.0%`** | [exp17b–17c Report](docs/results/exp17b_17c_sheaf_transfer.md) |
| **`exp17d`** | Active `d75` Steering (`48` GPU shards) | `PARTIAL_GO 2/5` | Bit-exact hooks (`cos=0.99978`), `G1/G2 PASS`, `8D` = `94.8%` Oracle, `TRUE_PUSH` + `pure_zero_out` / `haar_random` controls, `50.0%` + `29.2%` readout split | [exp17d Report](docs/results/exp17d_sheaf_steer.md) |

---

## Quickstart (CPU & Colab GPU)

All unit/contract tests and `--quick` experiments run locally on CPU; full multi-world and real-LLM runs support `--device auto --bf16 --resume` with atomic `.safetensors` checkpoints on Colab GPU.

```bash
# 1. Clone and install (core + PyTorch bodies + safetensors + matplotlib viz + pytest-xdist)
git clone https://github.com/HakabaChannel/Ghost.git
cd Ghost
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[all,dev]"

# 2. Memory-Safe Verification Suite
# IMPORTANT: Avoid `-n auto` on ~8 GiB RAM / WSL setups (full-core PyTorch workers can exhaust RAM).
pytest -q -m "not slow" -n 3 --dist loadfile   # Tier 1: Fast contract, math, AST & viewer tests
pytest -q -m "slow" -n 2 --dist loadfile       # Tier 2: Slow E2E / --quick experiment tests

# 3. Fast CPU verification of key experiments
python experiments/exp08_instant_grokking.py --quick
python experiments/exp13_u35_anchored_rocket.py --quick
python experiments/exp14_g0_direct_ghost_exec.py --quick
python experiments/exp15_group_ood_and_exec.py --quick

# 4. Build and verify ghost-atlas-v1 (< 500 MB 4-track Parquet + safetensors package)
python -m ghost.atlas.cli build --output-dir artifacts/ghost-atlas-v1
python -m ghost.atlas.cli verify --atlas-dir artifacts/ghost-atlas-v1

# 5. Read-only re-rendering of PNGs + HTML reports from an existing summary.json
python -m ghost.viz.exp17_llm_microscope_viewer --summary-json artifacts/exp17_llm_microscope/summary.json --out-dir artifacts/exp17_llm_microscope/report --render-only
python -m ghost.viz.w6_lora_wd_viewer --summary-json artifacts/exp16_6world_lora_wd/summary.json --out-dir artifacts/exp16_6world_lora_wd/report --render-only
```

### 1-Click Google Colab Notebooks ([`notebooks/`](notebooks/))
- [`exp17d_sheaf_steer_colab.ipynb`](notebooks/exp17d_sheaf_steer_colab.ipynb) — `exp17d` Active Cross-Architecture Orthogonal Sheaf Steering ([Runbook](docs/exp17d_colab_runbook.md))
- [`exp17_llm_microscope_colab.ipynb`](notebooks/exp17_llm_microscope_colab.ipynb) — `R-6a` Real OSS LLM Representation Microscope ([Runbook](docs/exp17_colab_runbook.md))
- [`exp16_6world_lora_wd_colab.ipynb`](notebooks/exp16_6world_lora_wd_colab.ipynb) — Step 3B 6-World Harmonic Anchored LoRA-WD & 2-Stage Rocket ([Runbook](docs/exp16_colab_runbook.md))
- [`exp15_group_ood_colab.ipynb`](notebooks/exp15_group_ood_colab.ipynb) — World #6 Non-Abelian Finite Groups & 5W→6W Atlas Closure
- [`exp13_u35_anchored_rocket_colab.ipynb`](notebooks/exp13_u35_anchored_rocket_colab.ipynb) · [`exp12_u3_5world_wd_colab.ipynb`](notebooks/exp12_u3_5world_wd_colab.ipynb) · [`exp11_dyck_ood_colab.ipynb`](notebooks/exp11_dyck_ood_colab.ipynb) · [`exp08_instant_grokking_colab.ipynb`](notebooks/exp08_instant_grokking_colab.ipynb)

---

## Repository Architecture & Documentation Map

```text
src/ghost/
├── core/       # Pure Python + NumPy ONLY (INV-1: zero torch/sklearn imports; ActionTypedGhostSheaf & orthogonal gauge transfer)
├── probe/      # Real-LLM microscope: Layer-0 masking, preprocessing OFAT, Self-Atlas OOD, commutator, projection, transfer & active steering
├── atlas/      # ghost-atlas-v1 4-track Parquet + safetensors dataset builder, strict validators & CLI
├── worlds/     # 6 Worlds: Pendulum (S^1), Lorenz, Modular (Z_p), Maze, Dyck-k / DFA, Finite Groups (D_n/S_4/S_5/S_4×Z_7)
├── bodies/     # Heterogeneous Bodies (MLP, Vision/1D/Pair CNN, GRU, Transformer across all 6 worlds)
├── eval/       # Spectral/geodesic fingerprints, layer selector, Pareto, 2-Axis OOD detector (Cauchy + cluster-independent)
├── genesis/    # Soft-Normalized Cosine sculpting, Rewired Nulls, FixedBasisLoRATrunk, anchored_harmonic heads, v3 WD + Reflow
├── substrate/  # Track G Direct-on-Ghost execution: ActionTypedSheafExecutor, SheafHopfieldSubstrate, GeometricAttachmentBoundary
├── runtime/    # Device resolution (--device auto), bf16 guardrails (fp32 geometry/SVD/OOD), atomic .safetensors resume
└── viz/        # Reproducible PNG & single-file HTML viewers (AST-isolated from torch/worlds)
experiments/    # Reproducible end-to-end scripts (exp01 .. exp17d)
notebooks/      # 1-click Google Colab notebooks (exp08, exp11, exp12, exp13, exp15, exp16, exp17, exp17d)
docs/           # Architecture invariants, roadmaps, Colab runbooks, and docs/results/ milestone reports
tests/          # 3-tier pytest suite (AST INV-1 isolation, OFAT wiring, contract & viewer QA)
```

Core design invariants (detailed in [`docs/architecture.md`](docs/architecture.md)):
- **`INV-1` Strict Layer Isolation**: `src/ghost/core/` depends solely on stdlib + `numpy`; `src/ghost/viz/` never imports `torch`, `scipy`, `pickle`, or `ghost.worlds` (enforced by AST tests).
- **`INV-4` Mandatory Null Calibration**: Raw global similarity (e.g., uncalibrated CKA) is never used to claim Ghost convergence; permutation-null statistics are required fields on `GhostGraph`.
- **Rewired-Null Causal Controls & 2-Axis OOD**: Causal reverse-projection claims are always benchmarked against degree-preserving edge-rewired nulls (`src/ghost/genesis/null_graphs.py`), separating unknown topologies from broken noise via 2-axis OOD + Cauchy-stabilized intrinsic significance.

---

## 日本語ガイド / Japanese Research Notes

Project Ghost（`v0.10.0`）の設計判断・ロードマップ・実験ガバナンス規則および note 連載記事は以下から参照できます。

- **実験結果アーカイブ（英語・図表完備）**: [`docs/results/README.md`](docs/results/README.md)
- **全体ロードマップ・現在地**: [`docs/roadmap.md`](docs/roadmap.md)
- **修正・アプデロードマップ（Phase U-1 〜 U-3）**: [`docs/upgrade_roadmap.md`](docs/upgrade_roadmap.md)
- **研究長期ロードマップ（Ghost Atlas・合成・3 層審判仮設計）**: [`docs/research_longterm_roadmap.md`](docs/research_longterm_roadmap.md)
- **アーキテクチャ不変条件・実験ガバナンス規則 (`R-1..R-7`)**: [`docs/architecture.md`](docs/architecture.md)
- **逆射影 (`genesis/`) 設計ドキュメント**: [`src/ghost/genesis/README.md`](src/ghost/genesis/README.md)
- **長期構想メモ（横軸×縦軸・未知トポロジー探索）**: [`docs/future_vision_ghost_exploration.md`](docs/future_vision_ghost_exploration.md)

### note 連載（全 6 回・Phase 1〜4）
1. [記事 1（Phase 1 前編）: 非線形単振り子における 3 モダリティ Ghost 抽出](https://note.com/rrsnaka0112/n/n3830af5715b8)
2. [記事 2（Phase 1 後編 / M4.5）: 密度バイアス自己反証と置換ヌル校正の監査](https://note.com/rrsnaka0112/n/n8118d908e22c)
3. [記事 3（Phase 2）: ローレンツ・ストレンジアトラクタ検証と 2 宇宙比較](https://note.com/rrsnaka0112/n/n41086afe6556)
4. [記事 4（Phase 3 完全版 / M7A〜M7C-3）: ラベルレス逆射影と連続物理パラメータ 0 勾配 Weight Diffusion](https://note.com/rrsnaka0112/n/nee347911a48b)
5. [記事 5（Phase 4 前編 / M8A〜M8B）: 離散モジュラー算術 $\mathbb{Z}_{59}$ における Grokking 相転移と $S^1$ Ghost](https://note.com/rrsnaka0112/n/n7931bcc803a9)
6. [記事 6（Phase 4 後編 / M8C）: 厳格 LOMO・完全ラベルレス彫刻による 0-Step 瞬時汎化と `wd = 0` Grokking](https://note.com/rrsnaka0112/n/n363e7ff460c4)

---

## Citation & License

Released under the [MIT License](LICENSE). Theoretical foundation: Gröger et al., *"The Aristotelian Representation Hypothesis"* (ICML 2026).

- **Concept DOI (all versions)**: [`10.5281/zenodo.25892839`](https://doi.org/10.5281/zenodo.25892839)
- **`v0.10.0` Version DOI** (`HakabaChannel/Ghost` `v0.10.0` @ `bb0e33d`, `2027-01-02`): [`10.5281/zenodo.25892840`](https://doi.org/10.5281/zenodo.25892840)

If you build on Project Ghost, please use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or cite:

```bibtex
@software{hakabachannel_2027_ghost_v0100,
  author       = {HakabaChannel},
  title        = {{Project Ghost: Aristotelian Local-Neighborhood Consensus Manifolds \& Labelless Cross-Modal Reverse Projection}},
  month        = jan,
  year         = 2027,
  publisher    = {Zenodo},
  version      = {v0.10.0},
  doi          = {10.5281/zenodo.25892840},
  url          = {https://doi.org/10.5281/zenodo.25892840}
}
```

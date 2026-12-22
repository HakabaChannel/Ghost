# Project Ghost

**Aristotelian Local-Neighborhood Consensus Manifolds ("Ghosts") & Labelless Cross-Modal Reverse Projection ("Genesis")**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Tests: 257 passing](https://img.shields.io/badge/tests-257%20passing-brightgreen.svg)](tests/)
[![CPU Only](https://img.shields.io/badge/runtime-CPU%20only%20(no%20GPU%20needed)-orange.svg)](#quickstart-cpu-only)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HakabaChannel/Ghost/blob/main/notebooks/exp08_instant_grokking_colab.ipynb)

**Project Ghost** is an independent research codebase testing the **Aristotelian Representation Hypothesis** (Gröger et al., ICML 2026): when heterogeneous neural networks ("**Bodies**") learn the same underlying domain through completely different input modalities and architectures, do they converge on a shared **local-neighborhood manifold** ("**Ghost**")—and can that Ghost be **transplanted back** into another architecture **without labels**?

Across **3 structurally distinct worlds** (Nonlinear Pendulum $S^1$, Chaotic Lorenz Attractor, and Discrete Modular Addition $\mathbb{Z}_{59}$), Project Ghost demonstrates:
1. **Cross-Modal Consensus Ghosts** calibrated against permutation nulls (`src/ghost/core/` — pure Python + NumPy, zero ML framework dependencies).
2. **0-Grad Continuous Weight Diffusion** generating MLP weights in ~0.2s from Ghost geometry alone, causally separated from degree-preserving **Rewired Null** graphs.
3. **Zero-Label Instant Grokking**: Transplanting a Leave-One-Modality-Out (LOMO) 3-view Consensus Ghost into a stuck memorizing network (`weight_decay = 0.0`) yields **95.5% (MLP)** and **100.0% (Transformer)** 0-step frozen linear probe accuracy—and triggers Grokking **without weight decay** in 100–300 fine-tuning steps.
4. **Unified 3-World Weight Diffusion (`v0.5.0` / R-1)**: A single `CanonicalMLPTrunk` (14,496 params) with frozen semi-orthogonal adapters and `safetensors` serialization generates 0-grad weights across all 3 heterogeneous worlds (Pendulum, Lorenz, and $\mathbb{Z}_{59}$), paired with a domain-agnostic OOD distance decay gate (`cond_ood_decay`) that preserves in-domain generations bit-identically (`Δ = 0.0000`) while attenuating topology-destroyed Rewired Nulls (`ood_gate = 0.0000`).

---

## Highlight Result: Zero-Label Instant Grokking (Phase 4 / M8C-3)

In `experiments/exp08_instant_grokking.py`, we take a student network stuck in pure memorization on modular addition $(a + b) \bmod 59$ (`train_acc = 100%`, `val_acc ≈ 0–6%`, `weight_decay = 0.0`). We extract a 3-view Consensus Ghost from **other architectures only** (Leave-One-Modality-Out: e.g., 2× One-Hot MLP + Binary MLP → Transformer, or 2× Transformer + Binary MLP → One-Hot MLP) on **1,600 unlabeled anchors** strictly disjoint from both `train` (1,392) and `holdout_val` (489).

We then sculpt only the student's upstream representation using **Soft-Normalized Cosine contrastive graph sculpting** (`soft_norm_c = 0.5`, `wd = 2.0`, `betas = (0.9, 0.98)`, **zero labels, zero teacher logits**), and evaluate:
1. **0-Step Frozen Linear Probe** on unseen `holdout_val`.
2. **Continuation Fine-Tuning** with both `wd > 0` and **`wd = 0.0`**, controlled against a **degree-preserving Rewired Null Ghost** subjected to the exact same sculpting optimizer and L2 norm shrinkage.

![Instant Grokking Curves](docs/assets/exp08_instant_grokking_curves.png)

![Frozen Probe and Speedup Controls](docs/assets/exp08_frozen_probe_and_speedup.png)

### Verified Results (`p = 59`, `student_seed = 101`, unified hyperparameters across both architectures)

#### Exp A: Target Student = One-Hot MLP *(Teachers: 2× Transformer + Binary MLP)*
0-Step Frozen Linear Probe: Memorizing `0.00%` | Rewired Null `0.61%` | **Real Ghost `95.50%`**

| Condition | `T90` (steps) | Speedup vs Van | Speedup vs Null | Final Val Acc | Min Post-`T90` | `F_top5` | `S1_cal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_wd_pos` (`wd > 0`) | 4500 | 1.00x | 0.67x | 99.39% | 90.59% | 0.7730 | 0.1376 |
| `vanilla_wd_zero` (`wd = 0`) | — | — | — | 0.00% | — | 0.3362 | -0.0005 |
| `ghost_sculpt_finetune_wdpos` | **200** | **22.50x** | **15.00x** | 99.39% | 70.55% | 0.8333 | 0.0793 |
| **`ghost_sculpt_finetune_wd0`** (`wd = 0`) | **300** | **15.00x** | **10.00x** | **94.48%** | **89.37%** | 0.7192 | **0.1536** |
| `rewired_deg_null_sculpt_finetune` (`wd > 0`) | 3000 | 1.50x | 1.00x | 99.59% | 98.98% | 0.9909 | 0.1666 |
| `rewired_deg_null_sculpt_finetune_wd0` (`wd = 0`) | — | — | — | **0.20%** | — | 0.3115 | -0.0018 |

#### Exp B: Target Student = Transformer *(Teachers: 2× One-Hot MLP + Binary MLP)*
0-Step Frozen Linear Probe: Memorizing `6.54%` | Rewired Null `1.02%` | **Real Ghost `100.00%`**

| Condition | `T90` (steps) | Speedup vs Van | Speedup vs Null | Final Val Acc | Min Post-`T90` | `F_top5` | `S1_cal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_wd_pos` (`wd > 0`) | 4250 | 1.00x | 0.94x | 100.00% | 97.96% | 0.9881 | 0.1274 |
| `vanilla_wd_zero` (`wd = 0`) | — | — | — | 14.72% | — | 0.2501 | 0.0129 |
| `ghost_sculpt_finetune_wdpos` | **100** | **42.50x** | **40.00x** | 100.00% | 34.76% | 0.9818 | 0.1287 |
| **`ghost_sculpt_finetune_wd0`** (`wd = 0`) | **100** | **42.50x** | **40.00x** | **100.00%** | **99.59%** | 0.9477 | **0.1299** |
| `rewired_deg_null_sculpt_finetune` (`wd > 0`) | 4000 | 1.06x | 1.00x | 100.00% | 97.96% | 0.9914 | 0.1274 |
| `rewired_deg_null_sculpt_finetune_wd0` (`wd = 0`) | — | — | — | **8.18%** | — | 0.2470 | 0.0059 |

> **Scientific Honesty & Scope Caveats**
> - **Not a total-FLOP wall-clock speedup**: Sculpting runs 3,000 unlabeled epochs (~75–104s on CPU) using pre-trained cross-modal teachers. The scientific finding is **0-label cross-modal manifold crystallization** and **weight-decay-free spectral sparsification** (e.g., Transformer effective Fourier frequencies collapse from `27.36` to `3.09` without `wd` during fine-tuning, eliminating post-`T90` slingshot drops: `99.59%` vs `34.76%`).
> - **Quotient-equivalence vs $S^1$ resolution**: At high anchor density (`n_genesis = 1600, k_genesis = 25`), over `99.9%` of Ghost edges link residue-equivalent pairs `(a+b) ≡ (a'+b') (mod 59)`, making the sculpting Ghost a labelless quotient-equivalence graph. Non-degenerate $S^1$ circle geometry is evaluated separately on a sparse holdout probe (`holdout_geo = 240, k_geo = 15`).
> - **Scale**: These are controlled causal PoC experiments on toy benchmarks ($\mathbb{Z}_{59}$, 2D/3D dynamical systems), not frontier-scale LLMs.

---

## Highlight Result 2: Unified 3-World Weight Diffusion & OOD Gate (Phase 5A / R-1)

In [`experiments/exp09_unified_3world_wd.py`](experiments/exp09_unified_3world_wd.py), we unify all 3 structurally incompatible worlds (**Pendulum** $L$, **Lorenz** $\rho$, and **Modular Addition** $\mathbb{Z}_{59}$) into a **single `ConditionalWeightDiffusion` model** using a shared fixed-shape `CanonicalMLPTrunk(128, (64, 64), 32)` (14,496 params), frozen semi-orthogonal domain input adapters, two-stage Hungarian weight alignment (`max_fwd_diff = 1.22e-4`), a 75-dim multi-component-safe `GhostConditioner`, and `safetensors` serialization (`roundtrip max_abs_diff = 0.0`).

![Unified 3-World Causal Comparison](docs/assets/exp09_three_world_causal_comparison.png)

![Condition PCA and Aligned Weight SVD Manifolds](docs/assets/exp09_condition_and_weight_manifolds.png)

### Verified Results (`36-trunk` balanced 12/12/12 corpus, 5 noise seeds, `cond_ood_decay_scale = 1.5`, `threshold = 2.5`)

| World (Unseen Target) | Condition | OOD Gate | Frozen Probe (`R²` / `Acc`) | `Ref-Ghost Cal` | `Holdout R²` / `F_top5` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pendulum** (`L = 1.5`) | **`matched` (0-grad)** | `1.0000` | **`0.9999`** | **`0.5200`** | **`0.8719`** (`holdout R²`) |
| | `swapped` (← Lorenz) | `1.0000` | `0.9957` | `0.3098` | `-0.0014` |
| | `rewired_deg` / `rewired_er` | **`0.0000`** | `0.9992` | `0.4827` | `-18.5102` |
| | `random_init` | — | `0.7435` | `0.4549` | `-0.0074` |
| **Lorenz** (`rho = 32.0`) | **`matched` (0-grad)** | `1.0000` | **`0.9997`** | `0.3827`\* | **`0.7023`** (`holdout R²`) |
| | `swapped` (← Modular) | `1.0000` | `0.9913` | `0.4517` | `-1.1134` |
| | `rewired_deg` / `rewired_er` | **`0.0000`** | `0.9963` | `0.4096` | `-46.3319` |
| | `random_init` | — | `0.6043` | `0.4636` | `-0.0991` |
| **Modular** ($\mathbb{Z}_{59}$) | **`matched` (0-grad)** | `1.0000` | **`0.2855`** | **`0.0048`** | **`0.7326`** (`F_top5`) |
| | `swapped` (← Pendulum) | `1.0000` | `0.0080` | `0.0011` | `0.3718` |
| | `rewired_deg` / `rewired_er` | **`0.0000`** | `0.1240` | `0.0046` | `0.4133` |
| | `random_init` | — | `0.0035` | `0.0025` | `0.2493` |

> **Scientific Honesty & Scope Caveats (R-1 / `exp09`)**
> - **Mechanical gate verdict `PARTIAL_OR_PIVOT_REVIEW` (`10/11` gates passed)**: The single failed gate is `lorenz.ref_ghost_beats_non_random_controls` (\*`matched = 0.3827 < rewired = 0.4096 < swapped = 0.4517`). Crucially, even the `supervised_oracle` (`0.4099`) scores below `random_init` (`0.4636`) on Lorenz `ref_ghost` alignment because near-identity random projections preserve 3D input neighborhoods, whereas dynamical prediction requires warping them (`matched holdout_r2 = 0.7023` vs `random_init = -0.0991`, `rewired = -46.3319`).
> - **OFAT `cond_ood_decay` ablation (`ON = 1.5` vs `OFF = None`)**: In-domain conditions (`matched` / `swapped`, `raw_rms = 0.69–1.26 ≤ 2.5`) are bit-identical (`Δ = 0.0000`). All topology-destroyed Rewired Nulls (`raw_rms = 8.44–9.35 > 2.5`) attenuate to `ood_gate = 0.0000`, falling back cleanly to the unconditional 3-world prior (causing `rewired_deg` and `rewired_er` to overlap identically).
> - **Additional disclosures**: `holdout_r2` / `val_acc` use the frozen domain reference output head (while `frozen_probe_*`, `ref_ghost`, `gt_*`, and `F_top5` depend only on the generated trunk). Modular `test_ghost` has `44.1%` mean anchor overlap with corpus ghosts (from a strictly disjoint 541-anchor `ghost_pool`), Modular matched trunk L2 shrinks to `0.57x` (`20.04` vs `35.20`) due to multi-modal frequency averaging, and 2D weight-space SVD captures only `27.08%` of variance (24-D WD latent = `93.33%`).

---

## Full Phase 1–5 (R-1) Progression

![Three-World Ghost Atlas](docs/assets/exp07_three_world_atlas.png)

| Phase | Experiment Script | World & Modalities | Key Verified Finding |
| :--- | :--- | :--- | :--- |
| **Phase 1** | [`exp01_pendulum_ghost.py`](experiments/exp01_pendulum_ghost.py) | Nonlinear Pendulum ($S^1$) — Numeric MLP, Vision CNN, History 1D-CNN | Permutation-null calibrated alignment rises `0.2167 → 0.6317`; consensus Ghost reaches GT Precision `67.2%` / F1 `0.475`. |
| **Phase 2** | [`exp02_lorenz_ghost.py`](experiments/exp02_lorenz_ghost.py) | Chaotic Lorenz Attractor — Numeric MLP, Vision CNN, History 1D-CNN | Calibrated alignment `0.4482 → 0.5612`; consensus Ghost GT Precision `92.4%` / F1 `0.573`; builds 2-world `GhostAtlas`. |
| **Phase 3** | [`exp05_weight_diffusion.py`](experiments/exp05_weight_diffusion.py), [`exp06_continuous_weight_diffusion.py`](experiments/exp06_continuous_weight_diffusion.py) | Continuous Pendulum ($L$) & Lorenz ($\rho$) Regimes | Rectified Flow Weight Diffusion generates MLP weights in **~0.2s (0-grad)** on unseen interpolated regimes (`lorenz_rho32`: matched `ref_ghost_cal = 0.5988, R² = 0.9994` vs Rewired Null `0.3801, R² = 0.9955`). |
| **Phase 4A** | [`exp07_grokking_ghost.py`](experiments/exp07_grokking_ghost.py) | Modular Addition $\mathbb{Z}_{59}$ — One-Hot MLP, Binary MLP, Transformer | Cross-modal Ghost emerges specifically at Grokking (`mem 0.0064 → grok 0.0695`), recovering the $S^1$ circle at Precision `85.8%`. |
| **Phase 4B** | [`exp08_instant_grokking.py`](experiments/exp08_instant_grokking.py) | Modular Addition $\mathbb{Z}_{59}$ — LOMO 3-View Teacher → Stuck Student | **0-step frozen probe `95.50% / 100.00%`** (vs Null `0.61% / 1.02%`) and **`wd = 0.0` Grokking** in `300 / 100` steps (`15.0x / 42.5x`). |
| **Phase 5A / R-1** | [`exp09_unified_3world_wd.py`](experiments/exp09_unified_3world_wd.py) | Unified 3 Worlds (Pendulum + Lorenz + $\mathbb{Z}_{59}$) — `CanonicalMLPTrunk` + `safetensors` | Single Weight Diffusion model beats Rewired/Swapped/Random on `frozen_probe` & `holdout_R² / F_top5` across all 3 worlds (`10/11` gates; OOD decay gate separates Rewired Nulls at `ood_gate = 0.0000`). |

---

## Quickstart (CPU-Only)

All experiments and the entire 257-test suite run on a standard CPU—**no GPU required**.

```bash
# 1. Clone and install (core + PyTorch bodies + safetensors + matplotlib viz + pytest)
git clone https://github.com/HakabaChannel/Ghost.git
cd Ghost
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[all,dev]"

# 2. Verify all 257 contract, math, and E2E tests
pytest -q

# 3. Fast verification of Instant Grokking (~20–40 seconds on CPU, p=23)
python experiments/exp08_instant_grokking.py --quick

# 4. Full p=59 7-condition Instant Grokking reproduction (~13–18 minutes on CPU)
python experiments/exp08_instant_grokking.py

# 5. Unified 3-World Weight Diffusion (--quick ~2.5 min, full 36-trunk ~12 min on CPU)
python experiments/exp09_unified_3world_wd.py --quick
python experiments/exp09_unified_3world_wd.py
# Re-render PNGs + report.html from an existing summary.json without retraining:
python experiments/exp09_unified_3world_wd.py --render-only --output-dir artifacts/exp09_unified_3world_wd
```

Outputs are written to `artifacts/exp08_instant_grokking/`:
- `summary.json` — complete machine-readable metrics and hyperparameters
- `report.html` — self-contained interactive report with embedded figures
- `01_instant_grokking_curves.png` .. `04_teacher_ghost_and_controls.png`

---

## Repository Architecture

```text
src/ghost/
├── core/       # Pure Python + NumPy ONLY (INV-1: zero torch/sklearn/downstream imports)
│   ├── types.py             # Frozen data contracts (AnchorSet, LocalChart, GhostGraph, GhostAtlas, BodySpec)
│   ├── knn.py               # k-NN local neighborhood chart extraction
│   ├── null_calibration.py  # Permutation-null calibration removing width/depth bias
│   └── consensus.py         # Multi-body calibrated consensus Ghost & GhostAtlas builder
├── worlds/     # Pendulum (S^1), Lorenz (chaos), Modular Arithmetic (Z_p)
├── bodies/     # Numeric MLP, Vision CNN, History 1D-CNN, One-Hot MLP, Binary MLP, Transformer
├── eval/       # Graph fingerprints, spectral metrics, layer selector, Pareto & alignment probes
├── genesis/    # Soft-Normalized Cosine sculpting, Rewired Nulls, CanonicalMLPTrunk, safetensors Weight Diffusion
└── viz/        # Reproducible PNG plots & single-file HTML report generators
experiments/    # Reproducible end-to-end experiment scripts (exp01 .. exp09)
notebooks/      # 1-click Google Colab notebook for exp08
docs/           # Architecture invariants, roadmap, and future exploration notes
tests/          # 257 pytest tests (including AST dependency checks & strict fail-fast contracts)
```

Core design invariants (detailed in [`docs/architecture.md`](docs/architecture.md)):
- **`INV-1` Strict Core Isolation**: `src/ghost/core/` depends solely on the Python standard library and `numpy` (enforced via AST static analysis in `tests/test_types_contract.py`).
- **`INV-4` Mandatory Null Calibration**: Raw global similarity (e.g., uncalibrated CKA) is never used to claim Ghost convergence; permutation-null statistics are required fields on `GhostGraph`.
- **Rewired-Null Causal Controls**: Because random node permutation is a graph isomorphism, causal reverse-projection claims are always tested against degree-preserving edge-rewired nulls (`src/ghost/genesis/null_graphs.py`).

---

## 日本語ガイド / Japanese Research Notes

Project Ghost の全フェーズ（Phase 1〜4）の詳細な実験記録・考察は、以下のドキュメントおよび note 連載記事で公開しています。

- **ロードマップ・現在地**: [`docs/roadmap.md`](docs/roadmap.md)
- **修正・アプデロードマップ（Tier 1〜3 改修チェックリスト）**: [`docs/upgrade_roadmap.md`](docs/upgrade_roadmap.md)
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

Released under the [MIT License](LICENSE). Theoretical foundation: Gröger et al., *"The Aristotelian Representation Hypothesis"* (ICML 2026). If you build on Project Ghost, please cite this repository.

# Project Ghost — Roadmap

Project Ghost は、アリストテレス的表現仮説（Gröger et al., ICML 2026）に基づき、単一のモデルや観測モダリティに依存しない局所近傍アトラクタ構造（**Ghost**）を置換ヌル校正のもとで抽出し、さらに Ghost から義体モデルの表現・重みを逆射影する **Genesis（Graph Sculpting / Weight Diffusion）** を実証するための段階的ロードマップを採用している。

> **現在地（v0.8.0 — Track A Step 3B 本番完了・`hakabaChannel/ghost-atlas-v1` Hugging Face 公開完了・Fast-Track #1 `R-6a (exp17)` 完了 `GO 4/5`）**：**Phase 1 〜 Phase 4（M0 〜 M8C-3）**、**Phase 5A（Phase U-1）**、**R-1（3 宇宙統合 WD）**、**R-2 World #4（`exp10_maze_ood_and_4world`）＆ World #5（`exp11_dyck_ood`）**、**Phase U-2.5**、**Phase U-3（`exp12_u3_5world_wd`）**、**Phase U-3.5（`exp13_u35_anchored_rocket`、`PASS 6/6`）**、**Track G: Phase G-0 / G-0.5（`exp14_g0_direct_ghost_exec`、`PASS 4/4`）**、**Track A Step 3A: World #6 非可換有限群（`exp15_group_ood_and_exec`、`W6B-G1..G5 PASS 5/5`）**、**Track A Step 3B（`v0.8.0`: `exp16` Colab GPU 90 トランク `PARTIAL 3/5` ＋ `hakabaChannel/ghost-atlas-v1` `65.01 MB` HF 公開完了）** に続き、**Fast-Track #1 `R-6a (exp17)` 実小型 OSS LLM 顕微鏡 PoC**（`Qwen/Qwen2.5-1.5B`・`HuggingFaceTB/SmolLM2-1.7B`・`state-spaces/mamba-1.4b-hf`、`36×160=5,760` unique prompts、`108/108` `float32` シャード）を Colab GPU 抽出＋ローカル CPU Stage 2 再集計（6W 補助プロファイル補完）で完走し、事前登録ゲート **`GO`（4/5 PASS: `E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`）** および `exp17_llm_microscope_viewer.py` Visual QA を完了。次段は **Fast-Track #2（`G-2 / R-4` 合成 $T^2$ 1 週サニティ → `R-6b` 実科学データブラインド位相発見 / `exp18`）** を最優先で推進する（World #7+ トイ追加・R-5 10 世界ゲーム・独自 3 層 `S3B-G2/G4` 最適化・Track A `R-3` / 実 LLM LoRA-WD は解除条件つき凍結；詳細：[research_longterm_roadmap.md](research_longterm_roadmap.md)）。

**関連ドキュメント**
- 修正・アプデロードマップ（Tier 1〜3 改修チェックリスト）: [upgrade_roadmap.md](upgrade_roadmap.md)
- 研究長期ロードマップ（Ghost Atlas・合成・3 層審判仮設計）: [research_longterm_roadmap.md](research_longterm_roadmap.md)
- アーキテクチャ不変条件・実験ガバナンス規則 (`R-1..R-7`): [architecture.md](architecture.md)
- 原点構想メモ（2026-12-20 時点）: [future_vision_ghost_exploration.md](future_vision_ghost_exploration.md)

---

## 完了済みフェーズ（Phase 1 〜 Phase 4）

### Phase 1：非線形単振り子の位相空間（M0 〜 M4.5）✅
- **M0**：リポジトリ骨格、純粋 NumPy 凍結データ契約（`src/ghost/core/types.py`）、`BaseWorld` / `BaseBody` プロトコル、不変条件 `INV-1..6`・AST 依存分離テストを確立。
- **M1–M4（`experiments/exp01_pendulum_ghost.py`）**：非線形単振り子（`pendulum_nonlinear_v1`）に対し、異種 3 モダリティ義体（数値 MLP / 画像 CNN / 時系列 1D-CNN）から置換ヌル校正済み Consensus Ghost を抽出。学習により平均校正一致度が `0.2167 → 0.6317` へ上昇、合意グラフは真値位相空間に対し Precision `67.2%` / F1 `0.475` を達成。
- **M4.5（`experiments/exp01b_calibration_audit.py`）**：幅・深さバイアスに対する置換ヌル校正の監査と統計的妥当性を検証。

### Phase 2：カオス系への横展開と計測基盤強化（M5 〜 M6.5）✅
- **M5–M6（`experiments/exp02_lorenz_ghost.py`）**：ローレンツ方程式（`lorenz_attractor_v1`、ストレンジアトラクタ）へ横展開。異種 3 義体の平均校正一致度が `0.4482 → 0.5612`、真値アトラクタに対する Precision `92.4%` / F1 `0.573` を達成し、2 宇宙を束ねる `GhostAtlas` を構築。
- **M6.5（`experiments/exp02b_instrument_upgrade.py`）**：層自動選択（`layer_selector.py`）、パレート診断（`pareto.py`）、信頼性重み推定など計測基盤を強化。

### Phase 3：Genesis — 逆射影と 0-Grad Weight Diffusion（M7A 〜 M7C-3）✅
- **M7A–M7B（`exp03_mini_genesis.py`, `exp04_lorenz_genesis.py`）**：ラベルなし対照グラフ彫刻（Graph Sculpting, `src/ghost/genesis/sculptor.py`）による振り子・ローレンツの逆射影と表現崩壊診断（`probe.py`）を確立。
- **M7C-1–M7C-2（`exp05_weight_diffusion.py`）**：正準ニューロン整列（`weight_codec.py`）＋等方スカラー RMS スケーリング＋Rectified Flow（`weight_diffusion.py`）により、Ghost 条件付きで 0-grad（約 0.14〜0.22 秒）に義体 MLP の重みを直接生成。
- **M7C-3（`exp06_continuous_weight_diffusion.py`）**：振り子（重力長 $L$）とローレンツ（レイリー数 $\rho$）の連続物理レジームを単一の Weight Diffusion 空間で補間・外挿。次数保存エッジ再配線コントロール（**Rewired Null**、`null_graphs.py`）により、同型シャッフルではない真のトポロジー因果分離を実証（例：未見 `lorenz_rho32` で `matched R²=0.9994 / ref_ghost_cal=0.5988` vs `rewired_null R²=0.9955 / 0.3801`）。

### Phase 4：離散代数・Grokking と 0-Label Instant Grokking（M8A 〜 M8C-3）✅
- **M8A–M8B（`exp07_grokking_ghost.py`）**：離散モジュラー加算 $\mathbb{Z}_{59}$（`modular_add_p59_v1`）へ拡張。One-Hot MLP / Binary MLP / Transformer の 3 異種モダリティで暗記相（`mean_cal=0.0064`）から汎化相（`mean_cal=0.0695`）への相転移を観測し、真値 $S^1$ 円環トポロジーを Precision `85.8%` で抽出。
- **M8C-2 → M8C-3（`exp08_instant_grokking.py`）**：Leave-One-Modality-Out（LOMO）3 視点教師 Ghost を、暗記停滞中（`wd = 0.0`）の生徒表現へ **完全ラベルなし** で彫刻（統一 Soft-Normalized Cosine `soft_norm_c=0.5`, `wd=2.0`, `betas=(0.9, 0.98)`, `n_genesis=1600, k_genesis=25`）。
  - **0-Step 凍結線形プローブ精度**：Exp A (One-Hot MLP) **`95.50%`**（Rewired Null `0.61%`）、Exp B (Transformer) **`100.00%`**（Rewired Null `1.02%`）。
  - **Weight Decay なし（`wd = 0.0`）での Grokking 突破**：Exp A **`T90 = 300`**（vs Vanilla `wd>0` `15.0x` / vs Null `wd>0` `10.0x`）、Exp B **`T90 = 100`**（`42.5x` / `40.0x`、最終 `100.00%`、`min_post_t90 = 99.59%`）。同じ L2 ノルム縮退を受けた Rewired Null (`wd = 0.0`) は `0.20%` / `8.18%` で完全不発となり、トポロジー因果を分離。
  - **Weight-Decay-Free スペクトル疎化**：彫刻のみで有効フーリエ周波数数が Exp B で `27.36 → 3.09`（`F_top5 = 0.9477`）へ集約。
  - M8C-2 ベースライン実測は `artifacts/exp08_instant_grokking_m8c2/` に保全。

---

## 次期フェーズ（Phase 5：土台刷新と Ghost Atlas 展開）

### Phase 5A：Pre-Expansion Core Upgrade（Tier 1 改修：Phase U-1 完了 ✅）
詳細チェックリスト: [upgrade_roadmap.md](upgrade_roadmap.md)
- **`GhostConditioner` の多成分分断耐性化（完了）**：全体 Laplacian 上位 8 固有値の 0 潰れ（`n_cc >= 8`）を解消し、全成分の非ゼロスペクトル・ヒートカーネルトレース・成分サイズエントロピー・アンカー相対特徴を導入。
- **合意抽出・プローブ・彫刻 API の洗練（完了）**：`body_reliability_weights` の `extract_consensus_ghost` 連携、`BaseBody.continue_fit()` / `reset_weights=False` 追加、`losses.py` の `torch.hypot` 数値安定化、`sculptor.py` の自動 L2 / Rank 診断・`soft_cosine_preset()` 追加。
- **Canonical Trunk + Domain I/O Adapter（完了）**：固定形状の共通体幹（`CanonicalMLPTrunk`）と薄い入出力アダプタを分離し、物理系と離散代数系を単一の Weight Diffusion 空間に統合＋`safetensors` シリアライズ化（`weights_only=False` 廃止）。

### Phase 5B：Ghost Atlas Dataset（R-1 完了 ✅ → R-2 World #4–#5 ＆ Phase U-2.5 / U-3 完了 ✅ → World #6 へ）
詳細仮設計・Go/Pivot 基準: [research_longterm_roadmap.md](research_longterm_roadmap.md)
- **R-1（`exp09_unified_3world_wd`）完了**：Pendulum（`L=1.5`）・Lorenz（`rho=32.0`）・Modular $\mathbb{Z}_{59}$ の 3 異種宇宙（36 体 12/12/12 均等コーパス、`safetensors` 往復一致 `0.0`）を単一 Weight Diffusion で学習・生成し、3 宇宙すべての主指標 `frozen_probe` および `holdout_R² / F_top5` で Rewired Null 等に勝利（`lorenz.ref_ghost` のみ `oracle` 含め `random_init` 未満となったため機械ゲート判定は `PARTIAL_OR_PIVOT_REVIEW` 10/11、OFAT `cond_ood_decay` 効果も検証済み；成果物 `artifacts/exp09_unified_3world_wd/`）。
- **R-2 World #4–#5 ＆ Phase U-2.5 完了**：
  - **World #4（木・迷路最短路：`exp10_maze_ood_and_4world`）**：3 義体合意 Ghost（12/12 で `max(Raw)` / `max(Null)` 超過）と未見 `holdout_tree` での 0-grad `probe_R² = 0.8531` を実証し、4W 拡張時の課題（グローバル標準化シフト・Modular L2 非対称）を特定。
  - **Phase U-2.5（`U2.5-A / B / C`）**：`TwoAxisOODDetector` の Axis 1/2 分離 API（平均 `33.95x–35.10x` 高速化）・クラスタ独立スケーリング（3W→4W→5W 既存ドリフト `Δ = 0.0`・Known HO `6/6`）・`src/ghost/runtime/`（`bf16` 精度ガードレール＋atomic `.safetensors` resume、`5+5` vs `10` step `max_abs_diff = 0.0`）・Axis 2 整数直径量子化対策（Cauchy M 推定量 `axis2_cauchy_scale = 1.5` で漏出 `136.13 → 1.30` へ約 104 倍圧縮、Broken Noise `76/76` 棄却・実構造 `38/38` 維持）を完了。
  - **World #5（Dyck-$k$ / DFA ミニ自然言語：`exp11_dyck_ood`）**：Colab GPU (`cuda`, `bf16` 学習・`fp32` 評価) で 20 固有ワールド完走。Transformer / GRU / PairCNN 54/54 合格、深度相転移ラダー `D=4..8`（`Spearman ρ = +0.900`）、4W→5W 断層閉包（深部ホールドアウト 2/2 吸収・既存 4 宇宙ドリフト `Δ = 0.0`）を実証。
- **Phase U-3（5 宇宙統合 Fixed-Basis LoRA WD ＆ Reflow 蒸留：`exp12_u3_5world_wd`）完了**：
  - 単一凍結 `CanonicalTransformerBackbone(base_init_scale=0.1)`＋固定直交基底 `FixedBasisLoRATrunk(rank=32, 50,176 params)`＋`90D` Ghost 条件により、5 宇宙（Pendulum / Lorenz / Maze / Modular $\mathbb{Z}_{59}$ / Dyck-2）× 4 対照の **全 `20/20` 因果勝利**（Pendulum `0.9993`, Lorenz `0.9829`, Maze `0.8507` = Oracle `96.7%`, Modular `0.1065`, Dyck `0.1791`, 5W Match `0.6237`）を達成。
  - **`norm_decoupled_group` 標準化（OFAT-1）**：異種ドメイン間 L2 比 `3.94x` により `coord_zscore` / `layer_group_rms` で `9.94%` に崩壊していた最小 SVD 維持率を **`91.09%`**（`dir_L2_ratio = 1.00x`, 5W Match `0.5129 → 0.6237`）へ回復。
  - **Reflow 1–4 ステップ蒸留（`v3 safetensors` 往復差 `0.0`）**：Teacher 40-step (`173.45 ms`) に対し、4-step で **`101.02%`**（`8.74 ms`, `19.85x`）・2-step で **`100.08%`**（`4.36 ms`, `39.79x`）・1-step で **`96.03%`**（**`1.58 ms`**, **`109.50x`**）を実証。
  - **科学的境界（機械ゲート `PARTIAL 4/5`）**：`U3B-G2`（Modular `F_top5 = 0.5473`・Maze シード分散）および参照 `OutputHead` 直接差し込み `direct_metric` の $GL(32)$ 回転自由度ギャップ（5W 平均 `-0.2997`）を残課題として記録。
- **Phase U-3.5（固定調和ヘッド係留＋2 段ロケット PoC：`exp13_u35_anchored_rocket`）完了（機械ゲート `PASS 6/6`）**：
  - **GL(32) 直接差し込みギャップ解消（`anchored_harmonic` + shape-ratio スケール則）**：`build_frozen_anchored_output_head(basis="harmonic", scale=2.0 if output_dim > latent_dim else 1.0)` により、5 宇宙 × 4 対照で **Direct `20/20`・Probe `20/20` 勝利**を達成し、5W 平均 `direct_metric` を **`-0.2997 → +0.5375`** へ回復（Stage 3 OFAT: `free_head -0.3885 (7/20)` / `anchored_qr +0.5093 (18/20, Modular Solo 0.098)` / `anchored_harmonic +0.5032 (20/20, Modular Solo 0.999)`）。`anchored_harmonic` ＋ shape-ratio スケール則を Step 3（World #6 ＆ `ghost-atlas-v1`）の公式規格として採択。
  - **Reflow 1–4 step 蒸留（Direct 指標基準）**：40-step 教師（`190.82 ms`, Direct `0.5375`）に対し、**1-step で `112.69x` 純 ODE 高速化・`98.5%` 維持率**（Direct `0.5295`）・4-step で **`12.53x`・`109.4%`（Direct `0.5879`）** を達成（`v3 safetensors` 往復差 `0.0`）。
  - **Stage 4 2 段ロケット PoC（`latent_anchor_weight=2.0`＋100 step TTT）**：Track 2A（ラベルなし彫刻）で潜在係留 `w=2.0` が回帰系 Direct 低下を **`90.5%` 削減**（`0.7768 → 0.0740`）しつつ離散系でラベルなし上昇（Modular Direct `0.262 → 0.300` / Probe `0.175 → 0.233`, Dyck Probe `0.186 → 0.384`）を記録。Track 2B（教師あり TTT）では全 `5/5` 宇宙が対照に勝利し、**Modular `0.262 → 0.930`**（`F_top5: 0.128 → 0.472`）・**Dyck `0.019 → 0.521`**（`slot_acc: 0.601 → 0.924`）・**Maze `0.812 → 0.945`** を達成。
- **次ステップ（Dual-Track 並行二本柱）**：
  - **Track A（Atlas & LoRA-WD：Step 3A 完了 ✅ → Step 3B）**：
    - **Step 3A（World #6 非可換有限群：`exp15_group_ood_and_exec`、Colab GPU `cuda`/`bf16`、`1915.34s`、機械ゲート `W6B-G1..G5 PASS 5/5`）完了**：19 固有ワールド（`dispersed_thinning_v2`、再開 `9` / 新規 `10`）で $D_n$ ターゲット **`15/15`** 合格・文字列重複 `0%`。5W→6W Atlas 拡張でコーパス **`12/12`** 検出、未見ホールドアウト **`3/3`** 閉包（`0.44–0.62`）、既存 5 宇宙閾値ドリフト **`Δ = 0.0`**、6W 往復差 **`0.0`**、6W Broken Noise **`38/38`** 棄却、Axis 1 平均 **`37.07x`** 高速化を達成。Track G Mode 1 は全 6 群族で `1.000`（無向 Cayley 同型対照で `gt_axis1_ood_diff = 0.0`・交換子比 **`2.33 × 10^13x`**）、Track A `anchored_harmonic` 互換（`direct_acc: 0.0125 → 0.2550`, `probe_acc: 0.0225 → 0.1250`）、`ghost-atlas-v1` 遷移スキーマは **19 ワールド `40,094` レコード**（群積一致率 `100%`）を検証済み。
    - **Step 3B（`v0.8.0` Colab GPU 本番実行＋`hakabaChannel/ghost-atlas-v1` HF 公開完了 ✅）**：`exp16_w6wd_pilot.py`（`472.4s`）でロックした `d80_j3_scaled` を用い、`exp16_6world_lora_wd.py` を Colab GPU（`cuda`/`bf16`, `4510.8s`）で全 90 トランク本番完走（機械ゲート **`PARTIAL 3/5`: `S3B-G1/G3/G5 PASS`, `S3B-G2/G4 FAIL`**）。World #6 コーパス `direct_acc=0.7246 / probe_acc=0.3185`（Oracle `0.7900`）、24 因果対照で Direct **`23/24`** (`0.4560`)・Probe **`23/24`** (`0.5352`)、Reflow 4-step **`107.6%` (`24.02x`)** / 1-step **`93.7%` (`119.60x`)**、2 段ロケット Track 2B **`6/6` 宇宙全勝**（Group $D_{80}$ `0.022 → 0.301`, Dyck `0.025 → 0.664`, Modular `0.073 → 0.322`, Maze `0.840 → 0.953`）、`w6_lora_wd_viewer.py` 本番 Visual QA 完了。境界として `S3B-G2`（`norm_decoupled_group` 平均 `95.11%`・5 宇宙 `95.6–100%` だが Pendulum 最小 SVD `75.08% < 85%`、vs `coord_zscore 39.43%`）と `S3B-G4`（正常域 6/6 `Δ=0.0` だが固定 OOD 減衰スケールでの Rewired ゲート `0.3090 > 0.05`）を正直に記録。`src/ghost/atlas/` により実重み込み `ghost-atlas-v1`（`provenance_mode="full_weights"`, **`65.01 MB < 500 MB`**, `90` トランク＋`2` WD モデル＋`90` 逆解読ペア＋`103` チェックサム）を構築・検証し、**`hakabaChannel/ghost-atlas-v1` として Hugging Face 公開を完了**。なお、独自 3 層バックボーン上での `S3B-G2/G4` 小数点最適化および Track A `R-3`（合成 WD）／実 LLM 中間層 LoRA-WD は v2.2 方針により解除条件つき凍結とする。
  - **Track G（Direct-on-Ghost 実行基板：Phase G-0 / G-0.5 完了 ✅ → Phase G-2 自律発見 → `R-6b` 実科学データへ）**：NN 重みへ逆射影せず Ghost 自体（`src/ghost/core/sheaf.py` の純 NumPy `ActionTypedGhostSheaf`＋`src/ghost/substrate/` の `SheafHopfieldSubstrate` / `ActionTypedSheafExecutor` / `GhostSubstrateTrunkModel`）を直接計算基盤として動かすパラダイムを 5 宇宙で実証（`exp14_g0_direct_ghost_exec.py`、`artifacts/exp14_g0_direct_ghost_exec/`、専用 Viewer `src/ghost/viz/g0_direct_ghost_viewer.py`）。
    - **Phase G-0（初回ベースライン：`PARTIAL 2/4`、`artifacts/exp14_g0_baseline/` 保全）**：Mode 1（0-backprop）で 5 宇宙 `15/15` 完全勝利（$\mathbb{Z}_{59}$ `1.0000` vs スカラー `0.0180`、Dyck-2 `0.8111` vs スカラー `0.0067`）を実証した一方、Mode 2 連続 MLP 境界のバイパス（`G0-1 PARTIAL`）と CPU レイテンシ比 `3.11x–5.33x`（`G0-4 FAIL`）を課題特定。
    - **Phase G-0.5（基盤仕上げ：機械ゲート `PASS 4/4`、CPU 本番 `160.71s`、閾値緩和ゼロ）**：① 連続 Mode 2 の自由 MLP 境界を `GeometricAttachmentBoundary`（学習可能対角メトリック＋Ghost グラフ平滑化アンカー RBF＋Dirichlet 正則化、境界パラメータ比率 `2.1%–2.4%` vs TF）＋0 パラメータ固有モード標準化へ刷新、② 離散 Mode 2 に凍結 0 パラメータ Modern Hopfield 連想読み出し残差を導入、③ 数学的等価な高速化（連続アンカー軌道キャッシュ・最終ステップ信念スキップ、離散 $k$-gram 事前融合・L2 常駐単一 SGEMM、全等価差 `< 7.5e-7`）を実装。結果、**Mode 1 `15/15`・Mode 2 `15/15` 因果完全勝利**、**全 5 宇宙で Vanilla Transformer を撃破（5/5）**（Pendulum `+0.8896` vs `+0.8385`、Lorenz `+0.8647` vs `+0.7980`、Maze `+0.8217` vs `+0.6184`、Modular `0.7420` vs `0.1840`、Dyck-2 `0.6000` vs `0.4489`［OFAT `+0.398`］）、**全 5 宇宙 CPU レイテンシ比 `0.73x–1.87x <= 2.0x`（平均 `1.32x`）**、および `safetensors` 往復差 `0.0` を達成。次は Mode 1 を高速検証器とする **Phase G-2（自律 Ghost 発見ループ）** へ接続し、合成 $T^2$ の 1 週間最小サニティ通過直後に **`R-6b`（実科学データでのブラインド位相発見）** へ直結する（任意 2 週間スピンオフ枠として部分観測・ノイズ下 Sheaf vs FSM/TF 検証を併記）。

### Phase 5C：R-6 Fast-Track 前倒し並走 ＆ 3 層審判による実データ未知構造探索（v2.2 優先順）
詳細仮設計・Go/No-Go 基準・凍結ライン: [research_longterm_roadmap.md](research_longterm_roadmap.md)
- **Fast-Track #1（完了 ✅ / `R-6a`・`exp17`、`GO 4/5`）**：異種 3 小型公開 LLM（`Qwen/Qwen2.5-1.5B`・`HuggingFaceTB/SmolLM2-1.7B`・`state-spaces/mamba-1.4b-hf`、`36×160=5,760` unique prompts、`108/108` `float32` シャード）で完走し、`exp17_llm_microscope_viewer.py`（`P-6` 準拠 4 PNG + base64 `report.html`）および Visual QA を完了。**`E17-G1/G2/G3/G5 PASS`、`E17-G4 FAIL`**: `depth=50% CtrlCAL=0.2673`（`CrossFam=0.2433`, `p=0.00498`, `Ret=0.383`）、`Axis-2 struct_z=10.59`、`Self-Atlas OOD AUROC=0.7639 > CKA(bidir) 0.7222 > Entropy(bidir) 0.5833`、`anom_logic_corrupt` では CKA `0.3333` / Entropy `0.5208` 失明に対し Self-Atlas `0.7083`・探索的 Commutator `0.9844`。補助 6W Atlas プロファイル（参照のみ）は `eval_anomaly=4.879 / eval_normal=4.846 / fit_normal=4.918`（最寄クラスタ `modular: 22, group: 13, lorenz: 1`）。正直な境界：`E17-G4`（`commutator_norm_auroc=0.7031 < 0.75`, `eval_only=0.5625`, `noncomm 2.7762 > comm 2.4623`, 候補数交絡による `Entropy=0.9375` 反転）。
- **Fast-Track #2（次段・Week 3–6 / `G-2 / R-4` 合成 $T^2$ 1 週サニティ → `R-6b` 実科学データブラインド位相発見 / `exp18` 相当）**：既知 Ghost の文法合成から未知トポロジー候補を生成し、（1）Rewired-Null ＆ 実体化フィルタ、（2）未知データ上の連続 Mode 1＋凍結プローブ外挿、（3）外部オラクルの 3 層審判で検証するブラインド発見 PoC。合成 $T^2 = S^1 \square S^1$ を 1 週間の最小サニティ（汚染 0%）で通過した直後に、**実科学データ（第一候補：公開神経発火データ $S^1 / T^2$［同一セッション神経群 3 分割で `INV-2` 準拠］、代替候補：実撮影二重振り子）** でのブラインド位相発見へ直結する（原点構想メモ：[docs/future_vision_ghost_exploration.md](future_vision_ghost_exploration.md)）。
- **明示的凍結ライン（解除条件つき）**：① World #7 以降のトイ追加、② R-5 隠された 10 世界ゲームの長期化、③ 独自 3 層 LoRA-WD `S3B-G2/G4` の小数点最適化（永久凍結）、④ Track A `R-3`（合成 WD）／実 LLM LoRA-WD（`R-6a` 実証まで保留）。

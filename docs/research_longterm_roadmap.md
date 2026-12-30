# Project Ghost — 研究長期ロードマップ（Ghost Atlas・合成・3 層審判）

本ドキュメントは、現在の到達点（Phase 1〜4 / 3 宇宙の個別実証）から、**「Ghost Atlas データセット化（横軸 × 縦軸）＋統合 Weight Diffusion」** および **「仮説生成 ⇄ 3 層反証審判による未知構造探索」** へ段階的に進むための長期研究ロードマップです。

> [!NOTE]
> **仮説運用メモ**：R-1 〜 R-6 には、現在の成果と長期構想の間にある「隙間（未検証の飛躍）」をつなぐための **★仮提案ブリッジ（暫定の接続実験）** と Go / Pivot ゲートを置いています。これらは確定仕様ではなく、各段階の実測結果に応じて末尾の「改訂・ピボットログ」で更新・差し替えながら運用します。

**関連ドキュメント**
- 全体ハブ（完了履歴・Phase 5 概要）: [roadmap.md](roadmap.md)
- 修正・アプデロードマップ（Tier 1〜3 コード改修）: [upgrade_roadmap.md](upgrade_roadmap.md)
- アーキテクチャ不変条件・実験ガバナンス規則 (`R-1..R-7`): [architecture.md](architecture.md)
- 原点構想メモ（2026-12-20 時点）: [future_vision_ghost_exploration.md](future_vision_ghost_exploration.md)

---

## 全体フロー俯瞰

```mermaid
flowchart TD
    R0["R-0: 3宇宙の個別実証 (完了)"]
    B1["★ブリッジ1: Canonical Trunk による統合"]
    R1["R-1: 統一規格化・3宇宙統合 Weight Diffusion (完了)"]
    B2["★ブリッジ2: 1宇宙追加ごとの OOD 断層検知"]
    R2["Track A / R-2: 横軸×縦軸拡張 (World #4-6 完了 / ghost-atlas-v1 HF 公開完了)"]
    B3["★ブリッジ3: 合成文法 G1□G2 と層間トラジェクトリ"]
    R3["Track A / R-3: 合成の縦断 (解除条件つき保留)"]
    G0["Track G / Phase G-0 & G-0.5: Direct-on-Ghost 実行基板 (完了 PASS 4/4)"]
    G2["Track G / Phase G-2: 自律 Ghost 発見ループ (Mode 1 高速検証器)"]
    B4["★ブリッジ4: 構成的生成器と 3層反証審判 PoC"]
    R4["R-4: 3層審判エンジン・ブラインド発見 (合成 T^2 1週サニティ)"]
    B5["★ブリッジ5: 断層検知→審判→登録の最小ループ"]
    R5["R-5: オープンエンド自己拡張ループ (10世界ゲーム / R-6b 後まで保留)"]
    B6["★ブリッジ6: 低計算資源で届く3つの実世界出口"]
    R6a["R-6a (Fast-Track #1): 実小型LLM顕微鏡 PoC (exp17 / 完了 GO 4/5)"]
    R6b["R-6b (Fast-Track #2): 実科学データブラインド発見 (exp18: 神経S¹/T² or 実二重振り子)"]
    R6["R-6: 実科学データ / AI内部回路 / 離散数学予想"]

    R0 --> B1 --> R1 --> B2 --> R2 --> B3 --> R3 --> B4
    R2 --> G0 --> G2 --> B4
    B4 --> R4 --> B5 --> R5 --> B6 --> R6
    R2 -.->|"Fast-Track #1: 学習ゼロ顕微鏡"| R6a
    R4 -.->|"Fast-Track #2: 合成T² 1週検証後に直結"| R6b
    R6a -.->|"ノイズ耐性・depth_step 知見合流"| R6b
    R6a --> R6
    R6b --> R6
```

> [!IMPORTANT]
> **Dual-Track（並行二本柱）＋ R-6 Fast-Track 前倒し並走（v2.2 改訂）**：World #6 完了および `hakabaChannel/ghost-atlas-v1` の Hugging Face 公開により、[future_vision_ghost_exploration.md](future_vision_ghost_exploration.md) §6.2 の「6〜8 原子で横軸を一旦止める」条件に到達した。現行の **Dual-Track（Track A / Track G）および R-0〜R-6 の構造・`INV-1..6` 規律は一切壊さず**、合成世界を直列完走してから最後に R-6 へ行く遅延構造だけを改める。具体的には、**① `R-6a`（実小型 LLM 顕微鏡 PoC / `exp17` 相当）→ ② `G-2 / R-4（合成 $T^2$ 1 週サニティ）→ R-6b`（実科学データからのブラインド位相発見 / `exp18` 相当）** を最優先の Fast-Track として前倒し実行し、合成世界の内輪拡張は下記の「解除条件つき凍結ライン」で明確に制御する。

---

## v2.2 実行優先順：R-6 Fast-Track 前倒し並走＆凍結ライン

### Fast-Track #1：`R-6a` — 実小型 LLM 顕微鏡 PoC ＋ `ghost-probe`（完了 ✅ / `exp17`、`GO 4/5`）
- **狙い**: 学習コストゼロ（Colab T4/L4 推論フック約 15 分＋ローカル CPU 解析）で、`ghost-atlas-v1` で校正した計器を実在の公開モデルへ最速接続し、**「トイ世界＝実モデルを測る顕微鏡の校正室だった」** ことを実証する。
- **実験対象（異種 3 小型公開モデル × 2 軸計測）**:
  - 異種 3 小型 OSS モデル（1B〜2B 規模、例：Transformer 2 系統＋SSM/Mamba または別系列 1 系統）を「異種 3 義体」として隠れ表現を取得。
  - 計測する 2 軸：① **多段状態追跡・順序入替（非可換性 `A→B` vs `B→A`）**、② **反事実／幻覚誘導**（vs 正常推論：状態追跡・算術・事実 QA）。
- **実モデル投入前の必須最小手当て（実装監査反映）**:
  1. **`Shallow-Layer Trap` 回避**：[layer_selector.py](../src/ghost/core/layer_selector.py) の単層 `argmax` を使わず、**正規化深度 `depth_step`（0 / 25 / 50 / 75 / 100%）の層間トラジェクトリ比較＋Layer-0（表層トークン）エッジ制御ヌル** を導入する。
  2. **6W OOD 全層張り付き回避**：`ood_detector_6world.json` はアンカー数・次数分布差に敏感なため、`N=160` 固定・次数マッチング・埋め込み中心化（異方性除去）を行ったうえで、**主指標を Atlas 非依存の Axis-2 `struct_z` ＋正常推論層で fit した Self-Atlas Axis-1 ＋ `ActionTypedGhostSheaf` 交換子ノルム** とし、6W 検出器距離は補助プロファイルとして記録する。
- **実測結果・ゲート判定（`GO 4/5`、`artifacts/exp17_llm_microscope/`、`exp17_llm_microscope_viewer.py` Visual QA 完了）**:
  - **モデル・抽出**：`Qwen/Qwen2.5-1.5B`・`HuggingFaceTB/SmolLM2-1.7B`・`state-spaces/mamba-1.4b-hf`、`36×160=5,760` unique prompts、`108/108` `float32` シャード（ゼロ行 0、重複 0.0%、`min_edge_coverage=1.0`）。
  - **PASS ゲート（`E17-G1/G2/G3/G5`）**：`depth=50% CtrlCAL=0.2673`（`CrossFam=0.2433`, `p=0.00498`, `Ret=0.383`）、`Axis-2 struct_z=10.59`、`Self-Atlas OOD AUROC=0.7639 > CKA(bidir) 0.7222 > Entropy(bidir) 0.5833`。サブファミリー別では `anom_logic_corrupt` で CKA `0.3333` / Entropy `0.5208` が失明する一方、Self-Atlas `0.7083`・探索的 Commutator `0.9844` が分離。
  - **補助 6W Atlas プロファイル（参照のみ）**：`eval_anomaly=4.879 / eval_normal=4.846 / fit_normal=4.918`（最寄クラスタ `modular: 22, group: 13, lorenz: 1`）。`E17-G1..G5` 数値のゼロドリフト（`max_abs_diff = 5.773e-15`）確認済み。
  - **正直な境界（`E17-G4 FAIL`）**：`commutator_norm_auroc=0.7031 < 0.75`（`eval_only=0.5625`, `mean_noncomm=2.7762 > mean_comm=2.4623`）。候補数交絡による `Entropy=0.9375` 反転や 6-bit XOR 難度・`eval_noncomm_affine_mod9` 外れ値が主因であり、次段の `G-2/R-4 → R-6b`（実科学データブラインド位相発見）へ知見を合流する。
- **事前登録 Go / No-Go ゲート**:
  - **Go**: (a) Layer-0 表層統制後も `depth_step >= 50%` で異種 3 モデルの置換ヌル校正合意が有意に正、かつ (b) 正常 vs 破綻（または可換 vs 非可換）の分離で Axis-2 / Self-Atlas / 交換子のいずれかが **AUROC >= 0.75 で生 CKA・出力エントロピーを上回る** → 任意の活性化 `(N, D)` を診断できる **Colab 3 分デモ `ghost-probe`** を公開（`hakabaChannel/ghost-atlas-v1` Track 4 と連携）し、Fast-Track #2 へ合流する。
  - **No-Go**: Layer-0 除去で合意が消える、または既存ベースライン未満 → 実 LLM 診断の深追いを止め、即座に Fast-Track #2 へ切り替える。

### Fast-Track #2：`G-2 / R-4 → R-6b` — 脱・自作自演の自律 Ghost 発見 → 実科学データ直結（中期本命・Week 3–6 / `exp18` 相当）
- **狙い**: Track G Phase G-2 と R-4（3 層反証審判）の本線をそのまま推進しつつ、「自作トイ世界を自分で隠して再発見する」閉世界化を避け、**合成 $T^2$ の最小単体検証（1 週間）の直後に実科学データでのブラインド位相発見へ直結**させる。
- **2 ステップ実行手順**:
  1. **Step 1（Week 1 / 最小サニティ）**：構成的生成器（$S^1, I, \text{Lorenz}$ からの直積 $G_1 \square G_2$ 等）＋3 層反証審判を合成 2-Torus（$T^2 = S^1 \square S^1$）で単体検証（Atlas 汚染率 0%・$T^2$ 1 位指名）。合成 $D_p$ や「隠された 10 世界ゲーム」での長期足踏みは行わない。
  2. **Step 2（Week 2〜 / 実科学データ投入）**：同一コードをドメイン名非公開のまま実データへ投入する。
     - **第一候補**：**公開神経発火データ**（哺乳類の頭方向細胞 $S^1$ または海馬グリッド細胞 $T^2$ のスパイク列、数 MB）。別個体間では共通時刻アンカーが揃わないため、**同一セッション内のニューロン群 3 分割（split-half bodies）＋共通時刻アンカー $N=160$** で `INV-2` を満たす。
     - **代替候補**：**実撮影二重振り子**（実撮影動画特徴＋角度センサーによる真の異種モダリティ）。
     - **L2 審判の実装方針**：離散完全遷移表に依存せず、既存の連続 Mode 1（`SheafHopfieldSubstrate`）＋凍結線形 Ridge 外挿（`src/ghost/genesis/probe.py`）を使用する。
- **事前登録 Go / No-Go ゲート**:
  - **Go**: 実データ上で Axis-2 が Broken Noise を棄却（`struct_z >= 3.0`）し、L2 凍結プローブ外挿で真の潜在位相（$S^1$ / $T^2$）が Rewired Null および不適合原子（木・群・カオス等）を抑えて上位指名される。
  - **No-Go**: 実ノイズで合意グラフが崩壊する（`cal <= 0.05` または `LCC < 0.7`）→ 時間遅れ埋め込み等のデノイジングを見直すか、Track G 独立スピンオフ枠へ軸足を移す。

### 任意スピンオフ枠（2 週間・余力時）：Track G 部分観測・ノイズ下での非可換 Sheaf 補完（FSM 撃破検証）
- **狙い**: Track G Mode 1 の「完全遷移表（`coverage = 1.0`）ならハッシュ表／FSM で 0.01ms・100% 解ける」という弱点を正面突破する独立検証。
- **実験・Go 基準**: $D_{80}, S_4, S_5$ および非可換ステートマシンで **遷移観測率 `coverage = 1.0 / 0.5 / 0.3 / 0.2`＋遷移ノイズ 5–10%** とし、未見 `(s, a)` を含む長さ 50–200 の系列追跡で **Sheaf vs FSM（ハッシュ表）vs Transformer/GRU** を比較。`coverage <= 0.5` の未見遷移混在で、共有 $Q_a \in O(d)$ による代数補完が **FSM（KeyError で崩壊）と Transformer の双方を +20pt 以上上回れば Go**（小型 LLM 外付け非可換コプロセッサ構想へ展開）。

### 明示的凍結ライン（Explicit Freeze & 解除条件）

現行ロードマップの方針を壊さずに計算資源と時間を実世界接続へ集中するため、以下の 4 項目は **解除条件（Re-entry Trigger）を満たすまで明示的に凍結** する。

| 凍結項目 | 凍結理由（v2.2 時点の判断） | 解除条件（Re-entry Trigger） |
| :--- | :--- | :--- |
| **① World #7 以降の合成トイ世界追加** | 6 宇宙で 4 大ファミリー（連続・離散対称性・階層分岐・非可換）が揃い、`future_vision_ghost_exploration.md` §6.2 の横軸停止条件を満た済み。横追加は図鑑化と WD 干渉を招く | `R-6a` / `R-6b` の実ターゲット検証で「既存の 6 原子・合成文法では表現できない不足原子」が具体的に見つかった場合のみ追加 |
| **② `R-5`「隠された 10 世界ゲーム」の長期化** | 自分で作った合成世界を自分で隠して当てる閉世界ループに数ヶ月を溶かすリスクを回避するため | `R-6b` で実科学データ上のブラインド位相発見が成立した後の、大規模自己拡張ストレステストとして解除 |
| **③ 独自 3 層 LoRA-WD の小数点最適化（`S3B-G2/G4`）** | 独自 `d_model=64` バックボーン上での Pendulum SVD 改善（`75.08%→85%`）や固定 OOD 減衰チューニングは外部価値・汎用性が薄い | **トイ 3 層バックボーン上では永久凍結**（適応 OOD 減衰等は実モデル接続時に必要になった場合のみ新規設計） |
| **④ Track A `R-3`（合成 WD）および実 LLM 中間層 LoRA-WD** | `exp16` で 6W 容量干渉（Modular TTT 低下・`S3B-G2/G4`）と `anchored_harmonic` の $\mathbb{Z}_p$ 巡回バイアスが露呈しており、実 LLM 表現計測前の突入は早計 | `R-6a` で実 LLM 中間層の Ghost 条件ベクトルがタスク構造を分離できることを実証し、凍結 LM-head での回転不整合なしを小規模（2〜3 タスク）確認した後に解除 |

---

## 各ステージ詳細（R-0 〜 R-6）

### R-0：3 宇宙での双方向因果の確立（完了 ✅）

- **達成内容**:
  - [x] 非線形単振り子（連続・周期 $S^1$）：3 モダリティ合意 Ghost 抽出（`mean_calibrated_alignment 0.2167 → 0.6317`、GT Precision `67.2%` / F1 `0.475`）
  - [x] ローレンツ方程式（連続・カオス）：ストレンジアトラクタ抽出（`0.4482 → 0.5612`、GT Precision `92.4%` / F1 `0.573`）＋連続レジーム 0-grad Weight Diffusion（`lorenz_rho32`: `ref_ghost_cal=0.5988, R²=0.9994` vs Rewired Null `0.3801, R²=0.9955`）
  - [x] 離散モジュラー加算 $\mathbb{Z}_{59}$（M8B / M8C-3）：Grokking 後の $S^1$ Ghost 抽出（GT Precision `85.8%`）と、完全ラベルなし LOMO Ghost 彫刻による 0-step 凍結線形プローブ **`95.50%`**（Exp A: One-Hot MLP, Null `0.61%`）／**`100.00%`**（Exp B: Transformer, Null `1.02%`）、および `wd = 0.0` 下での Grokking 突破（Exp A `T90=300`, `15.0x` vs Van / `10.0x` vs Null；Exp B `T90=100`, `42.5x` / `40.0x`, `min_post_t90=99.59%`, `F_top5=0.9477`, `eff_freq=3.09`）
- **科学的な境界（誤記防止）**:
  - M8C-3 の価値は「総 FLOP・実時間の短縮」ではなく **「0-label 異種幾何結晶化と Weight-Decay-Free スペクトル疎化」** である（彫刻 CPU 実測 `75.2s / 104.3s` は Vanilla `5,000 step` の `15.4s / 56.6s` より長い）。
  - M8C-3 の彫刻 Ghost（`n_genesis=1600, k_genesis=25`）の実体は $S^1$ 隣接順序ではなく **商同値類グラフ（`d0` 99.95〜99.99%）** であり、非退化な $S^1$ 幾何評価は分離した `holdout_geo (240, k_geo=15)` で測定する。

---

### R-1：統一規格化 — バラバラの 3 宇宙を 1 本の Weight Diffusion に繋ぐ（実装・検証完了 ✅ / 境界レビュー）

- **目的・現在の隙間**:
  - 振り子とローレンツが 1 つの `ConditionalWeightDiffusion` に同居できたのは、偶然両方 `3 → 64 → 64 → 32 → 3` の同形 MLP だったからである。モジュラー算術（入出力次元が異なる）は現在同じ重み空間に入れない。
- **★仮提案ブリッジ（`exp09_unified_3world_wd`）**:
  - [upgrade_roadmap.md](upgrade_roadmap.md) Phase U-1 の `CanonicalMLPTrunk`（全宇宙共通の固定形状体幹）＋薄い `InputAdapter / OutputHead` ＋多成分耐性 `GhostConditioner` を使い、**振り子・ローレンツ・モジュラー $\mathbb{Z}_p$ の 3 異種宇宙を単一の Weight Diffusion モデルで同時学習・生成**する。
- **チェックリスト＆完了条件**:
  - [x] Phase U-1（特に多成分スペクトル強化・Canonical Trunk・`safetensors` 化）完了を確認
  - [x] `exp09_unified_3world_wd` を実装・実行（同一トランク＋ドメイン別アダプタで 3 宇宙を学習）
  - [x] 各宇宙で **Rewired Null** を対照群に置き、トポロジー因果を検証
- **実測結果・科学的境界（`artifacts/exp09_unified_3world_wd/`）**:
  - **統一コーパス・構造検証**: `CanonicalMLPTrunk(128, (64, 64), 32)`（14,496 パラメータ）で 36 体均等コーパス（12/12/12）を学習し、2 段階 Hungarian 整列（`max_fwd_diff=1.22e-04`）と `safetensors` 往復一致（`max_abs_diff=0.0`）を確認。
  - **3 宇宙での因果検証**: 3 宇宙すべての主指標 `frozen_probe` および `holdout_R² / F_top5` で Rewired Null（Deg/ER）・Swapped・Random Init に勝利（Pendulum `probe_R²=0.9999, holdout_R²=0.8719, ref_ghost=0.5200` vs Rewired `0.9992 / -18.51 / 0.4827`；Lorenz `probe_R²=0.9997, holdout_R²=0.7023` vs Rewired `0.9963 / -46.33`；Modular $\mathbb{Z}_{59}$ `probe_acc=0.2855, F_top5=0.7326, gt_s1_cal=0.0407` vs Rewired `0.1240 / 0.4133 / 0.0137`・Swapped `0.0080`）。
  - **機械ゲート判定 `PARTIAL_OR_PIVOT_REVIEW`（10/11 通過）**: `lorenz.ref_ghost_calibrated_alignment` のみ `matched=0.3827` が `random_init=0.4636`・`rewired=0.4096`・`swapped=0.4517` を下回った（`supervised_oracle=0.4099` 自身も `random_init` 未満であり、Lorenz テストアンカー上での `ref_ghost` 指標の非単調・低識別性に起因）。一方、表現力（`probe_R²=0.9997`, `holdout_R²=0.7023`）は維持されており、LoRA ピボットではなく `CanonicalMLPTrunk` 採用で R-2 へ進行可能と判断。
  - **OFAT `cond_ood_decay`（`ON=1.5` vs `OFF=None`）効果**: 正常域（`matched / swapped`）は `ood_gate=1.0` で完全不変（`Δ=0.0000`）。一方 Rewired Null は `raw_rms_norm=8.44〜9.35 > 2.5` を検知して `ood_gate=0.0000` となり、Deg/ER ともに同一の無条件出力にフォールバック。
  - **留意境界**: `holdout_r2 / val_acc` は凍結リファレンス出力ヘッドに依存する。Modular `test_ghost` は `ghost_pool`（541 点）からの 240 点サンプリングのためコーパス Ghost と平均 `44.1%` のアンカー重複を持つ（`train/probe/eval/pool` 自体は厳密排他）。Modular 生成重み L2 は多峰性平均化により `0.57x`（`20.04` vs `35.20`）へ収縮し、2D 重み SVD 累積寄与率は `27.08%`（24D WD 潜在空間は `93.33%`）に留まる。
- **Go / Pivot ゲート**:
  - **Go（条件付き実質 Go）**: 3 宇宙すべてで主指標 `probe`（および `holdout_R² / F_top5`）が Rewired Null を上回り、`CanonicalMLPTrunk` 統合が成立 → 指標特性を踏まえて **R-2** へ進む。
  - **Pivot（不要と判定）**: 固定形状 MLP トランクで離散タスクの表現力が不足する場合 → **固定ランク LoRA トランク（凍結バックボーン＋低ランク差分生成）** へ切り替える。

---

### R-2：横軸 × 縦軸の拡張 → `ghost-atlas-v1` 公開

- **目的・現在の隙間**:
  - 3 宇宙だけでは Ghost 空間に「秩序の文法」が十分立ち上がらない。一方、ただデータセットを増やすだけでは「繋がらないデモの博物館」になるため、**共通規格（Canonical Trunk）＋標準密度＋未知検知の同時検証**が必要。
- **横軸（初期デフォルト順：トポロジー的に直交する 6 宇宙）**:
  - 既存：① 連続・可積分（単振り子 $S^1 \times \mathbb{R}$）、② 連続・カオス（ローレンツ）、③ 離散・可換群（モジュラー $\mathbb{Z}_p$）
  - 新規デフォルト順：④ **木構造／迷路最短路**（分岐・ボトルネック・負曲率）→ ⑤ **Dyck-$k$ 括弧文法／有限オートマトン (DFA)**（ミニ NLP・スタック構造）→ ⑥ **非可換群 $D_n / S_4$ または制御力学系**（介入・反事実トポロジーへの入口）
- **縦軸（1 宇宙あたりの標準密度「3 × 6 × 3 キューブ」）**:
  - 異種義体 ≥ 3 × 相転移・レジームを跨ぐパラメータ 6〜10 × シード ≥ 3（＋Canonical Trunk 1 体＋ER / 次数保存 Rewired Null）
  - 6 宇宙合計でも約 144 トランク・**`safetensors` 500 MB 未満**に収め、低計算資源でも再現可能にする。
- **★仮提案ブリッジ（宇宙を 1 つ足すたびに「OOD 貼り合わせ不能性」を測る）**:
  - 単に図鑑を埋めるだけでなく、**「$N$ 宇宙しか知らない Atlas に $(N+1)$ 宇宙目（例：迷路）を見せたとき、既知チャートのどれにも貼れない＝未知の断層として異常スコアが跳ねるか？」** を毎回検証する。
  - これにより [future_vision_ghost_exploration.md](future_vision_ghost_exploration.md) §3 の「接続できないエリア（フロンティア）検知」が拡張の副産物として手に入る。
- **チェックリスト＆完了条件**:
  - [x] World #4（木構造／迷路最短路）を追加し、3 宇宙 Atlas からの OOD 断層検知を検証（完了・境界レビュー付き：`artifacts/exp10_maze_ood/`）
  - [x] World #5（Dyck-$k$ / DFA）を追加し、4 宇宙 Atlas からの OOD 断層検知を検証（完了・境界レビュー付き：`artifacts/exp11_dyck_ood/`）
  - [x] World #6（非可換群 $D_n / S_4$ または制御力学系）を追加し、5 宇宙 Atlas からの OOD 断層検知を検証（完了・境界メモ付き：`artifacts/exp15_group_ood/`、`W6B-G1..G5 PASS 5/5`）
  - [x] `ghost-atlas-v1`（`worlds.parquet`, `ghost_graphs.parquet`, `body_registry.parquet`, `safetensors`, `track4_ood/`）の **4 トラック** パッケージ化（`src/ghost/atlas/`・`65.01 MB < 500 MB`・`pyarrow`・103 SHA-256 検証・HF Dataset Card `README.md`・`exp16_6world_lora_wd` Colab GPU 90 トランク本番 `full_weights` 収録）および **`hakabaChannel/ghost-atlas-v1` の Hugging Face 公開を完了**。なお `worlds.parquet` の `description_1line` 等テキスト記述はデータセット／将来 AI 用であり、`src/ghost/core/`・`GhostConditioner`・`TwoAxisOODDetector` へリークさせない（`INV-1`）。
  - [x] OOD 検知の **Axis 1（高速一次フィルタ：`score_axis1()` / `score_axis1_batch()`）** と **Axis 2（低速・高精度な再配線検定：`score_axis2()`）** の分離 API・軸別レイテンシ記録・クラスタ独立スケーリングを Phase U-2.5（`U2.5-A`）で実装・検証完了（`N=160, B=25` で Axis 1 平均 **`33.95x`** 高速化、3W→4W 既存ドリフト `Δ = 0.0`・Known HO `6/6`；World #5 以降の診断ログでも軸別スコア・レイテンシを継続記録する）
  - [x] 新ドメイン 1〜2 個（特に World #5 の系列モデル）の義体構造を踏まえ、必要な分だけ [upgrade_roadmap.md](upgrade_roadmap.md) Phase U-3（共有バックボーン＋固定基底 LoRA トランク化等）を実施（完了・境界レビュー付き：`artifacts/exp12_u3_5world_wd/` — 単一凍結 `CanonicalTransformerBackbone(base_init_scale=0.1)`＋`FixedBasisLoRATrunk(rank=32, 50,176 params)`＋`norm_decoupled_group` により 5 宇宙 × 4 対照 **`20/20` 因果勝利**・SVD 維持率 `9.94% → 91.09%`・Reflow 1-step `1.58 ms (109.50x, 96.03%)` / 4-step `101.02%` を達成。機械ゲート `PARTIAL (4/5)`・残課題は `U3B-G2` および `direct_metric` の $GL(32)$ 回転自由度ギャップ `-0.2997`）
  - [x] **Phase U-3.5（固定調和ヘッド係留＋2 段ロケット PoC：`artifacts/exp13_u35_anchored_rocket/`）完了・Go 決定**：`anchored_harmonic`（`build_frozen_anchored_output_head(basis="harmonic")` ＋ shape-ratio スケール則 `2.0 if output_dim > latent_dim else 1.0`）により 5 宇宙 Direct `20/20`・Probe `20/20` 勝利（5W `direct_metric -0.2997 → +0.5375`）、Reflow 1-step `112.69x / 98.5%`、Track 2A `90.5%` ドリフト低下削減、Track 2B 2 段ロケット `5/5` 対照勝利（Modular `0.262 → 0.930`, Dyck `0.019 → 0.521`, Maze `0.812 → 0.945`）を達成（`PASS 6/6`）。`anchored_harmonic`＋shape-ratio 規格を `ghost-atlas-v1` 公式トランク仕様へ確定し、R-3 の 2 段ロケット実装根拠を確認（正直な境界：アンカー重複率 平均 `8.18%` / 最大 `18.57%`、Modular `min_post_t90=0.362`、Track 2A 連続系での軽微な Direct 低下、Track 2B 右打ち切り `>=2.0x` 加速比下限）。
- **実測結果・科学的境界（`artifacts/exp10_maze_ood/`）**:
  - **`R2-G1` PASS（World #4 Maze コーパス & 3 義体合意）**: 12/12 Maze コーパス＋未見ホールドアウト 2 体（`holdout_tree`, `holdout_mid_loop`）で、0% ワールド重複・厳密 4-way 排他・3 義体 `val_R² >= 0.88`（最小 `0.881`）・`LCC=1.0` を達成し、全 12/12 で 3 義体合意 Ghost が `max(Raw 3 Views)` および `max(Rewired Null)` を超過。
  - **`R2-G2` PASS（2 軸 OOD 検出器健全性）**: R-1 LOWO（`k=2`）3/3 宇宙で `AUROC=1.0`、3W Known Holdout `6/6`（100%）維持、Axis 2 `AUROC=1.0`（All/Maze vs Null）、Broken Noise 棄却率 3W `18/18`・4W `22/22`（100%）。
  - **科学的境界（`R2-G3 / G4 / G5` FAIL の事実と真因）**:
    - **`R2-G3`（相転移曲線）**: 3W 2 ブロック検出器上で **GT Maze 参照グラフ** は 6 レジームで `1.649 → 0.910`（$\rho=-0.829$；`braid=0.50` のみ `1.043`）と強い負相関を示した（先行 `r2a3` の 3 レジームでは `1.869 → 1.376 → 0.898`, $\rho=-1.000$）。一方、**学習済み `braid=0.00` 合意 Ghost**（`gt_maze_cal=0.464〜0.522`）は埋め込み誤差に由来する少数ショートカットにより広い Lorenz クラスタ内へ吸収され、Spearman $\rho=+0.325$ に反転した。
    - **`R2-G4`（4W Fault Closure）**: 4W Atlas 吸収により `holdout_mid_loop` は `lorenz 0.734 → maze 0.546` へ吸収され Broken Noise `22/22 (100%)`（`max_struct_z=1.416`）を維持した一方、`holdout_tree` は `lorenz` 近傍に留まり（`0.792 → 0.761`）、グローバル標準化シフトにより Pendulum Known HO 1 件が `1.048` へ微超過した（`5/6`）。（※後続の Phase U-2.5 `U2.5-A` / `exp10b_u25_ood_audit.py` にてクラスタ独立スケーリングを導入した結果、既存 3W クラスタの閾値・スコアドリフトは `Δ = 0.0`、Known HO は **`6/6` (100%)** へ完全解消し、R-1 LOWO `1.0 (18/18)`・Broken Noise `18/18 & 22/22`・レガシー JSON 完全互換を確認済み。）
    - **`R2-G5`（4 宇宙統合 WD & OFAT）**: 48 体整列 `max_fwd_diff=1.83e-04`・`safetensors` 往復一致 `0.0`・OFAT 正常域ビット不変 `Δ=0.0` を確認。**未見 Maze `holdout_tree`（0% 重複）で `frozen_probe_r2=0.8531`（vs Rewired `0.237/0.233`, Swapped `0.254`）** をはじめ Pendulum / Lorenz / Maze の **3/4 宇宙で勝利**した一方、Modular は Trunk L2 非対称（`35.2` vs 他 3 宇宙 `10.1–11.7`）による無条件事前分布の乗っ取りと条件付き多峰性平均縮退（`L2=18.51`）により `matched=0.1405 < rewired=0.3060` となった。
- **World #5 (`artifacts/exp11_dyck_ood/`) 実測結果・科学的境界**:
  - **実行環境・ゲート判定**: Colab GPU（`cuda`, `bf16` 学習・`fp32` 評価、`1247.5s`）で 20 固有ワールド（18 Dyck + 2 DFA）完走。`R2W5B-G2 / G3 / G5` PASS、`R2W5B-G1 / G4` FAIL（`3 PASS / 2 FAIL`）。
  - **異種 3 義体・合意 Ghost**: Transformer / GRU / PairCNN の 54/54 体（100%）が合格（`min exact_match_acc=0.9325`, `min slot_acc=0.9897`, `Oracle>Random 54/54`）。全 20/20 ワールドで `LCC=1.0, iso=0.0, string_overlap=0.0` を達成し、Dyck 18/18 の合意 Ghost が `max(Raw)` および `max(Null)` を超過（`cal=0.218–0.294`, `F1=0.380–0.462`）。
  - **深度相転移ラダー（`D=4..8`, `min_agreement=0.60`, `R2W5B-G2 PASS`）**: GT 5/5 が Quadrant II（`2.033–8.404`）を示す一方、実 3 義体合意 Ghost は浅部 `D=4,5`（`0.810, 0.871` `known_in_atlas`）→ 深部 `D=6,7,8`（`1.302, 1.010, 1.688` `unknown_frontier`）と非交絡の相転移（`Spearman ρ = +0.900`）を実証。
  - **4W→5W 拡張・断層閉包（`R2W5B-G3 PASS`）**: 既存 4 宇宙閾値ドリフト `Δ=0.0`、3W Known HO `6/6 → 6/6`（`Δ=0.0`）、5W JSON 往復差 `0.0`。4W フロンティア未見深部ホールドアウト 2/2（100%）が `dyck` へ閉包（`holdout_dyck_k2_d8: 1.489→0.469`, `holdout_dyck_k3_d6: 1.324→0.496`；`holdout_dyck_k2_d7` は 4W 境界 `0.997` → 5W `0.660 dyck`）。Axis 1 高速化は平均 `35.10x`（最小 `17.72x`）。
  - **科学的境界（`G1 / G4` FAIL の真因）**:
    - `R2W5B-G1 FAIL`: 高状態空間 Dyck 4/18 体（`k3_d7` 3 シード `deg=6.22–6.70`、`k3_d6_s142` `deg=6.83`）のみ `mean_degree < 7.0`（`LCC=1.0, iso=0.0, F1=0.404–0.460` で構造自体は健全）。
    - `R2W5B-G4 FAIL`: Broken Noise 棄却率 `33/34 (97.1%)`（Dyck/DFA BN は `22/22 = 100%`；唯一の漏れは既存密グラフ `known_3w_modular_4__degree_preserving` の Axis 2 整数直径量子化エッジケース：25 ヌルすべて直径 3 に対し対象が直径 4 で `geo_diam_mean_ratio z=256.65`, `struct_z=136.13`）。また Cross-Automaton DFA 対照 2 体（`dfa_ring_counter`, `dfa_stack_parity`）は GT では 5W でも `2/2 unknown_frontier` を維持する一方、実 3 義体合意 Ghost は 4W `2/2 unknown_frontier`（`1.254 / 1.394`）→ 5W `dyck` 縁辺へ吸収（`0.923 / 0.706`）され、32D コサイン合意の解像度境界を定量化。
    - `R2W5-A` Phase U-3 判定プローブ: `CanonicalMLPTrunk` の Dyck L2 ノルム `25.4–29.4`（連続系・迷路比 `2.18–2.91x > 2.0x`）・単独精度 `exact=0.42–0.52` を踏まえ、5 宇宙統合 WD の前に **Phase U-3（共有凍結バックボーン＋固定基底 LoRA＋ドメイン／層群別正規化）** へ進む根拠が確定。
- **World #6 (`artifacts/exp15_group_ood/`) 実測結果・科学的境界**:
  - **実行環境・サンプリング刷新・ゲート判定**: W6-B v1（BFS 由来ホール）から W6-B.2 で **`dispersed_thinning_v2`（Farthest-Point Dispersed Thinning）** へ刷新し、Colab GPU（`cuda`, `bf16` 学習・`fp32` 評価、`1915.34s`、resume `9` / 新規 `10`）で 19 固有ワールド完走。事前登録ゲート **`W6B-G1..G5` すべて `PASS 5/5`** を達成（専用 Viewer `src/ghost/viz/group_ood_viewer.py`）。
  - **異種 3 義体・合意 Ghost（`W6B-G1 PASS`）**: $D_n$ ターゲット **`15/15`** 合格、全 19 ワールドで文字列重複 `0%`。全 $D_n$ コーパス・ホールドアウト・ラダー（17/17）で `SEL@0.60` が `max(Raw)` および `max(Null)` を超過（コーパス `cal=0.219–0.255, F1=0.379–0.426, LCC=0.963–1.000`）。
  - **5W→6W 拡張・断層閉包（`W6B-G2 PASS`）**: 5W Atlas 上でコーパス **`12/12`** を `unknown_frontier` として検出。6W Atlas 拡張後の既存 5 クラスタ閾値ドリフト **`Δ = 0.0`**、6W 検出器往復差 **`0.0`**、未見ホールドアウト **`3/3`** が `group` へ閉包（`holdout_d82_j3_s342: 1.924→0.436`, `holdout_d88_j3_s342: 2.469→0.623`, `holdout_d91_j3_s342: 2.117→0.568`）、6W Broken Noise **`38/38`**（100%）棄却、Axis 1 平均 **`37.07x`** 高速化（最小 `21.36x`）を達成。
  - **Track G 実行器・交換子分離（`W6B-G3 PASS`）**: 6 群族すべてで Mode 1（0-backprop）`matched = 1.000`（Scalar `0.004–0.060`、Rewired-Deg `0.004–0.075`、Rewired-ER `0.000–0.065`）。無向 Cayley 同型対照（`abelian_prism_n80_std` vs `dihedral_n80_std`）で `gt_axis1_ood_diff = 0.0` を示しつつ、交換子ノルム比 **`2.33 × 10^13x`**（`7.68e-13` vs `17.89`）で非可換性を鮮明に分離。
  - **Track A `anchored_harmonic` ＆ `ghost-atlas-v1` 遷移スキーマ（`W6B-G4 PASS`）**: `d80_j3_s42` 互換検証で `direct_acc: 0.0125 → 0.2550`、`probe_acc: 0.0225 → 0.1250`、`effective_rank: 2.57 → 11.93`（有限性 OK、`is_collapsed=False`）。遷移スキーマは **19 ワールド `40,094` レコード**（欠損ゼロ・全必須列完備・群積一致率 `100%`）を検証済み。
  - **正直な科学的境界**: ① `contrast_s4_x_z7_s42` は層選択で浅層（`gru_1, conv_1, block_1`）が選ばれ `LCC=0.237`・6W でも `modular 3.101 (unknown_frontier)` に残留（`DIAG latent@0.60` は `cal=0.1011, LCC=0.975`）、② 非可解群 `contrast_symmetric_s5_s42` は Transformer `eval_acc = 0.1125`（GRU `0.9475`, CNN `0.5875`）で合意 `cal=0.0014`（`bRaw=False, bNull=False`）に留まる一方、Track G Mode 1 では `1.000` を達成、③ 短直径ラダー `ladder_d80_j11_s42`（`d=9`）は 6W でも `modular 2.156 (unknown_frontier)` に留まり、直径ラダー（`d=9, 12, 15`）の Consensus 5W Spearman `ρ = -1.000`（GT 5W `ρ = +1.000`）はレジーム境界として記録。
- **Go / Pivot ゲート**:
  - **Go**: 少なくとも 4〜6 宇宙で OOD 断層検知と `ghost-atlas-v1` の再現が確認できた → **R-3** へ進む。
  - **Pivot**: 特定ドメインで Canonical Trunk の精度が伸び悩む場合は、ドメイン群ごとのサブトランクまたは LoRA アダプタ方式へ再設計する。

---

### Track G（並行トラック）：Direct-on-Ghost 実行基板（Phase G-0 / G-0.5 完了 ✅ → Phase G-2）

- **目的・位置づけ（Track A との相互補完）**:
  - Track A（Weight Diffusion / LoRA 逆射影）は既存 NN への重み転写を担う一方、Track G は **「NN の重みへ逆射影せず、Ghost 層（Sheaf）自体を直接計算基盤（0-backprop / 凍結体幹）として実行する」** ことで、① 教師モデル不要の非可換アルゴリズム推論、② 境界の極小化による堅牢な因果分離、③ R-4/R-5（自律発見）の超高速検証器（Layer 2/3 直結）を確立する。
- **Phase G-0 → G-0.5 実測結果（`exp14_g0_direct_ghost_exec.py`、`artifacts/exp14_g0_direct_ghost_exec/`、CPU 本番 `160.71s`、機械ゲート `PASS 4/4`）**:
  - **純 NumPy 層分離（`INV-1` 遵守）**: `src/ghost/core/sheaf.py`（`ActionTypedGhostSheaf`、0-grad `lift_ghost_graph_to_sheaf`、教師不要 `build_action_typed_transition_sheaf`、Householder 因数分解、対称 Rewired/Swapped Null）と PyTorch 実行基板 `src/ghost/substrate/`（`SheafHopfieldSubstrate`, `ActionTypedSheafExecutor`, `GhostSubstrateTrunkModel`, `GeometricAttachmentBoundary`）および専用 Viewer `src/ghost/viz/g0_direct_ghost_viewer.py` を整備。
  - **Mode 1（完全 0-Backprop、5/5 宇宙・`15/15` 因果完全勝利）**:
    - 連続/グラフ 3 宇宙：Pendulum `+0.8999`（対 Raw `+0.0588`）、Lorenz `+0.8262`（`+0.2649`）、Maze `+0.7348`（**`+0.4339`**）、平均対 Raw `+0.2525`（`G0-2 PASS`）。
    - 離散非可換 2 宇宙：Modular $\mathbb{Z}_{59}$ **`1.0000`**（スカラー拡散 `0.0180`、`Δ+0.9820`、交換子 `1.26e-14`）、Dyck-2 **`0.8111`**（Slot `0.9361`、スカラー拡散 `0.0067`、`Δ+0.8044`、交換子 `14.01`）（`G0-3 PASS`）。
  - **Mode 2（凍結 Ghost 体幹置換、5/5 宇宙・`15/15` 因果完全勝利＆全 5 宇宙 Vanilla TF 撃破、`G0-1 PASS`）**:
    - G-0 ベースライン（`PARTIAL 2/4`、`artifacts/exp14_g0_baseline/` 保全）で露呈した連続 MLP 境界バイパスに対し、`GeometricAttachmentBoundary`（`input_dim + 1` の対角メトリック＋Ghost グラフ平滑化アンカー RBF＋Dirichlet 正則化、境界パラメータ比率 `2.1%–2.4%`）＋0 パラメータ固有モード標準化を導入し、Pendulum **`+0.8896`**（TF `+0.8385`、OFAT 因果マージン `+0.006 → +0.039`）、Lorenz **`+0.8647`**（TF `+0.7980`、`+0.016 → +0.043`）、Maze **`+0.8217`**（TF `+0.6184`、`+0.098 → +0.135`）、連続平均 **`+0.8586 >= 0.70`** を達成。
    - 離散 Mode 2 では 0 パラメータ凍結 Modern Hopfield 連想読み出し残差を導入し、Modular **`0.7420`**（TF `0.1840`、OFAT `+0.128`）、Dyck-2 **`0.6000`**（Slot `0.9172`、TF `0.4489`、OFAT **`+0.398`**）を達成。
  - **Hardware-Lottery ＆ 数値厳密性（`G0-4 PASS`）**: 連続アンカー軌道キャッシュ＋最終ステップ信念スキップ、および離散 $k$-gram 事前融合（Modular `k=3`）・L2 常駐単一 SGEMM（Dyck `batched_gemm`）により、数学的等価性（全 5 宇宙 `max_abs_diff <= 7.45e-7 < 1e-5`）と `safetensors` 往復差 `0.0` を維持しつつ、ローカル CPU 実測レイテンシ比 **`0.73x–1.87x <= 2.0x`（平均 `1.32x`）** を全 5 宇宙で達成。
  - **正直な科学的境界**: 連続 Mode 2 の Rewired Null 上でも対角入力メトリック＋線形 `gauge_align` の寄与により一定の $R^2$（Pendulum `0.850`, Lorenz `0.821`, Maze `0.687`）は残るが、全 3 宇宙・全 9 対照で Matched Ghost が一貫して上回る（因果マージン `+0.039〜+0.135`）。また Dyck Mode 2 の境界パラメータ比率は `91.2%`（`66,560 / 72,960`）であり、低ランク圧縮は次段階の最適化余地とする。
- **次ステップ（Phase G-2 → R-4 → R-6b 合流；v2.2 改訂）**:
  - [ ] Mode 1 の 0-backprop 実行器（連続 Sheaf-Hopfield ＋ 離散非可換 Action-Typed Householder）を高速検証器として接続し、まず合成 $T^2 = S^1 \square S^1$ を 1 週間の最小サニティ（汚染 0%）で通過した直後に、**`R-6b`（実科学データ：公開神経発火データ $S^1 / T^2$ または実撮影二重振り子からのブラインド位相発見）** へ直結する（詳細：冒頭 `Fast-Track #2`）。
  - [ ] （任意・2 週間独立スピンオフ枠）遷移欠損 `coverage = 0.2–0.5`＋ノイズ 5–10% 下で、非可換 `ActionTypedGhostSheaf` が FSM（ハッシュ表）と Transformer/GRU の双方を +20pt 以上上回るかを検証する。

---

### R-3：合成の縦断 — Ghost の「文法」と層間トラジェクトリ（※v2.2：合成 WD は解除条件つき保留／層間トラジェクトリ `depth_step` は `R-6a` へ前倒し）

> [!NOTE]
> **v2.2 実行順メモ**：本ステージの **層間トラジェクトリ（`depth_step`）** 検証は `R-6a`（実小型 LLM 顕微鏡 PoC）へ前倒しして実施する。一方、**合成ゼロショット WD および実 LLM 中間層 LoRA-WD** は `exp16` の 6W 干渉と `anchored_harmonic` バイアスを踏まえ、`R-6a` で実 LLM 表現の分離性を実証するまで解除条件つき保留とする（冒頭「明示的凍結ライン ④」参照）。

- **目的・現在の隙間**:
  - 「6 宇宙の図鑑（Atlas）」と「未知の仮説 Ghost を生成する探索機」の間には、**『既知の Ghost を足したり掛けたりした合成グラフが、本当に有用な帰納バイアス（重み）を生むのか？』** というミッシングリンクがある。
- **★仮提案ブリッジ（合成ゼロショット＆層間変形テスト）**:
  1. **合成演算テスト**: 既知原子の直積（例：$S^1 \square S^1 = T^2$ の 2 結合振動子、「迷路空間 × 巡回状態」）をグラフ演算で構成し、Weight Diffusion に入れたとき、未学習の複合タスクに対して凍結プローブ精度（または少数ショット適応速度）が単一原子・Rewired Null を上回るかを測る。
  2. **層間トラジェクトリ（縦軸の深化）**: 単一層の `GhostGraph` だけでなく、「浅層 → 中間層 → 深層」の 2〜3 段階の Ghost 列で条件付けすると、抽象化・不変量抽出タスク（Dyck 文法やモジュラー）の性能がどう変わるかを測る（データ構造は物理層名ではなく抽象的な計算深度ステップ `depth_step` として定義し、将来の Looped Transformer の反復トラジェクトリと互換にする）。
- **チェックリスト＆完了条件**:
  - [ ] 合成演算（直積 $G_1 \square G_2$ 等）によるゼロショット／少数ショット比較実験を実施
  - [ ] 層間トラジェクトリ条件付け（単層 vs 多層列）の比較実験を実施
- **Go / Pivot ゲート**:
  - **Go**: 0-grad 合成重みが単一原子・Rewired Null を上回る → **R-4** へ進む。
  - **Pivot / 発展本命**: 0-grad Weight Diffusion 単独では離散・未知合成への外挿や凍結ヘッド差し込みが弱い場合 → **2 段ロケット方式（0-grad WD で粗い初期化生成 ＋ 約 100 ステップの軽量 Graph Sculpting / 推論時 TTT で仕上げ）** へ移行する（M8C-3 の資産がそのまま活き、将来の動的自作 AI の推論エンジンにも直結する）。

---

### R-4：3 層反証審判エンジン ＆ ブラインド発見 PoC

- **目的・現在の隙間**:
  - 通常の GAN のように既知 Ghost で学習した Discriminator $D(\text{Ghost})$ を使うと、「既知分布 $P_{\text{known}}$ に似ているか」を判定してしまい、**本当に未知な新法則ほど Fake（棄却）とする閉世界トラップ**に陥る。
  - 実装上の注意：ランダムなノード置換シャッフルはグラフ同型でスペクトル不変なため、単一グラフの秩序性審判には使えず、`null_calibration.py` の置換ヌルも「2 グラフのアンカー整合」検定である。したがって内部審判には必ず **次数保存エッジ再配線（Rewired Null）** を使う。
- **★仮提案ブリッジ（構成的生成器 $G$ ＋ 3 層反証審判 Referee）**:
  - **生成器 $G$**: ノイズから闇雲に辺を張らず、Atlas の既知原子の合成（直積 $G_1 \square G_2$、商空間化、対称群拡張、貼り合わせ不能な空白地帯からのサンプリング）で仮説 Ghost を提案する。
  - **審判 Layer 1（内在トポロジー＆往復実現性 — 低コスト）**: Rewired Null を圧倒的に棄却するか？ `Ghost_hyp → 重み生成/彫刻 → Body → 再抽出 Ghost'` が崩壊せず（`is_collapsed == False`）往復一致するか？（※Battle A：往復整合による WD 解像度改善もここへ合流）
  - **審判 Layer 2（未知データへの予測驚き — 中コスト）**: 正体不明の観測 $X_{\text{mystery}}$ に対し、**本体凍結＋線形 Ridge プローブのみ**（`src/ghost/genesis/probe.py`）で少数ショット外挿予測し、**「Atlas 内の全既知 Ghost＋ランダム初期化＋Rewired Null」のすべてに勝つか** を競わせる（既知で解けない現象を解いた未知仮説に最高報酬が入るため、閉世界トラップを破れる）。
  - **審判 Layer 3（外部オラクル／形式検証 — 高コスト）**: 生き残った Ghost の不変量（Betti 数・群関係・スペクトルギャップ）を記号予想へ翻訳し、SymPy / 物理シミュレータ / SAT / Lean 4 で最終検証する。
- **10 分 CPU で回せる初実証 PoC（v2.2 優先順：第 1 ターゲット通過後に `R-6b` へ直結）**:
  - [ ] **第 1 ターゲット（連続・合成／Week 1 最小サニティ）**: $S^1$（振り子）・線分 $I$・ローレンツだけを知る Atlas に、正体不明の **2 結合振動子** の観測だけを渡し、構成的生成器＋3 層審判が既知原子や Rewired Null を押しのけて未見の **2-Torus ($T^2 = S^1 \square S^1$)** を汚染 0% で 1 位指名できるか検証 → 通過直後に **`R-6b`（実神経 $S^1 / T^2$ または実二重振り子）** へ進む
  - [ ] **第 2 ターゲット（離散・非可換／任意・`R-6b` 後またはスピンオフ枠）**: $\mathbb{Z}_p$ だけを知る Atlas から、未見の **非可換二面体群 $D_p$** をブラインドで 1 位指名できるか検証
- **Go / Pivot ゲート**:
  - **Go**: 第 1 ターゲット（$T^2$）で既知全原子と Rewired Null を安定して上回り 1 位指名に成功 → **R-5** へ進む。
  - **Pivot**: 候補数爆発や Layer 2 ノイズで誤指名が出る場合は、Layer 1 の不変量枝刈り強化・多シード投票審判・少数ショット数の調整を行う。

---

### R-5：オープンエンド自己拡張ループ（※v2.2：`R-6b` 実科学データ発見成功後まで保留）

> [!NOTE]
> **v2.2 凍結ライン ②**：合成 10 世界ゲームでの長期ループは「自作自演」化を避けるため、まず `R-4`（合成 $T^2$ 1 週サニティ）→ `R-6b`（実科学データでのブラインド発見）を先行させ、実データ発見の成立後に大規模ストレステストとして解除する。

- **目的・現在の隙間**:
  - 1 問のブラインド発見と「自律的に未知を掘り続ける研究ループ」の間には、**① どこを掘るか（探索効率）** と **② 偽陽性 Ghost 登録による Atlas 汚染** の 2 つの壁がある。
- **★仮提案ブリッジ（隠された 10 世界ゲームでの最小クローズドループ）**:
  - `R-2 の断層検知（貼り合わせ不能エリア） → 構成的生成器 G → L1 → L2 → L3 審判 → 合格原子のみ Atlas 登録 → Weight Diffusion 増分更新` を自動回転させる。
- **チェックリスト＆完了条件**:
  - [ ] 初期 3 宇宙からスタートし、隠した 10 種の力学系・群・文法を何個自律発見できるか測るベンチマークを作成
  - [ ] **偽陽性による Atlas 汚染率 0%**（Rewired Null / 幻覚グラフの混入ゼロ）を達成しつつ複数世界を自律発見
- **Go / Pivot ゲート**:
  - **Go**: 汚染率 0% で連続的に新原子を登録できる → **R-6** へ進む。
  - **Pivot**: 汚染が起きた場合は、Layer 3 の外部検証ゲート通過を Atlas 登録の必須条件に引き上げる。

---

### R-6：実世界・人類未踏フロンティアへの接続（v2.2：最小スライス `R-6a` / `R-6b` を前倒し並走）

- **目的・現在の隙間**:
  - トイ世界から実世界へ出ると、観測ノイズ・高次元・浅層トラップ（`Shallow-Layer Trap`）・明確な外部オラクルの不在が壁になる。これらを最後（R-5 の後）まで先送りせず、`ghost-atlas-v1` 公開直後の今、最小スライス **`R-6a`（出口②の前倒し）** と **`R-6b`（出口①の前倒し）** から反証検証を開始する（詳細手順・Go/No-Go 基準は冒頭「v2.2 実行優先順」参照）。
- **★仮提案ブリッジ（小計算資源のまま届く 3 つの現実的出口）**:
  - [ ] **出口① 実科学データの隠れ多様体・保存量発見（→ Fast-Track #2 `R-6b` で前倒し着手）**: 第一候補は公開神経発火データ（頭方向細胞 $S^1$・海馬グリッド細胞 $T^2$、同一セッション神経群 3 分割で `INV-2` 準拠）、代替候補は実撮影二重振り子（動画＋角度センサー）。既知アトラクタで貼れない断層を検出し、Layer 2（連続 Mode 1＋凍結プローブ外挿）＋Layer 3（既知神経位相オラクル／SymPy 記号回帰）で未知の有効自由度をブラインド発見する
  - [ ] **出口② AI 内部回路の発見（Mechanistic Interpretability → Fast-Track #1 `R-6a` で最優先着手）**: 異種 3 小型公開 LLM（1B〜2B・推論のみ）の `depth_step` 軌道と Layer-0 制御ヌルのもとで、多段状態追跡・順序入替（非可換性）および反事実／幻覚誘導の表現 Ghost・Axis-2 `struct_z`・Self-Atlas・交換子ノルムを診断し、Go なら `ghost-probe`（Colab 3 分デモ）として公開する
  - [ ] **出口③ 離散数学・組合せ構造の予想生成**: Layer 3 に SymPy / SAT / Lean 4 を接続し、Ghost 不変量から形式検証可能な新命題の候補を生成・検証

---

## 将来接続指針：Ghost 発の自作 AI（系統 A → 自然言語拡張）への先回りメモ

モデル本体のフルスクラッチ開発は `ghost-atlas-v1` の土台が整うまで着手しない前提とし、**R-2 完了（6 宇宙）＋ Phase U-3 完了の直後（R-3 の入口）を最初の合流点** に見据える。

- **初期ターゲット（系統 A：自然言語抜き構造推論 AI）**: 1M〜30M 規模の小型モデルで、① **自己回帰 Looped Transformer（`Prelude → 共有 Core × T ループ → Coda`）＋ 動的 Ghost-LoRA**、または ② **Action-Conditioned Looped JEPA（`Encoder` 共有・凍結＋潜在遷移 `Predictor` の LoRA を Weight Diffusion で動的生成する世界モデル型）** を有力候補とする。特に JEPA は自然言語ニュアンスを排して潜在多様体上で状態遷移・エネルギーを予測する点で Ghost 思想および既存の VICReg／`effective_rank` 崩壊防止資産（`losses.py`）と直結する。まずは自然言語を抜き、算術・群論・迷路・Dyck-$k$・合成構造で「クエリ／トポロジーに応じて回路を切り替える」推論機を実証する。
- **計算基盤（Colab GPU × ローカル CPU 二拠点）**: 重い学習・WD・LoRA 実験は Google AI Pro の Colab GPU（`bf16` / `safetensors` チェックポイント途中再開）で回し、軽量な成果物（`summary.json`・`safetensors`）を持ち帰ってローカル CPU の viewer で Visual QA する導線を Phase U-2〜R-2 のうちに固める。
- **Phase U-3 での設計軸**: Transformer 全層のニューロン／連続 $GL(d_k)$ ゲージ対称性整列は深追いせず、**共有凍結バックボーン＋固定基底 LoRA（$A$ 共有固定・$B$ 拡散）** を第 1 候補とする（`exp09` Modular で確認された多峰性による差し込み崩壊・残差ストリーム基底一致・将来の動的 MoE / Hyper-LoRA 規格を同時に解決する）。
- **将来の自然言語化（系統 B への非破壊拡張）**: Core / Predictor 自体に自然言語語彙を密結合させない分離設計（`Prelude / Core / Coda` または `Encoder / Predictor`）を保つことで、R-5〜R-6（出口② AI 内部回路）段階で ① 既存小型 OSS LLM を翻訳・発話フロントエンドとして接続する（思考・世界モデル＝Ghost-JEPA／Looped Core、発話＝小型 LLM の役割分担）、または ② 小型 LLM の中間層へ Ghost 動的 LoRA を差し込む形へ資産を捨てずに拡張できる。

---

## 改訂・ピボットログ（Revision / Pivot Log）

| 日付 | 版 | ステージ | 変更・ピボット内容と判断理由 |
| :--- | :--- | :--- | :--- |
| 2026-12-22 | v1.0 | 全体 | 初版作成（Phase 4 完了時点。R-2 デフォルト順を「木・迷路 → Dyck-k/DFA → 非可換群/制御力学」、R-4 PoC 第 1 ターゲットを連続 $T^2$・第 2 ターゲットを離散 $D_p$ に初期設定） |
| 2026-12-22 | v1.1 | R-1 | `exp09_unified_3world_wd`（36 体 12/12/12 統一コーパス）完了。3 宇宙すべての `probe` および `holdout_R² / F_top5` で Rewired Null 等に勝利し `CanonicalMLPTrunk` 採用を確認。`lorenz.ref_ghost` のみ `oracle` 含め `random_init` 未満となった指標特性により機械判定は `PARTIAL_OR_PIVOT_REVIEW (10/11)`、OFAT `cond_ood_decay`（正常域 `Δ=0.0000`／OOD 無条件フォールバック）を検証して R-2 へ進行 |
| 2026-12-25 | v1.2 | R-2〜R-6 / 全体 | 将来の自作 AI（系統 A：自然言語抜き Looped Transformer × 動的 Ghost-LoRA、Colab GPU 学習、将来的な自然言語拡張）を見据え、R-2 スキーマ・OOD 軸分離・R-3 `depth_step` 抽象化・合流ポイント（R-2＋U-3→R-3）の先回り指針を追記 |
| 2026-12-25 | v1.3 | R-2 (World #4) | `exp10_maze_ood_and_4world`（R2-B/C）完了。`R2-G1/G2` PASS、未見 Maze `holdout_tree` 0-grad `probe_R²=0.8531`（3/4 宇宙勝利）と `R2-G3/G4/G5` 境界原因（学習済み `braid=0.00` ショートカット吸収・グローバル標準化シフト `1.048`・Modular L2 非対称 `35.2` vs `10.1–11.7`）を記録し、監査反映（`worlds.parquet` テキスト非リーク `INV-1`、`score_axis1()/score_axis2()` 分離 API 課題）を追記 |
| 2026-12-25 | v1.4 | Phase U-2.5 (World #5 前準備) | `TwoAxisOODDetector` の Axis 1/2 分離 API（平均 `33.95x` 高速化）・クラスタ独立スケーリング（3W→4W ドリフト `0.0`・Known HO `6/6` 解消）および共通ランタイム基盤 `src/ghost/runtime/`（`bf16` 精度ガードレール＋単一ファイル atomic `.safetensors` resume、`5+5` vs `10` step `max_abs_diff == 0.0`）を完了。隔離ショートカット耐性パイロット（`U25A-G3`）の実測を踏まえ `U2.5-A.2` はスキップし、`conditioning.py` 無改変のまま World #5（Dyck-$k$ / DFA）へ進行可能とした |
| 2026-12-26 | v1.5 | R-2 / 将来接続指針 | 非自然言語の系統 A 候補として `Action-Conditioned Looped JEPA`（`Encoder` 共有＋`Predictor` 動的 Ghost-LoRA、発話と世界モデルの分離）を併記し、R-2 `worlds.parquet` スキーマ予定に状態遷移ビュー `(state_t, action, state_{t+1})` を軽く追記 |
| 2026-12-26 | v1.6 | R-2 (World #5) | `exp11_dyck_ood`（R2W5-B/C）完了反映。Colab GPU (`bf16` 学習・`fp32` 評価, `1247.5s`) で 20 固有ワールド完走、`R2W5B-G2/G3/G5` PASS・`G1/G4` FAIL（`mean_degree<7.0` 4/18 体、Broken Noise `33/34` の整数直径量子化エッジケース `known_3w_modular_4__degree_preserving`、DFA Consensus 5W 吸収境界）を正直に記録し、深度相転移 `ρ=+0.900`・4W→5W ドリフト `Δ=0.0`・`R2W5-A` での Phase U-3 移行根拠（Dyck L2 `25.4–29.4` = `2.18–2.91x`, `exact=0.42–0.52`）を同期 |
| 2026-12-26 | v1.7 | Phase U-3 (5W LoRA WD) | `exp12_u3_5world_wd`（`U3-A / U3-A.2 / U3-B / U3-B.2 / U3-C`、Colab GPU `bf16`、`456.14s`、60 コーパス＋15 held-out ターゲット、単一凍結 `CanonicalTransformerBackbone(base_init_scale=0.1)`＋`FixedBasisLoRATrunk(rank=32, 50,176 params)`、`90D` 条件）完了反映。5 宇宙 × 4 対照 **`20/20` 因果勝利**（Pendulum `0.9993`, Lorenz `0.9829`, Maze `0.8507` = Oracle `96.7%`, Modular `0.1065`, Dyck `0.1791`, 5W Match `0.6237`）。OFAT-1 で `norm_decoupled_group` の必須性を実証（SVD 維持率 `9.94% -> 91.09%`, 5W Match `0.5129 -> 0.6237`, `dir_l2_ratio=3.73–3.92 -> 1.00`）。Reflow 4-step 教師越え（`0.6301`, `101.02%`, 純 ODE `19.85x`）・2-step（`0.6242`, `100.08%`, `39.79x`）・1-step（`0.5989`, `96.03%`, `109.50x`）、`v3 safetensors` 往復差 `0.0`、OOD 正常域 `Δ=0.0`。残課題：`U3B-G2` FAIL（Modular `F_top5=0.5473`・Maze 分散）および `direct_metric`（5W 平均 `-0.2997`）の $GL(32)$ 回転自由度 |
| 2026-12-28 | v1.8 | Phase U-3.5 (Anchored Head + 2-Stage Rocket PoC) | `exp13_u35_anchored_rocket`（`U3.5-A / U3.5-B / U3.5-C`、Colab GPU `bf16`、`5188.5s`、**機械ゲート `PASS 6/6`**）完了・**Go 決定**：`anchored_harmonic`＋shape-ratio スケール則（`2.0 if output_dim > latent_dim else 1.0`）により 5 宇宙 Direct `20/20`・Probe `20/20` 勝利（5W `direct_metric -0.2997 -> +0.5375`）、3-Way Head OFAT（`free_head -0.3885 (7/20)` / `anchored_qr +0.5093 (18/20)` / `anchored_harmonic +0.5032 (20/20, Modular Solo 0.9993)`）、Reflow 1-step `112.69x / 98.5%`、Track 2A 潜在係留による回帰低下 `90.5%` 削減（`0.7768 -> 0.0740`）＋離散彫刻上昇、Track 2B `5/5` 対照勝利（Modular `0.262 -> 0.930`, Dyck `0.019 -> 0.521`, Maze `0.812 -> 0.945`）を達成。`anchored_harmonic` を `ghost-atlas-v1` 公式トランク仕様へ採択し、R-3 の 2 段ロケット PoC を確立（境界：アンカー重複率 平均 `8.18%` / 最大 `18.57%`、Modular `min_post_t90=0.362`、Track 2A 連続系軽微低下、Track 2B 右打ち切り `>=2.0x` 加速比下限） |
| 2026-12-28 | v1.9 | Track G: Phase G-0 / G-0.5 (Direct-on-Ghost 実行基板・Dual-Track 編入) | `exp14_g0_direct_ghost_exec`（G-0 初回 `PARTIAL 2/4` を `artifacts/exp14_g0_baseline/` へ保全後、G-0.5 で `GeometricAttachmentBoundary`・Dirichlet 正則化・0 パラメータ固有モード標準化・離散凍結 Modern Hopfield 連想読み出し残差・連続アンカー軌道キャッシュ・離散 $k$-gram / L2 常駐 SGEMM を実装）が CPU 本番 `160.71s` で **機械ゲート `PASS 4/4`（閾値緩和ゼロ）** を達成。Mode 1 `15/15`（Modular `1.0000` vs スカラー `0.0180`, Dyck `0.8111` vs `0.0067`, 連続対 Raw 平均 `+0.2525`）・Mode 2 `15/15` ＆全 5 宇宙 Vanilla TF 撃破（連続平均 `+0.8586`、Dyck `0.2022 -> 0.6000`［OFAT `+0.398`］、Modular `0.7420`）・全 5 宇宙 CPU レイテンシ比 `0.73x–1.87x <= 2.0x`（平均 `1.32x`）・数学等価差 `<= 7.45e-7`・`safetensors` 往復差 `0.0`・専用 Viewer (`g0_direct_ghost_viewer.py`) Visual QA 完了を受け、Track A（World #6・`ghost-atlas-v1`・LoRA-WD）と Track G（Direct-on-Ghost → G-2 自律発見）の Dual-Track 体制へ正式編入 |
| 2026-12-29 | v2.0 | Track A Step 3A: World #6 非可換有限群 (`exp15`) | `exp15_group_ood_and_exec`（W6-B v1 の BFS 穴空きを W6-B.2 で `dispersed_thinning_v2` へ刷新、Colab GPU `cuda`/`bf16`、`1915.34s`、19 固有ワールド）が **`W6B-G1..G5 PASS 5/5`** を達成。$D_n$ ターゲット `15/15` 合格・5W→6W コーパス `12/12` / 未見ホールドアウト `3/3` 閉包（`0.44–0.62`）・既存 5 宇宙ドリフト `Δ=0.0`・6W 往復差 `0.0`・Broken Noise `38/38`・Axis 1 平均 `37.07x` 高速化・Track G 6/6 `mode1=1.000`（無向同型 `diff=0.0` / 交換子比 `2.33×10^13x`）・Track A `anchored_harmonic`（`direct 0.0125->0.2550`）・`ghost-atlas-v1` 遷移スキーマ 19 ワールド `40,094` レコード検証・専用 Viewer (`group_ood_viewer.py`) Visual QA 完了。境界（`contrast_s4_x_z7_s42` 浅層選択、`contrast_symmetric_s5_s42` TF `0.1125` vs Track G `1.000`、`ladder_d80_j11_s42` 短直径レジーム境界）を記録し Step 3B（`ghost-atlas-v1` パッケージ化＋6W LoRA-WD）へ接続 |
| 2026-12-29 | v2.1 | Track A Step 3B (`v0.8.0`): `ghost-atlas-v1` `full_weights` & 6W LoRA-WD (`exp16`) | ローカル CPU パイロット `exp16_w6wd_pilot.py`（`472.4s`, `d80_j3_scaled` ロック）に続き、`exp16_6world_lora_wd.py` を Colab GPU（`cuda`/`bf16`, `4510.8s`, 90 トランク）で本番完走。事前登録ゲート **`PARTIAL 3/5`**（`S3B-G1/G3/G5 PASS`, `S3B-G2/G4 FAIL`）：World #6 コーパス `direct_acc=0.7246 / probe_acc=0.3185`（Oracle `0.7900`）、24 対照で Direct **`23/24`** (`0.4560`)・Probe **`23/24`** (`0.5352`)、Reflow 4-step **`107.6%` (`24.02x`)** / 2-step **`103.2%` (`48.36x`)** / 1-step **`93.7%` (`119.60x`)**、2 段ロケット Track 2A ドリフト削減 `-93.6%`（`0.837->0.053`）・Track 2B **`6/6` 宇宙全勝**（Group $D_{80}$ `0.022->0.301`, Dyck `0.025->0.664`, Modular `0.073->0.322`, Maze `0.840->0.953`）、`w6_lora_wd_viewer.py` 本番 Visual QA 完了。境界：`S3B-G2`（`norm_decoupled_group` 平均 `95.11%`・`dir_l2_ratio=1.000` vs `coord_zscore 39.43%` だが最小 Pendulum SVD `75.08% < 85%`、ただし 0-grad 生成 `0.9977`）、`S3B-G4`（正常域 6/6 `Δ=0.0` だが固定 `threshold=2.5, decay_scale=1.5` の Rewired ゲート `0.3090 > 0.05`）。`src/ghost/atlas/` で **`full_weights` 版 `ghost-atlas-v1`（`65.01 MB < 500 MB`, `90` GPU トランク＋`2` WD モデル＋`90` 逆解読ペア＋`103` チェックサム）**を構築・検証完了（`hakabaChannel/ghost-atlas-v1` HF 公開完了） |
| 2026-12-29 | v2.2 | 全体 / R-6 Fast-Track ＆ 凍結ライン | `hakabaChannel/ghost-atlas-v1` の Hugging Face 公開完了（6 宇宙横軸停止条件到達）を機に、既存の R-0〜R-6・Dual-Track（Track A / Track G）・`INV-1..6` を非破壊で維持したまま「R-6 最小スライスの前倒し並走」へ実行順を再設計。**Fast-Track #1 `R-6a`（実小型 LLM 3 異種モデル × `depth_step` 軌道＋Layer-0 制御＋Axis-2/Self-Atlas/交換子の顕微鏡 PoC、Go なら `ghost-probe` 公開）** → **Fast-Track #2 `G-2/R-4（合成 $T^2$ 1 週サニティ）→ R-6b`（実神経発火 $S^1/T^2$ 第一候補・実撮影二重振り子代替候補でのブラインド位相発見）** を本線に据え、任意 2 週間スピンオフ枠として Track G 部分観測 Sheaf（FSM/TF 比較）を併記。あわせて ① World #7+ トイ追加、② `R-5` 10 世界ゲーム長期化、③ 独自 3 層 `S3B-G2/G4` 最適化（永久凍結）、④ Track A `R-3` / 実 LLM LoRA-WD の 4 項目を「解除条件つき凍結ライン」として明文化 |
| 2026-12-30 | v2.3 | Fast-Track #1 `R-6a (exp17)` 完了 | `Qwen/Qwen2.5-1.5B`・`HuggingFaceTB/SmolLM2-1.7B`・`state-spaces/mamba-1.4b-hf`（`36×160=5,760` unique prompts, `108/108` `float32` シャード）で本番完走＋6W 補助プロファイル再集計ゼロドリフト（`max_abs_diff = 5.773e-15`）＋`exp17_llm_microscope_viewer.py` Visual QA 完了。事前登録ゲート **`GO 4/5`（`E17-G1/G2/G3/G5 PASS`, `E17-G4 FAIL`）**：`depth=50% CtrlCAL=0.2673`（`CrossFam=0.2433, p=0.00498`）、`Axis-2 struct_z=10.59`、`Self-Atlas OOD AUROC=0.7639 > CKA(bidir) 0.7222 > Entropy(bidir) 0.5833`、`anom_logic_corrupt` で CKA `0.3333` / Entropy `0.5208` 失明 vs Self-Atlas `0.7083` / 探索的 Commutator `0.9844`。補助 6W Atlas：`eval_anomaly=4.879 / eval_normal=4.846 / fit_normal=4.918`（`modular: 22, group: 13, lorenz: 1`）。境界：`E17-G4`（`commutator_norm_auroc=0.7031 < 0.75, eval_only=0.5625`, 候補数交絡による `Entropy=0.9375` 反転）。次段 **`G-2/R-4` 合成 $T^2$ 1 週サニティ → `R-6b` 実科学データブラインド位相発見（`exp18`）** へ合流 |

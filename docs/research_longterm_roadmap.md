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
    R1["R-1: 統一規格化・3宇宙統合 Weight Diffusion"]
    B2["★ブリッジ2: 1宇宙追加ごとの OOD 断層検知"]
    R2["R-2: 横軸×縦軸拡張 (ghost-atlas-v1 公開)"]
    B3["★ブリッジ3: 合成文法 G1□G2 と層間トラジェクトリ"]
    R3["R-3: 合成の縦断 (ゼロショット重み / 2段ロケット)"]
    B4["★ブリッジ4: 構成的生成器と 3層反証審判 PoC"]
    R4["R-4: 3層審判エンジン・ブラインド発見 (T^2 / D_p)"]
    B5["★ブリッジ5: 断層検知→審判→登録の最小ループ"]
    R5["R-5: オープンエンド自己拡張ループ (10世界ゲーム)"]
    B6["★ブリッジ6: 低計算資源で届く3つの実世界出口"]
    R6["R-6: 実科学データ / AI内部回路 / 離散数学予想"]

    R0 --> B1 --> R1 --> B2 --> R2 --> B3 --> R3 --> B4 --> R4 --> B5 --> R5 --> B6 --> R6
```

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
  - [ ] World #5（Dyck-$k$ / DFA）を追加し、4 宇宙 Atlas からの OOD 断層検知を検証
  - [ ] World #6（非可換群 $D_n / S_4$ または制御力学系）を追加し、5 宇宙 Atlas からの OOD 断層検知を検証
  - [ ] `ghost-atlas-v1`（`worlds.parquet`, `ghost_graphs.parquet`, `body_registry.parquet`, `safetensors`）を **4 トラック**（Ghost 抽出 / Ghost→重み / 重み→Ghost 解読 / 未知トポロジー OOD 検知）のベンチマークとして HuggingFace 等へ公開（将来の自作 AI 学習・自然言語拡張に備え、`worlds.parquet` に統一タスク入出力と `anchor_id` の紐付け規約および 1 行の構造記述メタデータを含める。なおテキスト記述はデータセット／将来 AI 用であり、`src/ghost/core/`・`GhostConditioner`・`TwoAxisOODDetector` へリークさせない：`INV-1`）
  - [x] OOD 検知の **Axis 1（高速一次フィルタ：`score_axis1()` / `score_axis1_batch()`）** と **Axis 2（低速・高精度な再配線検定：`score_axis2()`）** の分離 API・軸別レイテンシ記録・クラスタ独立スケーリングを Phase U-2.5（`U2.5-A`）で実装・検証完了（`N=160, B=25` で Axis 1 平均 **`33.95x`** 高速化、3W→4W 既存ドリフト `Δ = 0.0`・Known HO `6/6`；World #5 以降の診断ログでも軸別スコア・レイテンシを継続記録する）
  - [ ] 新ドメイン 1〜2 個（特に World #5 の系列モデル）の義体構造を踏まえ、必要な分だけ [upgrade_roadmap.md](upgrade_roadmap.md) Phase U-3（共有バックボーン＋固定基底 LoRA トランク化等）を実施
- **実測結果・科学的境界（`artifacts/exp10_maze_ood/`）**:
  - **`R2-G1` PASS（World #4 Maze コーパス & 3 義体合意）**: 12/12 Maze コーパス＋未見ホールドアウト 2 体（`holdout_tree`, `holdout_mid_loop`）で、0% ワールド重複・厳密 4-way 排他・3 義体 `val_R² >= 0.88`（最小 `0.881`）・`LCC=1.0` を達成し、全 12/12 で 3 義体合意 Ghost が `max(Raw 3 Views)` および `max(Rewired Null)` を超過。
  - **`R2-G2` PASS（2 軸 OOD 検出器健全性）**: R-1 LOWO（`k=2`）3/3 宇宙で `AUROC=1.0`、3W Known Holdout `6/6`（100%）維持、Axis 2 `AUROC=1.0`（All/Maze vs Null）、Broken Noise 棄却率 3W `18/18`・4W `22/22`（100%）。
  - **科学的境界（`R2-G3 / G4 / G5` FAIL の事実と真因）**:
    - **`R2-G3`（相転移曲線）**: 3W 2 ブロック検出器上で **GT Maze 参照グラフ** は 6 レジームで `1.649 → 0.910`（$\rho=-0.829$；`braid=0.50` のみ `1.043`）と強い負相関を示した（先行 `r2a3` の 3 レジームでは `1.869 → 1.376 → 0.898`, $\rho=-1.000$）。一方、**学習済み `braid=0.00` 合意 Ghost**（`gt_maze_cal=0.464〜0.522`）は埋め込み誤差に由来する少数ショートカットにより広い Lorenz クラスタ内へ吸収され、Spearman $\rho=+0.325$ に反転した。
    - **`R2-G4`（4W Fault Closure）**: 4W Atlas 吸収により `holdout_mid_loop` は `lorenz 0.734 → maze 0.546` へ吸収され Broken Noise `22/22 (100%)`（`max_struct_z=1.416`）を維持した一方、`holdout_tree` は `lorenz` 近傍に留まり（`0.792 → 0.761`）、グローバル標準化シフトにより Pendulum Known HO 1 件が `1.048` へ微超過した（`5/6`）。（※後続の Phase U-2.5 `U2.5-A` / `exp10b_u25_ood_audit.py` にてクラスタ独立スケーリングを導入した結果、既存 3W クラスタの閾値・スコアドリフトは `Δ = 0.0`、Known HO は **`6/6` (100%)** へ完全解消し、R-1 LOWO `1.0 (18/18)`・Broken Noise `18/18 & 22/22`・レガシー JSON 完全互換を確認済み。）
    - **`R2-G5`（4 宇宙統合 WD & OFAT）**: 48 体整列 `max_fwd_diff=1.83e-04`・`safetensors` 往復一致 `0.0`・OFAT 正常域ビット不変 `Δ=0.0` を確認。**未見 Maze `holdout_tree`（0% 重複）で `frozen_probe_r2=0.8531`（vs Rewired `0.237/0.233`, Swapped `0.254`）** をはじめ Pendulum / Lorenz / Maze の **3/4 宇宙で勝利**した一方、Modular は Trunk L2 非対称（`35.2` vs 他 3 宇宙 `10.1–11.7`）による無条件事前分布の乗っ取りと条件付き多峰性平均縮退（`L2=18.51`）により `matched=0.1405 < rewired=0.3060` となった。
- **Go / Pivot ゲート**:
  - **Go**: 少なくとも 4〜6 宇宙で OOD 断層検知と `ghost-atlas-v1` の再現が確認できた → **R-3** へ進む。
  - **Pivot**: 特定ドメインで Canonical Trunk の精度が伸び悩む場合は、ドメイン群ごとのサブトランクまたは LoRA アダプタ方式へ再設計する。

---

### R-3：合成の縦断 — Ghost の「文法」と層間トラジェクトリ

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
- **10 分 CPU で回せる初実証 PoC（初期デフォルト順）**:
  - [ ] **第 1 ターゲット（連続・合成）**: $S^1$（振り子）・線分 $I$・ローレンツだけを知る Atlas に、正体不明の **2 結合振動子** の観測だけを渡し、構成的生成器＋3 層審判が既知原子や Rewired Null を押しのけて未見の **2-Torus ($T^2 = S^1 \square S^1$)** を 1 位指名できるか検証
  - [ ] **第 2 ターゲット（離散・非可換）**: $\mathbb{Z}_p$ だけを知る Atlas から、未見の **非可換二面体群 $D_p$** をブラインドで 1 位指名できるか検証
- **Go / Pivot ゲート**:
  - **Go**: 第 1 ターゲット（$T^2$）で既知全原子と Rewired Null を安定して上回り 1 位指名に成功 → **R-5** へ進む。
  - **Pivot**: 候補数爆発や Layer 2 ノイズで誤指名が出る場合は、Layer 1 の不変量枝刈り強化・多シード投票審判・少数ショット数の調整を行う。

---

### R-5：オープンエンド自己拡張ループ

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

### R-6：実世界・人類未踏フロンティアへの接続

- **目的・現在の隙間**:
  - トイ世界から実世界へ出ると、観測ノイズ・高次元・明確な外部オラクルの不在が壁になる。
- **★仮提案ブリッジ（小計算資源のまま届く 3 つの現実的出口）**:
  - [ ] **出口① 実科学データの隠れ多様体・保存量発見**: 物理・化学・生物（神経発火・生態系・非線形振動子など）の公開時系列データで、既知アトラクタで貼れない断層を検出し、Layer 2（凍結プローブ外挿）＋Layer 3（SymPy 記号回帰／実験検証）で未知の有効自由度を探索
  - [ ] **出口② AI 内部回路の発見（Mechanistic Interpretability）**: 学習済み小〜中規模 Transformer の特定層や LoRA 空間から Ghost を抽出し、既知のフーリエ回路・誘導ヘッド等では説明できない未知のアルゴリズム回路を探索
  - [ ] **出口③ 離散数学・組合せ構造の予想生成**: Layer 3 に SymPy / SAT / Lean 4 を接続し、Ghost 不変量から形式検証可能な新命題の候補を生成・検証

---

## 将来接続指針：Ghost 発の自作 AI（系統 A → 自然言語拡張）への先回りメモ

モデル本体のフルスクラッチ開発は `ghost-atlas-v1` の土台が整うまで着手しない前提とし、**R-2 完了（6 宇宙）＋ Phase U-3 完了の直後（R-3 の入口）を最初の合流点** に見据える。

- **初期ターゲット（系統 A：自然言語抜き構造推論 AI）**: 1M〜30M 規模の小型 **Looped Transformer（`Prelude → 共有 Core × T ループ → Coda`）＋ 動的 Ghost-LoRA（Weight Diffusion 生成）** を想定。まずは自然言語を抜き、算術・群論・迷路・Dyck-$k$・合成構造で「クエリ／トポロジーに応じて回路を切り替える」推論機を実証する。
- **計算基盤（Colab GPU × ローカル CPU 二拠点）**: 重い学習・WD・LoRA 実験は Google AI Pro の Colab GPU（`bf16` / `safetensors` チェックポイント途中再開）で回し、軽量な成果物（`summary.json`・`safetensors`）を持ち帰ってローカル CPU の viewer で Visual QA する導線を Phase U-2〜R-2 のうちに固める。
- **Phase U-3 での設計軸**: Transformer 全層のニューロン／連続 $GL(d_k)$ ゲージ対称性整列は深追いせず、**共有凍結バックボーン＋固定基底 LoRA（$A$ 共有固定・$B$ 拡散）** を第 1 候補とする（`exp09` Modular で確認された多峰性による差し込み崩壊・残差ストリーム基底一致・将来の動的 MoE / Hyper-LoRA 規格を同時に解決する）。
- **将来の自然言語化（系統 B への非破壊拡張）**: Core 自体に自然言語語彙を密結合させない 3 分割（`Prelude / Core / Coda`）を保つことで、R-5〜R-6（出口② AI 内部回路）段階で ① 既存小型 OSS LLM を翻訳フロントエンドとして前に繋ぐ、または ② 小型 LLM の中間層へ Ghost 動的 LoRA を差し込む形へ資産を捨てずに拡張できる。

---

## 改訂・ピボットログ（Revision / Pivot Log）

| 日付 | 版 | ステージ | 変更・ピボット内容と判断理由 |
| :--- | :--- | :--- | :--- |
| 2026-12-22 | v1.0 | 全体 | 初版作成（Phase 4 完了時点。R-2 デフォルト順を「木・迷路 → Dyck-k/DFA → 非可換群/制御力学」、R-4 PoC 第 1 ターゲットを連続 $T^2$・第 2 ターゲットを離散 $D_p$ に初期設定） |
| 2026-12-22 | v1.1 | R-1 | `exp09_unified_3world_wd`（36 体 12/12/12 統一コーパス）完了。3 宇宙すべての `probe` および `holdout_R² / F_top5` で Rewired Null 等に勝利し `CanonicalMLPTrunk` 採用を確認。`lorenz.ref_ghost` のみ `oracle` 含め `random_init` 未満となった指標特性により機械判定は `PARTIAL_OR_PIVOT_REVIEW (10/11)`、OFAT `cond_ood_decay`（正常域 `Δ=0.0000`／OOD 無条件フォールバック）を検証して R-2 へ進行 |
| 2026-12-25 | v1.2 | R-2〜R-6 / 全体 | 将来の自作 AI（系統 A：自然言語抜き Looped Transformer × 動的 Ghost-LoRA、Colab GPU 学習、将来的な自然言語拡張）を見据え、R-2 スキーマ・OOD 軸分離・R-3 `depth_step` 抽象化・合流ポイント（R-2＋U-3→R-3）の先回り指針を追記 |
| 2026-12-25 | v1.3 | R-2 (World #4) | `exp10_maze_ood_and_4world`（R2-B/C）完了。`R2-G1/G2` PASS、未見 Maze `holdout_tree` 0-grad `probe_R²=0.8531`（3/4 宇宙勝利）と `R2-G3/G4/G5` 境界原因（学習済み `braid=0.00` ショートカット吸収・グローバル標準化シフト `1.048`・Modular L2 非対称 `35.2` vs `10.1–11.7`）を記録し、監査反映（`worlds.parquet` テキスト非リーク `INV-1`、`score_axis1()/score_axis2()` 分離 API 課題）を追記 |
| 2026-12-25 | v1.4 | Phase U-2.5 (World #5 前準備) | `TwoAxisOODDetector` の Axis 1/2 分離 API（平均 `33.95x` 高速化）・クラスタ独立スケーリング（3W→4W ドリフト `0.0`・Known HO `6/6` 解消）および共通ランタイム基盤 `src/ghost/runtime/`（`bf16` 精度ガードレール＋単一ファイル atomic `.safetensors` resume、`5+5` vs `10` step `max_abs_diff == 0.0`）を完了。隔離ショートカット耐性パイロット（`U25A-G3`）の実測を踏まえ `U2.5-A.2` はスキップし、`conditioning.py` 無改変のまま World #5（Dyck-$k$ / DFA）へ進行可能とした |

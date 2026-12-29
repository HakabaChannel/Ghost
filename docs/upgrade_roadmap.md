# Project Ghost — 修正・アプデロードマップ（技術基盤・コード改修）

本ドキュメントは、Project Ghost（`v0.4.0` 起案・現 **`v0.8.0`**）の内部コード改修・技術的負債解消・新ドメイン拡張前の基盤強化を管理する **公開用の実務チェックリスト** です。  
「すべて直してから次へ進む」のではなく、**次ドメイン拡張の直前に壊れる急所（Phase U-1）だけを先に潰し、重い Weight Diffusion 一般化（Phase U-3）は新ドメインを 1〜2 個見てから行う** 3 段階ハイブリッド方針を採用しています。

**関連ドキュメント**
- 全体ハブ（完了履歴・Phase 5 概要）: [roadmap.md](roadmap.md)
- アーキテクチャ不変条件・実験ガバナンス規則 (`R-1..R-7`): [architecture.md](architecture.md)
- 研究長期ロードマップ（Ghost Atlas・合成・3 層審判）: [research_longterm_roadmap.md](research_longterm_roadmap.md)
- 逆射影モジュール設計: [src/ghost/genesis/README.md](../src/ghost/genesis/README.md)

---

## 完了済み（Step 1 / v0.4.0 公開基盤）

- [x] 中核ドキュメント 3 点の同期（[roadmap.md](roadmap.md)、[architecture.md](architecture.md) の `R-1..R-7` 反映、[src/ghost/genesis/README.md](../src/ghost/genesis/README.md)）
- [x] 公開パッケージ整備（`pyproject.toml` v0.4.0、`LICENSE` MIT、`README.md`、代表 PNG 3 枚、1-click CPU Colab ノートブック）
- [x] 公開リポジトリ `HakabaChannel/Ghost` への URL 置換・初回公開完了（`v0.4.0`）

---

## Phase U-1（Tier 1：次ドメイン着手「前」に必須の軽量コア改修 — 高 ROI）

横軸ドメイン（木・迷路・文法など）を増やした瞬間に破綻する「時限爆弾」を先に解消します。

### 1. 多成分・疎グラフ耐性化
- **対象**: `src/ghost/eval/metrics.py`, `src/ghost/genesis/conditioning.py`
- **背景**: 現状は `lcc_nonzero_laplacian_spectrum` を持つ一方、グラフ全体の `laplacian_spectrum[:8]` が `n_cc >= 8` で `[0.0]*8` に潰れ、M8C-3 のような細分化グラフ（`n_cc=53〜60, LCC=2.56〜4.0%`）では LCC スペクトルすら 1 クラスタしか見えない。
- [x] 全連結成分の非ゼロ Laplacian スペクトル（`eigvals[eigvals > eps][:k]`）を追加
- [x] ヒートカーネルトレース、連結成分サイズ分布／エントロピー、高次トポロジー指標を追加
- [x] アンカー相対特徴を条件付け設計へ追加
- **完了条件**: 50 成分以上に分断された合成グラフでも条件ベクトルが全ゼロ縮退せず、異なるトポロジーを識別できる単体テストが PASS する

### 2. 信頼度重み付き合意と `mutual` 設定化
- **対象**: `src/ghost/core/consensus.py`, `src/ghost/eval/probes.py`
- **背景**: `layer_selector.py` で算出済みの `body_reliability_weights` が `extract_consensus_ghost` に未接続で硬い多数決のみになっており、`probes.py` も `mutual=True` 固定のため、弱い／異質な 1 モダリティがグラフを過剰分断しやすい。
- [x] `extract_consensus_ghost` にオプショナルな信頼度重み（`body_reliability_weights`）を接続（`src/ghost/core/` の純 Python + NumPy 隔離 `INV-1` を厳守）
- [x] `probes.py` の `mutual` 引数を設定可能化（既存デフォルト `mutual=True` で後方互換を維持）
- **完了条件**: 既存デフォルト挙動が変わらず、重み付き合意・`mutual=False` の両オプションおよび AST `INV-1` テストが PASS する

### 3. Soft-Normalized Cosine 損失の数値安定化
- **対象**: `src/ghost/genesis/losses.py`（L135–L140 付近）
- **背景**: `norms * norms + soft_c * soft_c` と `eps_val * eps_val` は極大入力（`~1e20`）での二乗オーバーフローや極小 `eps` でのアンダーフロー余地がある。
- [x] `torch.hypot` と `finfo.tiny` 下限クランプへ置換
- **完了条件**: ゼロ行・極小定数・`1e20` 極大入力・重み `0.0` 短絡のそれぞれで forward / backward が有限値（NaN / Inf ゼロ）になるテストが PASS する

### 4. `sculptor.py` の自動診断とプリセット化
- **対象**: `src/ghost/genesis/sculptor.py`
- **背景**: M8C-2 の教訓（損失成分支配・暗記盆地の巨大 L2 ノルム停滞・危険なハイパラ組合せ）をライブラリ側の自動安全装置へ昇格させる。
- [x] `GenesisResult` に初期成分損失・彫刻前後 `weight_l2_norm` を自動記録
- [x] `GenesisConfig.soft_cosine_preset()` を追加
- [x] 崩壊リスク設定（`soft_norm_c=0, var_weight=0, wd>=0.5`）への警告ロジックを内蔵
- [x] Config 引数を 1 個ずつ変更して挙動変化を確認する OFAT（One-Factor-at-a-Time）テストを追加
- **完了条件**: OFAT テストおよび表現崩壊検知テストが PASS する

### 5. 重み維持の継続学習インターフェース公式化
- **対象**: `src/ghost/bodies/base.py`, `src/ghost/bodies/modular/onehot_mlp.py`, `experiments/exp08_instant_grokking.py`
- **背景**: `fit_with_checkpoints()` が毎回モデルを再初期化するため、`exp08` が private の `body._validate_view()` を直接呼んで迂回している。
- [x] `reset_weights: bool = True` オプションまたは `continue_fit()` メソッドを `BaseBody` / モジュラー義体へ公式追加
- [x] `exp08_instant_grokking.py` から private `_validate_view()` 直呼びを撤去
- **完了条件**: `exp08` が公開 API のみで動作し、既存 `--quick` 検証および回帰テストが PASS する

### 6. Canonical Trunk 契約と `safetensors` 移行
- **対象**: `src/ghost/genesis/weight_codec.py`, `src/ghost/genesis/weight_diffusion.py`
- **背景**: 振り子とローレンツが同一の Weight Diffusion 空間に同居できたのは、偶然両方 `3 -> 64 -> 64 -> 32 -> 3` の同形 MLP だったためであり、モジュラー算術（入出力次元が異なる）とは断絶している。また `torch.load(..., weights_only=False)` を排除する必要がある。
- [x] 全ドメイン共通の固定形状体幹（`CanonicalMLPTrunk`）＋薄い `InputAdapter / OutputHead` 契約を導入
- [x] 保存・読込を `safetensors` へ移行し、`weights_only=False` の利用を廃止
- **完了条件**: 異種入出力次元（例：物理 3D と離散 Z_p）が同一トランク形状で `safetensors` 往復保存・読込できるテストが PASS する

### Go / Pivot ゲート（U-1 → 研究ロードマップ R-1）
- [x] フルテストスイート（`pytest -q`、149 件以上＋AST `INV-1` 検査含む）全件 PASS
- [x] 50 成分以上に分断されたグラフの非縮退テスト PASS
- [x] `CanonicalMLPTrunk` の `safetensors` ラウンドトリップテスト PASS
- **Pivot 条件**: 固定形状 MLP トランクで離散・文法タスクの表現力が明確に不足する場合は、**固定ランク LoRA トランク（凍結バックボーン＋低ランク差分生成）** へ切り替える（[research_longterm_roadmap.md](research_longterm_roadmap.md) R-1 参照）。

---

## Phase U-2（Tier 2：次ドメイン実装と並行する整理リファクタ — 中 ROI）

次ドメイン（迷路・文法など）の実装と並行して少しずつ片付ける保守・再現性向上項目です。

- [ ] `exp07` / `exp08` 間の重複ヘルパーを `src/ghost/` へ昇格（`ghost_to_local_chart`, `_calibrate_ghost_against_chart`, `_edge_weight_distribution`, 入力検証を復旧した `compute_fourier_circle_metrics`, `_chart_connectivity_stats`, 商空間距離統計, 学習曲線サマリおよび `T90 == 0` 時の speedup 契約整理）
- [x] `experiments/exp08_instant_grokking.py`（L1028–L1033）の bare `assert` 6 行を、`src/ghost/core/types.py` の `assert_disjoint_anchor_sets()`（`ValueError` 送出・`python -O` 耐性）＋`holdout_geo ⊆ holdout_val` 明示 `ValueError` へ置換し、AST bare `assert == 0` テストを追加（Batch `U2.5-B` 完了・保護済み `artifacts/exp08_instant_grokking_m8c2/` 全 6 ファイル不変確認済み）
- [x] 全 11 つの `src/ghost/viz/*_viewer.py` で重複していた `_ensure_parent` / `_encode_png_base64` / `_normalize_zero` / `_fmt_num` / `_fmt` / `_fmt_pm` を `src/ghost/viz/_common.py` へ集約し、`-0.000` 正規化を全 viewer へ横展開（Batch R2-C 完了）
- [ ] 実験出力 `summary.json` に明示的な `schema_version` を付与（旧スキーマ viewer の後方互換を維持）
- [x] 共通ランタイム基盤 `src/ghost/runtime/`（`device.py`・`checkpoint.py`）を新設し、`--device auto` 解決・`bf16` 精度ガードレール（`train` のみ `bf16` 可、`loss/geometry/svd/procrustes/ood/spectral` は常に `fp32` 強制）・単一ファイル atomic `.safetensors` チェックポイント途中再開（`5+5` vs `10` step `max_abs_diff == 0.0`・CPU⇄GPU 互換）を実装（Batch `U2.5-B` 完了）
- [x] 重い実験スクリプト（World #5 / `exp11` 以降〜；必要に応じ `exp10` へ追補）へ `src/ghost/runtime/` による `--device auto` / `bf16` / チェックポイント途中再開（resume）を接続し、「Colab GPU で学習 ⇄ 軽量成果物を持ち帰ってローカル CPU で Visual QA」する二拠点ワークフローを実運用化（`exp11_dyck_ood.py` + `notebooks/exp11_dyck_ood_colab.ipynb` による Colab GPU `cuda` + `bf16` 学習・`fp32` 評価・atomic `.safetensors` resume 実運用を実証）
- [x] **Axis 2 整数直径量子化エッジケースへの対処**（`exp11` の `known_3w_modular_4__degree_preserving` 漏出 `struct_z = 136.13` に対し、`TwoAxisOODConfig.axis2_cauchy_scale: float | None = 1.5` による Cauchy/Lorentzian M 推定量 `_axis2_robust_rms` / `_cauchy_effective_z` を導入。実漏出を `136.13 -> 1.30` へ約 104 倍圧縮し、ローカル Broken Noise `76/76 (100%)` 棄却・実構造 `38/38 (100%)` 維持（最小 `z = 15.10`）・`exp11 --quick` `24/24` 棄却・旧 JSON レガシーフォールバック `None` との完全一致（`max_abs_diff = 0.0`）および Axis 1 ゼロドリフトを達成。あわせて `consensus.py` に 3 義体近均等重み時の `min_agreement = 0.60` 推奨ガイダンスと段差再現テストを整備；Batch `U2.5-C` 完了）
- [x] `TwoAxisOODDetector` に Axis 1（`score_axis1()` / `score_axis1_batch()`）・Axis 2（`score_axis2()`）分離 API と軸別レイテンシ記録、およびクラスタ独立スケーリング（`scaling_mode="cluster_independent"`, `add_cluster()`）を実装し、`exp10b_u25_ood_audit.py` で Axis 1 平均 `33.95x` 高速化（最小 `28.93x`）・3W→4W 既存ドリフト `Δ = 0.0`・Known HO `6/6` 維持・R-1 LOWO `1.0 (18/18)`・レガシー JSON 完全一致を検証（Batch `U2.5-A` 完了；`U2.5-A.2` は隔離パイロット `U25A-G3` の実測に基づきスキップ判断）
- [ ] M8C-3 の多シード（3〜5 seed）フル 7 条件 `summary.json` 集計を永続化（保全中の `artifacts/exp08_instant_grokking_m8c2/` は一切変更しない）

---

## Phase U-3（重量級 Weight Diffusion 改修：新ドメイン 1〜2 個を見てから着手）

> [!NOTE]
> 次ドメインの義体（迷路の CNN / GNN、Dyck 文法の Transformer など）の実構造を見る前に Weight Diffusion を大規模抽象化すると、過剰設計ややり直しリスクが高くなります。以下は意図的に **Phase U-3 へ先送り** しています。

- [x] 非 MLP（CNN / Transformer）対応の主軸として **「共有凍結バックボーン＋固定基底 LoRA トランク（$\Delta W = B A$ のうち $A$ を共有直交固定し $B$ のみ拡散）」** を優先検討・実装する（`U3-A / U3-B / U3-C` 完了：`FixedBasisLoRATrunk(rank=32, 50,176 params)`＋`CanonicalTransformerBackbone(base_init_scale=0.1)`＋`norm_decoupled_group` を実装し、`exp12_u3_5world_wd` 本番 60 トランク＋15 ターゲット Colab GPU `bf16` 実行で **5 宇宙 × 4 対照 `20/20` 因果勝利**（Maze `0.8507` = Oracle `96.7%`, Modular `0.1065`, Dyck `0.1791`, 5W Match `0.6237`）・`norm_decoupled_group` による SVD 維持率改善（`9.94% -> 91.09%`）を実証。機械ゲートは正直に **`PARTIAL (4/5)`**：`U3B-G1/G3/G4/G5` PASS、`U3B-G2` FAIL（Modular `mean_f_top5=0.5473`・Maze 分散 `probe_r2=0.8251 ± 0.0483`）および参照 `OutputHead` 直接差し込み `direct_metric` の $GL(32)$ 回転自由度ギャップ（5W 平均 `-0.2997`）を残課題として記録）
- [x] `src/ghost/genesis/weight_diffusion.py` の自動ランク SVD（`latent_dim=16` ハードコード解消）、層グループ別正規化（`norm_decoupled_group` / `layer_group_rms` / `coord_zscore`）、クランプ付き CFG（既定 `guidance_scale=1.2`, `cfg_delta_norm_clip=3.0`）、`_ConditionalVelocityNet.cond_mlp` ブロック正規化（`cond_norm_mode="block"`）、`v3 safetensors` 往復完全一致（`max_abs_diff=0.0`）、bare `assert` 0 件化、および 1〜4 ステップ Reflow 蒸留フック（4-step: `0.6301`, `101.02%`, 純 ODE `19.85x`／2-step: `0.6242`, `100.08%`, `39.79x`／1-step: `0.5989`, `96.03%`, `109.50x`）
- [x] **Phase U-3.5（固定調和ヘッド係留＋2 段ロケット PoC：`U3.5-A / B / C`）完了**：`src/ghost/genesis/canonical_corpus.py`（`build_frozen_anchored_output_head`, `basis="harmonic"` / `"qr"`, shape-ratio スケール則 `2.0 if output_dim > latent_dim else 1.0`）および `src/ghost/genesis/lora_ttt.py`（`sculpt_lora_from_ghost` with `latent_anchor_weight`, `adapt_lora_supervised_ttt`）と `src/ghost/viz/u35_anchored_rocket_viewer.py` を実装。`exp13_u35_anchored_rocket`（Colab GPU `bf16`, `5188.5s`, 機械ゲート **`PASS 6/6`**）で 5 宇宙 Direct `20/20`・Probe `20/20` 勝利（5W `direct_metric -0.2997 -> +0.5375`）、Reflow 1-step `112.69x / 98.5%`、Track 2A `90.5%` ドリフト低下削減、Track 2B `Modular 0.262 -> 0.930` / `Dyck 0.019 -> 0.521` / `Maze 0.812 -> 0.945`（`5/5` 対照勝利）を達成し、`anchored_harmonic` を Step 3（World #6 ＆ `ghost-atlas-v1`）公式規格へ採択。
- [x] **Track G Phase G-0 / G-0.5（Direct-on-Ghost 実行基板：`exp14_g0_direct_ghost_exec`）完了**：`src/ghost/core/sheaf.py`（`ActionTypedGhostSheaf`, `lift_ghost_graph_to_sheaf`, `build_action_typed_transition_sheaf`, Householder 因数分解）および `src/ghost/substrate/`（`SheafHopfieldSubstrate`, `ActionTypedSheafExecutor`, `GhostSubstrateTrunkModel`, `GeometricAttachmentBoundary`）と `src/ghost/viz/g0_direct_ghost_viewer.py` を実装。`exp14`（CPU `160.71s`, 機械ゲート **`PASS 4/4`**）で Mode 1 0-Backprop 実行 `15/15` 勝利（Modular `1.0000`, Dyck `0.8111`, Maze `0.7348`, Lorenz `0.8262`, Pendulum `0.8999`）、Mode 2 Frozen Substrate で **`15/15` 因果勝利＆全 5 宇宙 Vanilla Transformer 撃破**（CPU 推論レイテンシ `0.73x–1.87x`, `safetensors` 往復差 `0.0`）を達成。
- [x] **World #6（非可換有限群 6W Atlas 拡張＋Dual-Track 統合検証：`exp15_group_ood_and_exec`）完了**：`src/ghost/worlds/group/`（$D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$, `GHOST_STATE_SAMPLING_VERSION = "dispersed_thinning_v2"`）および `src/ghost/bodies/group/`（Transformer / GRU / PairCNN）と `src/ghost/viz/group_ood_viewer.py` を実装。`exp15`（Colab GPU `bf16`, `1915.34s`, 19 ワールド, 機械ゲート **`PASS 5/5`**）で 5W→6W 未知閉包（`3/3` unseen holdouts, 既存 5 宇宙閾値ドリフト `0.0`, Broken Noise `38/38` 棄却, Axis-1 平均 `37.07x` 高速化）、無向 Cayley 同型対照（`gt_axis1_ood_diff = 0.0`）に対する Track G 交換子分離（**`2.33 × 10^13x`**、`17.8885` vs `7.683e-13`）と 6 群族 Mode 1 **`1.000`**（`edge_cov = 1.0`）、および `ghost-atlas-v1` `40,094` レコード（群乗算一致 `100%`）を達成。
- [x] **Track A Step 3B（`v0.8.0`：`ghost-atlas-v1` 4 トラック基盤＋6 宇宙 LoRA-WD `exp16` Colab GPU 本番）完了**：`src/ghost/atlas/`（Parquet + `v3 safetensors` + JSON, `< 500 MB`, 非リーク境界 `assert_no_text_metadata_leak`）、`exp16_w6wd_pilot.py`（`472.4s`, `d80_j3_scaled` ロック）、`exp16_6world_lora_wd.py`（Colab GPU `bf16`, `4510.8s`, 90 トランク, 機械ゲート **`PARTIAL 3/5`: `S3B-G1/G3/G5 PASS`, `S3B-G2/G4 FAIL`**）、`w6_lora_wd_viewer.py`（本番 Visual QA 完了）を完走。Direct **`23/24`** (`0.4560`)・Probe **`23/24`** (`0.5352`)、Reflow 4-step **`107.6%` (`24.02x`)** / 1-step **`93.7%` (`119.60x`)**、2 段ロケット Track 2B **`6/6` 宇宙全勝**（Group $D_{80}$ `0.022 → 0.301`）を実証し、`provenance_mode="full_weights"` の `ghost-atlas-v1`（**`65.01 MB`**, `90` GPU トランク＋`2` WD モデル＋`90` 逆解読ペア＋`103` チェックサム）をビルド・検証完了。残課題として `S3B-G2`（6W 統合時の Pendulum 最小 SVD `75.08% < 85%`）および `S3B-G4`（6W 条件分散拡大に対する固定 `cond_ood_decay_scale` の Rewired ゲート `0.3090 > 0.05`；正常域 `Δ=0.0`）を記録。
- [ ] **新規課題（World #6 実測由来）：`src/ghost/eval/layer_selector.py` の浅層吸引（Shallow-Layer Trap）対策**：`contrast_s4_x_z7_s42`（$S_4 \times \mathbb{Z}_7$）および `contrast_symmetric_s5_s42`（$S_5$）で、教師なし層選択 `select_best_ghost_layers` が浅層（`gru_1`, `conv_1`, `block_1` 等）を選択した結果、`consensus@0.60` の GT 整合が `diagnostic_latent_only@0.60` より著しく低下（$S_4 \times \mathbb{Z}_7$: `0.0260` vs `0.1011`, $S_5$: `0.0014` vs `0.0722`）する現象を確認。GT リークなしに連結成分崩壊・層別安定性・マルチスケール統合を考慮して浅層吸引を回避する選択則を整備する。
- [ ] **新規課題（World #6 実測由来）：`dispersed_thinning_v2`（`_sample_dispersed_connected_group_states`）の汎用ユーティリティ化**：`src/ghost/worlds/group/algebra.py` に実装した Farthest-Point Dispersed Thinning（連続欠損を避け誘導部分グラフの単一連結性 `n_cc == 1` と `geo_rad_diam_ratio >= 0.80` を保証）を、将来の新宇宙・大規模 Atlas サブサンプリングでも再利用できる共通位相保存サブサンプリング基盤へ昇格させる。
- [ ] グラフ意識型・アンカー相対特徴を本格統合した `GhostConditioner v2`（`include_geodesic_features=True` による 90 次元統合・`TwoAxisOODDetector` 分離 API（`U2.5-A` 完了）まで達成。`v2` 専用の未完拡張・本統合評価を残す）

---

## 常設の研究運用ルール・クイックチェック

全改修・全実験の完了時に以下を確認します（詳細定義は [architecture.md](architecture.md) §6）。

| ルール | 要点 |
| :--- | :--- |
| `R-1` | 逆射影用 `(n_genesis, k_genesis)` と幾何評価用 `(n_geo, k_geo)` を分離し、距離階級比・`n_cc`・LCC 比を `summary.json` に記録する |
| `R-2` | 介入副作用（強 WD 等）と対称なトポロジー破壊 **Rewired Null** を配置し、`speedup_vs_null` を必須指標にする |
| `R-3` | 複合損失の初期／最終成分比を監査し、介入直後の `effective_rank`・`median_dim_std`・前後 `weight_l2_norm` を記録する |
| `R-4` | 異種比較は単一統一 Config で通し、暗黙デフォルト（`AdamW betas` 等）を含めて全ハイパラを明示・JSON 保存する |
| `R-5` | 相転移帯域は密にサンプリングし、`final` だけでなく `T90 / peak / min_post_t90` で到達後安定性を評価する |
| `R-6` | 数値極限（ゼロ・極小・極大・重み `0.0`）有限性テストと OFAT 結線テストを必須化する |
| `R-7` | PNG 目視 Visual QA、`-0.000` 正規化、旧スキーマ `summary.json` 後方互換テストを完了条件に含める |
| 常設 | ノード置換同型シャッフルで因果主張しない（必ずエッジ再配線 Null）／新アーキテクチャごとに中間層 vs `latent` 層スキャンを実施 |

---

## 改訂・判断ログ（Revision / Pivot Log）

| 日付 | 版 | 内容・判断理由 |
| :--- | :--- | :--- |
| 2026-12-22 | v1.0 | 初版作成（Phase 4 M8C-3 完了・`v0.4.0` 公開時点の技術監査と 3 段階ハイブリッド改修計画を整理） |
| 2026-12-22 | v1.1 | Phase U-1 バッチ A 完了（項目 3 `losses.py` 数値安定化・項目 4 `sculptor.py` 自動診断/プリセット/警告/OFAT・項目 5 `BaseBody.continue_fit()`/`reset_weights` 公式化および `exp08` からの `_validate_view` 直呼び撤去、全 160 テスト PASS） |
| 2026-12-22 | v1.2 | Phase U-1 バッチ B 完了（項目 1 多成分・疎グラフ耐性化：`metrics.py` 10 指標追加＋`conditioning.py` 75 次元純トポロジーアンカー相対特徴、項目 2 `consensus.py` 信頼度重み付き合意＆`probes.py` `mutual` 設定化、`INV-1` 準拠・全 173 テスト PASS。Phase U-3 へ `cond_mlp` の `LayerNorm` 化メモを追記） |
| 2026-12-22 | v1.3 | Phase U-1 バッチ C 完了・**Phase U-1 全 6 項目 ＆ Go / Pivot ゲート通過**（項目 6：`CanonicalMLPTrunk` + 薄い `InputAdapter / OutputHead` / `CanonicalTrunkModel` 契約導入、`weight_diffusion.py` を含む `safetensors` 完全移行・`weights_only=False` 廃止、`pyproject.toml` optional-dependencies 更新、全 191 テスト PASS） |
| 2026-12-25 | v1.4 | 将来の自作 AI（Colab GPU 学習・系統 A 構造推論 → 自然言語拡張・動的 Ghost-LoRA）を見据え、Phase U-2 へ Colab 二拠点運用基盤、Phase U-3 へ「共有凍結バックボーン＋固定基底 LoRA（$A$ 固定・$B$ 拡散）」優先方針・Reflow 蒸留フック・OOD 軸分離を反映 |
| 2026-12-25 | v1.5 | Batch R2-C 完了反映：Phase U-2 の `_common.py` 集約（全 11 ビューア共有・`-0.000` 正規化横展開）を完了、`assert_disjoint_anchor_sets` 昇格済み状況を正確に注記、`--device auto / bf16 / resume` の対象整合＋`bf16` 精度ガードレール・OOD 分離 API／クラスタ独立スケーリングを追加、Phase U-3 に L2 非対称対策と Modular 表現力パイロットを補強 |
| 2026-12-25 | v1.6 | **Phase U-2.5（基盤先固めバッチ：`U2.5-A / U2.5-B / U2.5-C`）完了**。`U2.5-A`：`TwoAxisOODDetector` の Axis 1/2 分離 API（平均 `33.95x` 高速化）とクラスタ独立スケーリング（3W→4W ドリフト `0.0`・Known HO `6/6`・R-1 LOWO `1.0`・レガシー JSON 完全一致）を完了。`U2.5-A.2` は隔離パイロット `U25A-G3` で `cand_reff` が GT 制御注入下で最安定（`+0.943 → +0.851`）な一方、実 3 義体合意 `maze_b0p00_s42` は依然 `< 1.0` に留まったため `conditioning.py` 無改変でスキップ判断。`U2.5-B`：`src/ghost/runtime/`（`device.py` / `checkpoint.py`、`5+5` vs `10` step `max_abs_diff == 0.0`・`INV-1` 双方向 AST 検査）新設と `exp08` bare `assert == 0` 化を完了。あわせて WSL ext4 venv + `pytest-xdist` + `@pytest.mark.slow` 2-Tier テスト体制へ移行（全 304 テスト PASS） |
| 2026-12-26 | v1.7 | Batch `R2W5-C` 完了反映：Phase U-2 の Colab GPU ⇄ ローカル CPU 二拠点ワークフロー実運用化を `[x]` へ更新（`exp11_dyck_ood.py` + `notebooks/exp11_dyck_ood_colab.ipynb` による `cuda` + `bf16` 実運用実証）、Axis 2 整数直径量子化エッジケース（`known_3w_modular_4__degree_preserving`）の対処項目を Phase U-2 に追記、Phase U-3 へ `R2W5-A` プローブ根拠（Dyck `CanonicalMLPTrunk` L2 `25.4–29.4` = `2.18–2.91x`, `exact_match 0.42–0.52`）を追記 |
| 2026-12-26 | v1.8 | Batch `U2.5-C` 完了反映：Axis 2 整数直径量子化エッジケースを Cauchy/Lorentzian M 推定量（`TwoAxisOODConfig.axis2_cauchy_scale = 1.5`、レガシー JSON フォールバック `None` で完全互換）により解決（`known_3w_modular_4__degree_preserving`: `136.13 -> 1.30`, ローカル Broken Noise `76/76`・実構造 `38/38`・`exp11 --quick` `24/24`）、および `consensus.py` へ 3 義体近均等重み時の `min_agreement = 0.60` 推奨ガイダンス＆段差テストを追記（フル `pytest` `332 passed, 1 warning`） |
| 2026-12-26 | v1.9 | **Phase U-3 完了反映（`U3-A / U3-A.2 / U3-B / U3-B.2 / U3-C`）**：`FixedBasisLoRATrunk(rank=32, 50,176 params)`＋`CanonicalTransformerBackbone(base_init_scale=0.1)`・`weight_diffusion.py` v3 改修（自動ランク SVD・`norm_decoupled_group`・連続 RMS クランプ CFG・`cond_norm_mode="block"`・1〜4 step Reflow 蒸留・bare `assert` 0 件化）・`u3_lora_wd_viewer.py` を完了。`exp12_u3_5world_wd` Colab GPU `bf16` 本番再実行（60 トランク＋15 ターゲット, `456.14s`）で 5 宇宙 × 4 対照 `20/20` 因果勝利（Maze `0.8507` = Oracle `96.7%`, 5W Match `0.6237`）、SVD 維持率 `9.94% -> 91.09%`、Reflow 4-step `101.02%` (`19.85x`) / 1-step `96.03%` (`109.50x`)、`v3 safetensors` 往復差 `0.0` を達成。ゲート判定は正直に `PARTIAL (4/5)`（`U3B-G2` FAIL: Modular `F_top5=0.5473`・Maze 分散、`direct_metric` の $GL(32)$ 回転ギャップ `-0.2997`） |
| 2026-12-28 | v2.0 | **Phase U-3.5 完了反映（`U3.5-A / U3.5-B / U3.5-C`）**：`canonical_corpus.py`（`build_frozen_anchored_output_head`, `basis="harmonic"` / `"qr"`, shape-ratio スケール則 `2.0 if output_dim > latent_dim else 1.0`）・`lora_ttt.py`（`sculpt_lora_from_ghost`, `adapt_lora_supervised_ttt`）・`u35_anchored_rocket_viewer.py` を実装。`exp13_u35_anchored_rocket`（Colab GPU `bf16`, `5188.5s`）で **`PASS (6/6)`**：5 宇宙 Direct `20/20`・Probe `20/20` 勝利（5W `direct_metric -0.2997 -> +0.5375`）、3-Way Head OFAT（`free_head -0.3885 (7/20)` / `anchored_qr +0.5093 (18/20)` / `anchored_harmonic +0.5032 (20/20, Modular Solo 0.9993)`）、Reflow 1-step `112.69x / 98.5%`、Track 2A 回帰低下 `90.5%` 削減（`0.7768 -> 0.0740`）＋離散彫刻上昇、Track 2B `5/5` 対照勝利（Modular `0.262 -> 0.930`, Dyck `0.019 -> 0.521`, Maze `0.812 -> 0.945`）を達成。`anchored_harmonic`＋shape-ratio スケール則を Step 3 公式規格として採択 |
| 2026-12-29 | v2.1 | **Track G Phase G-0/G-0.5 ＆ World #6（`exp14` / `exp15`）完了・`v0.7.0` 同期**：`exp14_g0_direct_ghost_exec`（CPU, **`PASS 4/4`**）で Mode 1 `15/15`・Mode 2 `15/15`＆全 5 宇宙 Vanilla TF 撃破（CPU `0.73x–1.87x`）を実証。`exp15_group_ood_and_exec`（Colab GPU `bf16`, 19 ワールド, **`PASS 5/5`**）で 5W→6W ゼロドリフト閉包（`3/3` HO, Broken Noise `38/38` 棄却, `37.07x` 高速化）、無向 Cayley 同型対照上の交換子分離（**`2.33 × 10^13x`**）と 6 群族 Mode 1 `1.000`、`ghost-atlas-v1` `40,094` レコードを達成。あわせて新課題 2 件（`layer_selector.py` 浅層吸引対策、`dispersed_thinning_v2` 汎用化）を登録 |
| 2026-12-29 | v2.2 | **Track A Step 3B（`v0.8.0`：`src/ghost/atlas/`・`exp16` パイロット＆6W パイプライン・`w6_lora_wd_viewer`）同期**：`src/ghost/atlas/`（`schema.py`, `tracks.py`, `builder.py`, `cli.py`, `[atlas]` `pyarrow` オプション依存）を新設し、`ghost-atlas-v1` 4 トラックパッケージ（`< 500 MB`、非リーク境界、SHA-256、HF Dataset Card）を構築・検証。`exp16_w6wd_pilot.py` をローカル CPU で実測（`d80_j3_scaled` `direct_acc=0.7075`, `norm_decoupled_group` SVD 維持率 `90.18%` vs `coord_zscore 7.30%`）し、`exp16_6world_lora_wd.py`＋Colab ノートブック＋`w6_lora_wd_viewer.py` を実装・コントラクト／スモーク／Visual QA 検証完了（90 トランク Colab GPU 本番実行および Hugging Face 公開はユーザー実行待ち） |

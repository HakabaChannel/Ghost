# Project Ghost — Architecture, Invariants & Research Governance

> **Status**: M0 Frozen Invariants (`INV-1..6`, `EC-1..5`) remain strictly enforced through **v0.8.0 / Track A Step 3B (`src/ghost/atlas/`, `exp16_w6wd_pilot`, `exp16_6world_lora_wd`, `w6_lora_wd_viewer`)**. Component inventory and Experimental Governance Rules (`R-1..7`) are synchronized with Step 3B (`v0.8.0`).

## 1. 理論的背景と設計思想

Project Ghost は、プラトン的表現仮説（Huh et al., 2024）に対する **アリストテレス的表現仮説（Gröger et al., ICML 2026）** を理論的基盤とする。

- **置換ヌル校正の重要性**：高次元表現間の類似度指標は、ネットワークの幅（埋め込み次元数）と深さ（全層ペア探索）によって系統的に過大評価される。置換ヌル分布（permutation null）による校正を行うと大域的な線形・距離一致の多くは消失し、**「誰が誰の近くにいるか」という局所的な近傍関係（local neighborhood relationships）の共有**が本質的な共通構造として残る。
- **4層コンセプト**：
  - **World（知の宇宙）**：状態空間と観測生成・真値局所トポロジーを定義する問題領域（単振り子 $S^1$、ローレンツ・ストレンジアトラクタ、離散モジュラー算術 $\mathbb{Z}_p$、木構造／迷路最短路、Dyck-$k$ 括弧文法／DFA、非可換有限群 $D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$）。
  - **Body（義体・射影機）**：World の特定の観測モダリティ（`ObservationView`）から学習し、層ごとの表現（`EmbeddingBundle`）を出力する個々のAIモデル。
  - **Ghost（場・多様体）**：単一の Body に依存しない、局所近傍チャート（`LocalChart`）の置換ヌル校正済み合意構造（`GhostGraph`）と、複数宇宙を束ねるアトラス（`GhostAtlas`）。
  - **Genesis（逆射影・彫刻・重み拡散）**：`GhostGraph` / `GhostAtlas` を条件として、ラベルなしで生徒表現を彫刻する **Graph Sculpting**、および重み空間上で 0-grad にモデル重みを生成する **Weight Diffusion**。

---

## 2. コンポーネント機能一覧（v0.8.0 / Step 3B 時点）

> **注意**：本セクションは「何があるか（機能一覧）」のみを記述する。破ってはならない契約・禁止事項・エッジケース防御・実験ガバナンス規則は次章以降に厳格分離する。

| パッケージ / モジュール | 役割（v0.8.0 / Step 3B 時点） |
| --- | --- |
| `src/ghost/core/types.py` | 宇宙・モデル非依存の凍結データ契約（`AnchorSet`, `ObservationView`, `EmbeddingBundle`, `LocalChart`, `GhostGraph`, `GhostAtlas`, `BodySpec`, `BodyRegistryEntry`）と `assert_anchor_alignment`・`assert_disjoint_anchor_sets` |
| `src/ghost/core/knn.py` | 純粋 NumPy による `EmbeddingBundle` → `LocalChart`（k-NN 局所近傍グラフ）構築 |
| `src/ghost/core/null_calibration.py` | アンカー置換ヌル分布による幅・深さバイアス除去と校正済み局所一致スコア算出（`calibrate_pair` 等） |
| `src/ghost/core/consensus.py` | 複数義体の `LocalChart` を置換ヌル校正（および信頼度重み付き合意）の上で統合し `GhostGraph` / `GhostAtlas` を構築 |
| `src/ghost/core/sheaf.py` | 純粋 NumPy の Action-Typed Ghost Sheaf 契約・0-grad リフト（`ActionTypedGhostSheaf`, `lift_ghost_graph_to_sheaf`, `build_action_typed_transition_sheaf`, Householder 因数分解、対称 Null 構築） |
| `src/ghost/worlds/` | `BaseWorld` 抽象契約および 6 宇宙実装：`pendulum/`（非線形単振り子）、`lorenz/`（ローレンツ系）、`modular/`（離散モジュラー算術 $\mathbb{Z}_p$）、`maze/`（木構造／迷路最短路）、`dyck/`（Dyck-$k$ 括弧文法／DFA）、`group/`（非可換有限群 $D_n / S_4 / S_5 / S_4 \times \mathbb{Z}_7$） |
| `src/ghost/bodies/` | `BaseBody` 抽象契約、`registry.py`（永続化）、連続系義体（`numeric_mlp.py`, `vision_cnn.py`, `history_seq.py`）、離散代数義体（`modular/`）、Dyck/DFA 義体（`dyck/`）、有限群義体（`group/`） |
| `src/ghost/eval/` | 評価・診断基盤：`metrics.py`（Ghost 指紋・多成分スペクトル・真値照合）、`probes.py`（異種義体アライメント監査）、`layer_selector.py`（最適層選択・信頼性重み）、`pareto.py`（精度-純度パレート診断） |
| `src/ghost/genesis/` | 逆射影・未知検知基盤：`losses.py`（Soft-Normalized Cosine 対照損失・分散/共分散正則化）、`sculptor.py`（ラベルなし Graph Sculpting）、`probe.py`（表現崩壊・凍結プローブ診断）、`null_graphs.py`（次数保存エッジ再配線 Rewired Null）、`conditioning.py`（純トポロジー Ghost 条件埋め込み）、`canonical_corpus.py`（固定調和係留出力ヘッド `anchored_harmonic`・半直交入力アダプタ）、`lora_trunk.py`（`CanonicalTransformerBackbone`・`FixedBasisLoRATrunk`）、`lora_ttt.py`（2 段ロケット彫刻・TTT エンジン）、`weight_codec.py`（`CanonicalMLPTrunk`・正準ニューロン整列）、`weight_diffusion.py`（Rectified Flow 0-grad 重み生成・`safetensors` 永続化）、`ood_detector.py`（2 軸 OOD 検出器：Axis 1/2 分離 API・軸別レイテンシ・クラスタ独立スケーリング・Cauchy M 推定量・`add_cluster()`） |
| `src/ghost/substrate/` | Track G Direct-on-Ghost 実行基板（`SheafHopfieldSubstrate`, `ActionTypedSheafExecutor`, `GhostSubstrateTrunkModel`, `GeometricAttachmentBoundary`、離散 Hopfield 連想読み出し、等価キャッシュ／SGEMM 高速化） |
| `src/ghost/runtime/` | 実行基盤・二拠点運用ユーティリティ：`device.py`（`RuntimePrecisionConfig`, `resolve_runtime`, `autocast_context` による `bf16` 精度ガードレール, `fp32_guard_context`, `to_fp32_cpu_numpy`, `seed_runtime`）、`checkpoint.py`（単一ファイル atomic `.safetensors` チェックポイント保存・復元・検査；モデル／Optimizer／Scheduler／RNG 完全再現） |
| `src/ghost/atlas/` | `ghost-atlas-v1` 4 トラックパッケージ化（`schema.py`, `tracks.py`, `builder.py`, `cli.py`）：Parquet (`pyarrow`)＋`v3 safetensors`＋JSON エクスポート／検証・`< 500 MB` 予算チェック・SHA-256 整合・非リークテキスト境界（`assert_no_text_metadata_leak`）・HF Dataset Card (`README.md`) 生成（`pickle` / `torch.save` / `ghost.viz` / 裸 `assert` 禁止） |
| `src/ghost/viz/` | 再現可能な PNG プロットおよび単一ファイル HTML レポート生成群（`_common.py` 共通整形・`-0.000` 正規化、`pendulum_viewer.py`, `lorenz_viewer.py`, `grokking_viewer.py`, `instant_grokking_viewer.py`, `weight_diffusion_viewer.py`, `unified_3world_wd_viewer.py`, `maze_ood_viewer.py`, `dyck_ood_viewer.py`, `u3_lora_wd_viewer.py`, `u35_anchored_rocket_viewer.py`, `g0_direct_ghost_viewer.py`, `group_ood_viewer.py`, `w6_lora_wd_viewer.py` 等） |
| `experiments/` | Phase 1〜Step 3B の再現実験・監査スクリプト群（`exp01` 〜 `exp15_group_ood_and_exec.py`, `exp16_w6wd_pilot.py`, `exp16_6world_lora_wd.py`） |
| `tests/` | 契約・AST 境界・数学・世界・義体・Genesis・Substrate・Runtime・Viewer・実験 E2E を網羅する pytest スイート（`@pytest.mark.slow` による 3-Tier メモリ安全運用） |

---

## 3. 絶対に破ってはいけない不変条件（Invariants）

以下の不変条件は M0 以降の全マイルストーンを通じて絶対に維持する。

- **INV-1（依存方向の厳格分離）**
  `src/ghost/core/` 配下のモジュールは、`ghost.worlds`・`ghost.bodies`・`ghost.eval`・`ghost.viz`・`ghost.genesis`・`ghost.runtime` および `torch` / `jax` / `tensorflow` / `sklearn` 等の外部MLフレームワークを一切 import してはならない。許可される依存は Python 標準ライブラリ、`numpy`、および `ghost.core` 内部のみとする（`tests/test_types_contract.py` で AST 静的検査）。同様に `src/ghost/viz/*_viewer.py` は `ghost.worlds` / `scipy` / `pickle` / `torch` への直接依存を持たず、`src/ghost/runtime/` は `ghost.worlds` / `ghost.viz` / `scipy` / `pickle` 等へ依存しない。
- **INV-2（共通 `AnchorSet` による厳密整合）**
  異なる Body・異なるモダリティ・異なる層の間で表現や近傍構造を比較・統合するときは、必ず同一の `anchor_ids`（1次元・非空・一意・厳密昇順）で整合していなければならない。順序や集合が一致しない比較は即座に拒否する。
- **INV-3（`LocalChart` の局所近傍グラフ規約）**
  `LocalChart` は `1 <= k < N` を満たす整数 $k$、形状 `(N, k)` の整数インデックス配列 `neighbors`（範囲 `[0, N)`、自己ループ禁止 `neighbors[i, j] != i`、同一行内の重複近傍禁止）、および形状 `(N, k)` の有限・非負重み配列 `weights` を持たなければならない。
- **INV-4（置換ヌル校正の必須化）**
  `GhostGraph` は置換ヌル分布の統計量（有限な `null_baseline_mean`、有限かつ非負な `null_baseline_std`）および有限な `calibrated_alignment_score` を必須フィールドとして保持する。未校正のグローバル類似度のみで Ghost の一致・収束を判定してはならない。
- **INV-5（凍結不変性と数値健全性）**
  すべてのコアデータ型は `@dataclass(frozen=True)` とし、内包する `np.ndarray` はコピー後に `write=False`（読み取り専用）化、辞書は `MappingProxyType` 化する。また、すべての数値配列・スカラー統計量において `NaN` / `Inf` を生成時に拒否する。
- **INV-6（レジストリ契約の決定論的シリアライズ）**
  `BodySpec` と `BodyRegistryEntry` は `NaN`/`Inf` を含まない純粋な JSON へ決定論的にシリアライズ・デシリアライズ可能であり、ラウンドトリップ前後で厳密に等価でなければならない。

---

## 4. 禁止事項（Prohibitions）

1. **特定ドメイン定数の `core/` 混入禁止**：物理定数（重力加速度・振り子長・素数法 $p$ など）、データセット固有のハイパーパラメータ、特定モデルの層名等を `src/ghost/core/` にハードコードしてはならない。
2. **テスト専用抜け道・ハードコードの禁止**：テストを通過させるための条件分岐、ダミー値返却、アサーション緩和を行ってはならない。
3. **未校正グローバル指標での Ghost 判定禁止**：置換ヌル校正を経ていない生の CKA や生コサイン類似度のみを根拠に、異種義体間の Ghost 一致を主張してはならない。
4. **例外の握りつぶし禁止**：`except Exception: pass` のような無言の例外黙殺を禁止し、契約違反は必ず明示的な例外（`ValueError` 等）で即座に失敗させる（Fail-Fast）。
5. **同型シャッフルによる因果主張の禁止**：ノード ID のランダム置換はグラフ同型であり大域トポロジーを保存する。因果分離のコントロールには、必ず次数保存エッジ再配線（**Rewired Null**）などのトポロジー破壊コントロールを用いる。

---

## 5. 壊れそうなエッジケース5個と防御方針

| ID | 壊れそうなエッジケース | 想定される障害 | 防御方針（実装と検証） |
| --- | --- | --- | --- |
| **EC-1** | **アンカーID順序の不一致・重複・非1次元配列** | 異なるモダリティ間でサンプル対応がズレ、無関係な点同士の近傍を比較して偽の局所一致や構造崩壊を招く。 | `_validate_anchor_ids` が 1次元・非空・整数/文字列型・重複禁止・厳密昇順を `__post_init__` で強制。さらに `assert_anchor_alignment` が複数オブジェクト間の `anchor_ids` 完全一致を検証する。 |
| **EC-2** | **`NaN` / `Inf` を含む観測・埋め込み・重み・スコア** | 学習発散や数値オーバーフロー由来の非有限値が混入すると、kNN距離計算や置換ヌル統計が静かに汚染される。 | `_validate_numeric_array` と `_validate_finite_float` が `ObservationView.data`, `EmbeddingBundle.embeddings`, `LocalChart.weights`, `GhostGraph.edge_weights`, 各スカラー統計量、`BodyRegistryEntry.metrics` の全要素に `np.isfinite` / `math.isfinite` を強制する。 |
| **EC-3** | **$k \le 0$ / $k \ge N$ の不正近傍数・自己ループ・範囲外／重複近傍** | $k \ge N$ や自己ループ（`neighbors[i, j] == i`）、範囲外インデックス、同一行内重複、負重みが局所近傍トポロジーの定義を破壊する。 | `LocalChart.__post_init__` で `1 <= k < N`、形状 `(N, k)`、整数型、`0 <= neighbors < N`、自己ループ禁止、各行内ユニーク性、`weights >= 0` をすべて検証し `ValueError` で拒否する。 |
| **EC-4** | **異次元・異モダリティ間の軸不一致・データリーク・配列ミューテーション** | `data` / `embeddings` の先頭軸と `anchor_ids` 長の不一致、1D/3D埋め込みの混入、または生成後の `np.ndarray` インプレース改変により不変契約とデータ境界が壊れる。 | `ObservationView`（`data.shape[0] == N`）と `EmbeddingBundle`（厳密2D `(N, D)`, `D >= 1`）で形状を強制。全配列をコピー＋`write=False` 化し、辞書を `MappingProxyType` 化。さらに AST 静的検査で `core/` から下流・外部MLへの依存を遮断する。 |
| **EC-5** | **空エッジグラフ・不正疎グラフ表現（`GhostGraph`）および `GhostAtlas` キー不整合** | ヌル校正後の閾値過多でエッジ数0の空グラフや自己ループエッジ、インデックスと重みの件数不一致、`null_baseline_std < 0` が生じると、`GhostAtlas` や `genesis/` が破綻する。 | `GhostGraph.__post_init__` で `adjacency_indices` 形状 `(E, 2)`・`E >= 1`（空グラフ禁止）・範囲 `[0, N)`・`u != v`、`edge_weights` 形状 `(E,)`・正値（`> 0`）、`null_baseline_std >= 0` を検証。`GhostAtlas` はキーと `graph.world_id` の一致を検証する。 |

---

## 6. 実験・研究ガバナンス規則（Phase 3–4 教訓: `R-1..R-7`）

M7C-3 および M8C-2 → M8C-3 の実験・査読サイクルで確立した、今後の全実験に適用する運用規則：

- **R-1（二層アンカー解像度と商同値類退化チェック）**：高密度な彫刻用グラフ（例：`n=1600, k=25` では同値類内エッジ `d0` が支配的）と、非退化な多様体評価用グラフ（例：`holdout_geo n=240, k=15`）を明示的に分離し、`d0/d1/d2+` 比率・連結成分数 `n_cc`・`LCC` 比を必ず併記する。
- **R-2（介入副作用の対称コントロール & `speedup_vs_null` 必須化）**：彫刻時に `weight_decay` 等の副作用を伴う場合、同一の最適化手順・L2 ノルム縮退を受ける **Rewired Null** 対照群を `wd > 0` / `wd = 0` の両条件で必ず併走させ、`speedup_vs_null` を報告する。
- **R-3（損失バランスと Rank/Norm 崩壊ゲート）**：彫刻前後の重み L2 ノルム・有効ランク（`effective_rank`）・各損失項の初期/最終値を記録し、ランク崩壊やスケール逃避を機械的に検知する。
- **R-4（統一コンフィグとフレームワーク既定値の明示）**：モデル間で共通の単一ハイパーパラメータ設定を維持し、`AdamW` の `betas`（例：`(0.9, 0.98)`）等の暗黙の既定値をすべて `summary.json` へ明示記録する。
- **R-5（相転移密グリッドと Slingshot 安定性指標）**：相転移区間は粗いチェックポイントで丸めず密グリッドで観測し、最終精度だけでなく `peak_val_acc` および `min_post_t90_val_acc` を併記する。
- **R-6（極端値 NaN 耐性と OFAT 配線テスト）**：新規損失関数・条件付け器には極端スケールでの `NaN/Inf` 耐性テストと、設定値が実際に効いていることを検証する One-Factor-At-a-Time テストを追加する。
- **R-7（視覚 QA・`-0.000` 正規化・スキーマ後方互換）**：生成した PNG は必ず目視確認し、浮動小数フォーマットでの `-0.000` 表記を正規化し、ビューアの旧スキーマ後方互換をテストで担保する。

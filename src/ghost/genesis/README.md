# `ghost.genesis` — Reverse Projection (Graph Sculpting & Weight Diffusion)

本パッケージは、Phase 1–2 の順方向パイプライン（World → Body → Ghost）の逆問題である **逆射影（Reverse Projection / Genesis）** を実装する。

$$
(\text{GhostGraph / GhostAtlas},\; \text{BodySpec}) \;\longmapsto\; \theta_{\text{body}} \text{（義体の表現・重みパラメータ）}
$$

Phase 3（M7A–M7C-3）および Phase 4（M8C-2 / M8C-3）を通じて、**ラベルなし対照グラフ彫刻（Graph Sculpting）** と **0-grad 重み生成（Weight Diffusion）** の両系統が稼働している。

---

## 1. 実装済みモジュール一覧（Phase U-3 完了時点）

| ファイル | 主な役割 |
| --- | --- |
| `losses.py` | 対照グラフ彫刻損失（`contrastive_graph_sculpting_loss`, `variance_loss`, `covariance_loss`）。**Soft-Normalized Cosine**（`soft_norm_c > 0`）は `torch.hypot` と `finfo.tiny` 下限クランプにより数値安定化済みで、L2 ノルム縮退（`weight_decay > 0`）や極大入力下でも表現スケール崩壊・NaN/Inf を回避する。 |
| `sculptor.py` | ラベルを一切使わず `GhostGraph` の局所近傍構造を生徒モデルの指定層（およびその上流パラメータ）へ注入する `sculpt_body_from_ghost()` と `GenesisConfig`（`soft_cosine_preset()` 含む）/ `GenesisResult`（初期成分損失・L2 ノルム自動記録・崩壊リスク警告内蔵）。 |
| `probe.py` | 彫刻・生成後の表現崩壊検査（`check_representation_health`: effective rank, participation ratio, dim std）および凍結本体上の線形プローブ評価（回帰・分類 `evaluate_frozen_classification_probe`）。 |
| `null_graphs.py` | ノード置換（グラフ同型）ではなく真にトポロジーを破壊する次数保存エッジ再配線コントロール（`make_rewired_null_ghost` 等）。 |
| `conditioning.py` | `GhostGraph` の全連結成分非ゼロ Laplacian スペクトル・ヒートカーネルトレース・アンカー相対特徴から固定次元条件ベクトル（75D、および `include_geodesic_features=True` 時 **90D**）を生成する `GhostConditioner`（`INV-1` 準拠・bare `assert` 0 件）。 |
| `lora_trunk.py` | **Phase U-3 追加**。共有凍結 `CanonicalTransformerBackbone`＋固定直交基底 `FixedBasisLoRATrunk`（$\Delta W = B A$ のうち $A$ を共有固定し $B$ のみ拡散、5 宇宙共通 `rank=32, 50,176 params, 13 layer groups`）。異種入出力宇宙（振り子・ローレンツ・迷路・モジュラー・Dyck）を単一の重み空間で統合する。 |
| `weight_codec.py` | 複数義体 MLP の重みを共通座標系へ揃える 2 段階正準ニューロン整列（Weight Permutation Alignment）、`CanonicalMLPTrunk` / `CanonicalTrunkModel` 契約、および `safetensors` 往復保存・読込コーデック（`weights_only=False` 廃止済み）。 |
| `weight_diffusion.py` | **Phase U-3 拡張 (`v3 safetensors`)**。自動ランク SVD（`svd_variance_threshold=0.95`）、層グループ別正規化（`norm_decoupled_group` / `layer_group_rms` / `coord_zscore`）、連続 RMS クランプ付き CFG（`guidance_scale=1.2`, `cfg_delta_norm_clip=3.0`）、`cond_norm_mode="block"`、OOD 減衰ゲート（`cond_ood_decay_scale`、正常域 `Δ=0.0`）、および 1〜4 ステップ Reflow 蒸留を備えた Rectified Flow 重み生成器（往復差 `max_abs_diff=0.0`, bare `assert` 0 件）。 |

---

## 2. 入出力契約（`core/types.py` との境界）

1. **条件側（Ghost Geometry）**：`GhostGraph` / `GhostAtlas`
   - `anchor_ids`, `adjacency_indices`, `edge_weights`, `calibrated_alignment_score` 等の凍結契約のみを入力とする。
   - 生徒側のラベル（正解クラスや教師ロジット）は一切受け取らない。
2. **ターゲット側（Body / Body Registry）**：`BaseBody` / `BodyRegistryEntry`
   - **Graph Sculpting 経路**：未学習または暗記停滞中の `BaseBody`（`ModOneHotMLPBody`, `ModTransformerBody`, `VisionCNNBody`, `HistorySeqBody` 等）の上流パラメータを `GhostGraph` 上の未ラベル `ObservationView` のみで彫刻する。
   - **Weight Diffusion 経路**：`body_registry/` に蓄積された `BodyRegistryEntry` 群から重み多様体を学習し、`GhostGraph` 条件のみで新規重みを 0-grad 生成する。
3. **事後検証不変条件**：
   - 生成・彫刻された重みから対象 `AnchorSet` 上の `EmbeddingBundle` を抽出し、（a）表現崩壊がないこと（`check_representation_health`）、（b）凍結プローブおよび未見 `holdout_geo` での真値トポロジー整合が **Rewired Null** を明確に上回ることを検証する。

---

## 3. 既知の科学的境界・今後の技術課題（Phase U-3 完了時点）

- **完了済み（旧 `v0.4.0` 課題の解消）**：`GhostConditioner` の多成分非ゼロスペクトル・アンカー相対特徴（75D / 90D）、`CanonicalMLPTrunk`＋`safetensors` 統合、`FixedBasisLoRATrunk` による 5 宇宙統合、`weight_diffusion.py` の `v3 safetensors` / `norm_decoupled_group` / 自動ランク SVD / クランプ CFG / Reflow 蒸留、`losses.py` の `torch.hypot` 安定化は実装・検証済み。
- **参照 `OutputHead` 直接差し込み時の $GL(r)$ 回転自由度ギャップ（`P-6`）**：`exp12_u3_5world_wd`（`rank=32`）では 0-grad 凍結線形プローブ平均が `0.6237`（5 宇宙 × 4 対照 `20/20` 勝利）である一方、参照 `OutputHead` 直接差し込み `direct_metric` は平均 `-0.2997` に留まる。生成 LoRA の評価・運用では線形プローブと直接差し込みを併記する。
- **コーパス品質残課題（`U3B-G2`）**：Modular の `mean_f_top5=0.5473`（test `0.5128`）および Maze のシード間分散（corpus `probe_r2=0.8251 ± 0.0483`）は未達。また `GhostConditioner v2` のさらなる高度化は次段階の検討課題。

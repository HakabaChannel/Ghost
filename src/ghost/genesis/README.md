# `ghost.genesis` — Reverse Projection (Graph Sculpting & Weight Diffusion)

本パッケージは、Phase 1–2 の順方向パイプライン（World → Body → Ghost）の逆問題である **逆射影（Reverse Projection / Genesis）** を実装する。

$$
(\text{GhostGraph / GhostAtlas},\; \text{BodySpec}) \;\longmapsto\; \theta_{\text{body}} \text{（義体の表現・重みパラメータ）}
$$

Phase 3（M7A–M7C-3）および Phase 4（M8C-2 / M8C-3）を通じて、**ラベルなし対照グラフ彫刻（Graph Sculpting）** と **0-grad 重み生成（Weight Diffusion）** の両系統が稼働している。

---

## 1. 実装済みモジュール一覧（v0.4.0）

| ファイル | 主な役割 |
| --- | --- |
| `losses.py` | 対照グラフ彫刻損失（`contrastive_graph_sculpting_loss`, `variance_loss`, `covariance_loss`）。M8C-3 で導入した **Soft-Normalized Cosine**（`soft_norm_c > 0`、`tilde_z = z / sqrt(||z||_2^2 + c^2)`）により、L2 ノルム縮退（`weight_decay > 0`）下でも表現スケール崩壊を回避する。 |
| `sculptor.py` | ラベルを一切使わず `GhostGraph` の局所近傍構造を生徒モデルの指定層（およびその上流パラメータ）へ注入する `sculpt_body_from_ghost()` と `GenesisConfig` / `GenesisResult`。 |
| `probe.py` | 彫刻・生成後の表現崩壊検査（`check_representation_health`: effective rank, participation ratio, dim std）および凍結本体上の線形プローブ評価（回帰・分類 `evaluate_frozen_classification_probe`）。 |
| `null_graphs.py` | ノード置換（グラフ同型）ではなく真にトポロジーを破壊する次数保存エッジ再配線コントロール（`make_rewired_null_ghost` 等）。 |
| `conditioning.py` | `GhostGraph` のトポロジー指紋・スペクトル・次数統計から固定次元条件ベクトルを生成する `GhostConditioner`（Weight Diffusion 向け）。 |
| `weight_codec.py` | 複数義体 MLP の重みを共通座標系へ揃える正準ニューロン整列（Weight Permutation Alignment）および平坦化コーデック。 |
| `weight_diffusion.py` | 等方スカラー RMS スケーリング＋Rectified Flow（CFG `guidance_scale=1.2`）により、Ghost 条件から 0-grad（約 0.14〜0.22 秒）で義体 MLP 重みをサンプリングするモデル。 |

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

## 3. Phase 5 へ向けた既知の技術課題（計画済み）

- **`GhostConditioner` の多成分対応**：連結成分数 `n_cc >= 8` の疎な Ghost（ローレンツ・モジュラー算術）では全体 Laplacian 上位 8 固有値が `0.0` 潰れするため、全成分非ゼロスペクトル・ヒートカーネルトレース・アンカー相対特徴へ拡張予定。
- **異種アーキテクチャ統合（Canonical Trunk）**：現行の `weight_codec.py` / `weight_diffusion.py` は同一形状 MLP（例：`3->64->64->32->3`）前提。Phase 5 では固定形状の `CanonicalMLPTrunk` と薄いドメイン入出力アダプタを分離し、物理系と離散代数系を単一の拡散空間＋`safetensors` 形式へ統合予定。
- **数値安定性強化**：`losses.py` の Soft-Normalized Cosine 分母を `torch.hypot` ベースへ刷新予定。

---
name: ghost-zenn-writing
description: >-
  Project Ghost Zenn technical article writing, rewriting, and pre-publish QA
  protocol. Use when drafting, titling, rewriting, or reviewing Zenn articles
  in `公開/zenn/` for core ML engineers and researchers without diluting
  scientific rigor.
---

# Project Ghost — Zenn Writing & Pre-Publish Protocol

Optimize Zenn articles so **core ML engineers and researchers immediately
recognize why the experiment is worth reading**, while keeping Project Ghost's
scientific honesty and depth completely intact.

> **Core Principle**: Do **not** dumb down or pop-ify the content. Only lower
> the **entry cognitive load** (card title, emoji, first 10 lines).
> Keep the body rigorous, self-falsifying, and backed by exact measured logs.

---

## 1. Target Audience & Channel Split

- **Target reader**: ML engineers, MechInterp / representation learning
  practitioners, and researchers who care about PyTorch pitfalls, causal
  controls, architecture differences, and reproducible ablations.
- **Zenn (`公開/zenn/`)**: One article = one sharp question/finding,
  self-contained as a technical read.
- **GitHub (`docs/results/`)**: Complete archive with all experiment IDs, full
  gate tables, and figure sets. Link to it from Zenn instead of stuffing every
  internal detail into the Zenn opening.
- **Privacy boundary**: Follow `ghost-experiment-protocol` — never stage,
  commit, or push `公開/` to the repository, and never link to `private/` or
  untracked local `artifacts/`.

---

## 2. Title Rules (Card Survival & Sharp Hook)

Zenn cards truncate titles around **28–35 Japanese characters** (`…`). If the
punchline or keyword falls past the cut, core readers scroll past.

- **Length**: Aim for **26–34 characters** (never put the main payoff after
  character 35).
- **Technical terms**: Max **2** specialized terms per title.
- **No internal IDs in titles**: Move `exp17d`, `v0.10.0`, `PARTIAL_GO`,
  `GhostGraph`, etc. to subheadings or the body.
- **No hype or clickbait**: State the real measured contrast, paradox, or
  failure honestly.
- **Prefer 1 of 3 proven patterns**:
  1. **Intervention / Result**: `〜を〜してみたら、〜だった話`
  2. **Contrast / Mechanism**: `なぜ〜は〜なのに、〜は〜なのか`
  3. **Debugging / Trap**: `〜の罠を踏んで、〜で切り分けた記録`

### Rewrite Examples

| Before (cuts off / overloaded) | After (fits card / sharp for ML readers) |
| :--- | :--- |
| `Transformerの「思考操作」はAttentionのないMambaへゼ…` | `Transformerの思考をMambaに移植したら、なぜか動いた話` |
| `なぜTransformerは非可解群S_5で11%止まりなのにGRUは95…` | `Transformerが11%で詰んだ問題を、古いGRUが95%で解いた理由` |
| `PyTorchの表現崩壊・AdamW既定beta2の罠・OOD発散を「自…` | `PyTorchで「損失は下がるのに壊れる」4つの罠と潰し方` |

---

## 3. Thumbnail (`emoji`) & `topics` Rules

- **Stop repeating `👻` on every article**: Identical icons make the profile
  and feed look like duplicate posts from one niche series.
- Pick an `emoji` that matches the **article's mechanism or surprise** (e.g.,
  `⚡` causal steering, `🧭` transfer/alignment, `🔬`/`🧪` ablation/probe,
  `🪤`/`⚠️` PyTorch/training trap, `📐`/`🧩` geometry/structure, `🚀` speed).
- **Topics (max 5)**: Prioritize searchable ML tags that core readers actually
  follow (`machinelearning`, `pytorch`, `llm`, `deeplearning`, `transformer`,
  `mamba`, `python`, `debugging`, etc.).

---

## 4. Opening Rules (First 10 Lines)

The first screen must answer **"What interesting ML question is tested here,
and what actually happened?"** without requiring prior Project Ghost context.

- **Do NOT put in the first 10 lines**:
  - Long "last time on exp17b–17c..." recaps
  - Citation walls (keep paper citations in the body or references section)
  - Heavy LaTeX blocks
  - Internal experiment IDs (`exp17d`, `E17B-G5`, etc.)
- **DO include in the first 10 lines**:
  1. **The crisp question or paradox** (1–2 sentences)
  2. **The bottom-line result in plain numbers** — including failures /
     partial gates without sugarcoating (1–2 sentences)
  3. **What the reader can take away** (bullet or 1 line: e.g. failure mode,
     causal control design, readout bottleneck, implementation lesson)
- Compress any series continuity into **1 short link line** after the hook.

---

## 5. Non-Negotiable Scientific Rigor (Body)

Keep everything that differentiates Project Ghost from shallow AI blogs:

- **Exact verified numbers & primary-source bibliography**: Pull metrics
  directly from source reports / `summary.json`. Never estimate, round away
  inconvenient decimals, or inflate claims. Verify paper titles, version
  revisions, and author order directly against primary sources (never fill
  citations from memory).
- **Intro-vs-body consistency & confound disclosure**: Ensure the opening
  10-line summary and title never overclaim beyond the body's caveats (e.g.,
  disclose single-shard dominance, non-significant paired CIs, and 2-layer
  readout decomposition upfront rather than burying them in footnotes).
- **Disclose pre-registered gates & failures prominently**: Place `PASS`,
  `PARTIAL_GO`, `FAIL`, and Negative Controls in a visible callout or table.
- **Include causal/OOD controls & scope caveats**: Explicitly state what the
  experiment did *not* prove and where the readout or setup broke.
- **Actionable takeaways for ML practitioners**: Include minimal reproducible
  snippets, diagnostic checklists, or exact ablation tables where helpful.

---

## 6. Recommended Article Skeleton

```markdown
---
title: "26〜34文字で切れない、ML勢に刺さる問い・逆説"
emoji: "⚡" # 👻固定禁止。記事の主題ごとに変える
type: "tech"
topics: ["llm", "pytorch", "machinelearning", "transformer", "mamba"]
published: false
---

## 結論から言うと（10行以内）
（問い・逆説 1〜2文 → 実測結果 1〜2文（失敗/制約も正直に） → 読者の持ち帰り 1行）

> 事前登録ゲート結果：`PARTIAL_GO (2/5)` — 何が通り、何が落ちたかを1〜2行で明示。

## 検証した仮説と実験設計
（必要な範囲の前提・論文背景・`expXX` ID・比較ベースライン・対照実験）

## 結果①：通ったこと
（数値・表・図）

## 結果②：落ちたこと／予想外だったボトルネック
（Negative Control・自己反証・原因切り分け）

## 実装・研究で持ち帰れる知見
（読者が自分のPyTorch/LLM検証でそのまま使える教訓・コード断片）

## 限界と次の問い
（未検証事項・コード／詳細レポートへのGitHubリンク）
```

---

## 7. Pre-Publish Lint Checklist (Zenn)

Run the automated pre-publish linter first before flipping `published: true`:

```bash
wsl -e /home/owner/.venvs/ghost/bin/python .agents/skills/ghost-zenn-writing/scripts/lint_zenn.py --paths 公開/zenn/<article>.md --strict
```

Verify every check passes cleanly (and confirm when reviewing existing drafts):

1. **Frontmatter integrity (`ZENN-FM-001`, `ZENN-FM-002`)**:
   - Line 1 starts with clean `---` YAML delimiters (no leading Base64 images
     or rich-text copy-paste artifacts like `**title: "**`).
   - Valid `title`, `emoji`, `type: "tech"`, `topics` (≤ 5), and `published`
     boolean.
2. **No embedded base64 images (`ZENN-IMG-001`)**:
   - Zero `data:image/` strings; replace with Zenn-uploaded images or stable
     HTTPS URLs.
3. **Title & card check (`ZENN-TITLE-001`)**:
   - 26–34 chars, ≤ 2 technical terms, no internal experiment IDs (`exp17`,
     `E17`, `v0.10`) or version tags, key payoff visible before char 35.
4. **Emoji variety check (`ZENN-EMOJI-001`)**:
   - Not duplicating another article's `emoji` or defaulting to `👻`.
5. **Markdown & LaTeX hygiene (`ZENN-MD-001`, `ZENN-TEX-001`)**:
   - Zero spaced bold corruption (`** foo **`, `**foo **`, `** **`) and zero
     raw LaTeX commands/subscripts (`\mathsf{`, `\widehat{`, `R_{A...}`) outside
     `$...$`, `$$...$$`, or code blocks.
6. **First-10-lines check (`ZENN-OPEN-001`)**:
   - No citation wall (`et al., 20` ≥ 3 times), no `$$` LaTeX block, no
     internal gate IDs (`E17-G`, `E17D-G1`), and no long previous-episode recap.
7. **Single Source of Truth, honesty & link check (`ZENN-TRUTH-001`)**:
   - Numbers match verified `summary.json` artifacts (`ghost-statistical-rigor`);
     no falsified/confounded claims (`u->v AUROC = 1.0`, undecomposed
     `79% readout bottleneck`); no links to `private/`, `artifacts/`, `/mnt/c/`,
     or `C:\` local paths.

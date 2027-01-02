from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LINTER_PATH = (
    REPO_ROOT / ".agents" / "skills" / "ghost-zenn-writing" / "scripts" / "lint_zenn.py"
)


def _load_linter_module() -> Any:
    spec = importlib.util.spec_from_file_location("ghost_lint_zenn", LINTER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ghost_lint_zenn"] = mod
    spec.loader.exec_module(mod)
    return mod


LINT = _load_linter_module()

# 30 Japanese chars (within 26..34)
VALID_TITLE_30 = "異種モデル間で動的遷移作用素をゼロショット移植した実験の記録"


def _make_valid_article(
    *,
    title: str = VALID_TITLE_30,
    emoji: str = "🧭",
    topics: str = '["llm", "mamba", "transformer", "pytorch"]',
    published: str = "false",
    body: str | None = None,
) -> str:
    if body is None:
        body = (
            "## 結論から言うと\n\n"
            "AttentionのないモデルとTransformerのあいだで状態遷移を移植できるかを検証しました。\n"
            "結果として1ステップ保持率は高い水準に達しましたが、一部ゲートは未達でした。\n"
            "対照実験と局所感度分析の設計手順を本記事で持ち帰れます。\n\n"
            "## 実験設計と前処理\n\n"
            "重複のない検証データセットを用いて、4分割交差検証でリークを遮断しました。\n"
            "各モデルの隠れ状態は右パディングで統一し、勾配更新なしで評価しています。\n"
            "前処理の比較でも同じ傾向が確認されました。\n\n"
            "## 検証した仮説\n\n"
            "正規化深度における表現空間を $R_{A \\to B} \\in O(8)$ で整列します。\n"
            "式は次の通りです。\n\n"
            "$$\n\\widehat{Q}_a = R Q_a^{(A)} R^\\top\n$$\n\n"
            "コード例と **`self_sheaf`（`+0.1126`）および $\\Delta h$** の確認です。\n\n"
            "```python\n"
            "# Raw LaTeX inside fenced code should be ignored: \\mathsf{TC}^0\n"
            "x = 1\n"
            "```\n"
        )
    return (
        f"---\n"
        f'title: "{title}"\n'
        f'emoji: "{emoji}"\n'
        f'type: "tech"\n'
        f"topics: {topics}\n"
        f"published: {published}\n"
        f"---\n\n"
        f"{body}"
    )


def test_clean_article_passes_without_warnings_or_errors() -> None:
    text = _make_valid_article()
    findings, meta = LINT.lint_markdown_text(text, filename="clean.md")
    assert meta["has_valid_fm"] is True
    assert meta["title"] == VALID_TITLE_30
    assert meta["emoji"] == "🧭"
    assert findings == []


def test_all_nine_rule_ids_defined() -> None:
    expected = {
        "ZENN-FM-001",
        "ZENN-FM-002",
        "ZENN-IMG-001",
        "ZENN-TITLE-001",
        "ZENN-EMOJI-001",
        "ZENN-MD-001",
        "ZENN-TEX-001",
        "ZENN-OPEN-001",
        "ZENN-TRUTH-001",
    }
    assert set(LINT.RULE_IDS) == expected


@pytest.mark.parametrize(
    "bad_text",
    [
        'title: "abcdef"\n---\nhello\n',
        '![](data:image/png;base64,AAA)\n**title: "abc"**\n',
        '---\ntitle: "abc"\nemoji: "⚡"\n',
        '---\n**title**: "abc"\n---\nbody\n',
    ],
)
def test_fm_001_detects_missing_or_malformed_frontmatter(bad_text: str) -> None:
    findings, _ = LINT.lint_markdown_text(bad_text, filename="bad_fm.md")
    rules = {f.rule_id for f in findings}
    assert "ZENN-FM-001" in rules


def test_fm_002_validates_required_keys_and_multiline_topics() -> None:
    bad = (
        "---\n"
        'title: ""\n'
        'type: "idea"\n'
        'topics: ["a", "b", "c", "d", "e", "f"]\n'
        'published: "false"\n'
        "---\n\nbody\n"
    )
    findings, _ = LINT.lint_markdown_text(bad, filename="bad_keys.md")
    fm2 = [f for f in findings if f.rule_id == "ZENN-FM-002"]
    assert len(fm2) == 5  # title, emoji missing, type, topics > 5, published not bool

    # Multi-line YAML topics list must parse cleanly
    multiline_ok = (
        "---\n"
        f'title: "{VALID_TITLE_30}"\n'
        'emoji: "⚡"\n'
        'type: "tech"\n'
        "topics:\n"
        '  - "llm"\n'
        '  - "pytorch"\n'
        "published: true\n"
        "---\n\n## はじめに\n本文です。\n"
    )
    findings_ok, _ = LINT.lint_markdown_text(multiline_ok, filename="multiline.md")
    assert findings_ok == []


def test_img_001_detects_base64_image() -> None:
    text = _make_valid_article(
        body="## はじめに\n\n![](data:image/png;base64,iVBORw0KGgo=)\n"
    )
    findings, _ = LINT.lint_markdown_text(text, filename="img.md")
    assert any(f.rule_id == "ZENN-IMG-001" and f.severity == "error" for f in findings)


def test_title_001_length_warnings_and_internal_id_errors() -> None:
    short_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(title="短すぎるタイトル"), filename="short.md"
    )
    assert any(
        f.rule_id == "ZENN-TITLE-001" and f.severity == "warning"
        for f in short_findings
    )

    long_title = "あ" * 38
    long_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(title=long_title), filename="long.md"
    )
    assert any(
        f.rule_id == "ZENN-TITLE-001" and f.severity == "warning"
        for f in long_findings
    )

    for bad_id in ("exp17d", "E17", "v0.10.0"):
        id_title = f"実験結果を検証した記事のタイトル（{bad_id}）について詳しく書く"[:32]
        if bad_id not in id_title:
            id_title = f"検証結果と詳細分析まとめ（{bad_id}）の記録です"
        id_findings, _ = LINT.lint_markdown_text(
            _make_valid_article(title=id_title), filename="id_title.md"
        )
        assert any(
            f.rule_id == "ZENN-TITLE-001" and f.severity == "error"
            for f in id_findings
        )


def test_emoji_001_ghost_and_duplicate_across_files(tmp_path: Path) -> None:
    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    f3 = tmp_path / "c.md"
    f1.write_text(_make_valid_article(emoji="👻"), encoding="utf-8")
    f2.write_text(_make_valid_article(emoji="🧭"), encoding="utf-8")
    f3.write_text(_make_valid_article(emoji="🧭"), encoding="utf-8")

    report = LINT.lint_files([f1, f2, f3])
    emoji_findings = [x for x in report["findings"] if x["rule_id"] == "ZENN-EMOJI-001"]
    assert len(emoji_findings) == 2
    assert all(x["severity"] == "warning" for x in emoji_findings)
    flagged_files = {Path(x["file"]).name for x in emoji_findings}
    assert flagged_files == {"a.md", "c.md"}


def test_md_001_catches_spaced_bold_and_ignores_valid_inline_code_or_math() -> None:
    bad_body = (
        "## はじめに\n\n"
        "- 指標は ** **CtrlCAL = 0.2673** ** です。\n"
        "- こちらも ** spaced bold ** です。\n"
        "- 片側空白 **trailing ** も不可。\n"
        "- 逆側空白 ** leading** も不可。\n"
    )
    findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=bad_body), filename="bad_md.md"
    )
    md_findings = [f for f in findings if f.rule_id == "ZENN-MD-001"]
    assert len(md_findings) == 4

    clean_body = (
        "## はじめに\n\n"
        "- **`oracle_k8`（`94.8%`）** と **$\\Delta \\log p(\\text{dst})$** と **8 次元への局在**。\n"
        "- **最初の太字** と **2つ目の太字** が同じ行にあっても誤検知しません。\n"
    )
    clean_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=clean_body), filename="clean_md.md"
    )
    assert [f for f in clean_findings if f.rule_id == "ZENN-MD-001"] == []


def test_tex_001_catches_raw_latex_and_ignores_math_and_code() -> None:
    bad_body = (
        "## はじめに\n\n"
        "これは \\mathsf{TC}^0 の限界です。\n"
        "作用素 \\widehat{Q}_a と \\mathbb{R}^8 を使います。\n"
        "見かけの押上 \\Delta \\log p(dst) です。\n"
        "直交行列 Q_a \\in O(k) とゲージ R_{A \\to B} です。\n"
    )
    findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=bad_body), filename="bad_tex.md"
    )
    tex_findings = [f for f in findings if f.rule_id == "ZENN-TEX-001"]
    assert len(tex_findings) == 4

    ok_body = (
        "## はじめに\n\n"
        "これは $\\mathsf{TC}^0$ と $\\widehat{Q}_a \\in O(k)$ と $R_{A \\to B}$ です。\n"
        "費用は $10k から $150k の範囲で、ファイル名は `mamba_1p4b` です。\n\n"
        "$$\n\\Delta \\log p(\\text{dst}) = \\ell_{\\text{dst}} - \\log Z\n$$\n"
    )
    ok_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=ok_body), filename="ok_tex.md"
    )
    assert [f for f in ok_findings if f.rule_id == "ZENN-TEX-001"] == []


def test_open_001_checks_first_ten_nonempty_body_lines_only() -> None:
    early_bad = (
        "## 導入\n\n"
        "Smith et al., 2024 と Huh et al., 2024 と Gu et al. (2023) の研究があります。\n"
        "ゲート E17D-G5 も通過しました。\n\n"
        "$$\nE = mc^2\n$$\n"
    )
    findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=early_bad), filename="early_open.md"
    )
    open_findings = [f for f in findings if f.rule_id == "ZENN-OPEN-001"]
    assert len(open_findings) == 3

    filler = "\n".join(f"導入後の通常の本文行その{i}です。" for i in range(1, 12))
    late_ok = (
        "## 結論から言うと\n\n"
        f"{filler}\n\n"
        "Smith et al., 2024 と Huh et al., 2024 と Gu et al. (2023) を引用。\n"
        "ゲート E17D-G5 の詳細はここに記載します。\n\n"
        "$$\nE = mc^2\n$$\n"
    )
    late_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=late_ok), filename="late_open.md"
    )
    assert [f for f in late_findings if f.rule_id == "ZENN-OPEN-001"] == []


def test_truth_001_catches_falsified_claims_and_path_leaks() -> None:
    bad_body = (
        "## 結論\n\n"
        "先行検証では u->v の AUROC = 1.000 を達成しました。\n"
        "別表記の u→v でも AUROC = 1.000 が出ました。\n"
        "数式表記の $u \\to v$ でも AUROC = 1.000 でした。\n"
        "全 38/48 シャード（79%）が読み出しボトルネックでした。\n"
        "出力は /mnt/c/dev/Ghost/foo.json と C:\\dev\\Ghost\\bar.json にあります。\n"
        "詳細は private/masterplan.md と artifacts/exp17d/summary.json を参照。\n"
    )
    findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=bad_body), filename="truth_bad.md"
    )
    truth_findings = [f for f in findings if f.rule_id == "ZENN-TRUTH-001"]
    assert len(truth_findings) >= 8
    uv_findings = [f for f in truth_findings if "AUROC = 1.000" in f.message]
    assert len(uv_findings) == 3

    # Properly decomposed 79% phrasing should NOT trigger ZENN-TRUTH-001
    decomposed_body = (
        "## 結論\n\n"
        "79%の非応答領域は、50%の可換タスク内部計算限界と29%の読み出しボトルネック候補に分解されます。\n"
    )
    ok_findings, _ = LINT.lint_markdown_text(
        _make_valid_article(body=decomposed_body), filename="truth_ok.md"
    )
    assert [f for f in ok_findings if f.rule_id == "ZENN-TRUTH-001"] == []


def test_cli_paths_json_and_strict_exit_codes(tmp_path: Path) -> None:
    clean = tmp_path / "clean.md"
    clean.write_text(_make_valid_article(), encoding="utf-8")

    res_clean = subprocess.run(
        [sys.executable, str(LINTER_PATH), "--paths", str(clean), "--json", "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_clean.returncode == 0
    payload_clean = json.loads(res_clean.stdout)
    assert payload_clean["passed"] is True
    assert payload_clean["n_errors"] == 0
    assert payload_clean["n_warnings"] == 0

    bad = tmp_path / "bad.md"
    bad.write_text(
        _make_valid_article(body="## はじめに\n\n生TeX \\mathsf{TC}^0 が露出。\n"),
        encoding="utf-8",
    )

    # Non-strict returns 0 even when errors exist
    res_nonstrict = subprocess.run(
        [sys.executable, str(LINTER_PATH), "--paths", str(tmp_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_nonstrict.returncode == 0
    payload_dir = json.loads(res_nonstrict.stdout)
    assert payload_dir["n_files"] == 2
    assert payload_dir["passed"] is False
    assert payload_dir["n_errors"] >= 1

    # Strict returns 1 when errors exist
    res_strict = subprocess.run(
        [sys.executable, str(LINTER_PATH), "--paths", str(bad), "--json", "--strict"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_strict.returncode == 1

    # Missing path returns 2
    res_missing = subprocess.run(
        [sys.executable, str(LINTER_PATH), "--paths", str(tmp_path / "missing.md"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 2

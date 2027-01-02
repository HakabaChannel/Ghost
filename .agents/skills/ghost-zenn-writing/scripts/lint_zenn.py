#!/usr/bin/env python3
"""Pre-publish Markdown & rigor linter for Project Ghost Zenn articles.

Pure Python stdlib CLI & library. Enforces frontmatter integrity, Base64 image
prohibition, title card survival & internal-ID hygiene, emoji variety, spaced
bold corruption checks, raw LaTeX leak detection, first-10-lines opening rules,
and Single-Source-of-Truth / local-path leak checks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

RULE_IDS: tuple[str, ...] = (
    "ZENN-FM-001",
    "ZENN-FM-002",
    "ZENN-IMG-001",
    "ZENN-TITLE-001",
    "ZENN-EMOJI-001",
    "ZENN-MD-001",
    "ZENN-TEX-001",
    "ZENN-OPEN-001",
    "ZENN-TRUTH-001",
)

_DATA_IMAGE_RE = re.compile(r"data:image/", re.IGNORECASE)
_INTERNAL_TITLE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:exp\d+[a-z]?|E\d+[A-Z]?-G\d*|E17[A-Z]?|v\d+\.\d+(?:\.\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_GATE_ID_RE = re.compile(r"(?<![A-Za-z0-9_])E\d+[A-Z]?-G\d*(?![A-Za-z0-9_])")
_CITATION_WALL_RE = re.compile(r"et\s+al\.?,?\s*\(?20\d{2}")
_RAW_LATEX_CMD_RE = re.compile(
    r"\\(?:mathsf|widehat|mathbb|mathcal|text|textbf|mathrm|operatorname|frac|sum|prod|"
    r"Delta|Sigma|Lambda|lambda|alpha|beta|gamma|theta|rho|sigma|phi|psi|omega|"
    r"neq|leq|geq|approx|equiv|setminus|subset|subseteq|in|notin|cdot|times|top|perp|to|mapsto|big|bigl|bigr)\b"
)
_RAW_LATEX_SCRIPT_RE = re.compile(r"[A-Za-z0-9\\)][_^]\{[^}\n]+\}")
_RAW_LATEX_INLINE_OP_RE = re.compile(r"[A-Za-z0-9]_[A-Za-z0-9]+\s*\\in\s*O\(")
_TRUTH_UV_RE = re.compile(
    r"u\s*(?:->|→|\\rightarrow\b|\\to\b)\s*v.*AUROC.*1\.0",
    re.IGNORECASE,
)
_TRUTH_79_RE = re.compile(r"79%(?:(?!(?:内部計算限界|29%|分解)).)*読み出しボトルネック")
_TRUTH_PATH_RE = re.compile(
    r"(?:/mnt/c/|[Cc]:\\|(?<![A-Za-z0-9_-])(?:private|artifacts)/)"
)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_URL_RE = re.compile(r"\[([^\]\n]*)\]\(([^)\n]+)\)")
_INLINE_MATH_RE = re.compile(r"\$(?!\s)([^$\n]*?)(?<!\s)\$(?!\d)")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True)
class LintFinding:
    file: str
    line: int
    rule_id: str
    severity: str
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_quotes(token: str) -> str:
    val = token.strip()
    if len(val) >= 2 and (
        (val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")
    ):
        inner = val[1:-1]
        if val[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        else:
            inner = inner.replace("\\'", "'")
        return inner
    return val


def _parse_inline_list(raw: str) -> list[str] | None:
    stripped = raw.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    inner = stripped[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            cur.append(ch)
            escaped = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            cur.append(ch)
            continue
        if ch == "," and quote is None:
            tok = _strip_quotes("".join(cur))
            if tok:
                items.append(tok)
            cur = []
            continue
        cur.append(ch)
    if quote is not None:
        return None
    last_tok = _strip_quotes("".join(cur))
    if last_tok:
        items.append(last_tok)
    return items


def _parse_frontmatter_lines(fm_lines: list[str]) -> tuple[dict[str, Any], list[str]]:
    data: dict[str, Any] = {}
    errors: list[str] = []
    idx = 0
    while idx < len(fm_lines):
        raw_line = fm_lines[idx]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if ":" not in raw_line:
            errors.append(f"Malformed frontmatter line: {stripped!r}")
            idx += 1
            continue
        key_part, val_part = raw_line.split(":", 1)
        key = key_part.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_-]*$", key):
            errors.append(f"Invalid frontmatter key: {key!r}")
            idx += 1
            continue
        val_raw = val_part.strip()
        if val_raw == "":
            # Check for multi-line YAML list
            list_items: list[str] = []
            j = idx + 1
            while j < len(fm_lines):
                nxt = fm_lines[j]
                nxt_stripped = nxt.strip()
                if not nxt_stripped or nxt_stripped.startswith("#"):
                    j += 1
                    continue
                if re.match(r"^\s*-\s+", nxt):
                    item_val = re.sub(r"^\s*-\s+", "", nxt).strip()
                    list_items.append(_strip_quotes(item_val))
                    j += 1
                    continue
                break
            if list_items:
                data[key] = list_items
                idx = j
                continue
            data[key] = ""
            idx += 1
            continue
        if val_raw.lower() == "true":
            data[key] = True
        elif val_raw.lower() == "false":
            data[key] = False
        elif val_raw.startswith("["):
            parsed_list = _parse_inline_list(val_raw)
            if parsed_list is None:
                errors.append(f"Malformed inline list for key {key!r}: {val_raw!r}")
            else:
                data[key] = parsed_list
        else:
            data[key] = _strip_quotes(val_raw)
        idx += 1
    return data, errors


def _mask_inline_code(line: str) -> str:
    return _INLINE_CODE_RE.sub(lambda m: "`" + ("C" * max(1, len(m.group(0)) - 2)) + "`", line)


def _find_spaced_bold_issue(line: str) -> str | None:
    stripped = line.strip()
    if re.match(r"^(\*{3,}|-{3,}|_{3,})$", stripped):
        return None
    masked = _mask_inline_code(line)
    # Remove single-asterisk / triple-asterisk tokens from interfering?
    # Scan exact '**' pairs (skip '***' runs of length >= 3).
    positions: list[int] = []
    i = 0
    n = len(masked)
    while i < n:
        if masked[i] == "*":
            j = i
            while j < n and masked[j] == "*":
                j += 1
            run_len = j - i
            if run_len == 2:
                positions.append(i)
            i = j
        else:
            i += 1
    if not positions:
        return None
    if len(positions) % 2 == 1:
        return "Unpaired `**` bold delimiter on line"
    for p_idx in range(0, len(positions), 2):
        start = positions[p_idx]
        end = positions[p_idx + 1]
        inner = masked[start + 2 : end]
        if not inner or inner.strip() == "":
            return "Empty or whitespace-only `** **` bold span"
        if inner[0].isspace() or inner[-1].isspace():
            return f"Whitespace adjacent to `**` inside bold span: {line[start : end + 2]!r}"
    return None


def _strip_math_and_code_from_lines(lines: Sequence[str]) -> list[tuple[int, str, str]]:
    """Return (1-based line_no, plain_for_tex, plain_for_md) excluding fenced code & $$...$$ math."""
    out: list[tuple[int, str, str]] = []
    fence_char: str | None = None
    fence_len = 0
    in_display_math = False

    for line_no, raw_line in enumerate(lines, start=1):
        if fence_char is None and not in_display_math:
            m_open = _FENCE_OPEN_RE.match(raw_line)
            if m_open:
                marker = m_open.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                out.append((line_no, "", ""))
                continue
        elif fence_char is not None:
            if re.match(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$", raw_line):
                fence_char = None
                fence_len = 0
            out.append((line_no, "", ""))
            continue

        # Handle $$ display math blocks (single-line or multi-line)
        line = raw_line
        if in_display_math:
            close_idx = line.find("$$")
            if close_idx == -1:
                out.append((line_no, "", ""))
                continue
            line = line[close_idx + 2 :]
            in_display_math = False

        # Remove complete $$...$$ pairs on the same line
        md_line = line
        tex_line = line
        while True:
            open_idx = tex_line.find("$$")
            if open_idx == -1:
                break
            close_idx = tex_line.find("$$", open_idx + 2)
            if close_idx == -1:
                tex_line = tex_line[:open_idx]
                md_open = md_line.find("$$")
                if md_open != -1:
                    md_line = md_line[:md_open] + "MATH"
                in_display_math = True
                break
            tex_line = tex_line[:open_idx] + " " + tex_line[close_idx + 2 :]
            md_open = md_line.find("$$")
            if md_open != -1:
                md_close = md_line.find("$$", md_open + 2)
                if md_close != -1:
                    md_line = md_line[:md_open] + "MATH" + md_line[md_close + 2 :]

        # Mask inline code, markdown link URLs, and inline $...$ math
        masked_tex = _INLINE_CODE_RE.sub(" ", tex_line)
        masked_tex = _LINK_URL_RE.sub(r"[\1](URL)", masked_tex)
        masked_tex = _INLINE_MATH_RE.sub(" ", masked_tex)

        masked_md = _INLINE_CODE_RE.sub("CODE", md_line)
        masked_md = _LINK_URL_RE.sub(r"[\1](URL)", masked_md)
        masked_md = _INLINE_MATH_RE.sub("MATH", masked_md)

        out.append((line_no, masked_tex, masked_md))

    return out


def lint_markdown_text(text: str, *, filename: str = "<memory>") -> tuple[list[LintFinding], dict[str, Any]]:
    """Lint a single Zenn markdown string and return (findings, metadata)."""
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines()
    findings: list[LintFinding] = []
    meta: dict[str, Any] = {"title": None, "emoji": None, "has_valid_fm": False}

    # 1. ZENN-IMG-001: check entire file for embedded data:image/
    for line_no, raw_line in enumerate(lines, start=1):
        if _DATA_IMAGE_RE.search(raw_line):
            findings.append(
                LintFinding(
                    file=filename,
                    line=line_no,
                    rule_id="ZENN-IMG-001",
                    severity="error",
                    message="Embedded Base64 data:image/ payload is forbidden in Zenn articles.",
                    snippet=raw_line.strip()[:120],
                )
            )

    # 2. ZENN-FM-001 & ZENN-FM-002: YAML frontmatter checks
    body_start_idx = 0
    if not lines or lines[0].strip() != "---":
        first_snip = lines[0].strip()[:120] if lines else ""
        findings.append(
            LintFinding(
                file=filename,
                line=1,
                rule_id="ZENN-FM-001",
                severity="error",
                message="Missing or malformed YAML frontmatter: line 1 must be `---`.",
                snippet=first_snip,
            )
        )
    else:
        close_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                close_idx = idx
                break
        if close_idx is None:
            findings.append(
                LintFinding(
                    file=filename,
                    line=1,
                    rule_id="ZENN-FM-001",
                    severity="error",
                    message="Malformed YAML frontmatter: missing closing `---` delimiter.",
                    snippet="---",
                )
            )
        else:
            fm_lines = lines[1:close_idx]
            fm_data, fm_parse_errors = _parse_frontmatter_lines(fm_lines)
            if fm_parse_errors:
                for err in fm_parse_errors:
                    findings.append(
                        LintFinding(
                            file=filename,
                            line=2,
                            rule_id="ZENN-FM-001",
                            severity="error",
                            message=err,
                        )
                    )
            else:
                meta["has_valid_fm"] = True
            body_start_idx = close_idx + 1

            # ZENN-FM-002 required key validation
            title_val = fm_data.get("title")
            if not isinstance(title_val, str) or not title_val.strip():
                findings.append(
                    LintFinding(
                        file=filename,
                        line=2,
                        rule_id="ZENN-FM-002",
                        severity="error",
                        message="Frontmatter `title` must be a non-empty string.",
                    )
                )
            else:
                meta["title"] = title_val.strip()

            emoji_val = fm_data.get("emoji")
            if not isinstance(emoji_val, str) or not emoji_val.strip():
                findings.append(
                    LintFinding(
                        file=filename,
                        line=2,
                        rule_id="ZENN-FM-002",
                        severity="error",
                        message="Frontmatter `emoji` must be a non-empty string.",
                    )
                )
            else:
                meta["emoji"] = emoji_val.strip()

            type_val = fm_data.get("type")
            if type_val != "tech":
                findings.append(
                    LintFinding(
                        file=filename,
                        line=2,
                        rule_id="ZENN-FM-002",
                        severity="error",
                        message=f"Frontmatter `type` must be 'tech' (got {type_val!r}).",
                    )
                )

            topics_val = fm_data.get("topics")
            if (
                not isinstance(topics_val, list)
                or len(topics_val) == 0
                or len(topics_val) > 5
                or any(not isinstance(t, str) or not t.strip() for t in topics_val)
            ):
                findings.append(
                    LintFinding(
                        file=filename,
                        line=2,
                        rule_id="ZENN-FM-002",
                        severity="error",
                        message="Frontmatter `topics` must be a list of 1..5 non-empty strings.",
                    )
                )

            pub_val = fm_data.get("published")
            if not isinstance(pub_val, bool):
                findings.append(
                    LintFinding(
                        file=filename,
                        line=2,
                        rule_id="ZENN-FM-002",
                        severity="error",
                        message=f"Frontmatter `published` must be boolean true/false (got {pub_val!r}).",
                    )
                )

    # 3. ZENN-TITLE-001: Title length & internal IDs
    title_str = meta["title"]
    if isinstance(title_str, str) and title_str:
        m_id = _INTERNAL_TITLE_ID_RE.search(title_str)
        if m_id:
            findings.append(
                LintFinding(
                    file=filename,
                    line=2,
                    rule_id="ZENN-TITLE-001",
                    severity="error",
                    message=f"Title contains internal ID {m_id.group(0)!r}; move internal IDs to body.",
                    snippet=title_str,
                )
            )
        t_len = len(title_str)
        if t_len < 26 or t_len > 34:
            findings.append(
                LintFinding(
                    file=filename,
                    line=2,
                    rule_id="ZENN-TITLE-001",
                    severity="warning",
                    message=f"Title length {t_len} is outside recommended 26..34 chars (card truncation risk).",
                    snippet=title_str,
                )
            )

    # 4. ZENN-EMOJI-001: Hardcoded ghost emoji warning
    if meta["emoji"] == "👻":
        findings.append(
            LintFinding(
                file=filename,
                line=3,
                rule_id="ZENN-EMOJI-001",
                severity="warning",
                message="Avoid overusing default 👻 emoji; choose a mechanism-specific emoji.",
                snippet="👻",
            )
        )

    # Body analysis
    body_lines = lines[body_start_idx:]
    plain_body = _strip_math_and_code_from_lines(body_lines)

    # 5. ZENN-MD-001 & ZENN-TEX-001
    for rel_line_no, plain_tex, plain_md in plain_body:
        abs_line_no = body_start_idx + rel_line_no
        if plain_md:
            bold_issue = _find_spaced_bold_issue(plain_md)
            if bold_issue is not None:
                findings.append(
                    LintFinding(
                        file=filename,
                        line=abs_line_no,
                        rule_id="ZENN-MD-001",
                        severity="error",
                        message=bold_issue,
                        snippet=lines[abs_line_no - 1].strip()[:120],
                    )
                )

        if plain_tex:
            tex_match = (
                _RAW_LATEX_CMD_RE.search(plain_tex)
                or _RAW_LATEX_SCRIPT_RE.search(plain_tex)
                or _RAW_LATEX_INLINE_OP_RE.search(plain_tex)
            )
            if tex_match is not None:
                findings.append(
                    LintFinding(
                        file=filename,
                        line=abs_line_no,
                        rule_id="ZENN-TEX-001",
                        severity="error",
                        message=f"Raw LaTeX outside math/code delimiters: {tex_match.group(0)!r}.",
                        snippet=lines[abs_line_no - 1].strip()[:120],
                    )
                )

    # 6. ZENN-OPEN-001: First 10 non-empty body lines
    non_empty_open: list[tuple[int, str]] = []
    for rel_idx, raw_line in enumerate(body_lines):
        if raw_line.strip():
            non_empty_open.append((body_start_idx + rel_idx + 1, raw_line))
            if len(non_empty_open) >= 10:
                break

    if non_empty_open:
        for ln, raw_line in non_empty_open:
            if "$$" in raw_line:
                findings.append(
                    LintFinding(
                        file=filename,
                        line=ln,
                        rule_id="ZENN-OPEN-001",
                        severity="warning",
                        message="Display LaTeX `$$` block in first 10 non-empty body lines.",
                        snippet=raw_line.strip()[:120],
                    )
                )
                break
        for ln, raw_line in non_empty_open:
            m_gate = _GATE_ID_RE.search(raw_line)
            if m_gate:
                findings.append(
                    LintFinding(
                        file=filename,
                        line=ln,
                        rule_id="ZENN-OPEN-001",
                        severity="warning",
                        message=f"Internal gate ID {m_gate.group(0)!r} in first 10 non-empty body lines.",
                        snippet=raw_line.strip()[:120],
                    )
                )
                break
        open_block = "\n".join(txt for _, txt in non_empty_open)
        cites = _CITATION_WALL_RE.findall(open_block)
        if len(cites) >= 3:
            findings.append(
                LintFinding(
                    file=filename,
                    line=non_empty_open[0][0],
                    rule_id="ZENN-OPEN-001",
                    severity="warning",
                    message=f"Citation wall in first 10 non-empty body lines ({len(cites)} `et al.` citations).",
                )
            )

    # 7. ZENN-TRUTH-001: Falsified/confounded claims & local path leaks (all lines)
    for line_no, raw_line in enumerate(lines, start=1):
        if _TRUTH_UV_RE.search(raw_line):
            findings.append(
                LintFinding(
                    file=filename,
                    line=line_no,
                    rule_id="ZENN-TRUTH-001",
                    severity="error",
                    message="Banned falsified/confounded claim: `u->v` AUROC = 1.000 must not be cited as independent proof.",
                    snippet=raw_line.strip()[:120],
                )
            )
        if _TRUTH_79_RE.search(raw_line):
            findings.append(
                LintFinding(
                    file=filename,
                    line=line_no,
                    rule_id="ZENN-TRUTH-001",
                    severity="error",
                    message="Un-decomposed `79% readout bottleneck` claim; decompose into 50% commutative internal-computation limit + 29% readout-bottleneck candidate.",
                    snippet=raw_line.strip()[:120],
                )
            )
        for m_path in _TRUTH_PATH_RE.finditer(raw_line):
            findings.append(
                LintFinding(
                    file=filename,
                    line=line_no,
                    rule_id="ZENN-TRUTH-001",
                    severity="error",
                    message=f"Local or private path leak detected: {m_path.group(0)!r}.",
                    snippet=raw_line.strip()[:120],
                )
            )

    return findings, meta


def _expand_paths(raw_paths: Sequence[str | Path]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for p_raw in raw_paths:
        p = Path(p_raw)
        if not p.exists():
            raise FileNotFoundError(f"Lint target path does not exist: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*.md")):
                rc = child.resolve()
                if rc not in seen:
                    seen.add(rc)
                    resolved.append(child)
        else:
            rc = p.resolve()
            if rc not in seen:
                seen.add(rc)
                resolved.append(p)
    return resolved


def lint_files(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Lint one or more markdown files/directories and return structured report."""
    files = _expand_paths(paths)
    all_findings: list[LintFinding] = []
    seen_emojis: dict[str, str] = {}

    for path in files:
        text = path.read_text(encoding="utf-8")
        file_str = str(path)
        findings, meta = lint_markdown_text(text, filename=file_str)
        all_findings.extend(findings)

        emoji = meta.get("emoji")
        if isinstance(emoji, str) and emoji:
            if emoji in seen_emojis and emoji != "👻":
                all_findings.append(
                    LintFinding(
                        file=file_str,
                        line=3,
                        rule_id="ZENN-EMOJI-001",
                        severity="warning",
                        message=f"Duplicate emoji {emoji!r} already used by {seen_emojis[emoji]}.",
                        snippet=emoji,
                    )
                )
            elif emoji not in seen_emojis:
                seen_emojis[emoji] = file_str

    n_errors = sum(1 for f in all_findings if f.severity == "error")
    n_warnings = sum(1 for f in all_findings if f.severity == "warning")
    return {
        "files_checked": [str(f) for f in files],
        "n_files": len(files),
        "n_errors": n_errors,
        "n_warnings": n_warnings,
        "passed": n_errors == 0,
        "findings": [f.to_dict() for f in all_findings],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-publish linter for Project Ghost Zenn markdown articles."
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        required=True,
        help="Markdown files or directories to lint.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any error-severity finding is detected.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        report = lint_files(args.paths)
    except FileNotFoundError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for item in report["findings"]:
            print(
                f"{item['file']}:{item['line']}: [{item['severity'].upper()}] "
                f"{item['rule_id']}: {item['message']}"
            )
        print(
            f"Summary: {report['n_files']} file(s), "
            f"{report['n_errors']} error(s), {report['n_warnings']} warning(s)."
        )

    if args.strict and report["n_errors"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

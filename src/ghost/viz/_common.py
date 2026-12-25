"""Shared pure-stdlib helper utilities for headless Ghost visualizers (Phase U-2).

Contains path preparation, base64 PNG encoding, signed-zero normalization (``-0.000``
-> ``0.000``), and HTML-safe numeric formatting. Strictly pure Python standard library
(ZERO imports from ``ghost.worlds``, ``scipy``, ``pickle``, ``torch``, or ``numpy``).
"""

from __future__ import annotations

import base64
import html
import math
import numbers
from pathlib import Path
from typing import Any


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _normalize_zero(val: float, digits: int = 4) -> float:
    """Clamp values that round to zero at ``digits`` decimals so ``-0.000`` never appears."""
    fval = float(val)
    if not math.isfinite(fval):
        return fval
    if abs(fval) < 0.5 * (10.0 ** (-digits)):
        return 0.0
    return fval


def _fmt_num(
    val: Any,
    digits: int = 4,
    *,
    signed: bool = False,
    none_str: str = "N/A",
) -> str:
    """Format a scalar float with strict ``-0.000`` normalization (R-7)."""
    if val is None:
        return none_str
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return none_str
    if not math.isfinite(fval):
        return "NaN"
    fval = _normalize_zero(fval, digits)
    if signed:
        if fval == 0.0:
            return f"{0.0:.{digits}f}"
        return f"{fval:+.{digits}f}"
    return f"{fval:.{digits}f}"


def _fmt(val: Any, digits: int = 4, none_str: str = "N/A") -> str:
    """HTML-safe value formatter with ``-0.000`` normalization."""
    if val is None:
        return none_str
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, numbers.Integral):
        return str(int(val))
    if isinstance(val, numbers.Real):
        return _fmt_num(val, digits=digits, none_str=none_str)
    return html.escape(str(val))


def _fmt_pm(
    mean_val: Any,
    std_val: Any,
    digits: int = 4,
    none_str: str = "N/A",
) -> str:
    """Format ``mean ± std`` with strict ``-0.000`` normalization."""
    if mean_val is None:
        return none_str
    m_str = _fmt_num(mean_val, digits=digits, none_str=none_str)
    if std_val is None:
        return m_str
    s_str = _fmt_num(std_val, digits=digits, none_str=none_str)
    return f"{m_str} &plusmn; {s_str}"

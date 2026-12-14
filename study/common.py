"""Shared helpers for the study scripts (mirror of the JavaScript in study/web/app.js)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [
    [("B", "S1"), ("C", "S2")],
    [("C", "S1"), ("B", "S2")],
    [("B", "S2"), ("C", "S1")],
    [("C", "S2"), ("B", "S1")],
]


def load_study_data(path: Path = HERE / "web" / "data.js") -> dict:
    txt = path.read_text()
    start = txt.index("window.STUDY = ") + len("window.STUDY = ")
    return json.loads(txt[start:].rstrip().rstrip(";"))


def fnv1a(s: str) -> int:
    """32-bit FNV-1a over UTF-16 code units (same as JS charCodeAt for BMP strings)."""
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def assignment(code: str, b_orders: list[str], number: int | None = None) -> tuple[int, str]:
    """(Latin-square group, B order).

    With a participant ``number`` (link ``index.html?p=1``, ``?p=2``, ...) the groups are exactly
    balanced over every 4 participants; without one they come from a hash of the code.
    """
    h = number - 1 if number else fnv1a(code.strip().lower())
    return h % 4, b_orders[(h >> 2) % len(b_orders)]


def encode(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj, ensure_ascii=False).encode("utf-8")).decode()


def decode(code: str) -> dict:
    return json.loads(base64.b64decode(code.strip()).decode("utf-8"))

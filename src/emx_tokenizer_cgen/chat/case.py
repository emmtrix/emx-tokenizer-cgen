"""Python's str.upper of the Unicode of case_data, whatever the Unicode of
the running Python: what the C of the upper filter computes, so the
constant folding agrees with it."""

from __future__ import annotations

from functools import cache

from .case_data import UPPER_RUNS, UPPER_SPECIAL


@cache
def _table() -> dict[int, str]:
    """Code point to its upper, of every code point upper changes."""
    table = {c: chr(c + d) for f, la, st, d in UPPER_RUNS for c in range(f, la + 1, st)}
    table.update(dict(UPPER_SPECIAL))
    return table


def upper(s: str) -> str:
    """Python's ``s.upper()`` of Unicode ``case_data.UNICODE_VERSION``."""
    table = _table()
    return "".join(table.get(ord(ch), ch) for ch in s)

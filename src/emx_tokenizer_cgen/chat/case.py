"""Python's str.upper, str.lower, str.capitalize, str.title,
str.swapcase and str.casefold of the Unicode of case_data, whatever the
Unicode of the running Python, and Jinja's title of them: what the C of the
upper, lower, capitalize and title filters and of the title, swapcase and
casefold methods computes, so the constant folding agrees with it."""

from __future__ import annotations

import bisect
import re
from functools import cache

from . import class_data
from .case_data import (
    CASE_IGNORABLE,
    CASED,
    CASED_IGNORABLE,
    FOLD_RUNS,
    FOLD_SPECIAL,
    LOWER_RUNS,
    LOWER_SPECIAL,
    TITLE_SPECIAL,
    UPPER_RUNS,
    UPPER_SPECIAL,
)

_SIGMA = 0x3A3


def _build(runs: tuple[tuple[int, int, int, int], ...],
           special: tuple[tuple[int, str], ...]) -> dict[int, str]:
    table = {c: chr(c + d) for f, la, st, d in runs for c in range(f, la + 1, st)}
    table.update(dict(special))
    return table


@cache
def _table() -> dict[int, str]:
    """Code point to its upper, of every code point upper changes."""
    return _build(UPPER_RUNS, UPPER_SPECIAL)


@cache
def _lower_table() -> dict[int, str]:
    """Code point to its lower, of every code point lower changes (the
    capital sigma: see lower)."""
    return _build(LOWER_RUNS, LOWER_SPECIAL)


@cache
def _fold_table() -> dict[int, str]:
    """Code point to its casefold, of every code point casefold changes."""
    return _build(FOLD_RUNS, FOLD_SPECIAL)


@cache
def _title() -> dict[int, str]:
    """Code point to its title case, of those whose title case is not their
    upper."""
    return dict(TITLE_SPECIAL)


@cache
def _sets() -> tuple[frozenset[int], frozenset[int]]:
    """The case-ignorable code points, the cased ones."""
    return (frozenset(c for f, la in CASE_IGNORABLE for c in range(f, la + 1)),
            frozenset(c for f, la in CASED for c in range(f, la + 1)))


def upper(s: str) -> str:
    """Python's ``s.upper()`` of Unicode ``case_data.UNICODE_VERSION``."""
    table = _table()
    return "".join(table.get(ord(ch), ch) for ch in s)


def casefold(s: str) -> str:
    """Python's ``s.casefold()`` of Unicode ``case_data.UNICODE_VERSION``."""
    table = _fold_table()
    return "".join(table.get(ord(ch), ch) for ch in s)


def _final(s: str, i: int) -> bool:
    """The capital sigma at s[i] is final: a cased code point before it, none
    after it (case-ignorable ones skipped), as CPython's handle_capital_sigma."""
    ignorable, cased = _sets()
    j = i - 1
    while j >= 0 and ord(s[j]) in ignorable:
        j -= 1
    if j < 0 or ord(s[j]) not in cased:
        return False
    j = i + 1
    while j < len(s) and ord(s[j]) in ignorable:
        j += 1
    return j == len(s) or ord(s[j]) not in cased


def lower(s: str) -> str:
    """Python's ``s.lower()`` of Unicode ``case_data.UNICODE_VERSION``."""
    table = _lower_table()
    return "".join(("ς" if _final(s, i) else "σ") if ord(ch) == _SIGMA
                   else table.get(ord(ch), ch) for i, ch in enumerate(s))


def _lower_at(s: str, i: int) -> str:
    """The lower of s[i] in s (a capital sigma: final or small)."""
    if ord(s[i]) == _SIGMA:
        return "\u03c2" if _final(s, i) else "\u03c3"
    return _lower_table().get(ord(s[i]), s[i])


def capitalize(s: str) -> str:
    """Python's ``s.capitalize()`` of Unicode ``case_data.UNICODE_VERSION``:
    its first code point's title case (its upper but of TITLE_SPECIAL), the
    rest's lower (as lower: of the whole string)."""
    if not s:
        return s
    first = _title().get(ord(s[0])) or upper(s[0])
    return first + "".join(_lower_at(s, i) for i in range(1, len(s)))


def ptitle(s: str) -> str:
    """Python's ``s.title()`` of Unicode ``case_data.UNICODE_VERSION``
    (CPython's do_title): a code point after a cased one (CASED,
    CASED_IGNORABLE) its lower (as lower: of the whole string), else its
    title case."""
    cased = _sets()[1] | {c for f, la in CASED_IGNORABLE for c in range(f, la + 1)}
    out, prev = [], False
    for i, ch in enumerate(s):
        out.append(_lower_at(s, i) if prev else _title().get(ord(ch)) or upper(ch))
        prev = ord(ch) in cased
    return "".join(out)


def in_ranges(ranges: tuple[tuple[int, int], ...], cp: int) -> bool:
    """Code point cp in the sorted ranges (first, last)."""
    i = bisect.bisect_right(ranges, (cp, 0x110000)) - 1
    return i >= 0 and cp <= ranges[i][1]


def swapcase(s: str) -> str:
    """Python's ``s.swapcase()`` of Unicode ``case_data.UNICODE_VERSION``
    (CPython's do_swapcase): an Uppercase code point (class_data.CASES) its
    lower (as lower: of the whole string), a Lowercase one its upper, any
    other (a titlecase one too) itself."""
    up, lo = class_data.CASES["upper"], class_data.CASES["lower"]
    return "".join(_lower_at(s, i) if in_ranges(up, ord(ch))
                   else upper(ch) if in_ranges(lo, ord(ch)) else ch for i, ch in enumerate(s))


# Jinja's do_title's word split (\s: str.isspace, the same in every Unicode).
_WORD_SPLIT = re.compile(r"([-\s({\[<]+)")


def title(s: str) -> str:
    """Jinja's ``do_title``: of each item of its split, the first code
    point's upper, the rest's lower (of the rest alone)."""
    return "".join(upper(it[0]) + lower(it[1:]) for it in _WORD_SPLIT.split(s) if it)

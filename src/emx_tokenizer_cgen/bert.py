"""BertNormalizer with the Unicode data of ``tokenizers``.

``tokenizers``' BertNormalizer, in this order: clean_text drops NUL, U+FFFD
and the "other" characters (Cc, Cf, Co of Unicode 8.0; not tab, newline,
carriage return) and makes white space (Rust's ``char::is_whitespace``) a
space; handle_chinese_chars puts spaces around CJK ideographs;
strip_accents decomposes the text (NFD, Unicode 9.0) and drops the
non-spacing marks (Mn, Unicode 8.0); lowercase is Rust's
``char::to_lowercase`` per character (Unicode 17.0).  All checked against
tokenizers 0.23.3 over every code point (``tools/unicode_categories.py``),
and their composition over random strings.

The generator builds its C tables and stage from here, and normalizes the
content of normalized added tokens with :func:`normalize`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import category_data
from . import nfc as _nfc

# Rust's char::is_whitespace (the White_Space property, unchanged since
# Unicode 6.3): BertPreTokenizer removes these, clean_text makes them " ".
WHITESPACE = [(0x9, 0xD), (0x20, 0x20), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680),
              (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F),
              (0x3000, 0x3000)]

# The CJK ideographs of tokenizers' is_chinese_char.
CJK = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF),
       (0x2A700, 0x2B81F), (0x2B920, 0x2CEAF), (0x2F800, 0x2FA1F)]

# The flags of a code point (one table).
DROP, SPACE, IDEOGRAPH, MARK = 1, 2, 4, 8


@dataclass(frozen=True)
class Bert:
    """The options of a BertNormalizer (strip_accents None: as lowercase)."""

    clean: bool
    chinese: bool
    strip: bool
    lower: bool

    @staticmethod
    def of(node: dict) -> Bert:
        lower = node.get("lowercase", True)
        strip = node.get("strip_accents")
        return Bert(node.get("clean_text", True), node.get("handle_chinese_chars", True),
                    lower if strip is None else strip, lower)


def _cps(ranges: list[tuple[int, int]]) -> set[int]:
    return {c for a, b in ranges for c in range(a, b + 1)}


@lru_cache(maxsize=1)
def _classes() -> dict[int, int]:
    """Code point -> its flags (non-zero only)."""
    flags: dict[int, int] = {}
    drop = (_cps(category_data.OTHER) - {0x9, 0xA, 0xD}) | {0, 0xFFFD}
    for c in drop:
        flags[c] = DROP
    for c in _cps(WHITESPACE) - drop - {0x20}:
        flags[c] = SPACE
    for c in _cps(CJK):
        flags[c] = flags.get(c, 0) | IDEOGRAPH
    for c in _cps(category_data.NONSPACING):
        flags[c] = flags.get(c, 0) | MARK
    return flags


def normalize(text: str, bert: Bert) -> str:
    """*text* normalized like tokenizers' BertNormalizer."""
    flags = _classes()
    chars = []
    for ch in text:
        f = flags.get(ord(ch), 0)
        if bert.clean and f & DROP:
            continue
        if bert.clean and f & SPACE:
            ch = " "
        chars.append(f" {ch} " if bert.chinese and f & IDEOGRAPH else ch)
    out = "".join(chars)
    cps = ([c for c in _nfc.nfd(out) if not flags.get(c, 0) & MARK] if bert.strip
           else [ord(c) for c in out])
    low = category_data.LOWERCASE if bert.lower else {}
    return "".join(chr(x) for c in cps for x in low.get(c, (c,)))


def growth(bert: Bert) -> tuple[Fraction, Fraction]:
    """The most code points and UTF-8 bytes the stage makes of an input
    byte (the stage works per character, the canonical order keeps the
    length)."""
    cps, out = Fraction(1), Fraction(1)
    if bert.chinese:  # " c ", c of 3 or 4 bytes
        out = max(out, Fraction(5, 3))
    candidates = set(category_data.LOWERCASE) if bert.lower else set()
    if bert.strip:
        candidates |= set(_nfc.full_decomposition()) | {0xAC01}  # (Hangul LVT: 3 bytes, 3 cps)
    for c in candidates:
        size = len(chr(c).encode())
        if bert.strip:
            cps = max(cps, Fraction(len(_nfc.nfd(chr(c))), size))
        if bert.chinese and _classes().get(c, 0) & IDEOGRAPH:
            cps = max(cps, Fraction(len(_nfc.nfd(chr(c))) + 2, size))
        out = max(out, Fraction(len(normalize(chr(c), bert).encode()), size))
    return cps, out


def c_tables(prefix: str, bert: Bert) -> str:
    """The tables and lookup functions of the stage."""
    from .generator import _c_array  # noqa: PLC0415 - shared emitter

    p = prefix
    parts = []
    wanted = (DROP | SPACE if bert.clean else 0) | (IDEOGRAPH if bert.chinese else 0) | (
        MARK if bert.strip else 0)
    if wanted:
        flags = {c: f & wanted for c, f in _classes().items() if f & wanted}
        parts += [_nfc._trie(p, "bflag", "uint8_t", flags), f"""
/* The flags of u ({DROP}: dropped, {SPACE}: white space, {IDEOGRAPH}: CJK, {MARK}: Mn). */
static uint32_t {p}_bflag(uint32_t u)
{{
    return u > 0x10FFFFu ? 0 : {p}_bflag_blk[(uint32_t){p}_bflag_idx[u >> 7] << 7 | (u & 127u)];
}}
"""]
    if bert.lower:
        low = sorted(category_data.LOWERCASE.items())
        index = {c: i + 1 for i, (c, _) in enumerate(low)}  # 0: itself
        off, data = [0], []
        for _, seq in low:
            data += seq
            off.append(len(data))
        parts += [_nfc._trie(p, "low", "uint16_t", index),
                  _c_array("uint16_t", f"{p}_low_off", off),
                  _c_array("uint32_t", f"{p}_low_data", [f"0x{x:X}u" for x in data], per_line=8),
                  f"""
/* 1 + the index of u's lowercase, 0 for u itself. */
static uint32_t {p}_low(uint32_t u)
{{
    return u > 0x10FFFFu ? 0 : {p}_low_blk[(uint32_t){p}_low_idx[u >> 7] << 7 | (u & 127u)];
}}
"""]
    return "".join(parts)


def c_stage(prefix: str, name: str, nxt: str, bert: Bert) -> str:
    """The BertNormalizer stage: s[0, n) normalized, then passed to *nxt*.

    The code points (cleaned, CJK in spaces, decomposed) go to ids[out,
    ...), are put in canonical order and the marks dropped; the UTF-8
    result (lowercased) goes to the end of the ids buffer, and *nxt* gets
    the ids buffer before it.  Ordering depends on the marks before:
    serial steps.
    """
    p = prefix
    none = f"{p.upper()}_NONE"
    flag = f"        f = {p}_bflag(u);\n" if bert.clean or bert.chinese else ""
    decl_f = ", f" if bert.clean or bert.chinese else ""
    body = []
    if bert.clean:
        body += [f"        if (f & {DROP})",
                 "            continue;",
                 f"        if (f & {SPACE})",
                 "            u = 0x20u;"]
    body += ([f"        m = {p}_decompose(u, dec);"] if bert.strip
             else ["        dec[0] = u;", "        m = 1;"])
    pad = f"(f & {IDEOGRAPH} ? 2u : 0u)" if bert.chinese else "0u"
    body += [f"        if (room - d < m + {pad})",
             f"            return {none};"]
    if bert.chinese:
        body += [f"        if (f & {IDEOGRAPH})",
                 "            cp[d++] = 0x20u;"]
    body += ["        for (k = 0; k < m; k++)",
             "            cp[d++] = dec[k];"]
    if bert.chinese:
        body += [f"        if (f & {IDEOGRAPH})",
                 "            cp[d++] = 0x20u;"]
    marks = ""
    if bert.strip:
        marks = f"""    {p}_order(cp, d);
    for (i = 0; i < d; i++) /* strip_accents: without the marks */
        if (!({p}_bflag(cp[i]) & {MARK}))
            cp[c++] = cp[i];
    d = c;
"""
    if bert.lower:
        size = f"""        uint32_t k = {p}_low(cp[i]), j;
        if (k == 0)
            t += {p}_u8size(cp[i]);
        for (j = k ? {p}_low_off[k - 1] : 0; k && j < {p}_low_off[k]; j++)
            t += {p}_u8size({p}_low_data[j]);"""
        put = f"""            uint32_t k = {p}_low(cp[i]), j;
            if (k == 0)
                o = {p}_u8put(o, cp[i]);
            for (j = k ? {p}_low_off[k - 1] : 0; k && j < {p}_low_off[k]; j++)
                o = {p}_u8put(o, {p}_low_data[j]);"""
    else:
        size = f"        t += {p}_u8size(cp[i]);"
        put = f"            o = {p}_u8put(o, cp[i]);"
    nl = "\n"
    decl_c = ", c = 0" if bert.strip else ""
    return f"""
static size_t {p}_{name}(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    uint32_t *cp = ids + out;
    size_t i, l, d = 0{decl_c}, t = 0, room, text;
    if (cap > {none} / 4)
        cap = {none} / 4;
    room = cap - out;
    /* An invalid byte (also of an overlong form or beyond U+10FFFF) passes
     * through as it is. */
    for (i = 0; i < n; i += l) {{
        uint32_t u = {p}_cp(s, n, i, &l){decl_f}, dec[4];
        size_t m, k;
        if (u == 0xFFFFFFFFu || u > 0x10FFFFu || u < (l == 2 ? 0x80u : l == 3 ? 0x800u
                                                       : l == 4 ? 0x10000u : 0u)) {{
            u = 0x80000000u | s[i];
            l = 1;
        }}
{flag}{nl.join(body)}
    }}
{marks}    for (i = 0; i < d; i++) {{ /* the UTF-8 length */
{size}
        if (t > 4 * (room - d))
            return {none};
    }}
    text = 4 * cap - t;
    {{
        unsigned char *o = (unsigned char *)ids + text;
        for (i = 0; i < d; i++) {{
{put}
        }}
    }}
    return {nxt}((const unsigned char *)ids + text, t, ids, text / 4, out);
}}
"""

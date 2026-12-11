"""NFC, NFKC, NFD and NFKD with the Unicode data of ``tokenizers``
(:mod:`.nfc_data`).

The generator builds its C tables from here, and normalizes the content of
normalized added tokens with :func:`nfc` (:func:`nfkc`) and :func:`nfd`, as
``tokenizers`` does when it loads them.  NFKC (NFKD) is NFC (NFD) with the
compatibility decompositions as well (*compat*).
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache

from . import nfc_data

# Hangul syllables: composed and decomposed algorithmically.
S_BASE, L_BASE, V_BASE, T_BASE = 0xAC00, 0x1100, 0x1161, 0x11A7
L_COUNT, V_COUNT, T_COUNT = 19, 21, 28
N_COUNT = V_COUNT * T_COUNT
S_COUNT = L_COUNT * N_COUNT


@lru_cache(maxsize=1)
def ccc_table() -> dict[int, int]:
    """Code point -> canonical combining class (non-zero only)."""
    return {cp: c for a, b, c in nfc_data.CCC for cp in range(a, b + 1)}


def full_decomposition(compat: bool = False) -> dict[int, tuple[int, ...]]:
    """Code point -> its full canonical (*compat*: compatibility)
    decomposition (not Hangul)."""
    return _full_decomposition(bool(compat))


@lru_cache(maxsize=2)
def _full_decomposition(compat: bool) -> dict[int, tuple[int, ...]]:
    one = dict(nfc_data.DECOMPOSITION)
    if compat:
        one.update(nfc_data.COMPAT_DECOMPOSITION)

    def expand(cp: int) -> tuple[int, ...]:
        d = one.get(cp)
        return (cp,) if d is None else tuple(x for c in d for x in expand(c))

    return {cp: expand(cp) for cp in one}


@lru_cache(maxsize=1)
def compositions() -> dict[tuple[int, int], int]:
    """(starter, mark) -> primary composite (not Hangul)."""
    excluded = {cp for a, b in nfc_data.COMPOSITION_EXCLUSION for cp in range(a, b + 1)}
    return {d: cp for cp, d in nfc_data.DECOMPOSITION.items()
            if len(d) == 2 and cp not in excluded}


def _decompose(cp: int, compat: bool = False) -> tuple[int, ...]:
    s = cp - S_BASE
    if 0 <= s < S_COUNT:
        lv = (L_BASE + s // N_COUNT, V_BASE + s % N_COUNT // T_COUNT)
        return lv + ((T_BASE + s % T_COUNT,) if s % T_COUNT else ())
    return full_decomposition(compat).get(cp, (cp,))


def nfd(text: str, compat: bool = False) -> list[int]:
    """The code points of *text* decomposed and in canonical order (NFD;
    *compat*: NFKD)."""
    cps = [x for c in text for x in _decompose(ord(c), compat)]
    ccc = ccc_table()
    for i in range(1, len(cps)):  # a stable insertion sort of each run of marks
        u, cc, j = cps[i], ccc.get(cps[i], 0), i
        while cc and j > 0 and ccc.get(cps[j - 1], 0) > cc:
            cps[j] = cps[j - 1]
            j -= 1
        cps[j] = u
    return cps


def _compose(a: int, b: int) -> int | None:
    if L_BASE <= a < L_BASE + L_COUNT and V_BASE <= b < V_BASE + V_COUNT:
        return S_BASE + ((a - L_BASE) * V_COUNT + b - V_BASE) * T_COUNT
    s = a - S_BASE
    if 0 <= s < S_COUNT and s % T_COUNT == 0 and T_BASE < b < T_BASE + T_COUNT:
        return a + b - T_BASE
    return compositions().get((a, b))


def nfkc(text: str) -> str:
    """*text* in Normalization Form KC, with the data of ``tokenizers``."""
    return nfc(text, compat=True)


def nfc(text: str, compat: bool = False) -> str:
    """*text* in Normalization Form C (*compat*: KC), with the data of
    ``tokenizers``."""
    ccc = ccc_table()
    cps = [x for ch in text for x in _decompose(ord(ch), compat)]
    # Canonical ordering: a stable sort of every run of non-starters.
    i = 0
    while i < len(cps):
        if ccc.get(cps[i], 0):
            j = i
            while j < len(cps) and ccc.get(cps[j], 0):
                j += 1
            cps[i:j] = sorted(cps[i:j], key=lambda c: ccc[c])
            i = j
        else:
            i += 1
    # Canonical composition: a character combines with the last starter
    # unless a character between them blocks it.
    out: list[int] = []
    starter = -1
    last_cc = 0
    for cp in cps:
        cc = ccc.get(cp, 0)
        if starter >= 0 and (len(out) - 1 == starter or (last_cc != 0 and last_cc < cc)):
            comp = _compose(out[starter], cp)
            if comp is not None:
                out[starter] = comp
                continue
        if cc == 0:
            starter = len(out)
        out.append(cp)
        last_cc = cc
    return "".join(map(chr, out))


# --- C code -----------------------------------------------------------------

_SHIFT = 7  # two-level tables: blocks of 128 code points


def _trie(prefix: str, name: str, ctype: str, values: dict[int, int]) -> str:
    """A two-level table of *values* (default 0) over U+0000..U+10FFFF:
    ``blk[idx[c >> 7] << 7 | (c & 127)]``, identical blocks shared."""
    size = 1 << _SHIFT
    blocks: dict[tuple[int, ...], int] = {}
    index = []
    for hi in range(0x110000 >> _SHIFT):
        block = tuple(values.get((hi << _SHIFT) | lo, 0) for lo in range(size))
        index.append(blocks.setdefault(block, len(blocks)))
    data = [v for block in blocks for v in block]
    idx_type = "uint8_t" if len(blocks) <= 256 else "uint16_t"
    from .generator import _c_array  # noqa: PLC0415 - shared emitter

    return (_c_array(idx_type, f"{prefix}_{name}_idx", index, per_line=16)
            + _c_array(ctype, f"{prefix}_{name}_blk", data, per_line=16))


def c_utf8(prefix: str) -> str:
    """``P_u8size`` and ``P_u8put``: code points (and invalid bytes) to UTF-8."""
    return _C_UTF8.replace("P_", f"{prefix}_")


def growth(compat: bool = False) -> tuple[Fraction, Fraction]:
    """The most code points the stage decomposes an input byte into, and
    the most UTF-8 bytes it makes of one (per character, decomposed or
    composed: composition, in its text maybe blocked, only shortens; an
    invalid byte stays one)."""
    return _growth(bool(compat))


@lru_cache(maxsize=2)
def _growth(compat: bool) -> tuple[Fraction, Fraction]:
    cps, out = Fraction(1), Fraction(1)
    for c in set(full_decomposition(compat)) | {0xAC01}:  # (Hangul LVT: 3 bytes, 3 cps)
        size = len(chr(c).encode())
        dec = _decompose(c, compat)
        cps = max(cps, Fraction(len(dec), size))
        text = max(len("".join(map(chr, dec)).encode()), len(nfc(chr(c), compat).encode()))
        out = max(out, Fraction(text, size))
    return cps, out


def per_byte(compat: bool = False) -> int:
    """The ids per input byte the stage needs (cap >= per_byte * len): 4
    for NFC (see :func:`c_stage`); for NFKC its code points and text in
    ids[out, cap), then the stages after it the ids buffer before the text
    (a byte of it at most 1 id), rounded down."""
    if not compat:
        return 4
    cps, text = growth(True)
    return math.ceil(max(cps + text / 4, text + text / 4) + Fraction(3, 4))


def c_tables(prefix: str, compose: bool = True, compat: bool = False) -> str:
    """The tables and lookup functions of the NFC stage (*compose*; *compat*:
    NFKC) or of NFD alone (``P_decompose``, ``P_order``)."""
    from .generator import _c_array  # noqa: PLC0415 - shared emitter

    p = prefix
    decomp = full_decomposition(compat)
    seqs = sorted(decomp)
    dec_index = {cp: i + 1 for i, cp in enumerate(seqs)}  # 0: none
    dec_off = [0]
    dec_data: list[int] = []
    for cp in seqs:
        dec_data += decomp[cp]
        dec_off.append(len(dec_data))
    if len(dec_data) >= 1 << 16:  # (dec_off: uint16_t)
        raise ValueError("decomposition data of 65536 code points or more")
    dec_c = _C_DECOMPOSE.replace("P_", f"{p}_")
    if compat:
        longest = max(map(len, decomp.values()))
        dec_c = dec_c.replace("full canonical decomposition", "full compatibility decomposition") \
            .replace("at most 4 code points", f"at most {longest} code points")
    parts = [
        _trie(p, "ccc", "uint8_t", ccc_table()),
        _trie(p, "dec", "uint16_t", dec_index),
        _c_array("uint16_t", f"{p}_dec_off", dec_off),
        _c_array("uint32_t", f"{p}_dec_data", [f"0x{x:X}u" for x in dec_data], per_line=8),
        dec_c,
        c_utf8(p),
    ]
    if compose:
        comp = compositions()
        keys = sorted(comp)
        parts += [
            f"#define {p.upper()}_NCOMP {len(keys)}u\n",
            _c_array("uint64_t", f"{p}_comp_key", [f"0x{a:X}{b:08X}u" for a, b in keys],
                     per_line=4),
            _c_array("uint32_t", f"{p}_comp_val", [f"0x{comp[k]:X}u" for k in keys], per_line=8),
            _C_COMPOSE.replace("P_", f"{p}_").replace("NCOMP", f"{p.upper()}_NCOMP"),
        ]
    return "".join(parts)


_C_UTF8 = r"""
/* The UTF-8 length of u, or 1 for an invalid byte (0x80000000 | byte). */
static size_t P_u8size(uint32_t u)
{
    return u < 0x80u || u >= 0x80000000u ? 1u : u < 0x800u ? 2u : u < 0x10000u ? 3u : 4u;
}

/* Write u as UTF-8 (an invalid byte as it is) at o; returns the end. */
static unsigned char *P_u8put(unsigned char *o, uint32_t u)
{
    if (u < 0x80u || u >= 0x80000000u) {
        *o++ = (unsigned char)u;
    } else if (u < 0x800u) {
        *o++ = (unsigned char)(0xC0u | u >> 6);
        *o++ = (unsigned char)(0x80u | (u & 0x3Fu));
    } else if (u < 0x10000u) {
        *o++ = (unsigned char)(0xE0u | u >> 12);
        *o++ = (unsigned char)(0x80u | (u >> 6 & 0x3Fu));
        *o++ = (unsigned char)(0x80u | (u & 0x3Fu));
    } else {
        *o++ = (unsigned char)(0xF0u | u >> 18);
        *o++ = (unsigned char)(0x80u | (u >> 12 & 0x3Fu));
        *o++ = (unsigned char)(0x80u | (u >> 6 & 0x3Fu));
        *o++ = (unsigned char)(0x80u | (u & 0x3Fu));
    }
    return o;
}

"""

_C_DECOMPOSE = r"""
/* Canonical combining class (Unicode 9.0, as tokenizers). */
static uint32_t P_ccc(uint32_t c)
{
    return c > 0x10FFFFu ? 0 : P_ccc_blk[(uint32_t)P_ccc_idx[c >> 7] << 7 | (c & 127u)];
}

/* 1 + the index of c's full canonical decomposition, 0 for none. */
static uint32_t P_dec(uint32_t c)
{
    return c > 0x10FFFFu ? 0 : P_dec_blk[(uint32_t)P_dec_idx[c >> 7] << 7 | (c & 127u)];
}

/* Write the full canonical decomposition of u (Hangul algorithmically) to
 * cp[0, ...): at most 4 code points; returns their number. */
static size_t P_decompose(uint32_t u, uint32_t *cp)
{
    uint32_t k = P_dec(u), j;
    size_t d = 0;
    if (u - 0xAC00u < 11172u) {
        uint32_t v = u - 0xAC00u;
        cp[d++] = 0x1100u + v / 588u;
        cp[d++] = 0x1161u + v % 588u / 28u;
        if (v % 28u)
            cp[d++] = 0x11A7u + v % 28u;
    } else if (k) {
        for (j = P_dec_off[k - 1]; j < P_dec_off[k]; j++)
            cp[d++] = P_dec_data[j];
    } else {
        cp[d++] = u;
    }
    return d;
}

/* Canonical order of cp[0, d): a stable insertion sort of every run of
 * marks; quadratic in the length of a run, which in real text is a few
 * marks. */
static void P_order(uint32_t *cp, size_t d)
{
    size_t i;
    for (i = 1; i < d; i++) {
        uint32_t u = cp[i], cc = P_ccc(u);
        size_t j = i;
        if (cc == 0)
            continue;
        while (j > 0 && P_ccc(cp[j - 1]) > cc) {
            cp[j] = cp[j - 1];
            j--;
        }
        cp[j] = u;
    }
}
"""

_C_COMPOSE = r"""
/* The primary composite of (a, b), 0 for none: Hangul algorithmically,
 * the rest by a branchless binary search over the sorted pairs. */
static uint32_t P_comp(uint32_t a, uint32_t b)
{
    uint64_t key = (uint64_t)a << 32 | b;
    uint32_t base = 0, len = NCOMP;
    if (a - 0x1100u < 19u && b - 0x1161u < 21u)
        return 0xAC00u + ((a - 0x1100u) * 21u + b - 0x1161u) * 28u;
    if (a - 0xAC00u < 11172u && (a - 0xAC00u) % 28u == 0 && b - 0x11A8u < 27u)
        return a + b - 0x11A7u;
    while (len > 1) {
        uint32_t half = len / 2;
        base = P_comp_key[base + half] <= key ? base + half : base;
        len -= half;
    }
    return P_comp_key[base] == key ? P_comp_val[base] : 0;
}
"""


def c_stage(prefix: str, name: str, nxt: str, compat: bool = False,
            compose: bool = True) -> str:
    """The NFC stage (*compat*: NFKC; not *compose*: NFD, NFKD): s[0, n)
    normalized, then passed to *nxt*.

    Text with no byte >= 0xCC (no code point >= U+0300; NFD: no byte >=
    0xC3, below U+00C0; NFKC, NFKD: no byte >= 0xC2, ASCII) is normalized
    already and passed as it is.  Otherwise the code points are decomposed
    into ids[out, ...), put in canonical order and (NFC, NFKC) composed in
    place; the UTF-8 result goes to the end of the ids buffer, and *nxt*
    gets the ids buffer before it.  ``cap >= 4 *
    len`` always suffices for NFC: decomposition makes at most 1.5 code
    points of an input byte, the result at most 3 bytes; for NFKC
    ``per_byte(True) * len`` (see :func:`per_byte`); for NFD and NFKD the
    generator's bound of a stage from :func:`growth` (5 and 15 * len before
    byte-level BPE).  Ordering and
    composition depend on the character before (the last starter, the class
    of the last mark): serial steps.
    """
    p = prefix
    none = f"{p.upper()}_NONE"
    compose_c = f"""    /* Compose: a character joins the last starter unless one between them
     * blocks it (a starter, or a mark of the same or a higher class). */
    for (i = 0; i < d; i++) {{
        uint32_t u = cp[i], cc = {p}_ccc(u);
        if (starter != {none} && (c - 1 == starter || (last != 0 && last < cc))) {{
            uint32_t z = {p}_comp(cp[starter], u);
            if (z) {{
                cp[starter] = z;
                continue;
            }}
        }}
        if (cc == 0)
            starter = c;
        cp[c++] = u;
        last = cc;
    }}
"""
    if not compose:
        compose_c = "    c = d;\n"
    first = "0xC2" if compat else "0xCC" if compose else "0xC3"
    decl = (f"    size_t i, l, d = 0, c = 0, t = 0, starter = {none}, room, text;\n"
            "    uint32_t last = 0;\n" if compose else
            "    size_t i, l, d = 0, c, t = 0, room, text;\n")
    # Room for the code points of a character before it is decomposed: NFC
    # 4 (at most 1.5 per byte: see growth); NFKC at most cps per byte of it.
    room = f"(size_t){math.ceil(growth(True)[0])}u * l" if compat else "4"
    return f"""
static size_t {p}_{name}(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    uint32_t *cp = ids + out;
{decl}    bool simple = true;
    for (i = 0; i < n; i++)
        simple = (bool)(simple & (s[i] < {first}));
    if (simple)
        return {nxt}(s, n, ids, cap, out);
    if (cap > {none} / 4)
        cap = {none} / 4;
    room = cap - out;
    /* Decompose (Hangul algorithmically); an invalid byte (also of an
     * overlong form or beyond U+10FFFF) passes through as it is. */
    for (i = 0; i < n; i += l) {{
        uint32_t u = {p}_cp(s, n, i, &l);
        if (u == 0xFFFFFFFFu || u > 0x10FFFFu || u < (l == 2 ? 0x80u : l == 3 ? 0x800u
                                                       : l == 4 ? 0x10000u : 0u)) {{
            u = 0x80000000u | s[i];
            l = 1;
        }}
        if (room - d < {room})
            return {none};
        d += {p}_decompose(u, cp + d);
    }}
    {p}_order(cp, d);
{compose_c}    /* UTF-8 at the end of the buffer, after the code points. */
    for (i = 0; i < c; i++)
        t += {p}_u8size(cp[i]);
    if (4 * cap - 4 * out < 4 * c + t)
        return {none};
    text = 4 * cap - t;
    {{
        unsigned char *o = (unsigned char *)ids + text;
        for (i = 0; i < c; i++)
            o = {p}_u8put(o, cp[i]);
    }}
    return {nxt}((const unsigned char *)ids + text, t, ids, text / 4, out);
}}
"""

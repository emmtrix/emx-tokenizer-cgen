"""The normalizer Precompiled (sentencepiece's charsmap) as ``tokenizers``
applies it.

The charsmap is a double-array trie (Darts-clone) of UTF-8 keys, then
their normalized strings, each ended by NUL.  ``tokenizers`` 0.23.3 walks
the text in extended grapheme clusters (UAX #29, Unicode 17.0 of the crate
``unicode-segmentation``): a grapheme of less than 6 bytes that starts
with a key becomes the string of the shortest such key, the rest of the
grapheme dropped; else each character that is a key becomes its string.
A key over a grapheme boundary never applies.

The generator builds its C tables and stage from here, and normalizes the
content of normalized added tokens with :meth:`Charsmap.normalize`.
"""

from __future__ import annotations

import base64
import binascii
import struct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import grapheme_data

# Grapheme_Cluster_Break values (Other 0), the bits of Extended_Pictographic
# and of Indic_Conjunct_Break: the C table holds them in one byte.
CR, LF, CONTROL, EXTEND, ZWJ, RI, PREPEND, SPACING, L, V, T, LV, LVT = range(1, 14)
_BREAK = {"CR": CR, "LF": LF, "Control": CONTROL, "Extend": EXTEND, "ZWJ": ZWJ,
          "Regional_Indicator": RI, "Prepend": PREPEND, "SpacingMark": SPACING, "L": L, "V": V,
          "T": T, "LV": LV, "LVT": LVT}
PICT = 16
CONSONANT, LINKER, INCB_EXTEND = 32, 64, 96  # the InCB values (mask 96)
_INCB = {"Consonant": CONSONANT, "Linker": LINKER, "Extend": INCB_EXTEND}


@lru_cache(maxsize=1)
def properties() -> dict[int, int]:
    """Code point -> its grapheme properties (non-zero only)."""
    props: dict[int, int] = {}
    for a, b, v in grapheme_data.GRAPHEME_BREAK:
        for c in range(a, b + 1):
            props[c] = _BREAK[v]
    for a, b in grapheme_data.EXTENDED_PICTOGRAPHIC:
        for c in range(a, b + 1):
            props[c] = props.get(c, 0) | PICT
    for a, b, v in grapheme_data.INCB:
        for c in range(a, b + 1):
            props[c] = props.get(c, 0) | _INCB[v]
    return props


def _joins(a: int, c: int, ri: int, emoji: int, incb: int) -> bool:
    """No boundary between a character of properties *a* and the next of
    *c* (GB3 to GB13), after *ri* (parity) regional indicators, in an emoji
    sequence (*emoji* 1: pictograph Extend*, 2: then ZWJ), in an Indic
    conjunct (*incb* 1: consonant, 2: then a linker)."""
    x, y = a & 15, c & 15
    if x == CR and y == LF:
        return True
    if x in (CR, LF, CONTROL) or y in (CR, LF, CONTROL):
        return False
    return ((x == L and y in (L, V, LV, LVT)) or (x in (LV, V) and y in (V, T))
            or (x in (LVT, T) and y == T) or y in (EXTEND, ZWJ, SPACING) or x == PREPEND
            or (incb == 2 and c & 96 == CONSONANT) or (emoji == 2 and bool(c & PICT))
            or (x == RI and y == RI and ri == 1))


def _state(c: int, ri: int, emoji: int, incb: int) -> tuple[int, int, int]:
    """The state after a character of properties *c*."""
    y = c & 15
    ri = ri ^ 1 if y == RI else 0
    emoji = (1 if c & PICT else 1 if emoji == 1 and y == EXTEND
             else 2 if emoji == 1 and y == ZWJ else 0)
    incb = (1 if c & 96 == CONSONANT else 2 if incb and c & 96 == LINKER
            else incb if incb and c & 96 == INCB_EXTEND else 0)
    return ri, emoji, incb


def graphemes(text: str) -> list[str]:
    """*text* in extended grapheme clusters."""
    props = properties()
    out: list[str] = []
    start, a, state = 0, 0, (0, 0, 0)
    for i, ch in enumerate(text):
        c = props.get(ord(ch), 0)
        if i and not _joins(a, c, *state):
            out.append(text[start:i])
            start, state = i, (0, 0, 0)
        state = _state(c, *state)
        a = c
    return [*out, text[start:]] if text else out


def _unsupported(what: str) -> Exception:
    from .generator import UnsupportedError  # noqa: PLC0415 - no import cycle

    return UnsupportedError(f"normalizer Precompiled charsmap {what}")


def _offset(u: int) -> int:
    return (u >> 10) << ((u & 0x200) >> 6)


@dataclass(frozen=True)
class Charsmap:
    """The units of the trie and the normalized strings."""

    units: tuple[int, ...]
    normalized: bytes

    @staticmethod
    def of(blob: object) -> Charsmap:
        """The charsmap of base64 *blob*; refused when malformed (also when
        tokenizers refuses it: strings not UTF-8)."""
        if not isinstance(blob, str):
            raise _unsupported("not base64")
        try:
            data = base64.b64decode(blob, validate=True)
        except (binascii.Error, ValueError):
            raise _unsupported("not base64") from None
        if len(data) < 4:
            raise _unsupported("truncated")
        size = struct.unpack_from("<I", data)[0]
        if size == 0 or size % 4 or 4 + size > len(data):
            raise _unsupported("truncated")
        try:
            data[4 + size:].decode("utf-8")
        except UnicodeDecodeError:
            raise _unsupported("malformed") from None
        cm = Charsmap(struct.unpack_from(f"<{size // 4}I", data, 4), data[4 + size:])
        cm.growth()  # every value checked
        return cm

    def find(self, key: bytes) -> bytes | None:
        """The string of the shortest key *key* starts with (Darts'
        common prefix search, its first result)."""
        units = self.units
        pos = _offset(units[0])
        for c in key:
            if c == 0:  # (spm_precompiled stops at NUL)
                return None
            pos ^= c
            if pos >= len(units) or units[pos] & 0x800000FF != c:
                return None
            u = units[pos]
            pos ^= _offset(u)
            if u & 0x100:
                if pos >= len(units):
                    return None
                v = units[pos] & 0x7FFFFFFF
                return self.normalized[v:self.normalized.index(b"\0", v)]
        return None

    def normalize(self, text: str) -> str:
        """*text* normalized."""
        out = []
        for g in graphemes(text):
            b = g.encode()
            found = self.find(b) if len(b) < 6 else None
            if found is not None:
                out.append(found.decode())
                continue
            for ch in g:
                found = self.find(ch.encode())
                out.append(ch if found is None else found.decode())
        return "".join(out)

    @lru_cache(maxsize=4)  # noqa: B019 - few, immutable charsmaps
    def growth(self) -> Fraction:
        """The most bytes of the result per byte of a key (at least 1);
        refused when a reachable value is not a NUL-ended string."""
        units, n = self.units, len(self.units)
        # The children of a node of base b: the units q with q ^ label = b
        # (a lookup of that label lands there).  Darts-clone shares subtrees
        # (bases), so a node has several keys: the shortest one (breadth
        # first) is the worst.
        children: dict[int, list[int]] = {}
        for q in range(n):  # (also the root: a lookup may land on it)
            if units[q] & 0x800000FF and not units[q] >> 31:
                children.setdefault(q ^ (units[q] & 0xFF), []).append(q)
        most = Fraction(1)
        seen = {_offset(units[0])}
        level, depth = [_offset(units[0])], 0
        while level:
            depth += 1
            nxt = []
            for base in level:
                for q in children.get(base, ()):
                    child = q ^ _offset(units[q])
                    if units[q] & 0x100:
                        if child >= n:
                            raise _unsupported("malformed")
                        v = units[child] & 0x7FFFFFFF
                        end = self.normalized.find(b"\0", v)
                        if end < 0:
                            raise _unsupported("malformed")
                        most = max(most, Fraction(end - v, depth))
                    if child not in seen:
                        seen.add(child)
                        nxt.append(child)
            level = nxt
        return most


def c_tables(prefix: str, cm: Charsmap) -> str:
    """The tables and functions of the stage: grapheme properties, the
    trie, the grapheme end and the search."""
    from . import nfc as _nfc  # noqa: PLC0415
    from .generator import _c_array, _c_bytes  # noqa: PLC0415 - shared emitter

    p = prefix
    return "".join([
        _nfc._trie(p, "gprop", "uint8_t", properties()),
        f"#define {p.upper()}_NUNITS {len(cm.units)}u\n",
        _c_array("uint32_t", f"{p}_pcu", [f"0x{u:X}u" for u in cm.units], per_line=8),
        _c_bytes(f"{p}_pcs", cm.normalized + b"\0"),
        _C_GRAPHEME.replace("P_", f"{p}_").replace("NUNITS", f"{p.upper()}_NUNITS"),
    ])


_C_GRAPHEME = r"""
/* The grapheme properties of u: Grapheme_Cluster_Break (low 4 bits; an
 * invalid byte is Control), 16 Extended_Pictographic, 32 / 64 / 96 InCB
 * Consonant / Linker / Extend. */
static uint32_t P_gprop(uint32_t u)
{
    return u > 0x10FFFFu ? 3u : P_gprop_blk[(uint32_t)P_gprop_idx[u >> 7] << 7 | (u & 127u)];
}

/* The end of the extended grapheme cluster (UAX #29) starting at s[i]; an
 * invalid byte is one of its own.  Serial: each boundary depends on the
 * characters before. */
static size_t P_gend(const unsigned char *s, size_t n, size_t i)
{
    size_t l;
    uint32_t a = P_gprop(P_cp(s, n, i, &l)), c, x, y;
    unsigned ri = (a & 15u) == 6u, emoji = a & 16u ? 1u : 0u, incb = (a & 96u) == 32u;
    for (i += l; i < n; i += l) {
        c = P_gprop(P_cp(s, n, i, &l));
        x = a & 15u;
        y = c & 15u;
        if (!(x == 1u && y == 2u)) { /* not CR LF */
            if (x == 1u || x == 2u || x == 3u || y == 1u || y == 2u || y == 3u)
                break;
            if (!((x == 9u && (y == 9u || y == 10u || y == 12u || y == 13u))
                  || ((x == 12u || x == 10u) && (y == 10u || y == 11u))
                  || ((x == 13u || x == 11u) && y == 11u)
                  || y == 4u || y == 5u || y == 8u || x == 7u
                  || (incb == 2u && (c & 96u) == 32u)
                  || (emoji == 2u && (c & 16u))
                  || (x == 6u && y == 6u && ri)))
                break;
        }
        ri = y == 6u ? ri ^ 1u : 0u;
        emoji = c & 16u ? 1u : emoji == 1u && y == 4u ? 1u : emoji == 1u && y == 5u ? 2u : 0u;
        incb = (c & 96u) == 32u ? 1u : incb && (c & 96u) == 64u ? 2u
             : incb && (c & 96u) == 96u ? incb : 0u;
        a = c;
    }
    return i;
}

/* The offset in P_pcs of the string of the shortest key s[0, n) starts
 * with, or 0xFFFFFFFF (Darts' common prefix search, its first result). */
static uint32_t P_pcfind(const unsigned char *s, size_t n)
{
    uint32_t pos = P_pcu[0] >> 10 << ((P_pcu[0] & 0x200u) >> 6), u;
    size_t i;
    for (i = 0; i < n && s[i] != 0; i++) {
        pos ^= s[i];
        if (pos >= NUNITS || (P_pcu[pos] & 0x800000FFu) != s[i])
            return 0xFFFFFFFFu;
        u = P_pcu[pos];
        pos ^= u >> 10 << ((u & 0x200u) >> 6);
        if (u & 0x100u)
            return pos < NUNITS ? P_pcu[pos] & 0x7FFFFFFFu : 0xFFFFFFFFu;
    }
    return 0xFFFFFFFFu;
}

/* The normalized grapheme s[i, e): its size, at most limit, else
 * (size_t)-1; written to o unless it is NULL. */
static size_t P_pcrun(const unsigned char *s, size_t i, size_t e, unsigned char *o,
                      size_t limit)
{
    size_t t = 0, l, j;
    uint32_t v = e - i < 6 ? P_pcfind(s + i, e - i) : 0xFFFFFFFFu;
    if (v != 0xFFFFFFFFu)
        l = e - i; /* the whole grapheme */
    for (; i < e; i += l) {
        if (v == 0xFFFFFFFFu) {
            (void)P_cp(s, e, i, &l);
            v = P_pcfind(s + i, l);
        }
        if (v == 0xFFFFFFFFu) {
            if (l > limit - t)
                return (size_t)-1;
            for (j = 0; j < l; j++, t++)
                if (o)
                    o[t] = s[i + j];
        } else {
            for (; P_pcs[v] != 0; v++, t++) {
                if (t == limit)
                    return (size_t)-1;
                if (o)
                    o[t] = P_pcs[v];
            }
        }
        v = 0xFFFFFFFFu;
    }
    return t;
}
"""


def c_stage(prefix: str, name: str, nxt: str) -> str:
    """The Precompiled stage: s[0, n) normalized to the end of the ids
    buffer (sized first, then written), then passed to *nxt* with the ids
    buffer before it."""
    p = prefix
    none = f"{p.upper()}_NONE"
    return f"""
static size_t {p}_{name}(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    size_t i, e, k, t = 0, room, text;
    if (cap > {none} / 4)
        cap = {none} / 4;
    room = 4 * (cap - out);
    for (i = 0; i < n; i = e) {{
        e = {p}_gend(s, n, i);
        k = {p}_pcrun(s, i, e, NULL, room - t);
        if (k == (size_t)-1)
            return {none};
        t += k;
    }}
    text = 4 * cap - t;
    for (i = 0, k = text; i < n; i = e) {{
        e = {p}_gend(s, n, i);
        k += {p}_pcrun(s, i, e, (unsigned char *)ids + k, t);
    }}
    return {nxt}((const unsigned char *)ids + text, t, ids, text / 4, out);
}}
"""

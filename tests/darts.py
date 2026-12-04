"""A ``precompiled_charsmap`` of the normalizer Precompiled for tests: a
double-array trie of the keys (the layout of sentencepiece's Darts-clone)
followed by the normalized strings, each ended by NUL."""

from __future__ import annotations

import base64
import struct

# The mapping of the tests (tests/test_precompiled.py, tests/test_generator.py).
MAP = {"\uff21": "A", "\uff58": "x", "\u00a0": " ", "\u00ad": "", "e\u0301": "\u00e9",
       "a\u0307": "b", "\ua733": "aa", "\u2460": "c", "xa": "bc", "\r\n": "a", "\r": " "}


def charsmap(mapping: dict[str, str]) -> str:
    """The base64 charsmap mapping each key of *mapping* to its value."""
    normalized = b""
    trie: dict = {}
    for key, value in sorted(mapping.items()):
        node = trie
        for byte in key.encode():
            node = node.setdefault(byte, {})
        node[None] = len(normalized)  # the leaf: the offset of the value
        normalized += value.encode() + b"\0"
    units = [0]
    used = {0}
    bases: set[int] = set()  # one node per base: else a lookup reaches another's child

    def place(node: dict, pos: int) -> None:
        labels = sorted(k for k in node if k is not None)
        slots = labels + ([0] if None in node else [])
        base = 1
        while (base in bases or any((base ^ c) in used for c in slots)
               or base ^ pos >= 1 << 21):
            base += 1
        bases.add(base)
        need = max(base ^ c for c in slots) + 1
        units.extend([0] * (need - len(units)))
        used.update(base ^ c for c in slots)
        units[pos] |= (base ^ pos) << 10 | (0x100 if None in node else 0)
        if None in node:
            units[base] = 0x80000000 | node[None]
        for c in labels:
            units[base ^ c] = c
        for c in labels:
            place(node[c], base ^ c)

    place(trie, 0)
    # Whole blocks of 256 units, as Darts-clone: a lookup (base ^ byte) of
    # any byte stays in the array (tokenizers does not check the bounds).
    end = max(len(units), *(b + 1 for b in bases))
    units.extend([0] * (-(-end // 256) * 256 - len(units)))
    data = struct.pack(f"<I{len(units)}I", 4 * len(units), *units) + normalized
    return base64.b64encode(data).decode()

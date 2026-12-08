"""The normalizer Precompiled: the Python reference against facts of
``tokenizers`` 0.23.3, the C stage against the reference.

The reference was checked once against ``tokenizers`` with the charsmap of
t5-base: 100 000 random strings of characters with grapheme properties
(Unicode 17.0) and every code point whose properties changed from Unicode
15.0 to 17.0 in contexts where the boundary decides (no difference).
"""

from __future__ import annotations

import base64
import os
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from darts import MAP, charsmap

from emx_tokenizer_cgen import generator, precompiled

CFLAGS = ["-std=c99", "-O1", "-Wall", "-Wextra", "-Wshadow", "-pedantic", "-Werror"]
T5 = (Path(__file__).parent / "data" / "hf_tokenizers"
      / "google-t5__t5-base@a9723ea7f1b3.json")
# Skipped without tools/fetch_tokenizers.py, but not in CI (which fetches
# first): a test there fails when the file is missing.
NO_T5 = pytest.mark.skipif(not T5.exists() and not os.environ.get("CI"),
                           reason="needs tools/fetch_tokenizers.py")

# Recorded from tokenizers 0.23.3 (normalize_str) with MAP: a grapheme of
# less than 6 bytes is replaced by the value of the shortest key it starts
# with, the rest of it dropped ("\r\n", "\uff21\u0301"); else each
# character by its key ("\u2460\u0301\u0301", 7 bytes).  A key over two
# graphemes never applies ("xa").
_FACTS = {
    "\uff21": "A", "\uff21b": "Ab", "a\u00a0b": "a b", "a\u00adb": "ab", "\u00ad": "",
    "e\u0301": "\u00e9", "e\u0301a": "\u00e9a", "e\u0301\u0301\u0301": "e\u0301\u0301\u0301",
    "a\u0307": "b", "a\u0307\u0304": "b", "a\u0307\u0304\u0304": "a\u0307\u0304\u0304",
    "\ua733": "aa", "\ua733b": "aab", "\u2460\u0301": "c", "\u2460\u0301\u0301": "c\u0301\u0301",
    "xa": "xa", "x\r\nx": "x x", "x\rx": "x x", "\r": " ", "\uff58\uff58": "xx",
    "\uff21\u0301b": "Ab", "": "", "\u00a0": " ", "\x00": "\x00",
}

# Recorded from tokenizers 0.23.3 with the charsmap of t5-base.
_T5_FACTS = {
    "O\u0307\u0304": "\u022e", "O\u0307\u0304x": "\u022ex", "\uff21\u0301": "A",
    "e\u0301": "\u00e9", "\u0915\u094d\u200d\u0937": "\u0915\u094d \u0937",
    "\U0001F1E9\U0001F1EA\U0001F1E9": "\U0001F1E9\U0001F1EA\U0001F1E9",
    "a\u0301\u0301\u0301": "a\u0301\u0301\u0301", "\ufb01": "fi", "\u2460\u0301": "1",
    "\r\n": " ", "a\u200b": "a ", "\ufdfa": "\u0635\u0644\u0649 \u0627\u0644\u0644\u0647 "
    "\u0639\u0644\u064a\u0647 \u0648\u0633\u0644\u0645", "\u00ad": "\u00ad",
    "\U0001F468\u200d\U0001F469": "\U0001F468 \U0001F469",
    "\u1100\u1161\u11a8": "\u1100\u1161\u11a8",
    "\u00a0\u0301": " ", "\u00a0\u0903": " ", "\u0600\u00a0": "\u0600 ", "\u00a0\u200d": " ",
    "x\u00a0\u0301\u0301": "x \u0301\u0301", "\t\u0301": " \u0301", "\uff10\uff11": "01",
    "Hello  World": "Hello  World", "\u3000a": " a", "\x00\x01": "\x00",
}


@pytest.mark.parametrize("text, expected", _FACTS.items())
def test_reference_facts(text, expected):
    assert precompiled.Charsmap.of(charsmap(MAP)).normalize(text) == expected


@NO_T5
def test_reference_t5_facts():
    import json  # noqa: PLC0415

    node = json.loads(T5.read_text(encoding="utf-8"))["normalizer"]
    cm = precompiled.Charsmap.of(node["precompiled_charsmap"])
    assert {t: cm.normalize(t) for t in _T5_FACTS} == _T5_FACTS
    assert cm.growth() == 11  # U+FDFA: 3 bytes to 33


@pytest.mark.parametrize("text, graphemes", [
    ("", []),
    ("ab", ["a", "b"]),
    ("\r\n\n", ["\r\n", "\n"]),
    ("a\u0301\u0302b", ["a\u0301\u0302", "b"]),
    ("\u0600a", ["\u0600a"]),                                   # Prepend
    ("\u0915\u0903", ["\u0915\u0903"]),                         # SpacingMark
    ("\u1100\u1161\u11a8\u1100", ["\u1100\u1161\u11a8", "\u1100"]),  # Hangul L V T
    ("\uac00\u11a8", ["\uac00\u11a8"]),                         # LV T
    ("\U0001F1E9\U0001F1EA\U0001F1E9", ["\U0001F1E9\U0001F1EA", "\U0001F1E9"]),
    ("\U0001F468\u200d\U0001F469", ["\U0001F468\u200d\U0001F469"]),  # emoji ZWJ
    ("a\u200d\U0001F469", ["a\u200d", "\U0001F469"]),
    ("\u0915\u094d\u0937", ["\u0915\u094d\u0937"]),             # Indic conjunct
    ("\u0915\u0937", ["\u0915", "\u0937"]),
    ("\t\u0301", ["\t", "\u0301"]),                             # Control
])
def test_graphemes(text, graphemes):
    assert precompiled.graphemes(text) == graphemes


def test_growth():
    assert precompiled.Charsmap.of(charsmap(MAP)).growth() == 1
    assert precompiled.Charsmap.of(charsmap({"a": "bcd", "\u00e9": "xxxxxxx"})).growth() == 3.5


def _root_leaf() -> str:
    """A malformed charsmap: the root unit has the label "A" and base 0x41,
    so "A" reaches unit 0 itself, a leaf whose value is past the strings."""
    units = [0] * 256
    units[0] = 0x41 << 10 | 0x100 | 0x41
    units[0x41] = 0x80000000 | 1000
    return base64.b64encode(struct.pack("<257I", 1024, *units) + b"b\0").decode()


def _not_utf8() -> str:
    """The charsmap of {"a": "b"} with the string 0xFF instead of "b"."""
    data = base64.b64decode(charsmap({"a": "b"}))
    return base64.b64encode(data[:-2] + b"\xff\0").decode()


@pytest.mark.parametrize("blob", ["", "AAAA", "!!", charsmap({"a": "b"})[:-8], None, 5,
                                  _root_leaf(), _not_utf8()])
def test_invalid_charsmap(blob):
    with pytest.raises(generator.UnsupportedError, match="Precompiled charsmap"):
        precompiled.Charsmap.of(blob)


_HARNESS = r"""
/* Every line of stdin normalized to a line of stdout. */
int main(void)
{
    static unsigned char buf[1 << 20];
    static uint32_t ids[1 << 22];
    size_t len = fread(buf, 1, sizeof buf, stdin), i, start = 0;
    for (i = 0; i <= len; i++) {
        if (i == len || buf[i] == '\n') {
            if (t_pc(buf + start, i - start, ids, GROWTH * (i - start) / 4 + 1, 0)
                == (size_t)-1)
                printf("FAIL");
            putchar('\n');
            start = i + 1;
        }
    }
    return 0;
}
"""


def _c_stage(tmp_path, cm: precompiled.Charsmap, flags=()):
    if shutil.which("gcc") is None:
        pytest.skip("needs gcc")
    src = "\n".join([
        "#include <stddef.h>", "#include <stdint.h>", "#include <stdbool.h>",
        "#include <stdio.h>",
        generator._runtime("t", True, False, True, generator._Decoder()),
        precompiled.c_tables("t", cm),
        "static size_t put(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,"
        " size_t out)\n{ (void)ids; (void)cap; fwrite(s, 1, n, stdout); return out; }",
        precompiled.c_stage("t", "pc", "put"),
        _HARNESS.replace("GROWTH", str(int(cm.growth() * 4) + 4)),
    ])
    c, exe = tmp_path / "pc.c", tmp_path / "pc"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, *flags, "-o", str(exe), str(c)], check=True)

    def run(lines: list[bytes]) -> list[bytes]:
        out = subprocess.run([str(exe)], input=b"\n".join(lines), capture_output=True,
                             check=True).stdout
        return out.split(b"\n")[:len(lines)]

    return run


def _pool() -> list[str]:
    from emx_tokenizer_cgen import grapheme_data  # noqa: PLC0415

    starts = [a for a, _, _ in grapheme_data.GRAPHEME_BREAK]
    starts += [a for a, _ in grapheme_data.EXTENDED_PICTOGRAPHIC][:200]
    starts += [a for a, _, _ in grapheme_data.INCB][:200]
    return [chr(c) for c in starts if not 0xD800 <= c < 0xE000] + list("aeOx\r\n \t")


def test_c_stage_matches_reference(tmp_path):
    cm = precompiled.Charsmap.of(charsmap(MAP))
    run = _c_stage(tmp_path, cm)
    rnd = random.Random(0)
    pool = _pool() + [k for k in MAP if "\n" not in k] + ["\u0301", "\u0307", "\u0304"]
    lines = list(_FACTS) + ["".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 9)))
                            for _ in range(3000)]
    lines = [line for line in lines if "\n" not in line]
    assert run([line.encode() for line in lines]) == [
        cm.normalize(line).encode() for line in lines]


@NO_T5
def test_c_stage_t5(tmp_path):
    import json  # noqa: PLC0415

    node = json.loads(T5.read_text(encoding="utf-8"))["normalizer"]
    cm = precompiled.Charsmap.of(node["precompiled_charsmap"])
    run = _c_stage(tmp_path, cm)
    rnd = random.Random(1)
    pool = _pool() + list("O\u0307\u0304\uff21\u0301\u00a0\u2460\ufdfa\ufb01\u3000")
    lines = list(_T5_FACTS) + ["".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 9)))
                               for _ in range(3000)]
    lines = [line for line in lines if "\n" not in line]
    assert run([line.encode() for line in lines]) == [
        cm.normalize(line).encode() for line in lines]


def test_c_stage_invalid_utf8(tmp_path):
    """Any bytes: no out-of-bounds access (sanitizers); an invalid byte is a
    grapheme of its own and stays."""
    cm = precompiled.Charsmap.of(charsmap(MAP))
    run = _c_stage(tmp_path, cm, ["-g", "-fsanitize=address,undefined",
                                  "-fno-sanitize-recover=all"])
    assert run([b"\xffe\xcc\x81", b"e\xcc", b"\xef\xbc", b"\xef\xbc\xa1\xcc\x81\xff"]) == [
        b"\xff\xc3\xa9", b"e\xcc", b"\xef\xbc", b"A\xff"]
    rnd = random.Random(2)
    pieces = [b"\xef\xbc\xa1", b"\xef\xbc", b"e", b"\xcc\x81", b"\xcc", b"\r", b"\xff", b"\xc2\xa0",
              b"\xf0\x9f\x87\xa9"]
    lines = [b"".join(rnd.choice(pieces) if rnd.random() < 0.8 else bytes([rnd.randrange(1, 256)])
                      for _ in range(rnd.randrange(12))) for _ in range(300)]
    lines = [line.replace(b"\n", b"") for line in lines]
    assert len(run(lines)) == len(lines)

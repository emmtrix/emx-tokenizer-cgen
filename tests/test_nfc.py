"""NFC: the C stage against the Python reference, the reference against
facts of ``tokenizers`` 0.23.3 (Unicode 9.0 data).

The reference was checked once against ``tokenizers.normalizers.NFC`` for
every code point, every mark, every composition pair and 100 000 random
strings (no difference), and so was the C stage (1.3 million strings).
"""

from __future__ import annotations

import random
import shutil
import subprocess

import pytest

from emx_tokenizer_cgen import generator, nfc

CFLAGS = ["-std=c99", "-O1", "-Wall", "-Wextra", "-Wshadow", "-pedantic", "-Werror"]

_HARNESS = r"""
/* Every line of stdin normalized to a line of stdout. */
int main(void)
{
    static unsigned char buf[1 << 20];
    static uint32_t ids[1 << 20];
    size_t len = fread(buf, 1, sizeof buf, stdin), i, start = 0;
    for (i = 0; i <= len; i++) {
        if (i == len || buf[i] == '\n') {
            if (t_nfc(buf + start, i - start, ids, PER_BYTE * (i - start), 0) == (size_t)-1)
                printf("FAIL");
            putchar('\n');
            start = i + 1;
        }
    }
    return 0;
}
"""


def _build(tmp_path, compat: bool):
    """The generated NFC (*compat*: NFKC) stage, cap its bound per byte
    (:func:`nfc.per_byte`) times len, as a function of lines."""
    if shutil.which("gcc") is None:
        pytest.skip("needs gcc")
    src = "\n".join([
        "#include <stddef.h>", "#include <stdint.h>", "#include <stdbool.h>",
        "#include <stdio.h>", f"#define PER_BYTE {nfc.per_byte(compat)}u",
        generator._runtime("t", False, False, True, generator._Decoder()),
        nfc.c_tables("t", compat=compat),
        "static size_t put(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,"
        " size_t out)\n{ (void)ids; (void)cap; fwrite(s, 1, n, stdout); return out; }",
        nfc.c_stage("t", "nfc", "put", compat=compat),
        _HARNESS,
    ])
    name = "nfkc" if compat else "nfc"  # (both in one test: two binaries)
    c, exe = tmp_path / f"{name}.c", tmp_path / name
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)

    def run(lines: list[str]) -> list[str]:
        out = subprocess.run([str(exe)], input="\n".join(lines).encode("utf-8"),
                             capture_output=True, check=True).stdout
        return out.decode("utf-8").split("\n")[:len(lines)]

    return run


@pytest.fixture
def c_nfc(tmp_path):
    return _build(tmp_path, False)


@pytest.fixture
def c_nfkc(tmp_path):
    return _build(tmp_path, True)


def test_fixtures_build_apart(c_nfc, c_nfkc):
    """NFC and NFKC built in one test: each its own binary."""
    assert (c_nfc(["\ufb01"]), c_nfkc(["\ufb01"])) == (["\ufb01"], ["fi"])


def test_c_stage_matches_reference(c_nfc):
    rnd = random.Random(0)
    marks = [chr(c) for c in nfc.ccc_table()]
    pool = marks[:300] + list("aeoAEOu ü각가ୋཱི")
    lines = ["".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 10)))
             for _ in range(3000)]
    lines += [chr(c) for c in range(0x300, 0x3000)]  # many decompositions
    lines += [chr(a) + chr(b) for a, b in list(nfc.compositions())[:500]]
    assert c_nfc(lines) == [nfc.nfc(line) for line in lines]


@pytest.mark.parametrize("text, expected", [
    ("é", "é"),
    ("Å̖", "Å̖"),            # marks reordered, then composed
    ("Å", "Å"),                         # singleton: ANGSTROM SIGN
    ("क़", "क़"),                   # composition exclusion
    ("각", "각"),             # Hangul L V T
    ("ୋ", "ୋ"),                   # two starters compose
    ("a̖᷶", "a̖᷶"),           # U+1DF6 has class 0 in Unicode 9.0
])
def test_reference_facts(text, expected):
    assert nfc.nfc(text) == expected


def _nfkc_pool() -> list[str]:
    """Characters with a compatibility decomposition, marks, starters."""
    compat = [chr(c) for c in nfc.full_decomposition(compat=True)
              if c not in nfc.full_decomposition()]
    return compat[:600] + [chr(c) for c in nfc.ccc_table()][:200] + list("aeA ü각가\ufdfa")


def test_nfkc_reference_matches_tokenizers():
    """The reference against ``tokenizers.normalizers.NFKC`` (Unicode 9.0):
    every code point of the BMP and the planes 1 and 2, random strings."""
    tokenizers = pytest.importorskip("tokenizers")
    norm = tokenizers.normalizers.NFKC()
    chars = [chr(c) for c in range(0x30000) if not 0xD800 <= c < 0xE000]
    text = "\n".join(chars)
    assert nfc.nfkc(text).split("\n") == norm.normalize_str(text).split("\n")
    rnd = random.Random(1)
    pool = _nfkc_pool()
    lines = ["".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 10)))
             for _ in range(3000)]
    assert [nfc.nfkc(x) for x in lines] == norm.normalize_str("\n".join(lines)).split("\n")


def test_c_nfkc_stage_matches_reference(c_nfkc):
    rnd = random.Random(2)
    pool = _nfkc_pool()
    lines = ["".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 10)))
             for _ in range(3000)]
    lines += [chr(c) for c in nfc.full_decomposition(compat=True)]
    lines += ["\ufdfa" * 7, "\u00a0x", "abc"]  # the longest expansion; NBSP (C2 A0)
    assert c_nfkc(lines) == [nfc.nfkc(line) for line in lines]


@pytest.mark.parametrize("text, expected", [
    ("\ufb01", "fi"),                         # ligature
    ("\u00bd", "1\u20442"),                  # fraction
    ("\uff76\uff9e", "\u30ac"),             # halfwidth katakana + voiced mark compose
    ("\u2460", "1"),                          # circled digit
    ("\u00a0", " "),                          # NBSP
    ("\u1e9b\u0323", "\u1e69"),             # long s with dot above and below
])
def test_nfkc_reference_facts(text, expected):
    assert nfc.nfkc(text) == expected

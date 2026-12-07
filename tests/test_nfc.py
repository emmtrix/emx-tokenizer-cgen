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
            if (t_nfc(buf + start, i - start, ids, 4 * (i - start), 0) == (size_t)-1)
                printf("FAIL");
            putchar('\n');
            start = i + 1;
        }
    }
    return 0;
}
"""


@pytest.fixture
def c_nfc(tmp_path):
    """The generated NFC stage (cap = 4 * len), as a function of lines."""
    if shutil.which("gcc") is None:
        pytest.skip("needs gcc")
    src = "\n".join([
        "#include <stddef.h>", "#include <stdint.h>", "#include <stdbool.h>",
        "#include <stdio.h>",
        generator._runtime("t", False, False, True, generator._Decoder()),
        nfc.c_tables("t"),
        "static size_t put(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,"
        " size_t out)\n{ (void)ids; (void)cap; fwrite(s, 1, n, stdout); return out; }",
        nfc.c_stage("t", "nfc", "put"),
        _HARNESS,
    ])
    c, exe = tmp_path / "nfc.c", tmp_path / "nfc"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)

    def run(lines: list[str]) -> list[str]:
        out = subprocess.run([str(exe)], input="\n".join(lines).encode("utf-8"),
                             capture_output=True, check=True).stdout
        return out.decode("utf-8").split("\n")[:len(lines)]

    return run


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


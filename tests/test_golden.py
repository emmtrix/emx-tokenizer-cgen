"""Golden tests: the committed tokenizer.json and C code of every case in
``golden_cases.py`` match what the generator writes now, and the C code,
compiled with the flags of the C code requirements, encodes the golden
texts to the ids ``tokenizers`` recorded and decodes them to its texts, at
once and streaming.  After an intended
change of the generated code: ``python tools/update_golden.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from golden_cases import CASES, CONFIGS, TEXTS

from emx_tokenizer_cgen import generate

GOLDEN = Path(__file__).parent / "golden"
CFLAGS = ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror"]
_HINT = "regenerate with: python tools/update_golden.py"


@pytest.mark.parametrize("name", CASES)
def test_golden(name):
    _, tokenizer = CASES[name]
    stored = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    assert stored == tokenizer, f"{name}.json is stale; {_HINT}"
    code = (GOLDEN / f"{name}.c").read_text(encoding="utf-8")
    assert code == generate(tokenizer, config=CONFIGS.get(name)), \
        f"{name}.c differs from generate(); {_HINT}"


_DRIVER = r"""
#include <stdio.h>

/* The ids, then the decoded texts without and with special tokens, each
 * after its length; then the same streaming, per id (length 0: no text). */
int main(void)
{
    static char text[4096], dec[4096];
    static uint32_t ids[4096], win[4096];
    size_t len = fread(text, 1, sizeof text, stdin), n, i, m;
    int skip;
    n = tok_encode(text, len, ids, sizeof ids / sizeof ids[0]);
    if (n == (size_t)-1)
        return 1;
    for (i = 0; i < n; i++)
        printf(" %lu", (unsigned long)ids[i]);
    printf("\n");
    for (skip = 1; skip >= 0; skip--) {
        m = tok_decode(ids, n, skip, dec, sizeof dec);
        if (m == (size_t)-1)
            return 1;
        printf("%lu\n", (unsigned long)m);
        fwrite(dec, 1, m, stdout);
    }
    for (skip = 1; skip >= 0; skip--) {
        struct tok_stream st = {win, sizeof win / sizeof win[0], 0, 0, false};
        st.skip_special = skip;
        for (i = 0; i < n; i++) {
            m = tok_decode_step(&st, ids[i], dec, sizeof dec);
            if (m >= (size_t)-2)
                return 1;
            printf("%lu\n", (unsigned long)m);
            fwrite(dec, 1, m, stdout);
        }
    }
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("name", CASES)
def test_golden_encodes(name, tmp_path):
    expected = json.loads((GOLDEN / f"{name}.oracle.json").read_text(encoding="utf-8"))
    assert list(expected) == TEXTS, f"{name}.oracle.json is stale; {_HINT}"
    c = tmp_path / "g.c"
    c.write_text((GOLDEN / f"{name}.c").read_text(encoding="utf-8") + _DRIVER,
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(tmp_path / "g"), str(c)], check=True)
    for text, want in expected.items():
        out = subprocess.run([str(tmp_path / "g")], input=text.encode("utf-8"),
                             capture_output=True, check=True).stdout
        ids, rest = out.split(b"\n", 1)
        assert [int(v) for v in ids.split()] == want["ids"], (name, text)
        for key in ("decoded", "decoded_special"):
            got, rest = _chunk(rest)
            assert got == want[key], (name, text, key)
        for key in ("stream", "stream_special"):
            steps = []
            for _ in want["ids"]:
                got, rest = _chunk(rest)
                steps.append(got or None)  # "" is no text yet
            assert steps == want[key], (name, text, key)


def _chunk(out):
    """The text after its length line at the start of *out*, and the rest."""
    size, out = out.split(b"\n", 1)
    return out[:int(size)].decode("utf-8"), out[int(size):]

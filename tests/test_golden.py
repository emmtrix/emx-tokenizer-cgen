"""Golden tests: the committed tokenizer.json and C code of every case in
``golden_cases.py`` match what the generator writes now, and the C code,
compiled with the flags of the C code requirements, encodes the golden
texts to the ids ``tokenizers`` recorded.  After an intended
change of the generated code: ``python tools/update_golden.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from golden_cases import CASES, TEXTS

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
    assert code == generate(tokenizer), f"{name}.c differs from generate(); {_HINT}"


_DRIVER = r"""
#include <stdio.h>

int main(void)
{
    static char text[4096];
    static uint32_t ids[4096];
    size_t len = fread(text, 1, sizeof text, stdin), n, i;
    n = tok_encode(text, len, ids, sizeof ids / sizeof ids[0]);
    for (i = 0; n != (size_t)-1 && i < n; i++)
        printf(" %lu", (unsigned long)ids[i]);
    printf("\n");
    return n == (size_t)-1;
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("name", CASES)
def test_golden_encodes(name, tmp_path):
    expected = json.loads((GOLDEN / f"{name}.ids.json").read_text(encoding="utf-8"))
    assert list(expected) == TEXTS, f"{name}.ids.json is stale; {_HINT}"
    c = tmp_path / "g.c"
    c.write_text((GOLDEN / f"{name}.c").read_text(encoding="utf-8") + _DRIVER,
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(tmp_path / "g"), str(c)], check=True)
    for text, ids in expected.items():
        out = subprocess.run([str(tmp_path / "g")], input=text.encode("utf-8"),
                             capture_output=True, check=True).stdout
        assert [int(v) for v in out.split()] == ids, (name, text)

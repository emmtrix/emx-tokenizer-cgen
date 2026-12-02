"""Golden tests: the committed tokenizer.json and C code of every case in
``golden_cases.py`` match what the generator writes now, and the C code
compiles with the flags of the C code requirements.  After an intended
change of the generated code: ``python tools/update_golden.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from golden_cases import CASES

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


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("name", CASES)
def test_golden_compiles(name, tmp_path):
    subprocess.run(["gcc", *CFLAGS, "-c", "-o", str(tmp_path / "g.o"),
                    str(GOLDEN / f"{name}.c")], check=True)

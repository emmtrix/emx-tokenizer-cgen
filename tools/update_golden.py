#!/usr/bin/env python
"""Write the golden files tests/golden/<name>.json, <name>.c and
<name>.ids.json (the ids of `tokenizers` for golden_cases.TEXTS) from
tests/golden_cases.py.  Run it when the generated code changes on purpose
and review the diff of the .c files (needs the `oracle` extra)::

    python tools/update_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from golden_cases import CASES, TEXTS  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from emx_tokenizer_cgen import generate  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def main() -> None:
    GOLDEN.mkdir(exist_ok=True)
    for path in GOLDEN.iterdir():  # files of removed cases
        if path.name.split(".")[0] not in CASES:
            path.unlink()
    for name, (_, tokenizer) in CASES.items():
        (GOLDEN / f"{name}.json").write_text(
            json.dumps(tokenizer, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (GOLDEN / f"{name}.c").write_text(generate(tokenizer), encoding="utf-8")
        oracle = Tokenizer.from_str(json.dumps(tokenizer))
        ids = {text: oracle.encode(text).ids for text in TEXTS}
        (GOLDEN / f"{name}.ids.json").write_text(
            json.dumps(ids, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} golden cases to {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

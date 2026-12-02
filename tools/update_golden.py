#!/usr/bin/env python
"""Write the golden files tests/golden/<name>.json and <name>.c from
tests/golden_cases.py.  Run it when the generated code changes on purpose
and review the diff of the .c files::

    python tools/update_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from golden_cases import CASES  # noqa: E402

from emx_tokenizer_cgen import generate  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def main() -> None:
    GOLDEN.mkdir(exist_ok=True)
    for name, (_, tokenizer) in CASES.items():
        (GOLDEN / f"{name}.json").write_text(
            json.dumps(tokenizer, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (GOLDEN / f"{name}.c").write_text(generate(tokenizer), encoding="utf-8")
    print(f"wrote {len(CASES)} golden cases to {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

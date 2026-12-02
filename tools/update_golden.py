#!/usr/bin/env python
"""Write the golden files tests/golden/<name>.json, <name>.c and
<name>.oracle.json (per text of golden_cases.TEXTS the ids of `tokenizers`
and the texts it decodes them to (transformers' decode: the clean-up of the
case's config), without and with special tokens, at once
and with DecodeStream one id after the other) from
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

from golden_cases import CASES, CONFIGS, TEXTS  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.decoders import DecodeStream  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from emx_tokenizer_cgen import generate  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def main() -> None:
    GOLDEN.mkdir(exist_ok=True)
    kept = {f"{name}{ext}" for name in CASES for ext in (".json", ".c", ".oracle.json")}
    for path in GOLDEN.iterdir():  # files of removed cases or of an old layout
        if path.name not in kept:
            path.unlink()
    for name, (_, tokenizer) in CASES.items():
        (GOLDEN / f"{name}.json").write_text(
            json.dumps(tokenizer, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (GOLDEN / f"{name}.c").write_text(generate(tokenizer, config=CONFIGS.get(name)),
                                          encoding="utf-8")
        oracle = Tokenizer.from_str(json.dumps(tokenizer))
        # With the clean-up of the case's config: decode as transformers.
        config = CONFIGS.get(name) or {}
        hf = oracle
        if config.get("clean_up_tokenization_spaces"):
            hf = PreTrainedTokenizerFast(tokenizer_object=oracle, **{
                k: v for k, v in config.items() if k.startswith("clean_up_tokenization_spaces")})
        expected = {}
        for text in TEXTS:
            ids = oracle.encode(text).ids
            expected[text] = {"ids": ids, "decoded": hf.decode(ids, skip_special_tokens=True),
                              "decoded_special": hf.decode(ids, skip_special_tokens=False)}
            for key, skip in (("stream", True), ("stream_special", False)):
                stream = DecodeStream(skip_special_tokens=skip)
                expected[text][key] = [stream.step(oracle, i) for i in ids]
        (GOLDEN / f"{name}.oracle.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} golden cases to {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Write the golden files tests/golden/<name>.json, <name>.c and
<name>.oracle.json (per text of golden_cases.TEXTS the ids of `tokenizers`
and the texts it decodes them to (transformers' decode: the clean-up of the
case's config), without and with special tokens, at once
and with DecodeStream one id after the other) from
tests/golden_cases.py, and <name>.chat.json for a case whose config has a
chat template (per conversation of golden_cases.CHATS transformers'
apply_chat_template, or {"error": ...}).  Run it when the generated code changes on purpose
and review the diff of the .c files (needs the `oracle` extra)::

    python tools/update_golden.py
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from typing import Any

import jinja2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from golden_cases import CASES, CHATS, CONFIGS, DATE, TEXTS  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.decoders import DecodeStream  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.utils import chat_template_utils  # noqa: E402


class _FixedDate(datetime.datetime):
    """``datetime`` of the templates' ``strftime_now``: always ``DATE``."""

    @classmethod
    def now(cls, tz=None):
        return cls(*DATE)

from emx_tokenizer_cgen import generate  # noqa: E402
from emx_tokenizer_cgen.chat import select_template  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def main() -> None:
    GOLDEN.mkdir(exist_ok=True)
    kept = {f"{name}{ext}" for name in CASES for ext in (".json", ".c", ".oracle.json")}
    kept |= {f"{name}.chat.json" for name, config in CONFIGS.items()
             if select_template(config, None)}
    for path in GOLDEN.iterdir():  # files of removed cases or of an old layout
        if path.name not in kept:
            path.unlink()
    for name, (_, tokenizer) in CASES.items():
        (GOLDEN / f"{name}.json").write_text(
            json.dumps(tokenizer, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        template = select_template(CONFIGS.get(name), None)
        (GOLDEN / f"{name}.c").write_text(
            generate(tokenizer, config=CONFIGS.get(name), chat_template=template),
            encoding="utf-8")
        oracle = Tokenizer.from_str(json.dumps(tokenizer))
        # With the clean-up of the case's config: decode as transformers.
        config = CONFIGS.get(name) or {}
        hf = oracle
        if config.get("clean_up_tokenization_spaces"):
            hf = PreTrainedTokenizerFast(tokenizer_object=oracle, **{
                k: v for k, v in config.items() if k.startswith("clean_up_tokenization_spaces")})
        expected: dict[str, dict[str, Any]] = {}
        for text in TEXTS:
            ids = oracle.encode(text).ids
            expected[text] = {"ids": ids, "decoded": hf.decode(ids, skip_special_tokens=True),
                              "decoded_special": hf.decode(ids, skip_special_tokens=False)}
            for key, skip in (("stream", True), ("stream_special", False)):
                stream = DecodeStream(skip_special_tokens=skip)
                expected[text][key] = [stream.step(oracle, i) for i in ids]
        (GOLDEN / f"{name}.oracle.json").write_text(
            json.dumps(expected, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if template:
            setattr(chat_template_utils, "datetime", _FixedDate)  # strftime_now: DATE
            chat = PreTrainedTokenizerFast(tokenizer_object=oracle, **config)
            rendered = []
            for conv in CHATS:
                try:
                    rendered.append(chat.apply_chat_template(
                        conv["messages"], tools=conv.get("tools"), tokenize=False,
                        add_generation_prompt=conv["add_generation_prompt"]))
                except jinja2.TemplateError as exc:
                    rendered.append({"error": f"{type(exc).__name__}: {exc}"})
            (GOLDEN / f"{name}.chat.json").write_text(
                json.dumps(rendered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(CASES)} golden cases to {GOLDEN.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

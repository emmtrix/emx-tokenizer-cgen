#!/usr/bin/env python3
"""Record how Hugging Face ``tokenizers`` encodes the corpus with every model.

Usage:
    pip install -e ".[oracle]"
    python tools/fetch_tokenizers.py
    python tools/record_oracle.py

Writes ``tests/data/oracle_results.json``: the ``tokenizers`` and
``transformers`` versions, the texts of ``tests/data/corpus.py``, the
conversations of ``tests/data/chat_corpus.py`` and its date and, per model, its revision, the token
ids of every text (``Tokenizer.encode(text)``: with the special tokens the
post-processor adds) and the text ``Tokenizer.decode`` makes of them, without
the special tokens (``decoded``, the default ``skip_special_tokens=True``)
and with them (``decoded_special``), and what ``DecodeStream.step`` returns
for one id after the other, ``null`` for no text yet (``stream`` without,
``stream_special`` with the special tokens), and the ids of the special
tokens: ``Tokenizer.token_to_id`` of the token every ``<role>_token`` of the
model's ``tokenizer_config.json`` names (``roles``) and the ids of the
special added tokens (``special``).  A model whose config asks for the
clean-up of ``decode`` (``clean_up_tokenization_spaces``) also gets the texts
of transformers' ``decode`` with it, forced for BPE (``decoded_cleanup``,
``decoded_special_cleanup``), for ``generate(..., clean_up_bpe=True)``.
A model with a chat template (``tokenizer_config.json`` or
``chat_template.jinja``) gets the prompt text transformers'
``apply_chat_template`` renders of every conversation of
``tests/data/chat_corpus.py`` (``chat``), ``{"error": ...}`` where the
template rejects it (``raise_exception``), ``{"unsupported": ...}`` where it
cannot render it; ``strftime_now`` returns the corpus's ``DATE``.
A model of ``tests/data/chat_models.py`` gets its revision and ``chat``
alone (``chat_models``): rendered with a stub ``tokenizer.json``
(``fetch_tokenizers.stub_tokenizer``), the special tokens of its config.
``tools/support_status.py`` checks the generator against them; neither it
nor the tests need ``tokenizers`` or ``transformers``.
"""

from __future__ import annotations

import copy
import datetime
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import jinja2
import tokenizers
import transformers
import transformers.utils.chat_template_utils as chat_template_utils
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "data"))
sys.path.insert(0, str(ROOT / "tools"))
from chat_corpus import CHATS, DATE  # noqa: E402
from corpus import TEXTS  # noqa: E402
from fetch_tokenizers import (  # noqa: E402
    CHAT_MODELS,
    config_path,
    extra_template_path,
    extra_templates,
    fetch,
    fetch_chat,
    stub_tokenizer,
    template_path,
)
from models import MODELS  # noqa: E402

OUT = ROOT / "tests" / "data" / "oracle_results.json"


TOKENIZERS_VERSION = "0.23.3"  # the "oracle" extra of pyproject.toml
TRANSFORMERS_VERSION = "5.25.1"


def stream(tok: tokenizers.Tokenizer, ids: list[int], skip: bool) -> list[str | None]:
    """DecodeStream.step of every id."""
    ds = DecodeStream(skip_special_tokens=skip)
    return [ds.step(tok, i) for i in ids]


def roles(tok: tokenizers.Tokenizer, config: dict | None) -> dict[str, int]:
    """The id of the token of every role of tokenizer_config.json."""
    out: dict[str, int] = {}
    for role in ("bos", "eos", "unk", "pad", "sep", "cls", "mask"):
        value = (config or {}).get(f"{role}_token")
        if isinstance(value, dict):
            value = value.get("content")
        i = tok.token_to_id(value) if isinstance(value, str) and value else None
        if i is not None:
            out[role] = i
    return out


class _FixedDate(datetime.datetime):
    """``datetime`` of the chat templates' ``strftime_now``: always ``DATE``
    (a keyword argument cannot replace it: transformers turns those into
    plain data)."""

    @classmethod
    def now(cls, tz=None):
        return DATE


def _in_template(exc: BaseException) -> bool:
    """Whether *exc* was raised while a Jinja template ran: a frame of its
    traceback is the template's (Jinja rewrites them to its file name,
    ``<template>`` for a template of a string)."""
    return any(frame.f_code.co_filename == "<template>"
               for frame, _ in traceback.walk_tb(exc.__traceback__))


def chat_model(model: str) -> dict[str, Any]:
    """The oracle entry of a model of ``chat_models.py``: its revision and
    the prompts of its template (ValueError without one: it is there for
    its template)."""
    rendered = chat(model)
    if rendered is None:
        raise ValueError(f"{model}: no chat template at {CHAT_MODELS[model]}")
    return {"revision": CHAT_MODELS[model], "chat": rendered}


def chat(model: str) -> list | None:
    """:func:`render_chats` of *model*'s files.  A model of
    ``chat_models.py``: with the stub tokenizer (transformers' fast
    tokenizer: its own class may need files it does not have; the special
    tokens are the config's all the same)."""
    with tempfile.TemporaryDirectory() as tmp:
        if model in CHAT_MODELS:
            fetch_chat(model)
            Path(tmp, "tokenizer.json").write_text(json.dumps(stub_tokenizer()))
        else:
            shutil.copy(fetch(model), f"{tmp}/tokenizer.json")
        if json.loads(config_path(model).read_text(encoding="utf-8")) is not None:
            shutil.copy(config_path(model), f"{tmp}/tokenizer_config.json")
        if template_path(model).read_bytes():
            shutil.copy(template_path(model), f"{tmp}/chat_template.jinja")
        for name in extra_templates(model):
            Path(tmp, "additional_chat_templates").mkdir(exist_ok=True)
            shutil.copy(extra_template_path(model, name),
                        f"{tmp}/additional_chat_templates/{name}.jinja")
        return render_chats(Path(tmp), fast=model in CHAT_MODELS)


def render_chats(directory: Path, fast: bool = False) -> list | None:
    """The prompt text of every conversation of the chat corpus of the
    tokenizer in *directory* (its ``tokenizer.json``,
    ``tokenizer_config.json``, chat templates), or ``{"error": message}``
    where the template rejects it itself (``raise_exception``),
    ``{"unsupported": message}`` where rendering fails otherwise (e.g. a
    message format the template does not expect); ``None`` without a chat
    template.  *fast*: transformers' fast tokenizer, not the config's
    class."""
    hf = (PreTrainedTokenizerFast if fast else AutoTokenizer).from_pretrained(str(directory))
    if hf is None or not hf.chat_template:
        return None
    out = []
    for conv in CHATS:
        try:
            out.append(hf.apply_chat_template(
                copy.deepcopy(conv["messages"]), tools=conv.get("tools"), tokenize=False,
                add_generation_prompt=conv["add_generation_prompt"]))
        except (jinja2.TemplateError, TypeError, ValueError, KeyError, IndexError,
                AttributeError) as exc:
            # raise_exception raises exactly TemplateError; its subclasses
            # (UndefinedError, ...) and Python's errors in the template (a
            # str and a dict added) mean the template cannot render the input.
            # Python's errors elsewhere (transformers' own) are no property
            # of the template.
            if not isinstance(exc, jinja2.TemplateError) and not _in_template(exc):
                raise
            kind = "error" if type(exc) is jinja2.TemplateError else "unsupported"
            out.append({kind: f"{type(exc).__name__}: {exc}"})
    return out


def tokenizer_entry(path: Path, config: dict | None) -> dict[str, Any]:
    """The oracle entry of the ``tokenizer.json`` at *path* (its texts of
    the corpus; *config* its ``tokenizer_config.json``) but its revision
    and chats."""
    tok = tokenizers.Tokenizer.from_file(str(path))
    ids = [tok.encode(text).ids for text in TEXTS]
    added = tok.get_added_tokens_decoder()
    entry: dict[str, Any] = {
        "ids": ids,
        "decoded": [tok.decode(i) for i in ids],
        "decoded_special": [tok.decode(i, skip_special_tokens=False) for i in ids],
        "stream": [stream(tok, i, True) for i in ids],
        "stream_special": [stream(tok, i, False) for i in ids],
        "roles": roles(tok, config),
        "special": sorted(i for i, t in added.items() if t.special),
    }
    if (config or {}).get("clean_up_tokenization_spaces") is True:
        hf = PreTrainedTokenizerFast(
            tokenizer_file=str(path), clean_up_tokenization_spaces=True,
            clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True)
        for key, skip in (("decoded_cleanup", True), ("decoded_special_cleanup", False)):
            entry[key] = [hf.decode(i, skip_special_tokens=skip) for i in ids]
    return entry


def main() -> None:
    if tokenizers.__version__ != TOKENIZERS_VERSION:
        sys.exit(f"tokenizers {TOKENIZERS_VERSION} expected, {tokenizers.__version__} installed")
    if transformers.__version__ != TRANSFORMERS_VERSION:
        sys.exit(f"transformers {TRANSFORMERS_VERSION} expected,"
                 f" {transformers.__version__} installed")
    setattr(chat_template_utils, "datetime", _FixedDate)  # strftime_now of the templates: DATE
    models: dict[str, dict[str, Any]] = {}
    for model, revision in MODELS.items():
        config = json.loads(config_path(model).read_text(encoding="utf-8"))
        models[model] = {"revision": revision, **tokenizer_entry(fetch(model), config)}
        rendered = chat(model)
        if rendered is not None:
            models[model]["chat"] = rendered
    chat_models = {model: chat_model(model) for model in CHAT_MODELS}
    result = {"tokenizers": tokenizers.__version__, "transformers": transformers.__version__,
              "texts": TEXTS, "chats": CHATS, "date": DATE.isoformat(), "models": models,
              "chat_models": chat_models}
    # One line per model and text keeps the diff of a re-recording readable.
    lines = ["{", f'  "tokenizers": {json.dumps(result["tokenizers"])},',
             f'  "transformers": {json.dumps(result["transformers"])},', '  "texts": [']
    lines += [f"    {json.dumps(t, ensure_ascii=False)}," for t in TEXTS]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ],", '  "chats": [']
    lines += [f"    {json.dumps(c, ensure_ascii=False)}," for c in CHATS]
    lines[-1] = lines[-1].rstrip(",")
    lines += ["  ],", f'  "date": {json.dumps(result["date"])},', '  "models": {']
    for i, (model, entry) in enumerate(models.items()):
        lines.append(f"    {json.dumps(model)}: {{")
        lines.append(f'      "revision": {json.dumps(entry["revision"])},')
        lines.append(f'      "roles": {json.dumps(entry["roles"])},')
        lines.append(f'      "special": {json.dumps(entry["special"])},')
        keys = [k for k in ("ids", "decoded", "decoded_special", "stream", "stream_special",
                            "decoded_cleanup", "decoded_special_cleanup", "chat") if k in entry]
        for key in keys:
            lines.append(f'      "{key}": [')
            lines += [f"        {json.dumps(x, ensure_ascii=False)}," for x in entry[key]]
            lines[-1] = lines[-1].rstrip(",")
            lines.append("      ]" + ("," if key != keys[-1] else ""))
        lines.append("    }" + ("," if i < len(models) - 1 else ""))
    lines += ["  },", '  "chat_models": {']
    for i, (model, entry) in enumerate(chat_models.items()):
        lines.append(f"    {json.dumps(model)}: {{")
        lines.append(f'      "revision": {json.dumps(entry["revision"])},')
        lines.append('      "chat": [')
        lines += [f"        {json.dumps(x, ensure_ascii=False)}," for x in entry["chat"]]
        lines[-1] = lines[-1].rstrip(",")
        lines.append("      ]")
        lines.append("    }" + ("," if i < len(chat_models) - 1 else ""))
    lines += ["  }", "}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert json.loads(OUT.read_text(encoding="utf-8")) == result


if __name__ == "__main__":
    main()

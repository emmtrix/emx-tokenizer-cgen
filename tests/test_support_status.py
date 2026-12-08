"""tools/support_status.py: its input of the generated main's chat mode, its table
of the models."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "support_status", Path(__file__).parent.parent / "tools" / "support_status.py")
assert _SPEC is not None and _SPEC.loader is not None
support_status = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(support_status)


def test_chat_input_fields():
    # tool_calls (a JSON field) as JSON (flag 1), a string field as is
    # (flag 0); a string field's value no string (the C API takes none):
    # left out, not passed as JSON (chat_set_json would refuse it).
    conv = {"add_generation_prompt": False, "messages": [
        {"role": "a", "content": None, "tool_calls": [{"id": "x"}], "name": "n", "index": 1}]}
    assert support_status.chat_input(conv, "2026-01-02") == (
        b"0 2026 1 2 1 -1\n1 -1 -1 2\na"
        b'10 13 1\ntool_calls[{"id": "x"}]'
        b"4 1 0\nnamen")


def test_model_table_results_first():
    # The results (supported, chat template, round trip, regexes) right of
    # the model, before its components: seen without scrolling.
    sections = {"normalizer": ["NFC"], "pre_tokenizer": ["ByteLevel"],
                "post_processor": [], "decoder": ["ByteLevel"]}
    row = ("org/m", "BPE", sections, 1, 2, 18, "bos; 1", "–", "✅ 7 of 7", "✅")
    assert support_status.model_table([row], 19) == [
        "| Model | Supported | Chat template | Round trip | Regexes | Type | Normalizer "
        "| Pre-tokenizer | Post-processor | Decoder | Special tokens | Clean-up |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|",
        "| org/m | ✅ | ✅ 7 of 7 | 18 of 19 | 1 of 2 | BPE | NFC | ByteLevel | – "
        "| ByteLevel | bos; 1 | – |",
    ]


def test_regressions():
    # A model supported (its chat template rendering all chats) in the
    # committed report and not any more: CI fails.  A model new, gone,
    # or newly supported is none.
    sections = {"normalizer": [], "pre_tokenizer": [], "post_processor": [], "decoder": []}

    def row(model, chat, status):
        return (model, "BPE", sections, 0, 0, 19, "–", "–", chat, status)

    old = "\n".join(["# Tokenizer support status", "", *support_status.model_table(
        [row("a/x", "✅ 7 of 7", "✅"), row("a/y", "✅ 7 of 7", "✅"),
         row("a/z", "❌ 6 of 7", "❌"), row("a/gone", "✅ 7 of 7", "✅")], 19), ""])
    new = [row("a/x", "✅ 7 of 7", "✅"), row("a/y", "❌ 6 of 7", "❌"),
           row("a/z", "✅ 7 of 7", "✅"), row("a/new", "❌ 0 of 7", "❌")]
    assert support_status.regressions(old, new) == [
        "a/y: supported ✅ → ❌", "a/y: chat template ✅ 7 of 7 → ❌ 6 of 7"]

"""tools/support_status.py's input of the generated main's chat mode."""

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

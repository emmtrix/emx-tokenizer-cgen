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



_SECTIONS = {"normalizer": [], "pre_tokenizer": [], "post_processor": [], "decoder": []}


def _row(model, chat, status):
    return (model, "BPE", _SECTIONS, 0, 0, 19, "–", "–", chat, status)


def _report(rows, texts=19, chats=7):
    # A report as main() writes it: the summary table, the model table, a
    # table after it (keys no model's).
    return "\n".join([
        "# Tokenizer support status", "",
        "| Oracle | emx-regex-cgen | Texts | Chats | Supported | Chat templates | Models |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| `tokenizers 0.23.3` | ✅ | {texts} | {chats} | 1 | 1 of 1 | 1 |", "",
        "## Models", "", *support_status.model_table(rows, texts), "",
        "## Components", "", "| Section | Type | Models |", "|---|---|---:|",
        "| a/w | ✅ | ✅ |", ""])


def test_regressions():
    # A model supported (its chat template rendering all chats) in the
    # base's report and not any more: a loss.  A model new, gone, newly
    # supported, without a chat template is none; nor a row of another table.
    old = _report([_row("a/x", "✅ 7 of 7", "✅"), _row("a/y", "✅ 7 of 7", "✅"),
                   _row("a/z", "❌ 6 of 7", "❌"), _row("a/gone", "✅ 7 of 7", "✅"),
                   _row("a/t", "–", "✅")])
    new = [_row("a/x", "✅ 7 of 7", "✅"), _row("a/y", "❌ 6 of 7", "❌"),
           _row("a/z", "✅ 7 of 7", "✅"), _row("a/new", "❌ 0 of 7", "❌"),
           _row("a/t", "–", "✅"), _row("a/w", "❌ 1 of 7", "❌")]
    assert support_status.regressions(old, new, 19, 7) == [
        "a/y: supported ✅ → ❌", "a/y: chat template ✅ 7 of 7 → ❌ 6 of 7"]
    assert support_status.regressions("", new, 19, 7) == []  # no base report


def test_regressions_of_new_data():
    # A text or a chat more (data first, AGENTS.md): the column it decides
    # not compared; the other one is.
    old = _report([_row("a/x", "✅ 7 of 7", "✅"), _row("a/y", "✅ 7 of 7", "✅")])
    new = [_row("a/x", "❌ 7 of 8", "✅"), _row("a/y", "✅ 8 of 8", "❌")]
    assert support_status.regressions(old, new, 19, 8) == ["a/y: supported ✅ → ❌"]
    assert support_status.regressions(old, new, 20, 7) == [
        "a/x: chat template ✅ 7 of 7 → ❌ 7 of 8"]


def test_regressions_columns_by_name():
    # The model table's columns found by their header (an order changed).
    old = "\n".join(["| Model | Chat template | Supported |", "|---|---|---|",
                     "| a/x | ✅ 7 of 7 | ✅ |", "",
                     "| Oracle | emx-regex-cgen | Texts | Chats |", "|---|---|---|---|",
                     "| o | ✅ | 19 | 7 |"])
    assert support_status.regressions(old, [_row("a/x", "✅ 7 of 7", "❌")], 19, 7) == [
        "a/x: supported ✅ → ❌"]


def test_base_report_of_the_merge_base(tmp_path, monkeypatch):
    # The base's report where the branch left it (git merge-base), not the
    # base's tip: support the base gained since is no loss of the branch.
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    # (a git of its own: no signing, hooks or repository of the caller's)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                        "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}",
                        *args], cwd=tmp_path, check=True, capture_output=True, env=env)

    report = tmp_path / "tests" / "data" / "support_status.md"
    report.parent.mkdir(parents=True)
    git("init", "-q", "-b", "main")
    report.write_text("then\n")
    git("add", ".")
    git("commit", "-q", "-m", "a")
    git("checkout", "-q", "-b", "pr")
    git("checkout", "-q", "main")
    report.write_text("now\n")
    git("commit", "-q", "-am", "b")
    git("checkout", "-q", "pr")
    monkeypatch.setattr(support_status, "ROOT", tmp_path)
    assert support_status.base_report("main") == "then\n"
    assert support_status.base_report("nothing") == ""


def test_chat_model_table():
    assert support_status.chat_model_table([("org/m", "✅ 7 of 7"), ("org/n", "❌ 6 of 7")]) == [
        "| Model | Chat template |", "|---|---|",
        "| org/m | ✅ 7 of 7 |", "| org/n | ❌ 6 of 7 |"]


def test_regressions_of_chat_models():
    # A model of chat_models.py (its own table): its chat template's ✅ lost.
    old = _report([_row("a/x", "✅ 7 of 7", "✅")]) + "\n".join(
        ["", "## Chat templates of further models", "",
         *support_status.chat_model_table([("c/y", "✅ 7 of 7"), ("c/z", "✅ 7 of 7")]), ""])
    new = [_row("a/x", "✅ 7 of 7", "✅")]
    assert support_status.regressions(
        old, new, 19, 7, [("c/y", "❌ 6 of 7"), ("c/z", "✅ 7 of 7")]) == [
        "c/y: chat template ✅ 7 of 7 → ❌ 6 of 7"]
    assert support_status.regressions(old, new, 19, 8, [("c/y", "❌ 6 of 8")]) == []


def test_report_text_one_blank_line():
    # A section without a table (no reasons) is followed by the next one
    # after one blank line, not two.
    assert support_status.report_text(["## A (0)", "", "", "## B", "", "x"]) == \
        "## A (0)\n\n## B\n\nx\n"

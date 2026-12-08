"""tools/record_oracle.py: the prompts of a model of chat_models.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")  # the "oracle" extra
_TOOLS = Path(__file__).parents[1] / "tools"
sys.path.insert(0, str(_TOOLS))
_SPEC = importlib.util.spec_from_file_location("record_oracle", _TOOLS / "record_oracle.py")
assert _SPEC and _SPEC.loader
record_oracle = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(record_oracle)
import fetch_tokenizers  # noqa: E402  (the module record_oracle reads paths of)


def test_chat_of_chat_model(tmp_path, monkeypatch):
    # Its config and template only (tokenizer.json: the stub): the special
    # tokens of the config, the template of the config; a conversation the
    # template rejects: {"error": ...}.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.CHAT_MODELS))
    template = ("{% if messages | length > 3 %}{{ raise_exception('long') }}{% endif %}"
                "{{ bos_token }}{% for m in messages %}{{ m.role }};{% endfor %}")
    fetch_tokenizers.config_path(model).write_text(
        json.dumps({"bos_token": "<s>", "chat_template": template}))
    fetch_tokenizers.template_path(model).write_text("")
    fetch_tokenizers.extra_list_path(model).write_text("[]")
    want = [{"error": "TemplateError: long"} if len(c["messages"]) > 3 else
            "<s>" + "".join(m["role"] + ";" for m in c["messages"])
            for c in record_oracle.CHATS]
    assert record_oracle.chat(model) == want


def test_chat_python_error(tmp_path, monkeypatch):
    # An error of Python's in the template (a str and a dict added): it
    # cannot render the conversation, as Jinja's errors other than
    # raise_exception's.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.CHAT_MODELS))
    fetch_tokenizers.config_path(model).write_text(
        json.dumps({"chat_template": "{{ 'a' + messages[0] }}"}))
    fetch_tokenizers.template_path(model).write_text("")
    fetch_tokenizers.extra_list_path(model).write_text("[]")
    assert record_oracle.chat(model)[0] == {
        "unsupported": 'TypeError: can only concatenate str (not "dict") to str'}


def test_chat_tooling_error_raises(tmp_path, monkeypatch):
    # A Python error of transformers' own (outside the template) is no
    # property of the template: it is raised, not recorded as unsupported.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.CHAT_MODELS))
    fetch_tokenizers.config_path(model).write_text(json.dumps({"chat_template": "x"}))
    fetch_tokenizers.template_path(model).write_text("")
    fetch_tokenizers.extra_list_path(model).write_text("[]")

    def broken(*args, **kwargs):
        raise ValueError("tools of the wrong format")

    monkeypatch.setattr(record_oracle.PreTrainedTokenizerFast, "apply_chat_template", broken)
    with pytest.raises(ValueError, match="wrong format"):
        record_oracle.chat(model)


def test_chat_model_without_template(tmp_path, monkeypatch):
    # A model of chat_models.py is there for its template: none at its
    # revision is an error naming it, not a "chat": null entry.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.CHAT_MODELS))
    fetch_tokenizers.config_path(model).write_text(json.dumps({"bos_token": "<s>"}))
    fetch_tokenizers.template_path(model).write_text("")
    fetch_tokenizers.extra_list_path(model).write_text("[]")
    with pytest.raises(ValueError, match=f"{model}.*no chat template"):
        record_oracle.chat_model(model)

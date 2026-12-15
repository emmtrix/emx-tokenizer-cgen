"""tools/fetch_tokenizers.py: the local cache of the pinned model files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_tokenizers", Path(__file__).parents[1] / "tools" / "fetch_tokenizers.py")
assert _SPEC and _SPEC.loader
fetch_tokenizers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_tokenizers)


def test_extra_templates_stale_cache(tmp_path, monkeypatch):
    # A cache fetched before the additional templates were listed: the error
    # names the remedy instead of a bare missing file.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.MODELS))
    with pytest.raises(RuntimeError, match="fetch_tokenizers.py"):
        fetch_tokenizers.extra_templates(model)


def test_extra_templates(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model = next(iter(fetch_tokenizers.MODELS))
    fetch_tokenizers.extra_list_path(model).write_text('["tool_use"]')
    fetch_tokenizers.extra_template_path(model, "tool_use").write_text("{{ x }}")
    assert fetch_tokenizers.extra_templates(model) == {"tool_use": "{{ x }}"}


def test_ci_fetches_before_the_tests():
    # The tests of the pinned models' files (tests/test_precompiled.py) skip
    # without them: CI downloads them before it runs the tests.
    ci = (Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml").read_text()
    assert ci.index("\n      - run: python tools/fetch_tokenizers.py\n") \
        < ci.index("\n      - run: pytest -n")


def test_fetch_chat_model(tmp_path, monkeypatch):
    # A model of chat_models.py: its config, chat template and additional
    # templates at its pinned revision, no tokenizer.json.
    monkeypatch.setattr(fetch_tokenizers, "CACHE_DIR", tmp_path)
    model, revision = next(iter(fetch_tokenizers.CHAT_MODELS.items()))
    got = []

    def get(path, missing=None):
        got.append(path)
        if path.startswith("api/"):
            return b'[{"type": "file", "path": "additional_chat_templates/tool_use.jinja"}]'
        return b"{}" if path.endswith(".json") else b"{{ x }}"

    monkeypatch.setattr(fetch_tokenizers, "_get", get)
    fetch_tokenizers.fetch_chat(model)
    assert got == [f"{model}/resolve/{revision}/tokenizer_config.json",
                   f"{model}/resolve/{revision}/chat_template.jinja",
                   f"api/models/{model}/tree/{revision}/additional_chat_templates",
                   f"{model}/resolve/{revision}/additional_chat_templates/tool_use.jinja"]
    assert fetch_tokenizers.extra_templates(model) == {"tool_use": "{{ x }}"}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        fetch_tokenizers.config_path(model).name.replace(".config.json", s)
        for s in (".config.json", ".chat.jinja", ".chat.tool_use.jinja", ".chat_extra.json"))
    assert fetch_tokenizers.config_path(model).name.endswith(f"@{revision[:12]}.config.json")


def test_models_disjoint():
    # A model is checked either with its tokenizer or for its template only.
    assert not set(fetch_tokenizers.MODELS) & set(fetch_tokenizers.CHAT_MODELS)


def test_tokenizer_path_of_chat_model():
    # A chat model has no tokenizer.json of its own: asking for it is a
    # mistake (KeyError), its template files have their paths all the same.
    model = next(iter(fetch_tokenizers.CHAT_MODELS))
    with pytest.raises(KeyError):
        fetch_tokenizers.tokenizer_path(model)
    with pytest.raises(KeyError):
        fetch_tokenizers.fetch(model)
    assert fetch_tokenizers.config_path(model).name.endswith(".config.json")


def test_stub_tokenizer():
    # The tokenizer.json of a chat model (its template checked alone): one
    # tokenizers loads and the generator supports.
    import tokenizers  # noqa: PLC0415

    from emx_tokenizer_cgen import generate  # noqa: PLC0415

    stub = fetch_tokenizers.stub_tokenizer()
    assert tokenizers.Tokenizer.from_str(json.dumps(stub)).encode("añ").ids == [97, 195, 177]
    assert "chat_render" in generate(stub, chat_template="{{ messages[0].role }}")


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b"ok"


def test_get_token(monkeypatch):
    # The token (HF_TOKEN, else huggingface_hub's) sent along, to
    # huggingface.co only (not to the host redirected to: unredirected);
    # none: no header.
    seen = []

    def urlopen(req, timeout=None):
        seen.append(req.get_header("Authorization"))
        assert "Authorization" not in req.headers  # (copied on a redirect)
        return _Resp()

    monkeypatch.setattr(fetch_tokenizers.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert fetch_tokenizers._token() == "hf_x"
    assert fetch_tokenizers._get("a/x") == b"ok"
    monkeypatch.setattr(fetch_tokenizers, "_token", lambda: None)
    assert fetch_tokenizers._get("a/x") == b"ok"
    assert seen == ["Bearer hf_x", None]


@pytest.mark.parametrize("code", [401, 403])
def test_get_refused_not_retried(monkeypatch, code):
    # Refused (no access, a gated model's terms): raised at once.
    import email.message
    import urllib.error
    calls = []

    def urlopen(req, timeout=None):
        calls.append(1)
        raise urllib.error.HTTPError("u", code, "no", email.message.Message(), None)

    monkeypatch.setattr(fetch_tokenizers.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch_tokenizers.time, "sleep", lambda s: pytest.fail("retried"))
    with pytest.raises(urllib.error.HTTPError):
        fetch_tokenizers._get("a/x")
    assert calls == [1]

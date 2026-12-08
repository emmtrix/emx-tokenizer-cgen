"""tools/fetch_tokenizers.py: the local cache of the pinned model files."""

from __future__ import annotations

import importlib.util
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

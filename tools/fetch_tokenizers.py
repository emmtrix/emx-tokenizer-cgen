#!/usr/bin/env python3
"""Download the ``tokenizer.json``, ``tokenizer_config.json``,
``chat_template.jinja`` and ``additional_chat_templates/*.jinja`` (the
template files transformers' tokenizer reads) of every model in
``tests/data/models.py`` at its pinned revision into
``tests/data/hf_tokenizers/`` (not committed); of the models of
``tests/data/chat_models.py`` (checked for their chat template only) the same
without ``tokenizer.json``.  A model without a
``tokenizer_config.json`` gets a file holding ``null``, one without a
``chat_template.jinja`` an empty file; the names of the additional templates
are listed in a JSON file (``[]``: none).

Usage:
    python tools/fetch_tokenizers.py

A file that is already there is kept: the revision is part of its name.
Files of models or revisions no longer pinned are removed.  CI caches the
directory, keyed by the model list.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "data"))
from chat_models import CHAT_MODELS  # noqa: E402
from models import MODELS  # noqa: E402

REVISIONS = {**CHAT_MODELS, **MODELS}

CACHE_DIR = ROOT / "tests" / "data" / "hf_tokenizers"


def _path(model: str, suffix: str) -> Path:
    """The local file of *model* at its pinned revision with *suffix* (the
    name may hold dots of its own: no ``with_suffix``)."""
    return CACHE_DIR / f"{model.replace('/', '__')}@{REVISIONS[model][:12]}{suffix}"


def tokenizer_path(model: str) -> Path:
    """The local file of *model*'s ``tokenizer.json`` at its pinned revision;
    a model of ``models.py`` only (KeyError otherwise)."""
    MODELS[model]
    return _path(model, ".json")


def config_path(model: str) -> Path:
    """The local file of *model*'s ``tokenizer_config.json`` (``null`` when
    the model has none) at its pinned revision."""
    return _path(model, ".config.json")


def template_path(model: str) -> Path:
    """The local file of *model*'s ``chat_template.jinja`` (empty when the
    model has none) at its pinned revision."""
    return _path(model, ".chat.jinja")


def extra_list_path(model: str) -> Path:
    """The local file listing the names of *model*'s
    ``additional_chat_templates/*.jinja`` (JSON) at its pinned revision."""
    return _path(model, ".chat_extra.json")


def extra_template_path(model: str, name: str) -> Path:
    """The local file of *model*'s ``additional_chat_templates/<name>.jinja``."""
    return _path(model, f".chat.{name}.jinja")


def extra_templates(model: str) -> dict[str, str]:
    """*model*'s additional chat templates (fetched): name, template."""
    path = extra_list_path(model)
    if not path.exists():
        raise RuntimeError(f"{path.name} missing (a cache fetched before the additional "
                           "chat templates were listed): run tools/fetch_tokenizers.py")
    names = json.loads(path.read_text(encoding="utf-8"))
    return {n: extra_template_path(model, n).read_text(encoding="utf-8") for n in names}


def fetch(model: str) -> Path:
    """Download *model*'s ``tokenizer.json``, ``tokenizer_config.json``,
    ``chat_template.jinja`` and additional chat templates; the path of the
    first."""
    path = tokenizer_path(model)
    fetch_chat(model)
    return _download(model, "tokenizer.json", path)


def fetch_chat(model: str) -> None:
    """Download *model*'s ``tokenizer_config.json``, ``chat_template.jinja``
    and additional chat templates."""
    _download(model, "tokenizer_config.json", config_path(model), missing=b"null")
    _download(model, "chat_template.jinja", template_path(model), missing=b"")
    if not extra_list_path(model).exists():
        tree = f"api/models/{model}/tree/{REVISIONS[model]}/additional_chat_templates"
        listing = json.loads(_get(tree, missing=b"[]"))
        names = sorted(f["path"].rsplit("/", 1)[1].removesuffix(".jinja") for f in listing
                       if f.get("type") == "file" and f["path"].endswith(".jinja"))
        for name in names:
            _download(model, f"additional_chat_templates/{name}.jinja",
                      extra_template_path(model, name))
        _write(extra_list_path(model), json.dumps(names).encode())


def _download(model: str, name: str, path: Path, missing: bytes | None = None) -> Path:
    if path.exists():
        return path
    _write(path, _get(f"{model}/resolve/{REVISIONS[model]}/{name}", missing))
    return path


def _write(path: Path, data: bytes) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _token() -> str | None:
    """The Hugging Face token: ``HF_TOKEN``, else the one of
    ``huggingface_hub`` (``hf auth login``), else none."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:  # (only of the oracle extra)
        return None
    return get_token()


def _get(path: str, missing: bytes | None = None) -> bytes:
    """The body of ``https://huggingface.co/<path>`` (*missing*: of a 404),
    with the token (:func:`_token`) where there is one: a gated model's
    files where its terms are accepted.  Refused (401, 403): raised at once."""
    url = f"https://huggingface.co/{path}"
    print(f"Downloading {url}", file=sys.stderr)
    token = _token()
    for attempt in range(4):  # Hugging Face answers 429 / 5xx now and then
        try:
            req = urllib.request.Request(url)
            if token:  # (to huggingface.co only: not to a host it redirects to)
                req.add_unredirected_header("Authorization", f"Bearer {token}")
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and missing is not None:
                data = missing
                break
            if attempt == 3 or exc.code in (401, 403):
                raise
            print(f"  retry after {exc}", file=sys.stderr)
            time.sleep(5 * 2**attempt)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 3:
                raise
            print(f"  retry after {exc}", file=sys.stderr)
            time.sleep(5 * 2**attempt)
    return data


def stub_tokenizer() -> dict:
    """The ``tokenizer.json`` of a model of ``chat_models.py`` (its chat
    template checked alone): byte-level BPE without merges, byte b id b."""
    b2u = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
           *range(ord("®"), ord("ÿ") + 1)]
    chars, n = {b: chr(b) for b in b2u}, 0
    for b in range(256):  # (GPT-2's bytes_to_unicode)
        if b not in chars:
            chars[b], n = chr(256 + n), n + 1
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                  "use_regex": True}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
            "normalizer": None, "pre_tokenizer": byte_level, "post_processor": None,
            "decoder": byte_level,
            "model": {"type": "BPE", "dropout": None, "unk_token": None,
                      "continuing_subword_prefix": None, "end_of_word_suffix": None,
                      "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": {chars[b]: b for b in range(256)}, "merges": []}}


def main() -> None:
    for model in MODELS:
        fetch(model)
    for model in CHAT_MODELS:
        fetch_chat(model)
    # Drop the files of revisions no longer pinned (the CI cache keeps them).
    wanted = {f(model) for model in MODELS for f in (tokenizer_path,)}
    wanted |= {f(model) for model in REVISIONS
               for f in (config_path, template_path, extra_list_path)}
    wanted |= {extra_template_path(model, name) for model in REVISIONS
               for name in extra_templates(model)}
    for path in [*CACHE_DIR.glob("*.json"), *CACHE_DIR.glob("*.jinja")]:
        if path not in wanted:
            path.unlink()


if __name__ == "__main__":
    main()

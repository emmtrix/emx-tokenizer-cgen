#!/usr/bin/env python3
"""Download the ``tokenizer.json``, ``tokenizer_config.json`` and
``chat_template.jinja`` of every model in ``tests/data/models.py`` at its
pinned revision into ``tests/data/hf_tokenizers/`` (not committed).  A model
without a ``tokenizer_config.json`` gets a file holding ``null``, one without
a ``chat_template.jinja`` an empty file.

Usage:
    python tools/fetch_tokenizers.py

A file that is already there is kept: the revision is part of its name.
Files of models or revisions no longer pinned are removed.  CI caches the
directory, keyed by the model list.
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "data"))
from models import MODELS  # noqa: E402

CACHE_DIR = ROOT / "tests" / "data" / "hf_tokenizers"


def tokenizer_path(model: str) -> Path:
    """The local file of *model*'s ``tokenizer.json`` at its pinned revision."""
    return CACHE_DIR / f"{model.replace('/', '__')}@{MODELS[model][:12]}.json"


def config_path(model: str) -> Path:
    """The local file of *model*'s ``tokenizer_config.json`` (``null`` when
    the model has none) at its pinned revision."""
    return tokenizer_path(model).with_suffix(".config.json")


def template_path(model: str) -> Path:
    """The local file of *model*'s ``chat_template.jinja`` (empty when the
    model has none) at its pinned revision."""
    return tokenizer_path(model).with_suffix(".chat.jinja")


def fetch(model: str) -> Path:
    """Download *model*'s ``tokenizer.json``, ``tokenizer_config.json`` and
    ``chat_template.jinja``; the path of the first."""
    _download(model, "tokenizer_config.json", config_path(model), missing=b"null")
    _download(model, "chat_template.jinja", template_path(model), missing=b"")
    return _download(model, "tokenizer.json", tokenizer_path(model))


def _download(model: str, name: str, path: Path, missing: bytes | None = None) -> Path:
    if path.exists():
        return path
    url = f"https://huggingface.co/{model}/resolve/{MODELS[model]}/{name}"
    print(f"Downloading {url}", file=sys.stderr)
    for attempt in range(4):  # Hugging Face answers 429 / 5xx now and then
        try:
            with urllib.request.urlopen(url, timeout=300) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and missing is not None:
                data = missing
                break
            if attempt == 3:
                raise
            print(f"  retry after {exc}", file=sys.stderr)
            time.sleep(5 * 2**attempt)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 3:
                raise
            print(f"  retry after {exc}", file=sys.stderr)
            time.sleep(5 * 2**attempt)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def main() -> None:
    for model in MODELS:
        fetch(model)
    # Drop the files of revisions no longer pinned (the CI cache keeps them).
    wanted = {f(model) for model in MODELS
              for f in (tokenizer_path, config_path, template_path)}
    for path in [*CACHE_DIR.glob("*.json"), *CACHE_DIR.glob("*.jinja")]:
        if path not in wanted:
            path.unlink()


if __name__ == "__main__":
    main()

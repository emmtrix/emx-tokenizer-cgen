#!/usr/bin/env python3
"""Download the ``tokenizer.json`` of every model in ``tests/data/models.py``
at its pinned revision into ``tests/data/hf_tokenizers/`` (not committed).

Usage:
    python tools/fetch_tokenizers.py

A file that is already there is kept: the revision is part of its name.
CI caches the directory, keyed by the model list.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "data"))
from models import MODELS  # noqa: E402

CACHE_DIR = ROOT / "tests" / "data" / "hf_tokenizers"


def tokenizer_path(model: str) -> Path:
    """The local file of *model*'s ``tokenizer.json`` at its pinned revision."""
    return CACHE_DIR / f"{model.replace('/', '__')}@{MODELS[model][:12]}.json"


def fetch(model: str) -> Path:
    path = tokenizer_path(model)
    if path.exists():
        return path
    url = f"https://huggingface.co/{model}/resolve/{MODELS[model]}/tokenizer.json"
    print(f"Downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=300) as resp:
        data = resp.read()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def main() -> None:
    for model in MODELS:
        fetch(model)


if __name__ == "__main__":
    main()

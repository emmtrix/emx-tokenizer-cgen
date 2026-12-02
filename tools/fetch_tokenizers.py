#!/usr/bin/env python3
"""Download the ``tokenizer.json`` of every model in ``tests/data/models.py``
at its pinned revision into ``tests/data/hf_tokenizers/`` (not committed).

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


def fetch(model: str) -> Path:
    path = tokenizer_path(model)
    if path.exists():
        return path
    url = f"https://huggingface.co/{model}/resolve/{MODELS[model]}/tokenizer.json"
    print(f"Downloading {url}", file=sys.stderr)
    for attempt in range(4):  # Hugging Face answers 429 / 5xx now and then
        try:
            with urllib.request.urlopen(url, timeout=300) as resp:
                data = resp.read()
            break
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
    wanted = {tokenizer_path(model) for model in MODELS}
    for path in CACHE_DIR.glob("*.json"):
        if path not in wanted:
            path.unlink()


if __name__ == "__main__":
    main()

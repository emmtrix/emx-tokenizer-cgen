"""Hugging Face ``tokenizer.json`` to C code generator.

The regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled with :mod:`emx_regex_cgen`; this package adds
everything around them.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("emx-tokenizer-cgen")
except PackageNotFoundError:  # not installed
    __version__ = "0.0.0"

__all__ = ["__version__"]

from __future__ import annotations

import emx_regex_cgen

import emx_tokenizer_cgen


def test_import() -> None:
    assert emx_tokenizer_cgen.__version__
    assert callable(emx_regex_cgen.generate)

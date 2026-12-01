# Agent Instructions

## Project Overview

**emx-tokenizer-cgen** generates C code from a Hugging Face
`tokenizer.json`.  Regex work (parsing, DFA construction, C emission of a
pattern) belongs in [emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen),
not here; this project only calls its API (`emx_regex_cgen.generate`,
scan mode for pre-tokenizer splits).

## Layout

```
src/emx_tokenizer_cgen/   # the package
tests/                    # pytest suite
```

## Checks

Before every commit:

```bash
ruff check src/ tests/      # line length 100
python -m pytest
```

## Conventions

* Python ≥ 3.10, `from __future__ import annotations` in every module.
* Tests build their own inputs (pytest fixtures); no test depends on another
  test's output.

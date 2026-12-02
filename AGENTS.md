# Agent Instructions

## Project Overview

**emx-tokenizer-cgen** generates C code from a Hugging Face
`tokenizer.json`.  Regex work (parsing, DFA construction, C emission of a
pattern) belongs in [emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen),
not here; this project only calls its API (`emx_regex_cgen.generate`,
scan mode for pre-tokenizer splits).  A new emx-regex-cgen release
can change the report: regenerate it and check its diff.

## Layout

```
src/emx_tokenizer_cgen/        # the package
tests/                         # pytest suite
tests/data/models.py           # models checked, each pinned to a revision
tests/data/corpus.py           # texts every model encodes
tests/data/oracle_results.json # token ids from `tokenizers` (record_oracle.py)
tests/data/support_status.md   # generated report (support_status.py)
tests/data/hf_tokenizers/      # downloaded tokenizer.json files, not committed
tools/fetch_tokenizers.py      # downloads them at the pinned revisions
tools/record_oracle.py         # writes oracle_results.json (needs `tokenizers`)
tools/support_status.py        # writes support_status.md
```

## Checks

Before every commit:

```bash
ruff check src/ tests/ tools/   # line length 100
python -m pytest
python tools/fetch_tokenizers.py && python tools/support_status.py
```

## Conventions

* Python ≥ 3.10, `from __future__ import annotations` in every module.
* Tests build their own inputs (pytest fixtures); no test depends on another
  test's output.

## Test first: support status

Tokenizer support is built test first, and each step shows its effect in
one generated report, `tests/data/support_status.md`: per model whether the
generated tokenizer encodes every corpus text to the oracle's token ids, the
pipeline components it uses, and why it is not supported yet.

1. **Data first, in its own PR.**  A new model goes into
   `tests/data/models.py` with its pinned revision (the commit of its HF
   repository; public models only, CI has no HF token), a new text into
   `tests/data/corpus.py`; then re-record the oracle and regenerate (needs
   network and `pip install -e ".[oracle]"`):
   ```bash
   python tools/fetch_tokenizers.py
   python tools/record_oracle.py
   python tools/support_status.py
   ```
   Never edit `oracle_results.json` by hand.
2. **Model support is tracked in the report, not in pytest.**  The corpus
   and the models are not pytest cases (no expected failures, no per-model
   tests): a change for better or worse shows in the report's diff.
   Regression tests for *features* do belong in pytest: a new component
   (a normalizer, a pre-tokenizer, a model type) or a bug fix gets focused
   tests of its semantics, with small inputs built in the test.
3. **CI keeps the report current.**  The `test` job downloads the
   `tokenizer.json` files (cached by `models.py`) and regenerates the
   report.  In a pull request it commits it to the PR branch ("Regenerate
   support status"): pull before pushing again.  On `main` the job fails
   when regenerating changes any file.  An unsupported model never fails CI.
4. **Every change regenerates the report and you must check it.**  After
   any change to `src/` or the emx-regex-cgen version, run
   `python tools/support_status.py` and read
   `git diff tests/data/support_status.md` before committing:
   - no model may go from ✅ to ❌ and no reason may get worse; if one
     does, it is a regression: fix it, do not commit the report as is;
   - every ❌ → ✅ must be one the change is meant to fix;
   - commit the regenerated report with the change; the PR description
     quotes the before/after numbers and names the models that changed.

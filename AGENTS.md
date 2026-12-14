# Agent Instructions

## Project Overview

**emx-tokenizer-cgen** generates C code from a Hugging Face
`tokenizer.json`.  Regex work (parsing, DFA construction, C emission of a
pattern) belongs in [emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen),
not here; this project only calls its API (`emx_regex_cgen.generate`,
scan mode for pre-tokenizer splits).  Its version is pinned exactly in
`pyproject.toml` (`==`); a new release is taken by raising the pin in its
own PR, as it can change the report and the goldens: regenerate both and
check their diff.  The same holds for jinja2, pinned as well: its parser
decides the whitespace of a chat template.

## Layout

```
src/emx_tokenizer_cgen/        # the package
  generator.py                 # tokenizer.json -> C (generate, UnsupportedError)
  chat/                        # chat template (Jinja) -> C, a compiler in passes:
    __init__.py                #   parse (transformers' settings), translate
    ir.py                      #   the IR: names resolved to symbols
    lower.py                   #   jinja2's syntax tree -> IR (never refuses)
    domain.py                  #   the abstract values (kinds, constant, truth, may fail)
    analyze.py                 #   abstract interpretation: a value per expression
    fold.py                    #   constant folding, dead branches removed
    emit.py                    #   IR -> the body of the C render
    runtime.py                 #   the C API around it (state, helpers)
    num_data.py                #   Unicode 15.1 spaces / digits of Python's int
    case_data.py               #   Unicode 15.1 str.upper / lower / capitalize / title
    class_data.py              #   Unicode 15.1 str.isspace / isalpha / islower / ...
    case.py                    #   those in Python (constant folding)
  nfc.py                       # NFC: Python reference and the C stage
  nfc_data.py                  # Unicode 9.0 tables (unicode_nfc.py), as tokenizers
  bert.py                      # BertNormalizer: Python reference and the C stage
  category_data.py             # character classes of Digits / Punctuation / BertNormalizer
tests/                         # pytest suite (feature tests compile with gcc)
tests/golden_cases.py          # one small tokenizer.json per feature
tests/golden/                  # its <name>.json, generated <name>.c and the
                               # ids and decoded texts of `tokenizers`
                               # (<name>.oracle.json); with a chat template
                               # the prompts of `transformers`
                               # (<name>.chat.json)
tests/test_chat_differential.py # random chat templates: the generated C
                               # against jinja2's render
tests/data/models.py           # models checked, each pinned to a revision
tests/data/chat_models.py      # models checked for their chat template only
tests/data/corpus.py           # texts every model encodes
tests/data/chat_corpus.py      # conversations every chat template renders
tests/data/oracle_results.json # ids, decoded texts and special token ids
                               # from `tokenizers`, chat prompts from
                               # `transformers` (record_oracle.py)
tests/data/support_status.md   # generated report (support_status.py)
tests/data/hf_tokenizers/      # downloaded tokenizer.json,
                               # tokenizer_config.json and
                               # chat_template.jinja files, not committed
tools/fetch_tokenizers.py      # downloads them at the pinned revisions
tools/record_oracle.py         # writes oracle_results.json (needs `tokenizers`,
                               # `transformers`: the `oracle` extra)
tools/support_status.py        # writes support_status.md (generates, compiles
                               # with gcc, checks with clang if installed,
                               # runs every model)
tools/update_golden.py         # writes tests/golden/ (the `oracle` extra)
tools/unicode_nfc.py           # writes nfc_data.py from the UCD 9.0 files
tools/unicode_categories.py    # writes category_data.py from the UCD files
tools/unicode_numbers.py       # writes chat/num_data.py (a Python of Unicode 15.1)
tools/unicode_case.py          # writes chat/case_data.py (a Python of Unicode 15.1)
tools/unicode_classes.py       # writes chat/class_data.py (a Python of Unicode 15.1)
```

## Checks

Before every commit:

```bash
ruff check src/ tests/ tools/   # line length 100
ty check                        # types (src/, tests/, tools/: pyproject.toml)
python -m pytest
python tools/fetch_tokenizers.py && python tools/support_status.py
```

A change of the generated code shows in the golden files: run
`python tools/update_golden.py` and check the diff of `tests/golden/*.c`
(CI regenerates them as well, see rule 3 of the test-first support status).
A new feature gets a golden case in `tests/golden_cases.py`; a chat-template
feature also an entry in [`docs/chat_template.md`](docs/chat_template.md)
(its section and the golden example).

## Conventions

* Python ≥ 3.10, `from __future__ import annotations` in every module.
* Tests build their own inputs (pytest fixtures); no test depends on another
  test's output.

## C code requirements

The generated code targets embedded systems without dynamic memory
management.  Every generator change keeps to these rules:

1. **Exact.**  For every model the report marks ✅, the generated
   tokenizer returns the same token ids as `tokenizers` (the oracle's
   version), special tokens included.  When it uses another algorithm than
   `tokenizers` (rule 9), the generator checks, when generating, the
   conditions under which both agree (e.g. merge ranks for BPE in rounds)
   and rejects a tokenizer.json that breaks them; the report confirms it.
2. **No dynamic memory.**  No `malloc`/`free`; recursion only where the
   template recurses (a macro calling itself), bounded (64 calls deep).
   Variable-length arrays and `alloca` (the same thing) are allowed but
   avoided where possible.  Tables are `static const` (they can live in
   flash).  No mutable static or global data: the code is reentrant and
   thread-safe.
3. **Bounded memory.**  The caller passes the input and output buffers.
   Stack use is bounded: a compile-time constant plus any variable-length
   arrays, whose size the generated code states as a function of *len*.
4. **Freestanding.**  Only `<stddef.h>`, `<stdint.h>` and `<stdbool.h>`;
   no C library calls.  The optional `main()` (for tests) may use
   `<stdio.h>`.
5. **Portable C99.**  Fixed-width integer types for tables and data
   (`size_t` and `char` in the API); compiles without warnings
   under `gcc` and `clang` with `-std=c99 -Wall -Wextra -Wshadow -pedantic -Werror`.
6. **API.**  Encoding,
   `size_t <prefix>_encode(const char *text, size_t len, uint32_t *ids, size_t cap)`:
   *text* is UTF-8 (not NUL-terminated), the return value is the number of
   ids written, or `(size_t)-1` when *cap* is too small.  *ids* is also
   the workspace (e.g. pair ranks of BPE); the generated code states the
   *cap* that always suffices, workspace included, as a function of *len*.
   Decoding,
   `size_t <prefix>_decode(const uint32_t *ids, size_t n, bool skip_special, char *text, size_t cap)`:
   the UTF-8 text of `tokenizers`' `decode` (without the special added
   tokens if *skip_special*; not NUL-terminated), the return value is its
   length, or `(size_t)-1` when *cap* is too small; the generated code
   states the *cap* that always suffices as a function of *n*.  An id
   without a token is skipped, as `tokenizers` does.  Then the clean-up of
   `transformers`' `decode` where the model's `tokenizer_config.json` asks
   for it (`clean_up_tokenization_spaces`): as transformers 5, not for BPE
   unless forced (`clean_up_bpe` of `generate` or the config's
   `clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output`;
   transformers 4 cleaned up BPE as well).  Streaming decoding,
   `size_t <prefix>_decode_step(struct <prefix>_stream *st, uint32_t id, char *text, size_t cap)`:
   the text `tokenizers`' `DecodeStream.step` returns for *id* (length 0:
   none yet), `(size_t)-1` when *cap* or the caller's id buffer in *st* is
   too small (the id is not added), `(size_t)-2` where `DecodeStream`
   fails (invalid prefix), without the clean-up (as `DecodeStream`).  The
   caller owns the state and its buffer.
   Special tokens, from the model's `tokenizer_config.json` (optional
   `config` of `generate`): `#define <PREFIX>_<ROLE>_ID` per role
   (`bos`, `eos`, `unk`, `pad`, `sep`, `cls`, `mask`) that names a token of
   the tokenizer, the id of `tokenizers`' `token_to_id`, and
   `#define <PREFIX>_ID_<NAME>` per special added token, *NAME* its ASCII
   letters and digits (`<|im_start|>` `IM_START`, `[/INST]` `END_INST`);
   the id is appended to a name already taken.
   Chat template, with `generate(..., chat_template=...)` (the model's
   template, `chat.select_template`): the caller collects the conversation
   in its buffers, `<prefix>_chat_init(st, msgs, max_msgs, text, cap)`,
   `bool <prefix>_chat_add(st, role, role_len, content, content_len,
   reasoning, reasoning_len)` (the message's `role`, `content` and
   `reasoning_content`; the strings are copied; false, the state
   unchanged, when full or at 2^16 messages; NULL: the field left out,
   as transformers drops `None` fields), sets any other field of the
   message added last, `bool <prefix>_chat_set(st, field, s, len)`
   (*field*: its name, NUL-terminated; a field the template does not read
   is ignored; false when there is no message, *field* is NULL or the
   text buffer is full), a JSON field (`tool_calls`, per the HF message
   schema: `JSON_FIELDS` in `chat/runtime.py`), `bool
   <prefix>_chat_set_json(st, field, json, len)` (the value's JSON text,
   kind 3, checked by the render as the tools' and read as a value of the
   tools; both setters false of a value for a field of the other kind, NULL
   either takes), and renders it,
   `size_t <prefix>_chat_render(st, add_generation_prompt, date, tools,
   tools_len, out, cap)` (*date*: the `struct <prefix>_date` strftime_now
   formats, NULL: none; *tools*: the JSON text of transformers' `tools`, an
   array, NULL: none): the prompt of transformers' `apply_chat_template`,
   `(size_t)-1` when *cap* (or the rest of the text buffer, scratch for the
   tools' strings with escapes and a kept `tojson`) is too small,
   `<PREFIX>_CHAT_ERROR` where the template raises an error (also
   strftime_now without a valid date, tools not JSON the render takes,
   tools passed where the template's reads of them are not translated)
   (and where a step of an int `+` / `-` leaves [-2^31 + 1, 2^31 - 1]:
   Python's ints are unbounded, checked at run time where the analysis
   cannot bound them; where `| int` of a string at run time does, or the
   float's rounding decides it).  Reflection macros (integer constants) state what
   the template reads: `<PREFIX>_CHAT_MAX_MESSAGES`, `<PREFIX>_CHAT_FIELDS(X)`
   (`X(index, "name")` per message field), `<PREFIX>_CHAT_JSON_FIELDS(X)`
   (those of them chat_set_json sets), `<PREFIX>_CHAT_NFIELDS`,
   `<PREFIX>_CHAT_FIELD_<name>` (a name that is a C identifier) and
   `<PREFIX>_CHAT_USES_TOOLS` / `_DATE` / `_GENERATION_PROMPT` (0: never read),
   `<PREFIX>_CHAT_TOOLS_REFUSED` (1: tools passed are the render's error),
   `<PREFIX>_CHAT_JSON_REFUSED` (1: a JSON field set is; `translate` tries
   tools and JSON fields, then without the JSON fields, without the tools,
   without both).
   A string the template grows in its for over the messages (a
   `namespace` attribute) is kept as references in the caller's messages
   (`r[K]` of `struct <prefix>_chat_msg`, K from the template), which the
   render writes: K references per message, so the memory grows with
   *max_msgs*, no extra buffer.
7. **Several tokenizers per translation unit.**  Every external symbol
   carries the prefix; everything else is `static`.  The macros carry it
   in upper case (`<PREFIX>_...`), so the prefixes of one translation unit
   must differ in upper case and none may be another's followed by `_ID`
   (`a`, `a_id`: `A_ID_X`).
8. **Any input is safe.**  On invalid UTF-8 the code reads and writes only
   within its buffers and terminates; the ids are then unspecified.  The
   same holds for decoding any ids.
9. **Vectorizable algorithms.**  The code is vectorized by emmtrix's own
   vectorizer, so what counts is that an algorithm *can* be vectorized,
   not whether `gcc` or `clang` auto-vectorize it today.  Plain scalar C,
   no target-specific intrinsics (SSE, NEON, ...); common compiler
   builtins (`__builtin_clz`, `__builtin_ctz`, `__builtin_popcount`, ...)
   are fine.  Hot loops are countable `for` loops over arrays.  Pick
   algorithms built from:
   - data-parallel steps over arrays: per-element table lookups (gathers),
     reductions (minimum, sum), stream compaction (prefix sums);
   - searches with a fixed trip count and no data-dependent branches
     (branchless binary search) instead of data-dependent loops;
   - flat struct-of-arrays tables, no pointer chasing (no linked lists,
     trees or heaps);
   - e.g. BPE in rounds: the rank of every adjacent pair, the minimum
     rank, merge all its occurrences, compact.

   An inherently serial step (the DFA scan of a regex) is fine where no
   data-parallel form exists; a comment in the generator says why.
10. **Scope: what a chatbot needs.**
    - encoding (rule 6);
    - decoding (rule 6), with the clean-up of
      `transformers` where the model's `tokenizer_config.json` asks for it
      (`clean_up_tokenization_spaces`);
    - streaming decoding, one id at a time as the model emits it (rule 6;
      rule 2: no static state);
    - the ids of the special tokens (BOS, EOS, chat markers) as named
      constants (rule 6);
    - the chat template (from `tokenizer_config.json` or
      `chat_template.jinja`, not `tokenizer.json`): a list of messages to
      the prompt text.  The goal is the template's Jinja translated to C
      (`chat/`), so tools and reasoning blocks work too; low priority, after encoding
      and decoding.

    No offsets.

## Test first: support status

Tokenizer support is built test first, and each step shows its effect in
one generated report, `tests/data/support_status.md`: per model whether the
generated tokenizer encodes every corpus text to the oracle's token ids, the
pipeline components it uses, and why it is not supported yet.

1. **Data first, in its own PR.**  A new model goes into
   `tests/data/models.py` with its pinned revision (the commit of its HF
   repository; public models only, CI has no HF token), a model checked
   for its chat template only into `tests/data/chat_models.py` (one per
   distinct template, none of `models.py`'s), a new text into
   `tests/data/corpus.py`, a new conversation into
   `tests/data/chat_corpus.py`; then re-record the oracle and regenerate (needs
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
3. **CI keeps the report and the goldens current.**  The `test` job
   regenerates `tests/golden/` (before pytest) and, with the
   files of `models.py` and `chat_models.py` downloaded (cached by both),
   the report.
   In a pull request it commits both to the PR branch ("Regenerate goldens
   and support status"): pull before pushing again.  On `main` the job
   fails when regenerating changes any file.  A model not supported never
   fails CI; support lost does: a model ✅ (or its chat template ✅) in the
   report of the base (`origin/main`, `--base`; where the branch left it)
   and not any more, the report committed all the same.  A column is
   compared only with as many texts (chats) as the base's: a data PR
   (rule 1) loses nothing, which is why data goes in its own PR, never
   with a change to `src/`.  A drop
   on purpose: the pull request's label `accept-regressions`
   (`--accept-regressions` locally), named in its description.
4. **Every change regenerates the report and you must check it.**  After
   any change to `src/` or the emx-regex-cgen version, run
   `python tools/support_status.py` and read
   `git diff tests/data/support_status.md` before committing:
   - no model may go from ✅ to ❌ and no reason may get worse; if one
     does, it is a regression: fix it, do not commit the report as is
     (the run fails for a ✅ lost, rule 3);
   - every ❌ → ✅ must be one the change is meant to fix;
   - commit the regenerated report with the change; the PR description
     quotes the before/after numbers and names the models that changed.

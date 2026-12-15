# emx-tokenizer-cgen

Generates portable, static C code from a Hugging Face `tokenizer.json`:
encoding, decoding (also streaming), the special token ids and the chat
template, for embedded targets without dynamic memory management.

The generated C code

- is C99 and includes only `stddef.h`, `stdint.h` and `stdbool.h`: no C
  library calls, no `malloc`;
- keeps its tables in `static const` data and writes only to buffers of
  the caller;
- has no recursion, except where a chat template's macro calls itself (at
  most 64 calls deep);
- is safe for any input ([all requirements](AGENTS.md#c-code-requirements)).

The regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled to C by
[emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen).

## Status

[`tests/data/support_status.md`](tests/data/support_status.md) checks a
pinned set of popular Hugging Face models against `tokenizers` and
`transformers`:

- encoding a text corpus to the same ids;
- decoding them to the same texts, at once and streaming;
- the special token ids;
- rendering a few conversations to the prompts of `apply_chat_template`,
  also for the chat templates of further models.

Its first table has the current numbers.  The same checks of the 500
most downloaded text-generation models, run by hand
(`tools/hf_status.py`): [docs/hf_status.md](docs/hf_status.md).  Gated
models are checked with a Hugging Face token (`HF_TOKEN`, else the one
of `hf auth login`) where their terms are accepted.

### Tokenizer

| Part | Supported | Not yet |
|---|---|---|
| Model | BPE: byte-level (GPT-2 style), over characters with byte fallback (Llama-2 style), `ignore_merges`; WordPiece (BERT); Unigram (SentencePiece; byte fallback) | Unigram with `BertNormalizer`, with `Replace` of one character by a string / `Prepend` and pre-tokenizer splits (other than a `Split` the normalizer makes never match), or `Metaspace` without `split` |
| Normalizer | NFC, NFKC, NFD, NFKD (adjacent forms one: compatibility if one is, composed if the last is; byte-level BPE; Unigram: a stage, also in a `Sequence` with `Replace` / `Prepend`, in its order), `Replace`, `Prepend` (with Unigram, or with normalized added tokens, both a stage before the model; a normalized added token matches the normalized text by its normalized content), `Replace` of a regex, or of a string other than one character or by nothing (as a regex of it) (Unigram: a stage before the model, Oniguruma's matches), `BertNormalizer` (alone), `Precompiled` (per grapheme as tokenizers, Unicode 17.0; Unigram, byte-level BPE, WordPiece; a stage in the `Sequence`'s order), `StripAccents` (the marks Mn, Mc, Me of Unicode 9.0 dropped; byte-level BPE and Unigram, a stage in the `Sequence`'s order) | `Precompiled` with BPE over characters, or twice; `Replace` of a regex (or of such a string) with other models, after a `Replace` of a string or `Prepend`, or with normalized added tokens; NFC / NFKC / NFD / NFKD and `StripAccents` with WordPiece or BPE over characters; in a `Sequence` a Unicode form, `StripAccents` or `Replace` of a character / `Prepend` apart (twice with another normalizer between) |
| Pre-tokenizer | `ByteLevel`, `Split`, `Digits`, `Punctuation`, `Metaspace`, `BertPreTokenizer`, `WhitespaceSplit`; `Metaspace` with `split` (Unigram, last, prepend_scheme always / never) | `Metaspace` with `split` for BPE / WordPiece, before other pre-tokenizers or with prepend_scheme first |
| Added tokens | special and normalized, `lstrip` / `rstrip` | |
| Post-processor | the special tokens of `TemplateProcessing`, `RobertaProcessing`, `BertProcessing` | |
| Truncation, padding | of `encode` (one text): `truncation` (`LongestFirst`, `OnlyFirst`; `direction`), `padding` (`Fixed`, `pad_to_multiple_of`; `direction`) | `OnlySecond`; a `stride` >= `max_length` less the special tokens |
| Decoder | `ByteLevel`; `Replace`, `ByteFallback`, `Fuse`, `Strip` (SentencePiece; `Replace` of a string or a literal regex, after `ByteFallback` of a character by a string not longer, after `Fuse` of a character at the start of the text by nothing, e.g. llm-jp's `(?<!\n)^ `); `WordPiece` (with its `cleanup`); `Metaspace` (alone); none; transformers' clean-up (`clean_up_tokenization_spaces`, for BPE only with `clean_up_bpe=True`) | `Metaspace` in a `Sequence`; `Replace` of another regex, after `Fuse` of anything else |
| Special tokens | a constant per role of `tokenizer_config.json` (BOS, EOS, UNK, PAD, ...) and per special added token | |

### Chat template

The chat template is translated from Jinja to C.  The render follows
jinja2 as `apply_chat_template` runs it, including where it fails.  It
covers the message fields, the tools and JSON fields such as
`tool_calls` (read in place), `for`, `if`, `set`, macros (also recursive
ones), namespaces, lists and dicts built at render time, and the common
filters, tests and string methods.  What is translated, and what is not,
is listed in [docs/chat_template.md](docs/chat_template.md).

## Usage

```bash
pip install emx-tokenizer-cgen
```

```python
import json
from emx_tokenizer_cgen import UnsupportedError, generate
from emx_tokenizer_cgen.chat import select_template

with open("tokenizer.json", encoding="utf-8") as f:
    tokenizer = json.load(f)
try:  # optional: the roles of the special tokens, the chat template
    with open("tokenizer_config.json", encoding="utf-8") as f:
        config = json.load(f)
except FileNotFoundError:
    config = None
template = select_template(config, None)  # or the text of chat_template.jinja

try:
    c_source = generate(tokenizer, prefix="tok", config=config, chat_template=template)
except UnsupportedError as e:  # a feature not supported yet
    print(e)
    if not str(e).startswith("chat template:"):
        raise
    c_source = generate(tokenizer, prefix="tok", config=config)  # without the chat API
```

`config` (optional) names the roles of the special tokens and asks for the
clean-up of `decode`; `chat_template` (optional) adds the chat API.
`select_template` picks the template as transformers does: of named ones
`default`; with `tool_use` too, both in one, rendering `tool_use` where the
tools are passed (not NULL), else `default` (none: the render fails).  Every
symbol of the generated code starts with the prefix; only the API below is
external.

## C API

```c
/* Text to token ids; cap >= len always suffices. */
size_t tok_encode(const char *text, size_t len, uint32_t *ids, size_t cap);

/* Token ids to UTF-8 text, like tokenizers' decode. */
size_t tok_decode(const uint32_t *ids, size_t n, bool skip_special, char *text, size_t cap);

/* Streaming, like DecodeStream: adds one id, writes the new text. */
size_t tok_decode_step(struct tok_stream *st, uint32_t id, char *text, size_t cap);

/* Special token ids. */
#define TOK_BOS_ID 128000u          /* per role of tokenizer_config.json */
#define TOK_ID_IM_START 151644u     /* per special added token (<|im_start|>) */

/* Chat template: a conversation in the caller's buffers, rendered to a prompt. */
void tok_chat_init(struct tok_chat *st, struct tok_chat_msg *msgs, size_t max_msgs,
                   char *text, size_t cap);
bool tok_chat_add(struct tok_chat *st, const char *role, size_t role_len,
                  const char *content, size_t content_len,
                  const char *reasoning, size_t reasoning_len);  /* reasoning_content */
bool tok_chat_set(struct tok_chat *st, const char *field,  /* of the last message */
                  const char *s, size_t len);              /* e.g. "thinking", "name" */
bool tok_chat_set_json(struct tok_chat *st, const char *field,  /* "tool_calls" */
                       const char *json, size_t len);           /* its JSON text */
size_t tok_chat_render(struct tok_chat *st, bool add_generation_prompt,
                       const struct tok_date *date,  /* strftime_now's; NULL: none */
                       const char *tools, size_t tools_len,  /* JSON array; NULL: none */
                       char *out, size_t cap);
```

Return values:

- The `size_t` functions return `(size_t)-1` when a buffer of the caller is
  too small (the render's output buffer also holds a set block's output of
  statements while it runs).
- `tok_chat_add` returns false when the conversation is full or holds 2^16
  messages (`NULL`: the field is left out).
- `tok_chat_set` sets another field of the message added last (a field the
  template does not read: ignored); it returns false when there is no
  message or the text buffer is full.
- `tok_chat_set_json` sets a JSON field (`tool_calls`, as the HF message
  schema has it) to a JSON value, read as the tools are (its text checked
  by the render as the tools'), likewise.  Both return false of a value for
  a field of the other kind; NULL, left out, either takes.
- `tok_chat_render` returns `TOK_CHAT_ERROR` where the template raises an
  error, also where it calls `strftime_now` without a valid date (`struct
  tok_date {int year, month, day;}`, year 1..9999) and where *tools* is
  not JSON it takes (an array, at most 64 containers deep, numbers without
  an exponent).

Each function's comment in the generated code states its exact contract
(the sizes that always suffice, the other error returns).

For a driver generic over templates, the generated code states what its
template reads, as integer constants (usable in `#if`):

- `TOK_CHAT_MAX_MESSAGES`;
- the message fields as an X macro `TOK_CHAT_FIELDS(X)` (`X(index,
  "name")` each: `tok_chat_add`'s three first, then those `tok_chat_set`
  and `tok_chat_set_json` set), their count `TOK_CHAT_NFIELDS`, and per
  name that is a C identifier `TOK_CHAT_FIELD_<name>` (its index);
- the JSON fields among them, `TOK_CHAT_JSON_FIELDS(X)`
  (`tok_chat_set_json`'s);
- `TOK_CHAT_USES_TOOLS`, `TOK_CHAT_USES_DATE` (`strftime_now`),
  `TOK_CHAT_USES_GENERATION_PROMPT`: 1 when the render may read it, 0 when
  never;
- `TOK_CHAT_TOOLS_REFUSED`: 1 when the template's reads of the tools were
  not translated (tools passed: `TOK_CHAT_ERROR`); likewise
  `TOK_CHAT_JSON_REFUSED` of the JSON fields (one set by
  `tok_chat_set_json`: `TOK_CHAT_ERROR`).

Example:

```c
uint32_t buf[64];
struct tok_stream stream = {buf, 64, 0, 0, true};  /* skip_special: true */

struct tok_chat_msg msgs[8];
char text[4096], prompt[8192];
struct tok_chat chat;
struct tok_date today = {2026, 1, 2};
size_t n;
tok_chat_init(&chat, msgs, 8, text, sizeof text);
tok_chat_add(&chat, "user", 4, "Hi", 2, NULL, 0);  /* no reasoning_content */
tok_chat_set(&chat, "name", "Ann", 3);              /* a field of that message */
tok_chat_add(&chat, "assistant", 9, NULL, 0, NULL, 0);
tok_chat_set_json(&chat, "tool_calls", "[]", 2);    /* a JSON field */
n = tok_chat_render(&chat, true, &today, NULL, 0,  /* add_generation_prompt, no tools */
                    prompt, sizeof prompt);
```

## Examples

The generated code for one small `tokenizer.json` per feature (golden
files, checked by `tests/test_golden.py`, rewritten by
`tools/update_golden.py`); each also encodes a few texts to the ids of
`tokenizers` and decodes them to its texts, at once and streaming
(`tests/golden/<name>.oracle.json`):

| Feature | tokenizer.json | Generated C |
|---|---|---|
| Byte-level BPE with the GPT-2 regex of ByteLevel (use_regex); decoder ByteLevel | [byte_level_bpe.json](tests/golden/byte_level_bpe.json) | [byte_level_bpe.c](tests/golden/byte_level_bpe.c) |
| ignore_merges: a word in the vocabulary is one token | [ignore_merges.json](tests/golden/ignore_merges.json) | [ignore_merges.c](tests/golden/ignore_merges.c) |
| Split before ByteLevel (regex, Isolated) | [split.json](tests/golden/split.json) | [split.c](tests/golden/split.c) |
| Digits (individual_digits) before ByteLevel | [digits.json](tests/golden/digits.json) | [digits.c](tests/golden/digits.c) |
| Punctuation (Isolated) before ByteLevel | [punctuation.json](tests/golden/punctuation.json) | [punctuation.c](tests/golden/punctuation.c) |
| A Split after ByteLevel, compiled over bytes | [split_after_byte_level.json](tests/golden/split_after_byte_level.json) | [split_after_byte_level.c](tests/golden/split_after_byte_level.c) |
| Added tokens: special (not normalized, lstrip / rstrip) and normalized | [added_tokens.json](tests/golden/added_tokens.json) | [added_tokens.c](tests/golden/added_tokens.c) |
| The NFC normalizer (Unicode 9.0 tables) | [nfc.json](tests/golden/nfc.json) | [nfc.c](tests/golden/nfc.c) |
| The NFKC normalizer (Unicode 9.0 tables, compatibility decompositions) | [nfkc.json](tests/golden/nfkc.json) | [nfkc.c](tests/golden/nfkc.c) |
| The NFKD normalizer (Unicode 9.0 tables, compatibility decompositions, no composition) | [nfkd.json](tests/golden/nfkd.json) | [nfkd.c](tests/golden/nfkd.c) |
| xlnet's NFKD, then StripAccents (the marks Mn, Mc, Me of Unicode 9.0 dropped) | [nfkd_strip_accents.json](tests/golden/nfkd_strip_accents.json) | [nfkd_strip_accents.c](tests/golden/nfkd_strip_accents.c) |
| TemplateProcessing: `<s> $A </s>`; special token constants with the roles of a tokenizer_config.json | [template_processing.json](tests/golden/template_processing.json) | [template_processing.c](tests/golden/template_processing.c) |
| truncation (max_length 6 less the 2 special tokens, the first ids) and padding (Fixed 5, to a multiple of 3: 6, in front) of encode; post-processor as template_processing | [truncation_padding.json](tests/golden/truncation_padding.json) | [truncation_padding.c](tests/golden/truncation_padding.c) |
| BPE over characters: a character without a token is dropped; no decoder: the tokens joined by ' ' | [char_bpe.json](tests/golden/char_bpe.json) | [char_bpe.c](tests/golden/char_bpe.c) |
| BPE over characters with byte_fallback and a fused unknown token; decoders ByteFallback, Fuse | [char_byte_fallback.json](tests/golden/char_byte_fallback.json) | [char_byte_fallback.c](tests/golden/char_byte_fallback.c) |
| gemma: Replace ' ' by U+2581; the Split at ' ' never matches and is left out; decoders Replace, ByteFallback, Fuse | [char_replace_split.json](tests/golden/char_replace_split.json) | [char_replace_split.c](tests/golden/char_replace_split.c) |
| Phi-3: Prepend U+2581 to every segment, Replace ' ' by U+2581; decoders Replace, ByteFallback, Fuse, Strip | [char_prepend.json](tests/golden/char_prepend.json) | [char_prepend.c](tests/golden/char_prepend.c) |
| H4 tiny-random Llama: Prepend U+2581, Replace ' ' by U+2581 (a stage before the model: each part between the added tokens), <s> a normalized added token | [char_prepend_added.json](tests/golden/char_prepend_added.json) | [char_prepend_added.c](tests/golden/char_prepend_added.c) |
| Mistral-7B: Metaspace (prepend_scheme first, split false), byte fallback, fused unk; decoders Replace, ByteFallback, Fuse, Strip | [metaspace.json](tests/golden/metaspace.json) | [metaspace.c](tests/golden/metaspace.c) |
| WordPiece (BERT): greedy longest match, "##" pieces, [UNK] for a word without a match or of more than 5 characters; BertPreTokenizer; decoder WordPiece (cleanup) | [wordpiece.json](tests/golden/wordpiece.json) | [wordpiece.c](tests/golden/wordpiece.c) |
| Unigram (SentencePiece): the best path by the sum of the scores (ties: the first), unknown characters fused, byte fallback (the emoji: no byte tokens, unknown); decoders ByteFallback, Fuse | [unigram.json](tests/golden/unigram.json) | [unigram.c](tests/golden/unigram.c) |
| Unigram with the normalizers Prepend U+2581 and Replace ' ' by U+2581 (as a stage before the model: each part between the added tokens), <m> a normalized added token | [unigram_replace.json](tests/golden/unigram_replace.json) | [unigram_replace.c](tests/golden/unigram_replace.c) |
| Unigram with the normalizers NFKC, then Prepend U+2581 and Replace ' ' by U+2581 (stages before the model, in their order), <m> a normalized added token | [unigram_nfkc.json](tests/golden/unigram_nfkc.json) | [unigram_nfkc.c](tests/golden/unigram_nfkc.c) |
| xlnet: Unigram with the normalizers Replace of strings ("'m" by ``, "' b" by '', then (xlnet's) `` and '' by ", ' ,' by ',', ' !' by nothing; as a regex of the string: a stage before the model) | [unigram_replace_string.json](tests/golden/unigram_replace_string.json) | [unigram_replace_string.c](tests/golden/unigram_replace_string.c) |
| llm-jp-4: Unigram with the normalizers Replace of the regex (?<!\n)^ by U+2581 (the start of each part between the added tokens) and of ' ' by U+2581, as stages before the model; decoders ByteFallback, Replace U+2581 by ' ' (also of a run's text), Fuse, Replace of (?<!\n)^ ' ' by nothing (a ' ' at the start of the text) | [unigram_replace_regex.json](tests/golden/unigram_replace_regex.json) | [unigram_replace_regex.c](tests/golden/unigram_replace_regex.c) |
| WhitespaceSplit: white space (Rust's char::is_whitespace) removed; Unigram | [whitespace_split.json](tests/golden/whitespace_split.json) | [whitespace_split.c](tests/golden/whitespace_split.c) |
| t5-base's pre-tokenizer: WhitespaceSplit, then Metaspace (add_prefix_space, split: U+2581 in front of every word); Unigram | [metaspace_split.json](tests/golden/metaspace_split.json) | [metaspace_split.c](tests/golden/metaspace_split.c) |
| t5-base's decoder Metaspace (add_prefix_space): U+2581 becomes ' ', the first token drops it; pre-tokenizer as metaspace_split | [metaspace_decoder.json](tests/golden/metaspace_decoder.json) | [metaspace_decoder.c](tests/golden/metaspace_decoder.c) |
| t5-base's normalizer Precompiled (a charsmap of a few keys) per grapheme: e + U+0301 composed, U+00B2 to 2, ',' dropped, b to B (the key bc spans two graphemes: never applies); pre-tokenizer and decoder as metaspace_decoder | [precompiled.json](tests/golden/precompiled.json) | [precompiled.c](tests/golden/precompiled.c) |
| xlnet's normalizers: Replace of `` and '' by ", NFKD, StripAccents, then Precompiled (a charsmap of a few keys), each a stage before the model in its order; pre-tokenizer as metaspace_decoder | [precompiled_sequence.json](tests/golden/precompiled_sequence.json) | [precompiled_sequence.c](tests/golden/precompiled_sequence.c) |
| bert-base-uncased: BertNormalizer (clean_text, CJK, strip_accents, lowercase), BertProcessing [CLS] $A [SEP], transformers' clean-up | [bert.json](tests/golden/bert.json) | [bert.c](tests/golden/bert.c) |
| Chat template (the config's, in [golden_cases.py](tests/golden_cases.py); prompts: [chat_template.chat.json](tests/golden/chat_template.chat.json)): one case per feature, listed in [docs/chat_template.md](docs/chat_template.md#golden-example) | [chat_template.json](tests/golden/chat_template.json) | [chat_template.c](tests/golden/chat_template.c) |
| Named chat templates (the config's `default` and `tool_use`, in [golden_cases.py](tests/golden_cases.py); prompts: [chat_tool_use.chat.json](tests/golden/chat_tool_use.chat.json)): tool_use rendered where the tools are passed (also `[]`), each with its own whitespace (a first new line, blanks before the end, one trailing new line dropped), a macro of the same name in both | [chat_tool_use.json](tests/golden/chat_tool_use.json) | [chat_tool_use.c](tests/golden/chat_tool_use.c) |

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,oracle]"
.venv/bin/ruff check src/ tests/ tools/
.venv/bin/ty check                           # type check (configured in pyproject.toml)
.venv/bin/python -m pytest
.venv/bin/python tools/fetch_tokenizers.py    # ~300 MB, pinned revisions (+ configs, chat templates)
.venv/bin/python tools/support_status.py      # tests/data/support_status.md
.venv/bin/python tools/update_golden.py       # tests/golden/; review the diff
.venv/bin/python tools/hf_status.py          # docs/hf_status.md (by hand; ~3 GB cache)
```

How features are added (test first, data first, the report) and the rules
for the generated C code: [AGENTS.md](AGENTS.md).

## License

MIT, see [LICENSE](LICENSE).

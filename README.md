# emx-tokenizer-cgen

Generates portable, static C code from a Hugging Face `tokenizer.json`, for
embedded targets without dynamic memory management
([requirements](AGENTS.md#c-code-requirements)).

The regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled to C by
[emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen); this project
handles everything else in `tokenizer.json`: pre-tokenizer and normalizer
pipelines, the vocabulary and the model (BPE, WordPiece, Unigram).

Status: encoding with BPE, byte-level (GPT-2 style) or over characters with
byte fallback (Llama-2 style), the NFC, `Replace` and `Prepend` normalizers,
`Split`, `Digits`, `Punctuation`, `ByteLevel` and `Metaspace` pre-tokenizers, added tokens and the
special tokens of the `TemplateProcessing`, `RobertaProcessing` and
`BertProcessing` post-processors; decoding, at once or streaming (as
`DecodeStream`), with the `ByteLevel` decoder, the SentencePiece chain
(`Replace`, `ByteFallback`, `Fuse`, `Strip`) or none, and the clean-up of
`transformers`' `decode` (`clean_up_tokenization_spaces`, for BPE only on
request: `clean_up_bpe=True`); the ids of the special
tokens as named constants (the roles BOS, EOS, ... of the model's
`tokenizer_config.json` and every special added token); the chat template
(Jinja to C; so far `for` over the messages, `if`, comparisons, `+` of
strings (also into a variable, as its parts: no memory of its own) and
ints, `loop`, the special tokens, `raise_exception`, `set` with Jinja's
scoping, `messages[k]`, `messages[k:]`, `messages | length`; no tools:
`tools` is none, the other message fields undefined, the branches that
rules out are left out).  [`tests/data/support_status.md`](tests/data/support_status.md)
tracks, per model of a pinned set of popular Hugging Face models, whether
the generated tokenizer encodes a text corpus to the same token ids as
`tokenizers` and decodes them to the same texts (also streaming), whether
its special token constants are those ids, and which pipeline components each model needs;
and whether its chat template renders a few conversations to the prompts of
transformers' `apply_chat_template`.

```python
import json
from emx_tokenizer_cgen import generate

with open("tokenizer.json", encoding="utf-8") as f:
    tokenizer = json.load(f)
try:  # optional: the roles of the special tokens (BOS, EOS, ...)
    with open("tokenizer_config.json", encoding="utf-8") as f:
        config = json.load(f)
except FileNotFoundError:
    config = None
c_source = generate(tokenizer, prefix="tok", config=config)
# With the chat template (UnsupportedError: not translatable yet):
# from emx_tokenizer_cgen.chat import select_template
# generate(..., chat_template=select_template(config, chat_template_jinja_text))
# size_t tok_encode(const char *text, size_t len, uint32_t *ids, size_t cap);
# size_t tok_decode(const uint32_t *ids, size_t n, bool skip_special, char *text, size_t cap);
# size_t tok_decode_step(struct tok_stream *st, uint32_t id, char *text, size_t cap);
# struct tok_stream (defined in the generated code, part of the API) is the
# state of a stream: {ids, cap, n, pi, skip_special}, ids a buffer of cap ids.
# #define TOK_BOS_ID 128000u      per role of tokenizer_config.json (bos, eos,
#                                 unk, pad, sep, cls, mask) that names a token
# #define TOK_ID_IM_START 151644u per special added token (<|im_start|>)
# Chat template: tok_chat_init(&st, msgs, max_msgs, text, cap);
# tok_chat_add(&st, "user", 4, "Hi", 2);  (false when full; NULL: no field)
# size_t tok_chat_render(&st, add_generation_prompt, out, cap);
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
| TemplateProcessing: `<s> $A </s>`; special token constants with the roles of a tokenizer_config.json | [template_processing.json](tests/golden/template_processing.json) | [template_processing.c](tests/golden/template_processing.c) |
| BPE over characters: a character without a token is dropped; no decoder: the tokens joined by ' ' | [char_bpe.json](tests/golden/char_bpe.json) | [char_bpe.c](tests/golden/char_bpe.c) |
| BPE over characters with byte_fallback and a fused unknown token; decoders ByteFallback, Fuse | [char_byte_fallback.json](tests/golden/char_byte_fallback.json) | [char_byte_fallback.c](tests/golden/char_byte_fallback.c) |
| gemma: Replace ' ' by U+2581; the Split at ' ' never matches and is left out; decoders Replace, ByteFallback, Fuse | [char_replace_split.json](tests/golden/char_replace_split.json) | [char_replace_split.c](tests/golden/char_replace_split.c) |
| Phi-3: Prepend U+2581 to every segment, Replace ' ' by U+2581; decoders Replace, ByteFallback, Fuse, Strip | [char_prepend.json](tests/golden/char_prepend.json) | [char_prepend.c](tests/golden/char_prepend.c) |
| Mistral-7B: Metaspace (prepend_scheme first, split false), byte fallback, fused unk; decoders Replace, ByteFallback, Fuse, Strip | [metaspace.json](tests/golden/metaspace.json) | [metaspace.c](tests/golden/metaspace.c) |
| Chat template (the config's, in [golden_cases.py](tests/golden_cases.py); prompts: [chat_template.chat.json](tests/golden/chat_template.chat.json)): for over the messages, if / elif / else, ==, !=, and, or, not, + of strings, loop.first / last / index0, is defined, bos_token / eos_token, add_generation_prompt, raise_exception, set (in if / else, in the for body; of a + b), messages[0] / [-1] / [1:] / [loop.index0 - 1], messages \| length, tools (none, its branch left out) | [chat_template.json](tests/golden/chat_template.json) | [chat_template.c](tests/golden/chat_template.c) |

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check src/ tests/
.venv/bin/python -m pytest
.venv/bin/python tools/fetch_tokenizers.py    # ~300 MB, pinned revisions (+ configs, chat templates)
.venv/bin/python tools/support_status.py      # tests/data/support_status.md
.venv/bin/python tools/update_golden.py       # tests/golden/, needs `tokenizers`; review the diff
```

How the report is built and checked: [AGENTS.md](AGENTS.md#test-first-support-status).

## License

MIT, see [LICENSE](LICENSE).

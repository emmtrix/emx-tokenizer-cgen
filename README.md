# emx-tokenizer-cgen

Generates portable, static C code from a Hugging Face `tokenizer.json`:
encoding, decoding (also streaming), the special token ids and the chat
template, for embedded targets without dynamic memory management.

The generated C code is C99, has no `malloc`, no recursion but where the
template recurses (a macro calling itself: at most 64 calls deep, a call
as a value counting 8) and no C library calls (only `stddef.h`, `stdint.h`, `stdbool.h`), keeps its tables
in `static const` data, writes to buffers of the caller and is safe for
any input ([all requirements](AGENTS.md#c-code-requirements)).  The
regular expressions of a tokenizer (pre-tokenizer splits, normalizer
replacements) are compiled to C by
[emx-regex-cgen](https://github.com/emmtrix/emx-regex-cgen).

## Status

[`tests/data/support_status.md`](tests/data/support_status.md) checks a
pinned set of popular Hugging Face models against `tokenizers` and
`transformers`: encoding a text corpus to the same ids, decoding them to the
same texts (at once and streaming), the special token ids, and rendering a
few conversations to the prompts of `apply_chat_template`; its first
table has the current numbers.

| Part | Supported | Not yet |
|---|---|---|
| Model | BPE: byte-level (GPT-2 style), over characters with byte fallback (Llama-2 style), `ignore_merges`; WordPiece (BERT); Unigram (SentencePiece; byte fallback) | Unigram with NFC, `Replace`, `Prepend` or `BertNormalizer`, or `Metaspace` without `split` |
| Normalizer | NFC, `Replace`, `Prepend`, `BertNormalizer` (alone), `Precompiled` (alone; per grapheme as tokenizers, Unicode 17.0) | `Precompiled` with BPE over characters or with other normalizers |
| Pre-tokenizer | `ByteLevel`, `Split`, `Digits`, `Punctuation`, `Metaspace`, `BertPreTokenizer`, `WhitespaceSplit`; `Metaspace` with `split` (Unigram, last, prepend_scheme always / never) | `Metaspace` with `split` for BPE / WordPiece, before other pre-tokenizers or with prepend_scheme first |
| Added tokens | special and normalized, `lstrip` / `rstrip` | |
| Post-processor | the special tokens of `TemplateProcessing`, `RobertaProcessing`, `BertProcessing` | |
| Decoder | `ByteLevel`; `Replace`, `ByteFallback`, `Fuse`, `Strip` (SentencePiece); `WordPiece` (with its `cleanup`); `Metaspace` (alone); none; transformers' clean-up (`clean_up_tokenization_spaces`, for BPE only with `clean_up_bpe=True`) | `Metaspace` in a `Sequence` |
| Special tokens | a constant per role of `tokenizer_config.json` (BOS, EOS, UNK, PAD, ...) and per special added token | |
| Chat template | Jinja to C: the message fields `role`, `content`, `reasoning_content`; `for` over the messages, `for` over `range(...)` (ints, also values of the tools as Python's int; a constant step; more than 100000 items: the render fails), `for ... if` (a test of the item and the outer scope: `loop` counting the items it passes), a `for` over `x \| selectattr(attr, test, args)` / `rejectattr` (as `for ... if` of the test of the item's `attr`: Jinja's getitem per part of the path; of none, of a false value of the tools (`0`, `false`, `""`, `[]`) no items; of a template's int or bool not translated), tests of a comparison (`eq` / `equalto` / `==`, `ne`, `lt`, `le`, `gt`, `ge` and their aliases, `in`: as the comparison), `if` (a test narrowing what its branches know of a variable, a message's field, also of `a if c else b` (a `get`): as of either branch where c holds), comparisons (`in` / `not in` of a list or tuple of constants: `==` of each; `==` / `!=` of two messages: the same one equal, differing in a string field the template reads (or in one set or not) not equal, else the render fails (a field the C API drops, a JSON field's value)), `and` / `or` / `not` and `a if c else b` (of operands of one kind, of strings and values: the operand, a value; of other kinds (strings, ints also maybe undefined, bools) the operand as a value, of ints and ints maybe undefined such an int), `+` of strings and ints (an int with a count or a checked operation in it: its decimal once, in scratch; `+` / `-` of a value of the tools (also maybe none or undefined: a `get`, a conditional) and an int: Python's int of an int or a bool; of a decimal or an int beyond 32 bits the render fails; `+` of values of the tools (also maybe ints, bools, none: of a conditional, a `get`): Python's by their kinds, of numbers as there), `*` of ints (also of a value of the tools as for `+`; beyond 32 bits, of a value of the tools a string or list repetition the render fails; of a template string not translated), a bool in int arithmetic (`+`, `-`, `*`, `%`, unary `-`): Python's int 1 / 0, `loop` (of a for over the messages also `previtem` / `nextitem`: the message before / after, undefined at the first / last; of a `for ... if` the item it passed before, `nextitem` not translated), the special tokens, `raise_exception`, `set` (Jinja's scoping; an int set in a branch undefined where unset), `set x` ... `endset` (the body's output, as a macro's without parameters called there: its sets end with it; a body of `for`s, namespace attribute sets (also `set x = f(...)` of such a macro): run in place, its output in the rest of the output buffer (too small: the render returns (size_t)-1), then in scratch; with a filter, leaving its loop (`break`, `continue`) not translated), `is number` (an int, a bool; of a value of the tools a number, a bool), `messages[k]` (k an int, < 0 from the end, a bool as 0 / 1, undefined: an undefined message), `messages[k:]` (k as there, undefined: the render fails; also of a slice of them), a list or tuple of constants indexed (`[c, ...][i]`: i evaluated once (but a string of parts), Python's index of an int or a bool, else undefined; ints: of an index the analysis bounds to the list), `messages \| length`, `\| length` of a string (its code points; of `a ~ b` the whole string, in scratch), `\| string` and `~` (of an int: a constant only; of a value of the tools or of operands of different kinds: Python's `str`, a number as Python prints it, `True`, `False`, `None`; of an array, an object, a list or dict built at render time Python's `repr` (also written, joined; printable as `str.isprintable` of the generating Python says)), `\| default` / `\| d` (`x if x is defined else d`, with a constant `boolean` true `x if x else d`; d evaluated as Jinja does), `\| safe` (a Markup of the string: written, `~`, compared, joined as it), `\| upper` (Python's `str.upper` of the string of it (as `\| string`): the full case mapping of Unicode 15.1, e.g. `ß` to `SS`, in scratch), `\| lower` (Python's `str.lower` as there: e.g. `İ` to `i̇`, a capital sigma final (a cased letter before it, none after it, case-ignorable ones skipped) `ς`), `\| capitalize` (Python's `str.capitalize` as there: the first code point's title case, e.g. `ǆ` to `ǅ`, `ß` to `Ss`, the rest as `\| lower`), `\| title` (Jinja's: per word (split at whitespace, `-`, `(`, `{`, `[`, `<`) its first code point's `upper`, the rest's `lower` of it alone), `\| min` / `\| max` of a list literal of ints (Python's; of an empty list undefined), `\| replace(old, new, count)` (Python's `str.replace` of the strings of them (as `\| string`); `count` an int (a bool as one; none or left out: all; of mixed kinds beyond ±(2^31 − 1) the render fails); in scratch, a comparison of `old` at each place: of its length times the string's), `\| map(attribute='a.b', default=d) \| list` (per item Jinja's getitem of each part, ASCII digits an int index; missing: undefined, with a constant default d the default; of undefined the render fails; of it false no items; in scratch), `\| map('upper')` / `\| map('lower')` / `\| map('capitalize')` / `\| map('title')` / `\| map('trim')` as a `\| list` (the filter of Python's `str` of each item of Python's iteration of it: a list's, an array's items, an object's keys, a string's characters; of it false (none, undefined, `0`, `""`) no items; an item a method: the render fails; in scratch), a string's (also of `a ~ b` / `a + b` of strings: joined, in scratch) `startswith` / `endswith` (of a constant), `strip` / `lstrip` / `rstrip` (of whitespace or constant ASCII characters), `split` (of a constant separator) indexed, in a `for` (its pieces) and its `length` (their count), `replace(old, new[, count])` (positional: Python's `str.replace` of strings, as `\| replace`; `count` an int or a bool; arguments also values of the tools, by their kind at the render; of none, undefined, an argument not a string (a count not an int): the render fails), macros (also defined in an `if`: called in its branch; expanded at each call, their output a string: texts, outputs and `if`s left after folding, a `set` in the body; called as an output of its own also `for`s and a `set` in a branch, in place; evaluated first in an output's, a `set`'s or an `if`'s (`elif`'s: where reached) expression (the operand of a filter, a test, an attribute, a method, the left operand, a macro call's first argument not a constant (evaluated before its body): `f(x) \| trim`, `f(x) ~ '.'`, `g(f(x))`) captured before it, as a `set` block; defaults, keyword arguments; an argument a value of the tools: read as one (its output Python's `str`); one calling itself, directly or through others, a C function: its arguments values as of the tools, its defaults constants, its output written in place or as a string in scratch (rendered twice: a call counting 8 calls), 64 calls deep the render fails), a `set` never read removed where it cannot fail (e.g. `messages \| selectattr(...) \| list`), a list of `selectattr` / `rejectattr` of the messages (of a string field: a test of `equalto`, `ne`, `defined`, `undefined`, `none`, `string` or its truth) indexed, its `length` and truth, `namespace` (flags, ints (`+` / `-`; where the analysis cannot bound them to 32 bits checked at run time), strings (set to `a + b` (also in `namespace()`), in a macro also of itself: a new string in scratch, of itself + strings past it where it was allocated last: linear); attributes also set after `namespace()` at the top level; a `namespace()` in a for or if (a new one each time); of one name in more than one scope (a macro's at each call, a for body's, the template's): one each; of a symbol set again at the top level (outside any for or if): a new one from there on (an attribute of the old one only undefined); a string growing in the for over the messages: kept as references in the caller's messages; in a for over a value of the tools (at the top level): its parts per item in scratch (scratch too small: the render returns (size_t)-1); set again to a string (at the top level, also in an if; also to another growing string): its value from there on; a part of `a + b` (set, written) and it set to a variable or another attribute: its value as of there, copied to scratch; its truth value, compared, tested, also of `a + b` with it and of `a if c else b` with it (a branch maybe not a string: its use per branch), `in` of it (either side)); `strftime_now` of a constant format (`%Y %y %m %d %e %j %b %B %a %A %%`; the caller's date); `tools` (the caller's JSON text per render, NULL: none; validated, then read in place: `tojson` with `indent` / `ensure_ascii` / `separators` (a constant tuple or list of two strings) as `json.dumps`, `for` over an array (an object's keys; `for k, v in x.items()` and `x \| items`: its members (of undefined `\| items` none); `for k, v in x \| dictsort` (by the key; `case_sensitive`, `reverse` constants; keys first differing in a character not ASCII, not case sensitive: the render fails; each item a scan of the members: quadratic in them; of a non-mapping the render fails); `x.keys()` / `x.values()` of an object in a `for`, `in`, `length`, `list`, `join`; `x.get(k, d)` as Python's `dict.get`, also of a message and a dict built at render time), `.attr` / `['key']` / `[k]` (of a string: its code point; k a string or int known at the render: the member, the item, of a method's name the method, as Jinja's getitem), truth, `length`, `==` with a string, `<` / `<=` / `>` / `>=` with an int (numbers, bools by value), `in` (a key, an item equal to a value (also not a constant; an int, a bool by value), a substring), `a or b` / `a and b` of them (a value), `is defined` / `none` / `string` / `mapping` / `iterable` / `sequence` / `number` / `boolean` / `integer` / `float`, `set`; a string with escapes and a kept `tojson` written to the rest of the text buffer; a template reading the tools otherwise: translated without them, rendering with tools fails); the messages' `tool_calls` (the caller's JSON text, read as the tools); lists and dicts built at render time (literals of strings, none, int and bool constants, values of the tools, lists, dicts, messages (a dict of the fields set; the keys the template reads of a value are fields the C API sets; what reads all its keys, its `length`, `tojson`, `for`, `repr`, not translated); `+` of lists (also of an array of the tools, the messages), a conditional, a variable (also one set to the messages elsewhere: a list of dicts there) or namespace attribute; `join` (of strings, numbers, bools; of a string its characters, of a dict, an object its keys; a separator of any value: Python's `str` of it), `list` (items, keys, characters), `tojson` (with `indent` / `ensure_ascii` / `separators`), `length`, truth, tests, `for` (`items()`), `keys()` / `values()` (as of the tools), `.attr` / `['key']` / `[k]` (of a string: its code point), `'key' in`, `in` of an item (an int, a bool by value; an int known at the render in no scratch); their items views in scratch (a list appended to in a for: linear in its items, also of dicts and lists), an int known only at the render as a value (an item, a macro's argument) its JSON text there, the rest of the text buffer: too small, the render returns (size_t)-1) | dict keys other than string constants, ints beyond ±(2^31 − 1) (the render fails), other string methods, `split` but indexed, in a `for` or its `length`, and a method of a growing namespace string, a growing string attribute of a `namespace()` in a for or if, a `namespace()` set in more than one place of one scope (an if's branches), a growing string attribute of a name more than one `namespace()` sets, `+` of a `\| safe` string or its methods with arguments (Markup escapes the other operand), macros with a `for`, a namespace attribute set or a `set` in a branch left after folding in an expression where not evaluated first (`'a' ~ f(x)`, a branch of `a if c else b`, `and` / `or`), setting a growing string attribute, recursive ones reading the tools, the date or `add_generation_prompt` or with a default not a constant, defined in more than one branch, or calling one defined in an `if` inside the one of their definition, `caller`, a macro reading a template variable or named like a global, `strftime_now` of other conversions (`%H`, ...) or of a format not constant, most filters (a `selectattr` of a JSON field but in a `for`), of the tools `items()` and `\| items` but in a for, filters but `length` / `tojson`, JSON numbers with an exponent or more than 15 significant digits (the render fails), content parts |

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

The `size_t` functions return `(size_t)-1` when a buffer of the caller is
too small (the render's output buffer also holds a set block's output of
statements while it runs); `tok_chat_add` returns false when the conversation is full
or holds 2^16 messages (`NULL`: the field is left out); `tok_chat_set`
sets another field of the message added last (a field the template does
not read: ignored) and returns false when there is no message or the text
buffer is full; `tok_chat_set_json` sets a JSON field (`tool_calls`, as
the HF message schema has it) to a JSON value, read as the tools are (its
text checked by the render as the tools'), likewise (both false of a value
for a field of the other kind; NULL, left out, either takes);
`tok_chat_render` returns `TOK_CHAT_ERROR` where the template raises an error (also where it calls
`strftime_now` without a valid date: `struct tok_date {int year, month,
day;}`, year 1..9999, and where *tools* is not JSON it takes: an array, at
most 64 containers deep, numbers without an exponent).  Each function's
comment in the generated code states its exact contract (the sizes that
always suffice, the other error returns).

For a driver generic over templates the generated code states what its
template reads, as integer constants (usable in `#if`):
`TOK_CHAT_MAX_MESSAGES`; the message fields as an X macro
`TOK_CHAT_FIELDS(X)` (`X(index, "name")` each, chat_add's three first,
then those `tok_chat_set` and `tok_chat_set_json` set), their count
`TOK_CHAT_NFIELDS` and per name that is a C identifier
`TOK_CHAT_FIELD_<name>` (its index), the JSON fields among them
`TOK_CHAT_JSON_FIELDS(X)` (tok_chat_set_json's); and
`TOK_CHAT_USES_TOOLS`, `TOK_CHAT_USES_DATE` (strftime_now),
`TOK_CHAT_USES_GENERATION_PROMPT`, 1 when the render may read it, 0 when
never; `TOK_CHAT_TOOLS_REFUSED` 1 when the template's reads of the tools
were not translated (tools passed: `TOK_CHAT_ERROR`), likewise
`TOK_CHAT_JSON_REFUSED` of the JSON fields (one set by `tok_chat_set_json`:
`TOK_CHAT_ERROR`).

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
| TemplateProcessing: `<s> $A </s>`; special token constants with the roles of a tokenizer_config.json | [template_processing.json](tests/golden/template_processing.json) | [template_processing.c](tests/golden/template_processing.c) |
| BPE over characters: a character without a token is dropped; no decoder: the tokens joined by ' ' | [char_bpe.json](tests/golden/char_bpe.json) | [char_bpe.c](tests/golden/char_bpe.c) |
| BPE over characters with byte_fallback and a fused unknown token; decoders ByteFallback, Fuse | [char_byte_fallback.json](tests/golden/char_byte_fallback.json) | [char_byte_fallback.c](tests/golden/char_byte_fallback.c) |
| gemma: Replace ' ' by U+2581; the Split at ' ' never matches and is left out; decoders Replace, ByteFallback, Fuse | [char_replace_split.json](tests/golden/char_replace_split.json) | [char_replace_split.c](tests/golden/char_replace_split.c) |
| Phi-3: Prepend U+2581 to every segment, Replace ' ' by U+2581; decoders Replace, ByteFallback, Fuse, Strip | [char_prepend.json](tests/golden/char_prepend.json) | [char_prepend.c](tests/golden/char_prepend.c) |
| Mistral-7B: Metaspace (prepend_scheme first, split false), byte fallback, fused unk; decoders Replace, ByteFallback, Fuse, Strip | [metaspace.json](tests/golden/metaspace.json) | [metaspace.c](tests/golden/metaspace.c) |
| WordPiece (BERT): greedy longest match, "##" pieces, [UNK] for a word without a match or of more than 5 characters; BertPreTokenizer; decoder WordPiece (cleanup) | [wordpiece.json](tests/golden/wordpiece.json) | [wordpiece.c](tests/golden/wordpiece.c) |
| Unigram (SentencePiece): the best path by the sum of the scores (ties: the first), unknown characters fused, byte fallback (the emoji: no byte tokens, unknown); decoders ByteFallback, Fuse | [unigram.json](tests/golden/unigram.json) | [unigram.c](tests/golden/unigram.c) |
| WhitespaceSplit: white space (Rust's char::is_whitespace) removed; Unigram | [whitespace_split.json](tests/golden/whitespace_split.json) | [whitespace_split.c](tests/golden/whitespace_split.c) |
| t5-base's pre-tokenizer: WhitespaceSplit, then Metaspace (add_prefix_space, split: U+2581 in front of every word); Unigram | [metaspace_split.json](tests/golden/metaspace_split.json) | [metaspace_split.c](tests/golden/metaspace_split.c) |
| t5-base's decoder Metaspace (add_prefix_space): U+2581 becomes ' ', the first token drops it; pre-tokenizer as metaspace_split | [metaspace_decoder.json](tests/golden/metaspace_decoder.json) | [metaspace_decoder.c](tests/golden/metaspace_decoder.c) |
| t5-base's normalizer Precompiled (a charsmap of a few keys) per grapheme: e + U+0301 composed, U+00B2 to 2, ',' dropped, b to B (the key bc spans two graphemes: never applies); pre-tokenizer and decoder as metaspace_decoder | [precompiled.json](tests/golden/precompiled.json) | [precompiled.c](tests/golden/precompiled.c) |
| bert-base-uncased: BertNormalizer (clean_text, CJK, strip_accents, lowercase), BertProcessing [CLS] $A [SEP], transformers' clean-up | [bert.json](tests/golden/bert.json) | [bert.c](tests/golden/bert.c) |
| Chat template (the config's, in [golden_cases.py](tests/golden_cases.py); prompts: [chat_template.chat.json](tests/golden/chat_template.chat.json)): for over the messages, if / elif / else, ==, !=, and, or, not, + of strings, loop.first / last / index0, is defined, bos_token / eos_token, add_generation_prompt, raise_exception, set (in if / else, in the for body; of a + b), messages[0] / [-1] / [1:] / [loop.index0 - 1], for over messages[::-1], messages \| length, namespace (a flag set after namespace(), a counter + 1 per message, a sum of loop.index (checked: beyond 32 bits the render fails), a string growing in the for, also in a reversed for; compared, a part of a + b, its truth value, a + b of it compared, two of them compared, a if c else b of it: a part of a + b, tested per branch; in of it), a if c else b (a part of a + b), is string narrowing the else to undefined (its [0] failing), % and unary - of ints, trim (of a + b: part by part; of another value Python's `str` of it, as `\| string`), is iterable (undefined: iterable), is sequence (as Jinja's: a string, undefined, the messages, a message, a list, a dict; not a loop), is mapping, [k] of a string (its code point; out of range undefined), a string's slice [a:b] (code points; of int bounds), an attribute a string lacks (undefined), tojson in an output (of a string, none, a bool; an operand of its a + b), string (of a string, none, undefined, a bool), safe (~ of it), a string's startswith / endswith / strip / lstrip / rstrip (of whitespace, of ASCII characters), split(sep)[k] (a piece, out of range undefined), a macro (a default, a keyword argument, a set in it, a set of its output of several parts; its if kept: content maybe undefined; one with a for; one of a value of the tools), strftime_now (defined; of a constant format, the caller's date), names the template does not set (custom_tools, date_string: undefined), the tools (tojson with indent, a for, an attribute, in; set from custom_tools in a branch folded away), a set of selectattr of the messages never read (removed: it cannot fail), a list of rejectattr of messages[1:] (its truth, length, [-1]), in of a message (its keys: the fields set) and of strings, == of two messages, not in of a list of constants, reasoning_content (set, left out), min / max of a list of ints, a macro defined in an if (also one calling itself), a growing string in a for over the tools, a growing string set again, a growing string a part of another, tojson with separators, a string set over a value of the tools (v = v \| tojson), unique (case_sensitive) \| list, sort (reverse, case_sensitive, attribute), messages[k] and a string's [k] of a value of the tools (Jinja's getitem), a call of a macro defined in an if where it maybe did not run (in an output: the render fails where it did not), a macro of a message argument that may fail, + of an operand of any kind (Python's + at the render); folded: a variable of a constant, a test the C API rules out | [chat_template.json](tests/golden/chat_template.json) | [chat_template.c](tests/golden/chat_template.c) |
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
```

How features are added (test first, data first, the report) and the rules
for the generated C code: [AGENTS.md](AGENTS.md).

## License

MIT, see [LICENSE](LICENSE).

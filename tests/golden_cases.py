"""The golden files: one small tokenizer.json per feature and the C code
generated from it, in ``tests/golden/``, with the ids ``tokenizers`` encodes
:data:`TEXTS` to and the texts it decodes them to.  Shared by ``test_golden.py`` and
``tools/update_golden.py`` (free of pytest so the updater runs without it)."""

from __future__ import annotations

from darts import charsmap

from emx_tokenizer_cgen.generator import bytes_to_unicode

_B2U = bytes_to_unicode()
_SP = "▁"


def _byte_bpe(merges, *, pre=None, normalizer=None, added=(), post=None,
              ignore_merges=False):
    """Byte-level BPE with the ByteLevel decoder: byte b has id b, then the
    merges' tokens, then the *added* tokens (content, overrides)."""
    vocab = {_B2U[b]: b for b in range(256)}
    for m in merges:
        a, b = m.split(" ")
        vocab.setdefault(a + b, len(vocab))
    return _tokenizer(vocab, merges, pre=pre or _byte_level(True), normalizer=normalizer,
                      added=added, post=post, ignore_merges=ignore_merges,
                      decoder=_byte_level(True))


def _char_bpe(chars, merges, *, pre=None, normalizer=None, added=(), post=None,
              unk=False, fuse=False, fallback=False, decoder=None):
    """BPE over characters: <unk> (id 0) if *unk*, the <0xXX> tokens if
    *fallback*, the characters, the merges' tokens, the *added* tokens."""
    vocab = {"<unk>": 0} if unk else {}
    if fallback:
        for b in range(256):
            vocab[f"<0x{b:02X}>"] = len(vocab)
    for c in chars:
        vocab.setdefault(c, len(vocab))
    for m in merges:
        a, b = m.split(" ")
        vocab.setdefault(a + b, len(vocab))
    tokenizer = _tokenizer(vocab, merges, pre=pre, normalizer=normalizer, added=added,
                           post=post, decoder=decoder)
    tokenizer["model"].update(unk_token="<unk>" if unk else None, fuse_unk=fuse,
                              byte_fallback=fallback)
    return tokenizer


def _tokenizer(vocab, merges, *, pre, normalizer, added, post, decoder, ignore_merges=False):
    added_tokens = []
    for i, (content, overrides) in enumerate(added):
        token = {"id": len(vocab) + i, "content": content, "single_word": False,
                 "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        token.update(overrides)
        added_tokens.append(token)
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": added_tokens, "normalizer": normalizer, "pre_tokenizer": pre,
        "post_processor": post, "decoder": decoder,
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": ignore_merges,
                  "vocab": vocab, "merges": list(merges)},
    }


def _wordpiece(words, *, normalizer=None, added=(), post=None):
    """WordPiece with BertPreTokenizer and the WordPiece decoder: [UNK] (id
    0), every character of TEXTS and its "##" form, *words*, then the
    *added* tokens (content, overrides); *post* "BertProcessing": that of
    the added [CLS] and [SEP]."""
    vocab = {"[UNK]": 0}
    for c in sorted({c for text in TEXTS for c in text if not c.isspace()}):
        vocab.setdefault(c, len(vocab))
        vocab.setdefault("##" + c, len(vocab))
    for w in words:
        vocab.setdefault(w, len(vocab))
    tokenizer = _tokenizer(vocab, [], pre={"type": "BertPreTokenizer"}, normalizer=normalizer,
                           added=added, post=None,
                           decoder={"type": "WordPiece", "prefix": "##", "cleanup": True})
    tokenizer["model"] = {"type": "WordPiece", "unk_token": "[UNK]",
                          "continuing_subword_prefix": "##", "max_input_chars_per_word": 5,
                          "vocab": vocab}
    if post == "BertProcessing":
        ids = {t["content"]: t["id"] for t in tokenizer["added_tokens"]}
        tokenizer["post_processor"] = {"type": "BertProcessing", "sep": ["[SEP]", ids["[SEP]"]],
                                       "cls": ["[CLS]", ids["[CLS]"]]}
    return tokenizer


def _unigram(pieces, *, added=(), decoder=None):
    """Unigram with byte fallback over the parts of a Split at " "
    (Removed): <unk> (id 0), the byte tokens of "\u00e9" (but not of the
    emoji), every other character of TEXTS (score -4), then *pieces*
    (piece, score), then the *added* tokens."""
    chars = sorted({c for text in TEXTS for c in text if not c.isspace()} - {"\u00e9"})
    vocab = [["<unk>", 0.0], ["<0xC3>", -9.0], ["<0xA9>", -9.0]]
    vocab += [[c, -4.0] for c in chars if c != "\U0001f600"] + [list(p) for p in pieces]
    vocab += [[content, 0.0] for content, _ in added]
    tokenizer = _tokenizer({}, [], pre=_split(" ", "Removed", kind="String"), normalizer=None,
                           added=[], post=None, decoder=decoder)
    tokenizer["added_tokens"] = [
        {"id": len(vocab) - len(added) + i, "content": content, "single_word": False,
         "lstrip": False, "rstrip": False, "normalized": False, "special": True, **over}
        for i, (content, over) in enumerate(added)]
    tokenizer["model"] = {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": True}
    return tokenizer


def _byte_level(use_regex=False):
    return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
            "use_regex": use_regex}


def _seq(*pre):
    return {"type": "Sequence", "pretokenizers": list(pre)}


def _split(pattern, behavior, kind="Regex"):
    return {"type": "Split", "pattern": {kind: pattern}, "behavior": behavior, "invert": False}


def _replace(src, dst):
    return {"type": "Replace", "pattern": {"String": src}, "content": dst}


def _decoders(*decoders):
    return {"type": "Sequence", "decoders": list(decoders)}


# The decoders of gemma and (with the Strip) of Phi-3 and Mistral-7B.
_SP_DECODERS = [_replace(_SP, " "), {"type": "ByteFallback"}, {"type": "Fuse"}]
_STRIP = {"type": "Strip", "content": " ", "start": 1, "stop": 0}


_MERGES = ["a b", "ab c"]

# <s> $A </s>, the added tokens 258 and 259.
_TEMPLATE = {
    "type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}},
               {"Sequence": {"id": "A", "type_id": 0}},
               {"SpecialToken": {"id": "</s>", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
    "special_tokens": {"<s>": {"id": "<s>", "ids": [258], "tokens": ["<s>"]},
                       "</s>": {"id": "</s>", "ids": [259], "tokens": ["</s>"]}}}

# The date of strftime_now in the chats (a leap day: %j after February).
DATE = (2024, 2, 29)

# Every golden is run on these texts; tools/update_golden.py records the ids
# of tokenizers and their decoded texts in tests/golden/<name>.oracle.json.
TEXTS = ["ab c abc", "123 4567, x.y", "e\u0301 \u00e9 \u00b2", "<s>ab  <m> xyz</s>", "",
         " a  b", "q\u00e9\U0001f600", "x , y ! I 'm a ' b ."]

# name: (what it shows, the tokenizer.json)
CASES: dict[str, tuple[str, dict]] = {
    "byte_level_bpe": (
        "Byte-level BPE with the GPT-2 regex of ByteLevel (use_regex); decoder ByteLevel",
        _byte_bpe(_MERGES),
    ),
    "ignore_merges": (
        "ignore_merges: a word in the vocabulary is one token",
        _byte_bpe(_MERGES, ignore_merges=True),
    ),
    "split": (
        "Split before ByteLevel (regex, Isolated)",
        _byte_bpe(_MERGES, pre=_seq(_split(r"\d", "Isolated"), _byte_level())),
    ),
    "digits": (
        "Digits (individual_digits) before ByteLevel",
        _byte_bpe(_MERGES, pre=_seq({"type": "Digits", "individual_digits": True},
                                    _byte_level())),
    ),
    "punctuation": (
        "Punctuation (Isolated) before ByteLevel",
        _byte_bpe(_MERGES, pre=_seq({"type": "Punctuation", "behavior": "Isolated"},
                                    _byte_level())),
    ),
    "split_after_byte_level": (
        "A Split after ByteLevel, compiled over bytes",
        _byte_bpe(_MERGES, pre=_seq(_byte_level(), _split("[0-9]{3}", "Isolated"))),
    ),
    "added_tokens": (
        "Added tokens: special (not normalized, lstrip / rstrip) and normalized",
        _byte_bpe(_MERGES, added=[("<s>", {}), ("<m>", {"lstrip": True, "rstrip": True}),
                                  ("xyz", {"normalized": True, "special": False})]),
    ),
    "nfc": (
        "The NFC normalizer (Unicode 9.0 tables)",
        _byte_bpe(_MERGES, normalizer={"type": "NFC"}),
    ),
    "nfkc": (
        "The NFKC normalizer (Unicode 9.0 tables, compatibility decompositions)",
        _byte_bpe(_MERGES, normalizer={"type": "NFKC"}),
    ),
    "nfkd": (
        "The NFKD normalizer (Unicode 9.0 tables, compatibility decompositions, no composition)",
        _byte_bpe(_MERGES, normalizer={"type": "NFKD"}),
    ),
    "nfkd_strip_accents": (
        "xlnet's NFKD, then StripAccents (the marks Mn, Mc, Me of Unicode 9.0 dropped)",
        _byte_bpe(_MERGES, normalizer={"type": "Sequence", "normalizers": [
            {"type": "NFKD"}, {"type": "StripAccents"}]}),
    ),
    "template_processing": (
        "TemplateProcessing: `<s> $A </s>`; special token constants with the roles of a"
        " tokenizer_config.json (CONFIGS)",
        _byte_bpe(_MERGES, added=[("<s>", {}), ("</s>", {})], post=_TEMPLATE),
    ),
    "truncation_padding": (
        "truncation (max_length 6 less the 2 special tokens, the first ids) and padding"
        " (Fixed 5, to a multiple of 3: 6, in front) of encode; post-processor as"
        " template_processing",
        {**_byte_bpe(_MERGES, added=[("<s>", {}), ("</s>", {}), ("<pad>", {})],
                     post=_TEMPLATE),
         "truncation": {"direction": "Right", "max_length": 6, "strategy": "LongestFirst",
                        "stride": 0},
         "padding": {"strategy": {"Fixed": 5}, "direction": "Left", "pad_to_multiple_of": 3,
                     "pad_id": 260, "pad_type_id": 0, "pad_token": "<pad>"}},
    ),
    "cleanup": (
        "decode with transformers' clean-up (clean_up_tokenization_spaces), forced for BPE"
        " (CONFIGS)",
        _byte_bpe(_MERGES),
    ),
    "char_bpe": (
        "BPE over characters: a character without a token is dropped; no decoder: the"
        " tokens joined by ' '",
        _char_bpe("abc", _MERGES),
    ),
    "char_byte_fallback": (
        "BPE over characters with byte_fallback and a fused unknown token; decoders"
        " ByteFallback, Fuse",
        _char_bpe("abc", _MERGES, unk=True, fuse=True, fallback=True,
                  decoder=_decoders({"type": "ByteFallback"}, {"type": "Fuse"})),
    ),
    "char_replace_split": (
        "gemma: Replace ' ' by U+2581; the Split at ' ' never matches and is left out;"
        " decoders Replace, ByteFallback, Fuse",
        _char_bpe("abc" + _SP, _MERGES + [f"{_SP} a"], normalizer=_replace(" ", _SP),
                  pre=_split(" ", "MergedWithPrevious", kind="String"),
                  unk=True, fallback=True, decoder=_decoders(*_SP_DECODERS)),
    ),
    "char_prepend": (
        "Phi-3: Prepend U+2581 to every segment, Replace ' ' by U+2581; decoders Replace,"
        " ByteFallback, Fuse, Strip",
        _char_bpe("abc" + _SP, _MERGES + [f"{_SP} a"],
                  normalizer={"type": "Sequence", "normalizers": [
                      {"type": "Prepend", "prepend": _SP}, _replace(" ", _SP)]},
                  added=[("<s>", {})], unk=True, fallback=True,
                  decoder=_decoders(*_SP_DECODERS, _STRIP)),
    ),
    "char_prepend_added": (
        "H4 tiny-random Llama: Prepend U+2581, Replace ' ' by U+2581 (a stage before the"
        " model: each part between the added tokens), <s> a normalized added token",
        _char_bpe("abc" + _SP, _MERGES + [f"{_SP} a"],
                  normalizer={"type": "Sequence", "normalizers": [
                      {"type": "Prepend", "prepend": _SP}, _replace(" ", _SP)]},
                  added=[("<s>", {"normalized": True})], unk=True, fallback=True,
                  decoder=_decoders(*_SP_DECODERS, _STRIP)),
    ),
    "metaspace": (
        "Mistral-7B: Metaspace (prepend_scheme first, split false), byte fallback, fused unk;"
        " decoders Replace, ByteFallback, Fuse, Strip",
        _char_bpe("abc" + _SP, _MERGES + [f"{_SP} a"],
                  pre={"type": "Metaspace", "replacement": _SP, "prepend_scheme": "first",
                       "split": False},
                  added=[("<s>", {})], unk=True, fuse=True, fallback=True,
                  decoder=_decoders(*_SP_DECODERS, _STRIP)),
    ),
    "wordpiece": (
        "WordPiece (BERT): greedy longest match, \"##\" pieces, [UNK] for a word without a"
        " match or of more than 5 characters; BertPreTokenizer; decoder WordPiece (cleanup)",
        _wordpiece(["ab", "abc", "##bc", "##ab", "12", "##45"], added=[("<s>", {}), ("<m>", {})]),
    ),
    "unigram": (
        "Unigram (SentencePiece): the best path by the sum of the scores (ties: the first), unknown"
        " characters fused, byte fallback (the emoji: no byte tokens, unknown); decoders"
        " ByteFallback, Fuse",
        _unigram([("ab", -3.0), ("abc", -5.5), ("bc", -3.0), ("12", -2.0), ("45", -2.0),
                  ("456", -4.0), ("67", -3.0), ("xy", -8.0), (".y", -1.0)],
                 added=[("<s>", {}), ("<m>", {}), ("</s>", {})],
                 decoder=_decoders({"type": "ByteFallback"}, {"type": "Fuse"})),
    ),
    "unigram_replace": (
        "Unigram with the normalizers Prepend U+2581 and Replace ' ' by U+2581 (as a stage"
        " before the model: each part between the added tokens), <m> a normalized added token",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), ("bc", -3.0), (_SP + "x", -2.5)],
                    added=[("<s>", {}), ("<m>", {"normalized": True, "special": False}),
                           ("</s>", {})]),
         "pre_tokenizer": None,
         "normalizer": {"type": "Sequence", "normalizers": [
             {"type": "Prepend", "prepend": _SP}, _replace(" ", _SP)]}},
    ),
    "unigram_nfkc": (
        "Unigram with the normalizers NFKC, then Prepend U+2581 and Replace ' ' by U+2581 (stages"
        " before the model, in their order), <m> a normalized added token",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), ("bc", -3.0), (_SP + "x", -2.5),
                     ("e\u0301", -1.0)],
                    added=[("<s>", {}), ("<m>", {"normalized": True, "special": False}),
                           ("</s>", {})]),
         "pre_tokenizer": None,
         "normalizer": {"type": "Sequence", "normalizers": [
             {"type": "NFKC"}, {"type": "Prepend", "prepend": _SP}, _replace(" ", _SP)]}},
    ),
    "unigram_replace_string": (
        "xlnet: Unigram with the normalizers Replace of strings (\"'m\" by ``, \"' b\" by '',"
        " then (xlnet's) `` and '' by \", ' ,' by ',', ' !' by nothing; as a regex of the"
        " string: a stage before the model)",
        {**_unigram([('"', -1.0), ("ab", -2.0), ("bc", -3.0), ("x,", -1.5)],
                    added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "normalizer": {"type": "Sequence", "normalizers": [
             _replace("'m", "``"), _replace("' b", "''"),
             _replace("``", '"'), _replace("''", '"'), _replace(" ,", ","),
             _replace(" !", "")]}},
    ),
    "unigram_replace_regex": (
        "llm-jp-4: Unigram with the normalizers Replace of the regex (?<!\\n)^ by U+2581 (the"
        " start of each part between the added tokens) and of ' ' by U+2581, as stages before"
        " the model; decoders ByteFallback, Replace U+2581 by ' ' (also of a run's text), Fuse,"
        " Replace of (?<!\\n)^ ' ' by nothing (a ' ' at the start of the text)",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), ("bc", -3.0), (_SP + "x", -2.5)],
                    added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "pre_tokenizer": None,
         "normalizer": {"type": "Sequence", "normalizers": [
             {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^"}, "content": _SP},
             {"type": "Replace", "pattern": {"Regex": " "}, "content": _SP}]},
         "decoder": _decoders(
             {"type": "ByteFallback"},
             {"type": "Replace", "pattern": {"Regex": _SP}, "content": " "}, {"type": "Fuse"},
             {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^ "}, "content": ""})},
    ),
    "whitespace_split": (
        "WhitespaceSplit: white space (Rust's char::is_whitespace) removed; Unigram",
        {**_unigram([("ab", -3.0), ("bc", -3.0)], added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "pre_tokenizer": {"type": "WhitespaceSplit"}},
    ),
    "metaspace_split": (
        "t5-base's pre-tokenizer: WhitespaceSplit, then Metaspace (add_prefix_space, split:"
        " U+2581 in front of every word); Unigram",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), (_SP + "x", -2.5), ("bc", -3.0)],
                    added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "pre_tokenizer": _seq({"type": "WhitespaceSplit"},
                               {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                                "add_prefix_space": True})},
    ),
    "metaspace_decoder": (
        "t5-base's decoder Metaspace (add_prefix_space): U+2581 becomes ' ', the first"
        " token drops it; pre-tokenizer as metaspace_split",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), (_SP + "x", -2.5), ("bc", -3.0)],
                    added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "pre_tokenizer": _seq({"type": "WhitespaceSplit"},
                               {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                                "add_prefix_space": True}),
         "decoder": {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                     "add_prefix_space": True}},
    ),
    "precompiled": (
        "t5-base's normalizer Precompiled (a charsmap of a few keys) per grapheme:"
        " e + U+0301 composed, U+00B2 to 2, ',' dropped, b to B (the key bc spans two"
        " graphemes: never applies); pre-tokenizer and decoder as metaspace_decoder",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), (_SP + "x", -2.5), ("bc", -3.0),
                     ("B", -4.0)], added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "normalizer": {"type": "Precompiled", "precompiled_charsmap": charsmap(
             {"e\u0301": "\u00e9", "\u00b2": "2", ",": "", "b": "B", "bc": "x"})},
         "pre_tokenizer": _seq({"type": "WhitespaceSplit"},
                               {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                                "add_prefix_space": True}),
         "decoder": {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                     "add_prefix_space": True}},
    ),
    "precompiled_sequence": (
        "xlnet's normalizers: Replace of `` and '' by \", NFKD, StripAccents, then"
        " Precompiled (a charsmap of a few keys), each a stage before the model in its"
        " order; pre-tokenizer as metaspace_decoder",
        {**_unigram([(_SP, -1.0), (_SP + "ab", -2.0), (_SP + "x", -2.5), ('"', -3.0),
                     ("B", -4.0)], added=[("<s>", {}), ("<m>", {}), ("</s>", {})]),
         "normalizer": {"type": "Sequence", "normalizers": [
             {"type": "Replace", "pattern": {"String": "``"}, "content": '"'},
             {"type": "Replace", "pattern": {"String": "''"}, "content": '"'},
             {"type": "NFKD"}, {"type": "StripAccents"},
             {"type": "Precompiled", "precompiled_charsmap": charsmap(
                 {"\u00b2": "2", ",": "", "b": "B"})}]},
         "pre_tokenizer": _seq({"type": "WhitespaceSplit"},
                               {"type": "Metaspace", "replacement": _SP, "str_rep": _SP,
                                "add_prefix_space": True})},
    ),
    "bert": (
        "bert-base-uncased: BertNormalizer (clean_text, CJK, strip_accents, lowercase),"
        " BertProcessing [CLS] $A [SEP], transformers' clean-up (CONFIGS)",
        _wordpiece(["ab", "abc", "##bc", "i"], normalizer={
            "type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
            "strip_accents": None, "lowercase": True},
            added=[("[CLS]", {}), ("[SEP]", {}), ("<s>", {})],
            post="BertProcessing"),
    ),
    "chat_template": (
        "Chat template (CONFIGS): for over the messages, if / elif / else, ==, !=, and, or,"
        " not, + of strings (of an undefined field: error), loop.first / last / index0,"
        " is defined, bos_token / eos_token, a if c else b (a part of a + b),"
        " add_generation_prompt, raise_exception, namespace (a flag, a string growing in"
        " the for), the tools (tojson, a for, an attribute, in, a for over a string, a"
        " method as a value: a dict's items, a or b of them, a value in one),"
        " int of a bool, of a string, length of a string, a field chat_add does not set"
        " (chat_set's), the reflection macros (the fields, what the render reads),"
        " an int maybe undefined (an item of a list of ints out of range), a list of"
        " strings built in the for (+, join; in scratch), a list of dicts (literals, tojson, a for"
        " over it, an item, in), the messages as a list of dicts; a namespace per message"
        " (in the for); a variable of the messages and of a list;"
        " list of a value (a string's characters, a dict's keys), join of a string;"
        " a macro with a for;"
        " a recursive macro (a function); a variable of the messages and a list in a macro;"
        " a code point of a string in a value (v[k]); default (d, boolean); value < int;"
        " value + int, value - int; an int known at the render as a value (d + 1);"
        " messages[k:] of k < 0, of an int known at the render, of a bool; a conditional of two;"
        " messages[k] of a bool,"
        " of an int maybe undefined; an int set in a branch (maybe undefined);"
        " safe (a Markup: ~ of it); a constant list's index evaluated once;"
        " an int with a call in a string (its decimal in scratch);"
        " or of a string and a value (a value); + of values (Python's by their kinds);"
        " is number (of an int maybe undefined, of a value);"
        " or / a conditional of different kinds (a value);"
        " ~ / string of a value of the tools (Python's str);"
        " ~ / string of an array, an object, a list (Python's repr), trim of a value;"
        " a value of the tools as a macro argument;"
        " join with a separator of a value of the tools (Python's str);"
        " length of a ~ b (the whole string);"
        " v[k] of a value of the tools, k known at the render;"
        " keys() / values() of an object of the tools (for, in, length);"
        " | items of an object (for k, v);"
        " get of a message, an object (x[k] if k in x else d);"
        " a * b of ints (checked); a bool in arithmetic (1 / 0); an int in a value;"
        " loop.previtem / nextitem of the messages;"
        " for over range() (start, stop, a constant step);"
        " a get of the tools + an int;"
        " a get of the tools + a get (Python's + by kinds);"
        " == / != of a value of the tools and a float constant;"
        " in of a list of values of the tools (an equal one after one not compared);"
        " in with a float constant (a list of constants, a value of the tools);"
        " for k, v in x | dictsort of the tools;"
        " a slice of a value of the tools (a list, a string);"
        " | first / | last of a value of the tools (an array, an object's key);"
        " a JSON number with an exponent (Python's repr, tojson, order);"
        " < of a float constant (a value of the tools, an int);"
        " a float constant as a list's item;"
        " a split set to a variable;"
        " min / max of a list of ints;"
        " a macro defined in an if;"
        " a growing string in a for over the tools;"
        " a growing string set again;"
        " upper (Python's, its full case mapping); lower (a final sigma); capitalize; title;"
        " replace (a count); a method of a ~ b (split); the replace method; split | length;"
        " map(attribute=, default=) | list; for over rejectattr (a comparison test);"
        " a namespace() set again at the top level; an attribute not in it set in an if;"
        " map('upper') / map('trim') | list;"
        " a macro of a for in an expression (f(x) | trim: captured first), in an if's, elif's test;"
        " such a call the first argument of a call (g(f(x))), the right operand after a constant"
        " ('|' ~ f(x));"
        " a string set over a value of the tools (v = v | tojson);"
        " unique (case_sensitive) | list;"
        " sort (reverse, case_sensitive, attribute);"
        " messages[k], a string's [k] of a value of the tools (Jinja's getitem);"
        " a str method of a value of the tools (upper, isalpha);"
        " a call of a macro defined in an if where it maybe did not run (Jinja's binding);"
        " a macro of a message argument that may fail (messages[k] of a value);"
        " a call of a macro of statements as an argument never read (made, its text unread);"
        " a macro and a variable of one name (gs: bound in the order written);"
        " a call block (gc: caller(k) in a for);"
        " with in a for (its targets, a set of one in the body);"
        " a filter block of two filters (a for in its body);"
        " a set block with filters (trim | length of a for's output);"
        " + of an operand of any kind (Python's + by the kinds at the render);"
        " | items as a value (a generator: no attributes but its methods, iterable);"
        " folded: a variable of a constant, a test the C API rules out (a field is none)",
        _byte_bpe(_MERGES, added=[("<s>", {}), ("</s>", {}), ("<|im_start|>", {}),
                                  ("<|im_end|>", {})]),
    ),
    "chat_tool_use": (
        "Named chat templates (CONFIGS): default and tool_use, tool_use rendered where the"
        " tools are passed (transformers' choice), each with its own whitespace and a macro"
        " of the same name",
        _byte_bpe(_MERGES, added=[("<s>", {}), ("</s>", {})]),
    ),
}

_CHAT_TEMPLATE = """\
{%- if custom_tools is defined %}{% set tools = custom_tools %}{% endif %}
{%- if date_string is not defined %}{% set date_string = '26 Jul' %}{% endif %}
{{- date_string }}{{ (messages | length > 2) | int }}
{%- if messages %}{{ messages[0].role | length }}{{ messages[0].role | int }}{% endif %}
{%- if strftime_now is defined %} ({{ strftime_now('%A %d %B %Y, day %j') }}){% endif %}
{%- set sep = ': ' %}
{%- if messages[0]['role'] == 'system' %}
    {%- if messages[0]['content'] is string %}{% set system = messages[0]['content'] %}
    {%- else %}{% set system = messages[0]['content'][0]['text'] %}{% endif %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- set cm = messages[1:] if messages[0].role == 'system' else messages %}{{ cm | length }}
{%- set hm = messages[:-1] %}{% if hm %}{% set hm = hm[1:3] %}{% endif %}
    {%- for m in hm %}{{ m.role }}{% endfor %}
{%- if system is defined %}<|im_start|>system{{ sep }}{{ system }}<|im_end|>
{% endif %}
{%- if tools %}<tools>{{ tools | tojson }}</tools>
    {%- for t in tools %}[{{ t.function.name }}
        {%- for c in t.function.name %}{% if loop.first %}({{ c }}){% endif %}{% endfor %}
        {%- if 'parameters' in t.function %}{{ t.function.parameters | tojson(indent=2) }}
            {%- set req = t.function.parameters.required or [] %}
            {%- for k in t.function.parameters.properties %}{{ k in req }}{% endfor %}
        {%- endif %}
        {%- if t.function['items'] %}{{ t.function['items'].type is defined }}{% endif %}
        {%- if t.function.n is defined %}{{ t.function.n + 1 }}{{ 1 - t.function.n }}{% endif %}
        {{- t.function.get('nn', 2) + 1 }}{{ t.function.get('nn', 2) + t.function.get('n', 3) }}]
    {%- endfor %}
    {%- for m in messages[-1:] %}{{ (m.content or tools) | length }}{% endfor %}
    {%- for t in tools %}{{ t.type + t.function.name }}{{ t.function.n is number }}
    {{- t.function.n == 2.5 }}{{ 1.0 != t.function.n }}
    {{- t.function in [tools[0].function, t.function] }}
    {{- t.function.n in [2.5, 2] }}{{ 2.5 in t.function }}
    {{- t.function.n ~ '|' }}{{ t.function.parameters ~ ['x', none] }}
    {{- t.function.n | trim }}{% endfor %}
    {{- (tools | first).type }}{{ tools[0].function | first }}{{ tools | last | last }}
    {{- tools[-1].e }}{{ tools[-1].e | tojson }}{{ tools[-1].e < 1 }}{{ tools[-1].e < 1e-7 }}
    {{- 0.5 < messages | length }}{{ [tools[-1].e, 2.0, 1e-7] | tojson }}
    {{- tools[-1].e | int }}{{ (tools[-1].e | int) + 1 }}
    {{- tools[-1].e | abs }}{{ (messages | length - 3) | abs }}
    {{- tools[-1].e | float }}{{ (tools[-1].e | float) is float }}
    {{- tools[-1].function | float(7) }}{{ tools[-1].e | float(default=-1.5) }}
    {{- tools[-1].e | round(6) }}{{ tools[-1].e | round(9) }}{{ (messages | length) | round }}
    {{- tools[-1].e | round(7) }}
    {{- [tools[-1].e, 1e-7, tools[-1].strict] | max }}{{ [tools[-1].e, 2] | min }}
    {{- tools[0].function.name | max }}{{ [tools[-1].function.name, 'Mo'] | min }}
    {{- [tools[-1].strict, tools[-1].function.n] | sum(start=messages | length) }}
    {{- tools[0].function.name | reverse }}
    {{- ([tools[0].function, tools[-1].function] | min(attribute='name')).name }}
    {{- [tools[0].function.name, 'X'] | max(true) }}
    {{- tools | map(attribute='function.name') | min }}
    {{- tools | map(attribute='function.name') | map('upper') | join(',') }}
    {{- tools | map(attribute='function.name') | first }}
    {%- if tools | length > 99 %}{{ tools | map(attribute='type') | last }}{% endif %}
    {{- tools | count }}
    {{- tools[0].function.items() | length }}
    {{- tools[0].function.name in messages[0] }}{{ tools[0].type == messages }}
{%- endif %}
{%- if messages %}{{ messages[0].content.count('e') }}{{ messages[0].content.count('') }}{% endif %}
{%- if messages %}{{ messages[0].role.capitalize() }}{{ messages[0].content.upper().lower() }}
{%- endif %}
{%- if messages %}{{ messages[0].content.title() }}{{ messages[0].content.removeprefix('He') }}
{{- messages[0].role.removesuffix('er') }}{{ messages[0].content.find('l') }}
{{- messages[0].content.rfind('') }}{% endif %}
{%- if messages %}{{ messages[0].content.isalpha() }}{{ messages[0].role.isascii() }}
{{- messages[0].content.istitle() }}{{ messages[0].role.islower() }}
{{- messages[0].content.split() | length }}{{ messages[0].content.split()[-1] }}
{{- messages[0].content.rsplit('l', 1)[0] }}{{ messages[0].content.rsplit(None, 1) | last }}
{{- messages[0].content.splitlines() | length }}{{ messages[0].content.splitlines(True)[-1] }}
{{- messages[0].content.partition(' ')[2] }}{{ messages[0].role.rpartition('s') | first }}
{{- messages[0].role.center(10, '*') }}{{ messages[0].content.zfill(12) }}
{{- messages[0].content.swapcase() }}{{ messages[0].role.casefold() }}
{{- (messages[0].role ~ '\t.').expandtabs(6) }}
{{- '-'.join(messages[0].role) }}
{{- messages[0].content.split(' ') | join('_') }}
{{- messages[0].content.split(' ')[1:] | join('_') }}
{{- messages[0].content.split() | reverse | join }}
{{- 'a' in messages[0].content.split(' ') }}
{{- messages[0].role ~ 'x' in (messages[0].content.split(' ') | list) }}
{{- messages[0].content in ['a', 1, none] }}
{{- messages[0].content.split(' ') == ['Hi'] }}
{{- (messages[0].role, 'x') | join('|') }}
{{- '|' }}{% for a, b in [('r', messages[0].role)] %}{{ a }}={{ b }}{% endfor %}
{{- '|' }}{% for c in messages[0].role | reverse %}{{ c }}{% endfor %}
{{- '|' }}{% for m in messages %}{{ loop.cycle('<', m.role) }}{% endfor %}
{{- '|' }}{% for m in messages if m.role == 'tool' %}{{ m.role }}{% else %}-{% endfor %}
{{- '|' }}{{ (messages | length - 3) // 2 }}
{{- '|' }}{{ (messages | length) ** 2 }}{{ (-2) ** (messages | length) }}
{{- '|' }}{% for m in messages %}{{ loop.index is even }}{{ loop.index is divisibleby 3 }}
    {%- endfor %}
{{- '|' }}{% for m in messages %}{{ m.content is lower }}{{ m.role is upper }}
    {{- m.content is sameas none }}{% endfor %}
{{- '|' }}{{ '=' * (messages | length) }}{{ 2 * messages[0].role }}
{{- '|' }}{{ ['-'] * (messages | length) }}{{ (2 * [messages[0].role]) | join }}
{{- '|' }}{% for t in tools or [] %}{{ -t.strict }}{{ 3 - -t.strict }}{% endfor %}
{%- if messages | length > 99 %}{{ -messages[0].role }}{% endif %}
{{- '|' }}{{ (-'a') if messages | length > 99 else messages | length }}
{%- if messages | length > 99 %}{{ none + 1 }}{% endif %}
{%- if messages | length > 98 %}{{ messages[0].role < 1 }}{% endif %}
{{- '|' }}{{ messages | length > 99 and ('a' < 1) }}{{ messages[0].role or none + 1 }}
{%- if messages | length > 97 %}{{ [1, none + 1] | length }}{% endif %}
{{- (messages | selectattr('role', 'equalto', 'system') | first) is defined }}
{{- (messages | rejectattr('role', 'equalto', 'x') | list | last).role }}
{%- for m in messages %}{{ m.role.startswith(('sys', 'u')) }}{% endfor %}
{%- for m in messages %}{{ '<%s|%s>%%' % (m.role, loop.index) }}{% endfor %}
{%- for m in messages %}{{ '{1}:{0}{{}}'.format(loop.index, m.role) }}{% endfor %}
{%- for m in messages %}{{ '%s/%s%%' | format(loop.index, m.role) }}{% endfor %}
{%- set gsum = namespace(l=[]) %}{% for m in messages %}
{%- set gsum.l = gsum.l + [m.content | length] %}{% endfor %}{{ gsum.l | sum(start=1) }}
{%- for m in messages %}{{ m.role | int(-1) }}{{ ('7' ~ m.role) | int(default=5) }}{% endfor %}
{%- for m in messages %}{{ (m.role ~ '\n\nx\n') | indent(2, blank=true) }}{% endfor %}
{%- for m in messages %}[{{ m.role | center(11) }}{{ loop.index | center }}]{% endfor %}
{%- for m in messages %}{{ (m.role ~ ' a_b, c\u00e4!') | wordcount }}{% endfor %}
{%- for m in messages %}{{ (m.role ~ ' a/b?\u00e4') | urlencode }}{% endfor %}
{%- for m in messages %}[{{ (m.role ~ ' says hello world') | truncate(12) }}]{% endfor %}
{%- for m in messages %}[{{ ('<' ~ m.role ~ "&'") | e }}]{% endfor %}
{%- set groles = ('system', 'user') %}{% for m in messages if m.role in groles %}
{{- loop.index }}{{ groles[loop.index0 % 2] }}{% endfor %}{{ groles | join('/') }}
{{- messages | map(attribute='content') | map('length') | join('.') }}
{{- range(messages | length) | join('.') }}{{ range(1, 9, 3)[-1] }}{{ 4 in range(1, 9, 3) }}
{{- '|' }}{% for m in messages %}{% if loop.changed(m.role) %}{{ m.role[0] }}{% endif %}{% endfor %}
{{- '|' }}{% for r in messages | map(attribute='role') | batch(2, '-') %}{{ r | join('+') }};
{%- endfor %}{{ messages | map(attribute='role') | slice(2, '-') | list }}
{%- for g in messages | map(attribute='role') | groupby(0) %}{{ g.grouper }}{{ g.list | length }}
{%- endfor %}
{{- '|' }}{% for m in messages %}<m{{ {'role': m.role, 'n': loop.index, 'x': none} | xmlattr }}>
{%- endfor %}
{%- endif %}
{%- if messages | length > 1 %}{% set n2 = messages | length %}{% endif %}{{ n2 is defined }}
{{- n2 is number }}{{ [n2 or 'none', n2 if n2 else false] | tojson }}{{ n2 or 0 }}
{{- (messages | length) == 2.0 }}{{ messages[0].role != 1.5 }}
{{- messages[0].role in ['user', 2.5] }}{{ (messages | length > 1) == 1 }}
{{- messages[0].role < 'v' }}{{ messages[0].role >= messages[-1].role }}
{{- (messages | length > 1) != messages[0].role }}{{ none == (messages | length > 5) }}
{{- [messages[0].role, [1]] == ['user', [true]] }}{{ {'a': [messages | length]} != {'a': [2]} }}
{{- 2.5 in messages }}{{ messages[0].role not in messages }}{{ 1.5 in messages[0] }}
{{- 'u=' ~ (messages | selectattr('role', 'equalto', 'user') | list | length) }}
{%- for m in messages[-1:] %}({{ m.role }}{{ messages[(messages | length) - 2:] | length }})
{{- messages[messages | length > 1:] | length }}{%- endfor %}
{{- messages[messages | length > 1] is defined }}
{{- messages[[1, 0][messages | length - 1]] is defined }}
{%- macro visible(c, mark='') -%}
    {%- set text = c -%}
    {%- if c is string -%}{{ mark }}{{ text }}{%- else -%}(no text){%- endif -%}
{%- endmacro -%}
{%- macro names(l) -%}
    {%- for c in l %}{{ c.function.name if c.function is defined }}/{% endfor -%}
{%- endmacro -%}
{%- macro initials() -%}
    {%- set l = messages %}{% if messages | length > 2 %}{% set l = [{'role': '*'}] %}{% endif %}
    {%- for m in l %}{{ m.role[0] }}{{ m.role[-1] }},{% endfor -%}
{%- endmacro -%}
{{- initials() }}{{ messages[-1].reasoning_content | default("~") }}
{{- messages[0].content | d("_", true) }}
{%- macro flat(l, d=0) -%}
    {%- for x in l %}{% if x is string %}{{ x }}{% else %}({{ flat(x, d + 1) }}){% endif %}
    {%- endfor -%}
    {{- d }}{% if d < 1 %}<{% endif %}
{%- endmacro -%}
{%- macro keys(v) %}<{{ v | join(',') }}{{ v }}>{% endmacro %}
{%- set greet %}{% if messages %}{{ messages[0].role | trim }}{% endif %}!{% endset %}
{{- greet }}{{ greet | length }}
{%- for t in (tools or [])[::-1][:1] %}{{ t.type[1:3] }}{{ t.function.name[-2:] }}{% endfor %}
{%- macro gq(m) %}{% if m is defined %}{{ m.role }}{% endif %}{% endmacro %}
{%- macro gz(t) %}{{ '<' + t + '>' }}{% endmacro %}
{%- set gy = namespace(k=[0]) %}{% set gx = messages[gy.k[0]] %}
{%- if gx.content is string %}{{ gz(gx.content) }}{% endif %}
{%- if messages %}{{ (messages | last).role }}{{ messages[0].role | last }}{% endif %}
{%- if messages and messages[-1].content is string %}
    {{- (messages[-1].content.split('</think>') | last).strip() | first is defined }}{% endif %}
{%- set gw = namespace(n=0) %}
{%- macro gv(c) %}{% set gw.n = gw.n + 1 %}{{ gy.k[0] }}{{ c }}{% endmacro %}
{%- for m in messages %}{{ gv(m.role) }}{% endfor %}{{ gw.n }}
{%- macro ga(a, b) %}{{ a }}{% endmacro %}{{ ga(1, gv('u')) }}{{ gw.n }}
{%- set gb = none %}{% if messages | length > 1 %}{% set gb = messages[1] %}{% endif %}
{%- if gb and gb.content %}<{{ gb.content }}>{% endif %}{{ gb is none }}{{ gb.role }}
{%- set gb = messages[-1] if messages | length > 2 else none %}{{ gb is none }}{{ gb.role }}
{%- set gk = namespace(s='') %}{% for m in messages %}{% if gk.s and m.role != 'user' %}
    {%- set gk.s = gk.s + '+' + m.role %}{% else %}{% set gk.s = m.role ~ ':' %}{% endif %}
    {%- endfor %}{{ gk.s }}
{%- for m in messages %}{% set gc = '<' + m.role %}{{ gc[1:(gc | length) - 1] }}{% endfor %}
{%- set gh = messages and messages[0].role == 'system' %}{% if not gh %}(no system){% endif %}
{%- set gu = none %}{% if messages | length > 1 %}{% set gu = '<' + messages[1].role %}{% endif %}
    {{- gu is none }}{{ gu | length if gu is not none }}{% if gu %}{{ gu.strip() }}{% endif %}
{%- set gj = messages[0].role if messages else '' %}{{ gj | length }}
    {%- if tools %}{% set gj = tools[0].type %}{% endif %}{{ gj }}
{%- for t in tools or [] %}{{ loop.previtem.type if not loop.first }}
    {{- loop.nextitem.function.name if not loop.last }}{% endfor %}
{%- for m in messages %}{% if m.role == 'function' %}{% for k, v in m.content.items() %}{{ k }}
    {%- endfor %}{% endif %}{% endfor %}
{%- macro gp(t) %}{% for k in t %}{{ k }}.{% endfor %}{% endmacro %}{% set gd = namespace(l=[]) %}
    {%- for t in tools or [] %}{% set gd.l = gd.l + [gp(t.type)] %}{% endfor %}
    {{- gd.l | join(',') }}
{%- for t in tools or [] %}{% for k, v in t.function | dictsort %}{{ k }}{% endfor %}
{%- for t in tools or [] %}{{ t.type.upper() }}{{ t.type.isalpha() }}{% endfor %}
    {%- if t.strict is boolean %}(b){% elif t.strict is integer %}(i){% endif %}
    {%- if t.strict is false %}(f){% endif %}{{ add_generation_prompt is true }}
    {{- keys(t.function) }}{{ ['a', 'b'] | join(t.function.n) }}
    {{- (t.type ~ t.function) | length }}
    {%- for k in t.function %}{{ t.function[k] is string }}{% endfor %}
    {%- for k in t.function.keys() %}{{ k }}{% endfor %}{{ t.function.values() | length }}
    {%- for k, v in t.function.items() %}{% if v is not string %}{% set v = v | tojson %}{% endif %}
        {{- k + '=' + v }};{% endfor %}
    {%- for k, v in t.function.items() %}{% if k == 'name' %}{% set v = 'f.' ~ v %}{% endif %}
        {{- v }};{% endfor %}
    {{- [t.type, t.type | upper, 1, true] | unique | list }}{{ t.function | unique(true) | list }}
    {{- t.function | sort(true) }}
    {{- messages[0].role[t.function.n] }}{{ messages[t.function.n] is defined }}
    {{- gq(messages[t.function.n]) }}
    {{- [{'k': t.type, 'i': 1}, {'k': 'F', 'i': 2}] | sort(attribute='k')
        | map(attribute='i') | list }}
    {{- 'name' in t.function.keys() }}{{ (t.function.keys() | length) * loop.index * 3 }}
    {{- loop.first * 7 + loop.last }}{{ loop.index in t.function.values() }}
    {%- endfor %}
{%- if tools %}{% macro gt(t) %}[{{ t.type }}]{% endmacro %}{% endif %}
{%- for t in tools or [] %}{{ gt(t) }}{% endfor %}
{%- macro gi(s) %}{% if s.name is defined %}N{% endif %}{% if s.send is defined %}S{% endif %}
    {%- if s is iterable %}I{% endif %}{% if s is mapping %}M{% endif %}{% endmacro %}
{%- for t in tools or [] %}{{ gi(t.function | items) }}{% endfor %}
{%- set ns = namespace(roles='') %}
{%- set ns.user = false %}
{%- set users = messages | selectattr('role', 'equalto', 'user') | list %}
{%- set count = namespace(n=0, sum=0) %}
{%- set rv = namespace(s='') %}
{%- for message in messages[::-1] %}{% if loop.first %}({{ message.role }} last){% endif %}
    {%- set rv.s = rv.s + message.role[0] %}
    {{- loop.nextitem.role if loop.nextitem is defined else '^' }}
{%- endfor %}{{ rv.s }}
{%- for m in messages | reverse %}{{ m.role[0] }}{{ loop.revindex }}{% endfor %}
{{- messages[0].role | reverse }}
{%- set rl = ['x', messages[0].role] %}{{ rl | reverse | join('-') }}
{%- for m in messages if m.role != 'system' %}
    {{- loop.previtem.role if loop.previtem is defined else '<' }}
{%- endfor %}{{ ['', 'one', 'two'][messages | length] }}
{%- for i in range(messages | length - 1, -1, -1) if messages[i].role == 'user' %}
    {{- i }}{% if loop.last %}={{ loop.length }}{% endif %}
{%- endfor %}
{%- set others = messages[1:] | rejectattr('role', 'equalto', 'user') | list %}
{%- if others %}[{{ others | length }} others, last {{ others[-1].role }}]{% endif %}
{%- for message in loop_messages %}
    {%- if loop.first and system is not defined %}{{ bos_token }}{% endif %}
    {%- set role = message['role'] %}
    {%- if loop.first %}{{ '[' + role | tojson(indent=4) + ']' }}{% endif %}
    {%- if loop.first %}{{ (role == 'user') | string }}{% endif %}
    {%- if loop.last %}({{ role[1:-1] }}{{ role[:2] }}{{ role[::-2] }}){% endif %}
    {%- if loop.first %}[{{ (' ' + role + ' \n') | trim }}]{% endif %}
    {%- set head = '<|im_start|>' + role + '\n' + ('(first) ' if loop.first else '') %}
    {%- set ns.roles = ns.roles + role + ' ' %}
    {%- if role == 'user' %}{% set ns.user = true %}{% endif %}
    {%- if (role == 'user') != (loop.index0 % 2 == 0) %}(turn){% endif %}
    {%- set count.n = count.n + 1 %}{% if count.n % 2 == 0 %}(even){% endif %}
    {%- set count.sum = count.sum + loop.index %}{% if count.sum % 3 == 0 %}(3){% endif %}
    {%- if -count.n % 3 == 1 %}(-){% endif %}
    {%- if loop.index0 > 0 and messages[loop.index0 - 1].role == role %}(again){% endif %}
    {%- if loop.last %}<{{ role[0] }}{{ role[-1] }}{{ role.text is defined }}>{% endif %}
    {%- if message['content'] is none and sep %}(none){% endif %}
    {%- if message['content'] is not string and message['content'] is iterable %}(parts){% endif %}
    {%- if message['content'] is sequence and loop is not sequence %}(seq){% endif %}
    {%- for call in message.tool_calls %}{{ call | tojson }}{% endfor %}
    {%- for call in message.tool_calls %}{% for k, v in call.items() %}{{ k }}={{ v | tojson }}
    {%- endfor %}{% for k, v in call.function | items %}{{ k }}
    {%- endfor %}{% endfor %}
    {%- if 'tool_calls' in message %}(calls){% endif %}
    {{- message.get('reasoning_content', '-') }}{{ message.get('tool_calls') is none }}
    {{- names(message.tool_calls) }}
    {%- if loop.first %}{{ (message.role | safe) ~ '!' }}{% endif %}
    {%- if message.role not in ['system', 'tool'] %}(talk){% endif %}
    {%- if message == messages[-1] %}(last msg){% endif %}
    {%- for n in messages if n.role == message.role %}
    {%- if loop.last %}({{ loop.length }} same){% endif %}{% endfor %}
    {%- if loop.last %}{% set many = loop.index > 1 %}{% if many %}(many){% endif %}{% endif %}
    {%- set either = message['content'] or role %}{{ either }}{{ loop.index and 2 }}
    {%- if 'content' not in message %}(no content){% endif %}
    {%- if message is mapping and message['content'] is not mapping %}(dict){% endif %}
    {%- if role.startswith('u') and role.endswith('r') %}({{ role.strip('ru') }}){% endif %}
    {%- if loop.last %}<{{ role.split('s')[0] }}|{{ role.split('s')[-1] }}>{% endif %}
    {%- if loop.last %}{{ visible(message.content, mark='>') }}
    {%- set vis = visible(message.content, mark='<') %}{{ vis }}{% endif %}
    {%- if message['content'] is not defined and loop.index0 > 0 %}
        {{- raise_exception('no content') }}
    {%- elif role == 'user' or role == 'system' %}
{{ head + message['content'] | trim }}<|im_end|>
    {% elif not (role == 'assistant') %}
        {{- raise_exception('unknown role') }}
    {%- else %}
<|im_start|>assistant \u2192 {{ message['content'] }}{% if loop.last %}{{ eos_token }}
        {%- endif %}<|im_end|>
    {% endif %}
{%- endfor %}
{%- if ns.user and ns.roles != 'user ' %}[{{ '<' + ns.roles + '>' }}]
{%- elif ns.user %}[{{ ns.roles }}]{% endif %}
{%- if ns.roles and (ns.roles + 'x') != 'user x' %}(more){% endif %}
{{- '{' + (ns.roles if messages | length > 1 else '-') + '}' }}
{%- if (messages[0].content if ns.user else ns.roles) is defined %}(def){% endif %}
{%- if 'assistant user' in ns.roles + 'x' %}(asst){% endif %}
{%- if rv.s + 'ser ' == ns.roles %}(same){% endif %}
{%- if messages | length > 1 and messages[1].reasoning_content is defined %}
    {{- '<think>' + messages[1].reasoning_content + '</think>' }}
{%- endif %}
{%- if messages and messages[0].name is defined %}[name {{ messages[0].name }}]{% endif %}
{%- set pick = [7, 3, 9][messages | length] %}{% if pick is defined %}({{ pick + 1 }}){% endif %}
{%- set lp = namespace(l=[]) %}{% for m in messages %}{% set lp.l = lp.l + [m.role] %}{% endfor %}
{{- (lp.l + ['end']) | join('/') }}
{%- set dl = namespace(l=[]) %}{% for m in messages %}
    {%- set dl.l = dl.l + [{'r': m.role, 'n': 1}] %}{% endfor %}
{%- for d in dl.l %}<{{ d.r }}{{ d['n'] }}{{ 'r' in d }}>{% endfor %}{{ dl.l | tojson }}
{{- dl.l | tojson(separators=(',', ':')) }}
{%- set dl = namespace(n=messages | length) %}{{ dl.n }}{{ dl.l is defined }}
{%- macro gs(a) %}[{{ a }}]{% endmacro %}{{ gs(2) }}
{%- macro gc(k) %}({{ caller(k) }}){% endmacro %}{% for m in messages %}
{%- call(i) gc(loop.index) %}{{ i }}{{ m.role }}{% endcall %}{% endfor %}
{%- for m in messages %}{% with r = m.role, i = loop.index %}{% set r = r | upper %}
{{- i }}{{ r }}{% endwith %}{% endfor %}
{%- filter replace('a', '4') | upper %}{% for m in messages %}{{ m.role }}{% endfor %}
{%- endfilter %}
{%- set sf | trim | length %} {% for m in messages %}{{ m.role }} {% endfor %}{% endset %}
{{- sf + 1 }}
{{- messages | selectattr('role', 'in', ['user', 'system']) | list | length }}
{{- messages | map(attribute='role') | reject('in', ('user',)) | join(',') }}
{{- messages | rejectattr('role', '==', messages[-1].role) | list | length }}
{{- messages | map(attribute='role') | select('in', [messages[0].role, 'x']) | join(',') }}
{{- messages | rejectattr('content', 'sequence') | list | length }}
{{- [1, 1.5, true, {}, 'a'] | select('number') | list }}
{{- [3, 1, 2] | reject('le', 1) | list }}{{ ['b', 'a'] | select('>', 'a') | list }}
{%- if tools | selectattr('nope', 'eq', 1) %}G{% endif %}
{{- not (messages | map(attribute='role')) }}
{{- tools | selectattr('type') is iterable }}{{ messages | map(attribute='role') is sequence }}
{{- [1, 2, 3, 6] | select('odd') | list }}{{ [1, 2, 3, 6] | reject('divisibleby', 3) | list }}
{%- if tools %}{{ tools[-1].strict is odd }}{{ tools[-1].function.n is not even }}{% endif %}
{{- messages | selectattr('role', 'equalto', 'user') | rejectattr('name')
    | map(attribute='content') | join('|') }}
{%- set gsa = namespace(r='user') %}
{%- for m in messages | selectattr('role', 'equalto', gsa.r) %}{{ m.role }}
{%- set gsa.r = 'assistant' %}{% endfor %}
{%- macro gls() %}{% set x = messages | map(attribute='role') | list %}{{ x }}
{{- x | join('/') }}{% endmacro %}{{ gls() }}
{%- set gs = namespace(s='') %}{% for t in tools or [] %}{% set gs.s = gs.s + t.type %}
{%- endfor %}{{ gs.s }}
{%- if not tools %}{% set gs.s = 'none' %}{% endif %}{{ gs.s }}
{%- set hs = namespace(s='[') %}{% set hs.s = hs.s + gs.s + ']' %}{{ hs.s }}
{%- set aself = namespace(r='') %}{% for m in messages %}
    {%- set aself.r = aself.r + m.role[0] + aself.r %}{% endfor %}{{ aself.r }}
{%- set gf = namespace(r='') %}{% for m in messages %}{% set gf.r = gf.r + m.role %}
    {%- endfor %}{{ gf.r | upper }}{{ gf.r[1:3] }}{{ gf.r.startswith('s') }}{{ gf.r | length }}
{%- set ni = namespace() %}{% if messages | length > 1 %}{% set ni.a = messages[1].role %}
    {%- endif %}{{ ni.a is defined }}{{ ni.a }}
{%- for d in messages + [{'role': 'x'}] %}{{ d['role'] | length }}{{ 'content' in d }}{% endfor %}
{%- for m in messages %}{{ (m.content | list) | join('.') }}
    {{- ({'k': m.role} | list) | join }}{{ m.role | join('.') }}{% endfor %}
{%- for m in messages %}{% set nsm = namespace(k=0) %}
    {%- for c in m.role %}{% set nsm.k = nsm.k + 1 %}{% endfor %}{{ nsm.k }}{% endfor %}
{%- set lm = messages %}{% if messages | length > 2 %}{% set lm = [{'role': 'n'}] %}{% endif %}
{%- for m in lm %}{{ m.role }}{% endfor %}
{%- if messages %}{{ flat(['f', [messages[0].role, ['g']]]) }}{% endif %}
{%- if messages %}{{ (messages[-1].role ~ "\u00df") | upper }}{% endif %}
{%- if messages %}{{ messages[0].role | map('upper') | list | join(',') }}{% endif %}
{%- if messages %}{{ (messages[-1].role ~ "\u03a3 \u03a3") | lower }}
    {{- messages[0].role | capitalize }}{{ (messages[0].role ~ '-x yZ') | title }}
    {{- messages[0].role | replace('s', 'S', 1) }}{{ (messages[0].role ~ ',x').split(',')[1] }}
    {{- messages[0].role.replace('e', 'E', 1) }}{{ messages[0].role.split('s') | length }}
    {%- set sp = messages[0].role.split('s') %}{{ sp | length }}{{ sp[-1] }}
    {%- set gsm = (messages[0].role ~ ',x,y').split(',', 1) %}{{ gsm[-1] }}{{ gsm | length }}
    {%- for p in messages[0].role.split('s', maxsplit=1) %}<{{ p }}>{% endfor %}
    {{- [messages | length, 2] | min }}{{ [messages[0].role | length, 1, 3] | max }}
    {%- if messages[0].role %}{% macro gm(x) %}<{{ x }}>{% endmacro %}{{ gm(1) }}{% endif %}
    {%- if messages[0].role %}{% macro gn(n) %}({{ n }}){% endmacro %}
        {%- macro gr(n) %}{% if n > 0 %}{{ gr(n - 1) }}{{ gn(n) }}{% endif %}{% endmacro %}
        {{- gr(2) }}
    {%- endif %}
    {{- [{'a': messages[0].role}, {}] | map(attribute='a', default='-') | list | join(',') }}
    {{- messages | map(attribute='role') | join(',') }}
    {{- messages | rejectattr('role', 'eq', 'system') | map(attribute='role') | join(',') }}
    {%- for m in messages | rejectattr('role', 'eq', 'system') %}{{ loop.index }}{% endfor %}
    {%- endif %}
{%- set g2 = messages[0].role if messages else '' %}
{%- if messages | length > 1 %}{% set g2 = false %}{% endif %}
{{- g2 }}{{ g2 != false }}
{%- set g3 = messages %}{% if messages %}{% set g3 = g3 + [{'role': 'z'}] %}{% endif %}
{%- for m in g3 | rejectattr('role', 'equalto', 'system') | list %}{{ m.role }},{% endfor %}
{{- [messages[0].role if messages, 'x', ''] | reject('equalto', 'user') | join('/') }}
{%- set g4 = dict({'a': 1, 'b': 2}, b=3, c=messages | length) %}{{- g4 | tojson }}
{%- if messages %}{{ dict(messages[0], role='R').role }}{% endif %}
{%- for m in g3[:-1][::-1] %}{{ m.role }}.{% endfor %}
{%- set g5 = [('n' ~ (messages | length)) | tojson, messages[0].role | tojson if messages] %}
{{- g5 | join }}
{%- macro gml(ms) %}{% set gnl = namespace(l=[]) %}
    {%- for m in ms %}{% set gnl.l = gnl.l + [m.role] %}{% endfor %}
    {{- gnl.l | join(",") }}{% endmacro %}{{ gml(messages) }}
{%- macro gfl() %}{% set e = reasoning_effort if reasoning_effort is defined else 0.9 %}
    {%- set n = e | float %}{% if n < 0.0 %}{{ raise_exception('e') }}{% endif %}{{ n }}
    {%- endmacro %}
{{- gfl() }}
{%- set gtk = {'user': 'U', 'assistant': 'A', 'system': 'S'} %}{% for m in messages %}
    {%- if m.role in gtk %}{% set gh = namespace(t=gtk[m.role]) %}{% set gh.t = gh.t ~ loop.index %}
    {{- gh.t }}{% endif %}{% endfor %}
{%- if tools %}{{ tools | tojson(sort_keys=true, separators=(',', ':')) }}{% endif %}
{%- macro roles(ms) %}{% for m in ms %} {{ m.role }} {% endfor %}{% endmacro %}
{%- if messages %}[{{ roles(messages) | trim }}]{% endif %}
{%- macro br(t) %}<{{ t | trim }}>{% endmacro %}{{ br(roles(messages)) }}{{ '|' ~ roles(messages) }}
{%- if (roles(messages) | trim) == 'user' %}(one user)
    {%- elif roles(messages) | length > 9 %}(long){% endif %}
{%- if add_generation_prompt and messages[-1].role != 'assistant' %}
    {%- if messages | length > 2 %}(long) {% endif %}<|im_start|>assistant "??="
{% endif %}
"""

# The tokenizer_config.json of a case (its special token roles, its chat
# template), if any.
CONFIGS: dict[str, dict] = {
    "template_processing": {"bos_token": "<s>",
                            "eos_token": {"__type": "AddedToken", "content": "</s>"},
                            "pad_token": None},
    "cleanup": {"clean_up_tokenization_spaces": True,
                "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": True},
    "chat_template": {"bos_token": "<s>", "eos_token": "</s>", "chat_template": _CHAT_TEMPLATE},
    "chat_tool_use": {"bos_token": "<s>", "eos_token": "</s>", "chat_template": [
        {"name": "default", "template": "{% macro f(m) %}[{{ m.role }}]{% endmacro %}\n"
                                        "{% for m in messages %}{{ f(m) }}{{ m.content }}\n"
                                        "{% endfor %}\n"},
        {"name": "tool_use", "template": "\n{% macro f(t) %}<{{ t.function.name }}>"
                                         "{% endmacro %}{% for t in tools %}{{ f(t) }}"
                                         "{% endfor %}{{ messages | length }}  \n"}]},
    "bert": {"clean_up_tokenization_spaces": True, "cls_token": "[CLS]", "sep_token": "[SEP]",
             "unk_token": "[UNK]"},
}

# The conversations the chat template of a case renders
# (<name>.chat.json: the prompt of transformers' apply_chat_template, or
# {"error": ...}).
CHATS: list[dict] = [
    {"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True},
    {"messages": [{"role": "system", "content": "Be brief."},
                  {"role": "user", "content": " x\ny\u3000\n"},
                  {"role": "assistant", "content": "\u00e9 \U0001f642 ??/"}],
     "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "a"},
                  {"role": "assistant", "content": "b", "reasoning_content": "r"},
                  {"role": "user", "content": ""}], "add_generation_prompt": True},
    {"messages": [{"role": "user", "content": None}], "add_generation_prompt": True},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": None}],
     "add_generation_prompt": False},
    {"messages": [{"role": "tool", "content": "1"}], "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "1", "name": "f", "tool_call_id": "x"}],
     "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
     "add_generation_prompt": True},
    {"messages": [{"role": "system", "content": "s"}], "add_generation_prompt": True},
    {"messages": [{"role": "system", "content": None}], "add_generation_prompt": True},
    {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
     "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "w?"}], "add_generation_prompt": True,
     "tools": [{"type": "function", "function": {
         "name": "weather", "description": "In \"°C\".\n",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                        "required": ["city"]}}, "strict": True},
               {"type": "function", "function": {"name": "now", "n": 2}, "strict": 1,
                "e": 1.5e-07}]},
    {"messages": [{"role": "user", "content": "a"}], "add_generation_prompt": False,
     "tools": []},
]

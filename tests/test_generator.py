"""Feature tests of the generator: byte-level BPE, NFC, Split, Digits,
Punctuation, added tokens, post-processors.

Each test builds a small tokenizer.json; the expected ids were recorded once
with ``tokenizers`` 0.23.3 (``Tokenizer.from_str(...).encode(text).ids``).
The generated C is compiled with the flags of the C code requirements.
"""

from __future__ import annotations

import datetime
import itertools
import json
import random
import re
import shutil
import subprocess
import time
import unicodedata

import pytest
from darts import MAP as PC_MAP
from darts import charsmap
from golden_cases import DATE

from emx_tokenizer_cgen import UnsupportedError, generate, generator
from emx_tokenizer_cgen.generator import bytes_to_unicode

CFLAGS = ["-std=c99", "-O1", "-Wall", "-Wextra", "-Wshadow", "-pedantic", "-Werror"]

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

_B2U = bytes_to_unicode()


def _tokenizer(merges, *, extra=(), pre=None, added=(), ignore_merges=False, drop=()):
    """Byte-level BPE: byte b has id b (unless dropped), then the merges'
    tokens and *extra*, then the *added* tokens (content, overrides)."""
    vocab = {}
    for b in range(256):
        if b not in drop:
            vocab[_B2U[b]] = len(vocab)
    for m in merges:
        a, b = m.split(" ")
        vocab.setdefault(a + b, len(vocab))
    for e in extra:
        vocab.setdefault(e, len(vocab))
    added_tokens = []
    for i, (content, overrides) in enumerate(added):
        token = {"id": len(vocab) + i, "content": content, "single_word": False,
                 "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        token.update(overrides)
        added_tokens.append(token)
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": added_tokens, "normalizer": None,
        "pre_tokenizer": pre or _byte_level(use_regex=True),
        "post_processor": None, "decoder": None,
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": ignore_merges,
                  "vocab": vocab, "merges": list(merges)},
    }


def _nfc_tokenizer(merges, **kwargs):
    tokenizer = _tokenizer(merges, **kwargs)
    tokenizer["normalizer"] = {"type": "NFC"}
    return tokenizer


def _byte_level(use_regex=False):
    return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
            "use_regex": use_regex}


def _digits(individual):
    pre = {"type": "Digits", "individual_digits": individual}
    return {"type": "Sequence", "pretokenizers": [pre, _byte_level()]}


# Merges across character boundaries: "1 2", "a 1", then the last byte of
# U+00B2 with the first of U+2167, the last of U+11DE0 with the first of
# U+11DE1, "x" with the first byte of U+00B2, "z" with the first of U+0663.
_DIGIT_MERGES = ["1 2", "a 1", f"{_B2U[0xB2]} {_B2U[0xE2]}", f"{_B2U[0xA0]} {_B2U[0xF0]}",
                 f"x {_B2U[0xC2]}", f"z {_B2U[0xD9]}"]


def _seq(*pre):
    return {"type": "Sequence", "pretokenizers": list(pre)}


def _punct(behavior):
    return {"type": "Punctuation", "behavior": behavior}


# Merges across character boundaries: "a ,", ", .", ". b", "x" with the
# first byte of U+166D, the last byte of U+2E43 with "y", U+00BF with "c".
_PUNCT_MERGES = ["a ,", ", .", ". b", f"x {_B2U[0xE1]}", f"{_B2U[0x83]} y",
                 f"{_B2U[0xBF]} c"]
# For levels after ByteLevel: "123", "3 4", U+00B2 and U+00BF as one token
# each (C2 B2, C2 BF), "cd".
_BYTE_MERGES = ["1 2", "12 3", "3 4", f"{_B2U[0xC2]} {_B2U[0xB2]}",
                f"{_B2U[0xC2]} {_B2U[0xBF]}", "c d"]
_FALCON = _seq(_punct("Contiguous"), _byte_level(True),
               {"type": "Digits", "individual_digits": False},
               {"type": "Split", "pattern": {"Regex": "[0-9][0-9][0-9]"}, "behavior": "Isolated",
                "invert": False})


_SPECIAL = {"<s>": {"id": "<s>", "ids": [257], "tokens": ["<s>"]},
            "</s>": {"id": "</s>", "ids": [258, 257], "tokens": ["</s>", "<s>"]}}


def _template(*items):
    """TemplateProcessing; "$A" is the text, other items special tokens."""
    single = [{"Sequence": {"id": i[1:], "type_id": 0}} if i.startswith("$")
              else {"SpecialToken": {"id": i, "type_id": 0}} for i in items]
    return {"type": "TemplateProcessing", "single": single, "pair": single,
            "special_tokens": _SPECIAL}


def _post(post):
    """Added tokens <s> (257), </s> (258), and *post* as post-processor."""
    tokenizer = _tokenizer(["a b"], added=[("<s>", {}), ("</s>", {})])
    tokenizer["post_processor"] = post
    return tokenizer


def _split(pattern, behavior, invert=False, kind="Regex"):
    pre = {"type": "Split", "pattern": {kind: pattern}, "behavior": behavior, "invert": invert}
    return {"type": "Sequence", "pretokenizers": [pre, _byte_level()]}


_SP = "▁"


def _char_tokenizer(chars, merges=(), *, normalizer=None, pre=None, added=(), unk=None,
                    fuse=False, fallback=False, drop=()):
    """BPE over characters: <unk> (id 0) if *unk*, the <0xXX> tokens if
    *fallback* (unless in *drop*), the characters, the merges' tokens, then
    the *added* tokens (content, overrides)."""
    vocab = {"<unk>": 0} if unk else {}
    if fallback:
        for b in range(256):
            if b not in drop:
                vocab[f"<0x{b:02X}>"] = len(vocab)
    for c in chars:
        vocab.setdefault(c, len(vocab))
    for m in merges:
        a, b = m.split(" ")
        vocab.setdefault(a + b, len(vocab))
    tokenizer = _tokenizer([], added=added)
    tokenizer["added_tokens"] = [{**t, "id": len(vocab) + i}
                                 for i, t in enumerate(tokenizer["added_tokens"])]
    tokenizer.update(normalizer=normalizer, pre_tokenizer=pre)
    tokenizer["model"].update(vocab=vocab, merges=list(merges), unk_token="<unk>" if unk else None,
                              fuse_unk=fuse, byte_fallback=fallback)
    return tokenizer


def _replace(src, dst):
    return {"type": "Replace", "pattern": {"String": src}, "content": dst}


# gemma: spaces become U+2581, the Split at " " never matches.
_GEMMA_NORM = _replace(" ", _SP)
_GEMMA_PRE = {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious",
              "invert": False}
# Phi-3: U+2581 in front of every segment, spaces become U+2581.
_PHI3_NORM = {"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": _SP},
                                                  _replace(" ", _SP)]}



def _metaspace_tokenizer(scheme, bos=False):
    """Metaspace (split false) as Mistral-7B; the template adds <s> if *bos*."""
    pre = {"type": "Metaspace", "replacement": _SP, "prepend_scheme": scheme, "split": False}
    tokenizer = _char_tokenizer("ab" + _SP, [f"{_SP} a", f"{_SP} {_SP}"], pre=pre,
                                added=[("<s>", {}), ("<m>", {"normalized": True,
                                                             "special": False})],
                                unk=True, fuse=True, fallback=True)
    if bos:
        tokenizer["post_processor"] = _template("<s>", "$A")
        tokenizer["post_processor"]["special_tokens"] = {
            "<s>": {"id": "<s>", "ids": [262], "tokens": ["<s>"]}}
    return tokenizer


_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>

/* argv[1]: cap; stdin: the text. */
int main(int argc, char **argv)
{
    static char text[4096];
    static uint32_t ids[4096];
    size_t len = fread(text, 1, sizeof text, stdin), n, i;
    n = tok_encode(text, len, ids, argc > 1 ? (size_t)atoi(argv[1]) : 4096);
    if (n == (size_t)-1) {
        printf("-1\n");
        return 0;
    }
    for (i = 0; i < n; i++)
        printf(" %lu", (unsigned long)ids[i]);
    printf("\n");
    return 0;
}
"""


@pytest.fixture
def encoder(tmp_path):
    """Compile a tokenizer; returns encode(text, cap=None) -> ids or -1
    (each build its own binary)."""
    builds = itertools.count()

    def build(tokenizer, extra_flags=()):
        n = next(builds)
        c = tmp_path / f"tok{n}.c"
        exe = tmp_path / f"tok{n}"
        c.write_text(generate(tokenizer) + _DRIVER, encoding="utf-8")
        subprocess.run(["gcc", *CFLAGS, *extra_flags, "-o", str(exe), str(c)], check=True)

        def encode(text, cap=None):
            args = [str(exe)] + ([str(cap)] if cap is not None else [])
            data = text if isinstance(text, bytes) else text.encode("utf-8")
            out = subprocess.run(args, input=data, capture_output=True,
                                 check=True).stdout.split()
            return -1 if out == [b"-1"] else [int(v) for v in out]

        return encode

    return build


# name: (a builder of the tokenizer, text -> expected ids)
CASES = {
    # Lowest rank first, whatever the position.
    "merge_order": (
        lambda: _tokenizer(["b c", "a b", "ab c"]),
        {"abc": [97, 256], "abcabc": [97, 256, 97, 256], "aaa bc": [97, 97, 97, 32, 256]},
    ),
    # A run of one pair merges from the left.
    "leftmost_run": (
        lambda: _tokenizer(["a a", "aa a"]),
        {"aaaaa": [256, 257], "aaaa": [256, 256]},
    ),
    # A merge that makes a pair of lower rank ends the round: "ab a" (rank 0)
    # goes before the second "a b" (rank 1).
    "round_stops": (
        lambda: _tokenizer(["ab a", "a b"]),
        {"abab": [256, 98], "ababab": [256, 98, 257]},
    ),
    # ignore_merges: a word in the vocabulary is one token, merges or not.
    "ignore_merges": (
        lambda: _tokenizer(["a b"], extra=["abc"], ignore_merges=True),
        {"abc": [257], "abcd": [256, 99, 100], "ab": [256]},
    ),
    "split_isolated": (
        lambda: _tokenizer(["a b"], pre=_split(r"\d", "Isolated")),
        {"ab1ab22b": [256, 49, 256, 50, 50, 98]},
    ),
    "split_removed_invert": (
        lambda: _tokenizer(["a b"], pre=_split("[a-z]+", "Removed", invert=True)),
        {"ab, ab!b": [256, 256, 98]},
    ),
    "split_removed_string": (
        lambda: _tokenizer(["a b"], pre=_split("-", "Removed", kind="String")),
        {"ab-ab--a": [256, 256, 97]},
    ),
    # Leftmost, then longest: "b<" (259) starts before "<s>" (257).
    "added_leftmost_longest": (
        lambda: _tokenizer(["a b"], added=[("<s>", {}), ("<s>x", {}), ("b<", {})]),
        {"ab<s>xab<s>ab<": [97, 259, 115, 62, 120, 97, 259, 115, 62, 97, 259],
         "<s<s>": [60, 115, 257]},
    ),
    # lstrip / rstrip take Unicode whitespace (U+3000) along.
    "added_strip": (
        lambda: _tokenizer(["a b"], added=[("<m>", {"lstrip": True, "rstrip": True})]),
        {"ab  <m>  ab": [256, 257, 256], " <m>　a": [257, 97]},
    ),
    # Tokens with normalized false are split off first.
    "added_raw_first": (
        lambda: _tokenizer(["a b"], added=[("aa", {"normalized": True, "special": False}),
                                   ("a<", {})]),
        {"aa<x": [97, 258, 120], "aaaa": [257, 257]},
    ),
    # Punctuation: ASCII punctuation or category P of Unicode 8.0 (U+166D
    # yes, U+2E43 no: new in 9.0), each alone ...
    "punctuation_isolated": (
        lambda: _tokenizer(_PUNCT_MERGES, pre=_seq(_punct("Isolated"), _byte_level())),
        {"a,.b": [97, 44, 46, 98], "x\u166dz": [120, 225, 153, 173, 122],
         "x\u2e43y": [120, 226, 185, 260], "\u00bfc": [194, 191, 99]},
    ),
    # ... as runs ...
    "punctuation_contiguous": (
        lambda: _tokenizer(_PUNCT_MERGES, pre=_seq(_punct("Contiguous"), _byte_level())),
        {"a,.b": [97, 257, 98], "\u00bfc": [194, 191, 99]},
    ),
    # ... or removed.
    "punctuation_removed": (
        lambda: _tokenizer(_PUNCT_MERGES, pre=_seq(_punct("Removed"), _byte_level())),
        {"a,.b": [97, 98], "x\u166dz": [120, 122], "x\u2e43y": [120, 226, 185, 260]},
    ),
    # After ByteLevel the splits see one character per byte (falcon-7b): byte
    # B2 of U+00B2 is the digit "\u00b2", C2 is not.
    "after_byte_level": (
        lambda: _tokenizer(_BYTE_MERGES, pre=_FALCON),
        {"12345": [257, 52, 53], "x\u00b2y": [120, 194, 178, 121], "\u00bfcd": [260, 261]},
    ),
    # An escaped ASCII punctuation character after ByteLevel.
    "split_escaped_after_byte_level": (
        lambda: _tokenizer(["a b"], pre=_seq(_byte_level(), _split(".", "Removed", kind="String")[
            "pretokenizers"][0])),
        {"ab.ab..a": [256, 256, 97]},
    ),
    # Byte BF ("\u00bf") is punctuation, byte B2 is not.
    "punctuation_after_byte_level": (
        lambda: _tokenizer(_BYTE_MERGES, pre=_seq(_byte_level(), _punct("Isolated"))),
        {"x\u00b2y": [120, 259, 121], "\u00bfcd": [194, 191, 261]},
    ),
    # The post-processor's special tokens around the text, also around none.
    "template_bos": (
        lambda: _post(_template("<s>", "$A")),
        {"": [257], "ab ab": [257, 256, 32, 256], "a<s>b": [257, 97, 257, 98]},
    ),
    # A special token of two ids; ByteLevel in a Sequence adds nothing.
    "template_around": (
        lambda: _post({"type": "Sequence", "processors": [
            {**_byte_level(True), "trim_offsets": True}, _template("<s>", "$A", "</s>")]}),
        {"": [257, 258, 257], "ab ab": [257, 256, 32, 256, 258, 257]},
    ),
    "roberta": (
        lambda: _post({"type": "RobertaProcessing", "sep": ["</s>", 258], "cls": ["<s>", 257],
                       "trim_offsets": True, "add_prefix_space": False}),
        {"": [257, 258], "a<s>b": [257, 97, 257, 98, 258]},
    ),
    "bert_processing": (
        lambda: _post({"type": "BertProcessing", "sep": ["</s>", 258], "cls": ["<s>", 257]}),
        {"": [257, 258], "ab ab": [257, 256, 32, 256, 258]},
    ),
    # Digits: every numeric character (Rust's char::is_numeric, Unicode 17.0:
    # U+00B2, U+2167, U+11DE0) alone ...
    "digits_individual": (
        lambda: _tokenizer(_DIGIT_MERGES, pre=_digits(True)),
        {"a12b 345": [97, 49, 50, 98, 32, 51, 52, 53],
         "x\u00b2\u2167y": [120, 194, 178, 226, 133, 167, 121],
         "\U00011de0\U00011de1z\u0663": [240, 145, 183, 160, 240, 145, 183, 161, 122, 217, 163]},
    ),
    # ... or runs of them.
    "digits_contiguous": (
        lambda: _tokenizer(_DIGIT_MERGES, pre=_digits(False)),
        {"a12b 345": [97, 256, 98, 32, 51, 52, 53],
         "x\u00b2\u2167y": [120, 194, 258, 133, 167, 121],
         "\U00011de0\U00011de1z\u0663": [240, 145, 183, 259, 145, 183, 161, 122, 217, 163]},
    ),
    # NFC: composes, reorders marks by class (Unicode 9.0: U+1DF6 is no mark
    # yet and stays in front of U+0316), Hangul.
    "nfc": (
        lambda: _nfc_tokenizer(["a b"]),
        {"e\u0301": [195, 169], "A\u030a\u0316": [195, 133, 204, 150],
         "\u1100\u1161\u11a8": [234, 176, 129], "a\u1df6\u0316": [97, 225, 183, 182, 204, 150]},
    ),
    # A non-normalized added token splits the text before NFC: no composition
    # across it.
    "nfc_segments": (
        lambda: _nfc_tokenizer(["a b"], added=[("<s>", {})]),
        {"e<s>\u0301": [101, 257, 204, 129], "e\u0301<s>": [195, 169, 257]},
    ),
    # A normalized added token matches by its normalized content.
    "nfc_added_content": (
        lambda: _nfc_tokenizer(["a b"], added=[("e\u0301x", {"normalized": True,
                                                              "special": False})]),
        {"e\u0301x": [257], "\u00e9x": [257]},
    ),
    # A byte without a token is dropped.
    "dropped_byte": (
        lambda: _tokenizer(["a b"], drop=[0x0B]),
        {"a\x0bb": [96, 97]},
    ),
    # BPE over characters: a character without a token is dropped (no
    # unk_token, no byte_fallback); merges by the ids of the characters.
    "char_merges": (
        lambda: _char_tokenizer("abc", ["a b", "ab c"]),
        {"abcab": [4, 3], "axb": [3], "x": []},
    ),
    # byte_fallback: the UTF-8 bytes as <0xXX> tokens, the unknown token if
    # one of them is missing (<0x09> here, as in gemma-2).
    "char_byte_fallback": (
        lambda: _char_tokenizer("ab", unk=True, fallback=True, drop=[9]),
        {"a\u00e9b": [256, 195, 169, 257], "a\tb": [256, 0, 257],
         "\U0001f600": [240, 159, 152, 128]},
    ),
    # fuse_unk: consecutive unknown characters are one unknown token ...
    "char_unk_fuse": (
        lambda: _char_tokenizer("ab", unk=True, fuse=True),
        {"axyb": [1, 0, 2], "xy": [0], "a\u00e9": [1, 0]},
    ),
    # ... else one each.
    "char_unk": (
        lambda: _char_tokenizer("ab", unk=True),
        {"axyb": [1, 0, 0, 2], "xy": [0, 0]},
    ),
    # Byte fallback tokens do not end a pending unknown token: it comes after
    # them and fuses across them (tokenizers' BPE::merge_word).
    "char_unk_byte_fallback": (
        lambda: _char_tokenizer("ab", ["a b"], unk=True, fuse=True, fallback=True, drop=[9]),
        {"\t\t\u00e9\tb": [195, 169, 0, 257], "a\t\u00e9b": [256, 195, 169, 0, 257],
         "\t\u00e9": [195, 169, 0]},
    ),
    # Replace " " by U+2581 (gemma; its Split at " " never matches).
    "char_replace": (
        lambda: _char_tokenizer("ab" + _SP, [f"{_SP} b", f"a {_SP}b"], normalizer=_GEMMA_NORM,
                                pre=_GEMMA_PRE),
        {"a b": [4], "a  b ": [0, 2, 3, 2], " ": [2]},
    ),
    # Prepend U+2581 to every non-empty segment, also after an added token
    # (Phi-3).
    "char_prepend": (
        lambda: _char_tokenizer("ab" + _SP, [f"{_SP} a", f"{_SP} {_SP}"], normalizer=_PHI3_NORM,
                                added=[("<s>", {}), ("<m>", {"rstrip": True})]),
        {"a<s>b": [3, 5, 2, 1], " ": [4], "": [], "<s>": [5], "a b": [3, 2, 1],
         "<m>  a": [6, 3], "a <s> ": [3, 2, 5, 4]},
    ),
    # Metaspace: spaces become U+2581, which is prepended to a segment not
    # starting with it; with prepend_scheme first only at the start of the
    # text (Mistral-7B) ...
    "metaspace_first": (
        lambda: _metaspace_tokenizer("first"),
        {"a": [260], " a": [260], "a b": [260, 259, 258], "<s>a": [262, 257],
         "a<s>b": [260, 262, 258], "a<s> b": [260, 262, 259, 258], f"{_SP}a": [260],
         "  ": [261], "<m>a": [263, 257], "x": [259, 121]},
    ),
    # ... also behind the post-processor's <s> ...
    "metaspace_first_bos": (
        lambda: _metaspace_tokenizer("first", bos=True),
        {"": [262], "a": [262, 260], "<s>a": [262, 262, 257], "a<s>b": [262, 260, 262, 258]},
    ),
    # ... or to every segment ...
    "metaspace_always": (
        lambda: _metaspace_tokenizer("always"),
        {"a": [260], "<s>a": [262, 260], "a<s>b": [260, 262, 259, 258], "<m>a": [263, 260],
         "a<s> b": [260, 262, 259, 258]},
    ),
    # ... or never.
    "metaspace_never": (
        lambda: _metaspace_tokenizer("never"),
        {"a": [257], " a": [260], "a<s>b": [257, 262, 258], "x": [121]},
    ),
}


def test_fixture_builds_apart(encoder, decoder, streamer):
    """Each build of a fixture is its own binary: an earlier one stays live."""
    plain, stripped = _tokenizer(["a b"]), dict(_tokenizer(["a b"]),
                                                normalizer={"type": "StripAccents"})
    encode_plain = encoder(plain)
    encode_stripped = encoder(stripped)
    assert encode_plain("a\u0301") == [97, 204, 129]
    assert encode_stripped("a\u0301") == [97]
    decode_a = decoder(_tokenizer(["a b"], added=[("<s>", {})]))
    decode_b = decoder(_tokenizer(["a b"], added=[("<t>", {})]))
    assert (decode_a([257], skip=False), decode_b([257], skip=False)) == ("<s>", "<t>")
    stream_a = streamer(_tokenizer(["a b"], added=[("<s>", {})]))
    stream_b = streamer(_tokenizer(["a b"], added=[("<t>", {})]))
    assert (stream_a([257], skip=False), stream_b([257], skip=False)) == (["<s>"], ["<t>"])


def test_chat_fixture_builds_apart(chat):
    """Each build of the chat fixture is its own binary."""
    body = "{{ messages[0]['content'] }}"
    render_a, render_b = chat("A" + body), chat("B" + body)
    assert (render_a([("user", "x")]), render_b([("user", "x")])) == ("Ax", "Bx")


@pytest.mark.parametrize("name", CASES)
def test_encode(encoder, name):
    build, expected = CASES[name]
    encode = encoder(build())
    for text, ids in expected.items():
        assert encode(text) == ids, text


def test_cap(encoder):
    encode = encoder(_tokenizer(["a b"]))
    assert encode("") == []
    assert encode("ab ab", cap=5) == [256, 32, 256]  # cap >= len suffices
    assert encode("ab ab", cap=2) == -1


def test_cap_special(encoder):
    """cap >= len + the number of special tokens suffices."""
    encode = encoder(_post(_template("<s>", "$A", "</s>")))
    assert encode("ab ab", cap=5 + 3) == [257, 256, 32, 256, 258, 257]
    assert encode("", cap=3) == [257, 258, 257]
    assert encode("", cap=2) == -1
    assert encode("ab ab", cap=3) == -1


def _trunc(max_length, direction="Right", strategy="LongestFirst", stride=0):
    return {"direction": direction, "max_length": max_length, "strategy": strategy,
            "stride": stride}


def _pad(strategy="BatchLongest", direction="Left", multiple=None):
    return {"strategy": strategy, "direction": direction, "pad_to_multiple_of": multiple,
            "pad_id": 300, "pad_type_id": 0, "pad_token": "<pad>"}


_TEXTS = ["", "a", "ab ab", "ab ab ab b"]


@pytest.mark.parametrize(("post", "truncation", "padding", "expected"), [
    # The text's ids are cut to max_length less the special tokens (3): the
    # first (Right) ...
    (True, _trunc(5), None, [[257, 258, 257], [257, 97, 258, 257], [257, 256, 32, 258, 257],
                             [257, 256, 32, 258, 257]]),
    # ... or the last (Left) ...
    (True, _trunc(5, "Left"), None, [[257, 258, 257], [257, 97, 258, 257],
                                     [257, 32, 256, 258, 257], [257, 32, 98, 258, 257]]),
    # ... none with max_length below the special tokens, all at it.
    (True, _trunc(2), None, [[257, 258, 257], [257, 97, 258, 257],
                             [257, 256, 32, 256, 258, 257],
                             [257, 256, 32, 256, 32, 256, 32, 98, 258, 257]]),
    (True, _trunc(3, "Left"), None, [[257, 258, 257]] * 4),
    # OnlyFirst is LongestFirst for one text; the stride only makes overflows.
    (True, _trunc(5, strategy="OnlyFirst", stride=1), None,
     [[257, 258, 257], [257, 97, 258, 257], [257, 256, 32, 258, 257],
      [257, 256, 32, 258, 257]]),
    # BatchLongest pads one text only to a multiple, ...
    (True, None, _pad(), [[257, 258, 257], [257, 97, 258, 257], [257, 256, 32, 256, 258, 257],
                          [257, 256, 32, 256, 32, 256, 32, 98, 258, 257]]),
    (True, None, _pad(multiple=4), [
        [300, 257, 258, 257], [257, 97, 258, 257], [300, 300, 257, 256, 32, 256, 258, 257],
        [300, 300, 257, 256, 32, 256, 32, 256, 32, 98, 258, 257]]),
    # ... Fixed to its length (then to a multiple) after the special tokens.
    (True, None, _pad({"Fixed": 8}, "Right"), [
        [257, 258, 257, 300, 300, 300, 300, 300], [257, 97, 258, 257, 300, 300, 300, 300],
        [257, 256, 32, 256, 258, 257, 300, 300],
        [257, 256, 32, 256, 32, 256, 32, 98, 258, 257]]),
    (True, None, _pad({"Fixed": 8}, multiple=3), [
        [300] * 6 + [257, 258, 257], [300] * 5 + [257, 97, 258, 257],
        [300] * 3 + [257, 256, 32, 256, 258, 257],
        [257, 256, 32, 256, 32, 256, 32, 98, 258, 257]]),
    (True, _trunc(5), _pad({"Fixed": 7}), [
        [300] * 4 + [257, 258, 257], [300] * 3 + [257, 97, 258, 257],
        [300, 300, 257, 256, 32, 258, 257], [300, 300, 257, 256, 32, 258, 257]]),
    (False, _trunc(2, "Left"), _pad({"Fixed": 4}, "Right"), [
        [300] * 4, [97, 300, 300, 300], [32, 256, 300, 300], [32, 98, 300, 300]]),
    (False, _trunc(0), _pad(direction="Right", multiple=2), [[]] * 4),
    # (Fixed 0 pads nothing, also with a multiple)
    (False, None, _pad({"Fixed": 0}, multiple=4), [[], [97], [256, 32, 256],
                                                    [256, 32, 256, 32, 256, 32, 98]]),
])
def test_truncation_padding(encoder, post, truncation, padding, expected):
    """encode truncates, then pads as tokenizers' encode of one text."""
    tokenizer = _post(_template("<s>", "$A", "</s>")) if post else _tokenizer(["a b"])
    tokenizer.update(truncation=truncation, padding=padding)
    encode = encoder(tokenizer)
    assert [encode(text) for text in _TEXTS] == expected


def test_cap_truncation_padding(encoder):
    """cap >= (bound without truncation, or the padded length) suffices; the
    text is encoded whole before it is cut."""
    tokenizer = _post(_template("<s>", "$A", "</s>"))
    tokenizer.update(truncation=_trunc(5), padding=_pad({"Fixed": 8}, multiple=3))
    encode = encoder(tokenizer)
    assert encode("ab ab", cap=9) == [300] * 4 + [257, 256, 32, 258, 257]
    assert encode("ab ab", cap=8) == -1
    assert encode("ab ab ab b", cap=10 + 3) == [300] * 4 + [257, 256, 32, 258, 257]


def test_cap_nfc(encoder):
    """With NFC, cap >= 4 * len suffices, also for the longest expansions
    (U+0390: 1.5 code points per byte, U+1D1C0: 3 bytes per byte)."""
    encode = encoder(_nfc_tokenizer(["a b"]))
    for text in ["\u0390" * 5, "\U0001d1c0" * 5, "e\u0301" * 5]:
        assert encode(text, cap=4 * len(text.encode("utf-8"))) != -1, text
    # Behind an added token, with the ids of earlier segments in the buffer.
    encode = encoder(_nfc_tokenizer(["a b"], added=[("<s>", {})]))
    text = "\U0001d1c0" * 3 + "<s>" + "\U0001d1c0" * 3 + "<s>\u0390"
    assert encode(text, cap=4 * len(text.encode("utf-8"))) != -1


def test_nfkc(encoder):
    """Normalizer NFKC (EXAONE-3.5): as ``tokenizers``, also before an
    added token and of a normalized added token's content; cap >= 15 * len
    suffices (U+FDFA: 18 code points, 33 bytes of 3)."""
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = _tokenizer(["a b", f"{_B2U[0xEF]} {_B2U[0xBD]}"],
                           added=[("<s>", {}), ("\uff21x", {"normalized": True})])
    tokenizer["normalizer"] = {"type": "NFKC"}
    ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
    encode = encoder(tokenizer)
    for text in ["ab\ufb01\u00bd\u2460", "\uff76\uff9e<s>\u00a0a\u0301", "Ax\uff21x\uff41x",
                 "\ufdfa" * 3, "e\u0301\u1e9b\u0323", "plain ascii", ""]:
        assert encode(text) == ref.encode(text, add_special_tokens=False).ids, text
    for text in ["\ufdfa" * 5, "x\ufdfa<s>\ufdfa", "\u3392" * 4]:
        assert encode(text, cap=15 * len(text.encode("utf-8"))) != -1, text
    # Both forms in a Sequence, also one twice: NFKC (NFC of it a no-op),
    # NFC twice NFC.
    for forms in (["NFC", "NFC"], ["NFC", "NFKC"], ["NFKC", "NFC"], ["NFKC", "NFKC"]):
        tokenizer["normalizer"] = {"type": "Sequence",
                                   "normalizers": [{"type": f} for f in forms]}
        ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
        encode = encoder(tokenizer)
        for text in ["ab\ufb01\u00bd", "\uff76\uff9ea\u0301"]:
            assert encode(text) == ref.encode(text, add_special_tokens=False).ids, (forms, text)


def test_nfd(encoder):
    """Normalizers NFD / NFKD (alone, in a Sequence with NFC / NFKC: the
    adjacent forms one, the last's composition), byte-level BPE and
    Unigram: as ``tokenizers``, also of a normalized added token's content;
    cap >= the documented bound suffices."""
    tokenizers = pytest.importorskip("tokenizers")
    # (the fast path: NFD below U+00C0, its last 2-byte lead C2; NFKD ASCII)
    texts = ["ab\ufb01\u00bd\u2460", "\uff76\uff9e<s>\u00a0a\u0301", "Ax\uff21x\uff41x",
             "\ufdfa" * 3, "e\u0301\u1e9b\u0323", "\uac01\u00e9", "plain ascii", "",
             "\u00c5\u212b<s>\u0390", "\u00bf\u00a8\u00a0x", "\u00c0", "a\u00c0b"]
    forms = [["NFD"], ["NFKD"], ["NFC", "NFD"], ["NFD", "NFC"], ["NFKD", "NFC"],
             ["NFD", "NFKC"], ["NFKC", "NFD"]]
    byte_level = _tokenizer(["a b", f"{_B2U[0xEF]} {_B2U[0xBD]}"],
                            added=[("<s>", {}), ("\uff21x", {"normalized": True})])
    for form in forms:
        normalizer = _nseq(*({"type": f} for f in form))
        for tokenizer in (dict(byte_level, normalizer=normalizer),
                          _unigram_replace(normalizer, True)):
            ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
            found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
            assert found
            per_byte = int(found.group(1))
            encode = encoder(tokenizer)
            for text in texts:
                want = ref.encode(text, add_special_tokens=False).ids
                assert encode(text) == want, (form, text)
                cap = min(per_byte * len(text.encode("utf-8")), 4096)
                assert encode(text, cap=cap) == want, (form, text)
    # The stage named by its form.
    code = generate(dict(byte_level, normalizer={"type": "NFKD"}))
    assert "tok_nfd(" in code and "tok_nfc(" not in code


def test_strip_accents(encoder):
    """Normalizer StripAccents (the marks Mn, Mc, Me of Unicode 9.0 dropped:
    U+0D00, Mn since 10.0, stays; an invalid byte stays), alone and in a
    Sequence (after NFD / NFKD, before NFC, after Replace / Prepend),
    byte-level BPE and Unigram: as ``tokenizers``, also of a normalized
    added token's content; cap >= the documented bound suffices."""
    tokenizers = pytest.importorskip("tokenizers")
    texts = ["e\u0301a\u0903b\u20ddc", "\u00e9\u00c5<s>", "\u0d00a\u1ab0", "x\u0301y",
             "a\u0301x\u0301y", "\u0301\u0301", "plain ascii", "", "\uac01\u1e9b\u0323",
             "\ufb01 \u0300 a"]
    seqs = [["StripAccents"], ["NFD", "StripAccents"], ["NFKD", "StripAccents"],
            ["StripAccents", "NFC"], ["StripAccents", "StripAccents"]]
    byte_level = _tokenizer(["a b", f"{_B2U[0xEF]} {_B2U[0xBD]}"],
                            added=[("<s>", {}), ("x\u0301y", {"normalized": True})])
    tokenizers_ = []
    for seq in seqs:
        normalizer = _nseq(*({"type": f} for f in seq))
        tokenizers_ += [dict(byte_level, normalizer=normalizer),
                        _unigram_replace(normalizer, True)]
    tokenizers_.append(_unigram_replace(_nseq(
        {"type": "Prepend", "prepend": "\u2581"},
        {"type": "Replace", "pattern": {"String": "a"}, "content": "a\u0301"},
        {"type": "StripAccents"}), True))
    # (text of marks only: nothing left, no prefix)
    tokenizers_.append(_unigram_replace(_nseq(
        {"type": "StripAccents"}, {"type": "Prepend", "prepend": "\u2581"}), True))
    for tokenizer in tokenizers_:
        ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
        found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
        assert found
        per_byte = int(found.group(1))
        encode = encoder(tokenizer)
        for text in texts:
            want = ref.encode(text, add_special_tokens=False).ids
            assert encode(text) == want, (tokenizer["normalizer"], text)
            cap = min(per_byte * len(text.encode("utf-8")), 4096)
            assert encode(text, cap=cap) == want, (tokenizer["normalizer"], text)
    # An invalid byte passes through (byte-level: its byte's token); (the
    # encoder fixture builds one binary: the last build is the live one).
    want = encoder(byte_level)(b"a\xffb\xcc")
    encode = encoder(dict(byte_level, normalizer={"type": "StripAccents"}))
    assert encode(b"a\xcc\x81\xffb\xcc") == want


def test_cap_char(encoder):
    """BPE over characters: cap >= (symbols per byte + symbols of the
    prefix) * len suffices; here (3 + 3) * len: U+2581 has no token and
    becomes its three bytes."""
    tokenizer = _char_tokenizer("a", normalizer=_PHI3_NORM, fallback=True,
                                added=[("<s>", {})])
    encode = encoder(tokenizer)
    for text in [" " * 4, " <s> <s> ", "a"]:
        assert encode(text, cap=6 * len(text)) != -1, text
    assert len(encode("    ")) == 3 + 4 * 3
    assert encode("    ", cap=14) == -1


def test_nfc_keeps_invalid_bytes(encoder):
    """NFC changes no invalid byte: an overlong "e" (C1 A5) stays two
    bytes and does not compose with U+0301."""
    encode = encoder(_nfc_tokenizer(["a b"]))
    assert encode(b"\xc1\xa5\xcc\x81") == [0xC1, 0xA5, 0xCC, 0x81]


def test_invalid_utf8_is_safe(encoder):
    """Any bytes: no out-of-bounds access (sanitizers), always an answer."""
    tokenizer = _nfc_tokenizer(
        ["a b"], pre=_split(r"\p{L}+", "Isolated"),
        added=[("<m>", {"lstrip": True, "rstrip": True}), ("\u3000x", {"normalized": True})],
    )
    encode = encoder(tokenizer, ["-g", "-fsanitize=address,undefined",
                                 "-fno-sanitize-recover=all"])
    rnd = random.Random(0)
    pieces = [b"<m>", b" ", b"\xe3\x80\x80", b"\xe3\x80", b"\xf0", b"\x80", b"ab", b"\xff",
              b"\xcc\x81", b"\xcc", b"e", b"\xe1\x84\x80", b"\xe1\x85\xa1", b"\xc1\xa5"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


def test_invalid_utf8_metaspace(encoder):
    """Metaspace with any bytes, also an invalid or truncated first one: no
    out-of-bounds access (sanitizers), always an answer."""
    encode = encoder(_metaspace_tokenizer("first", bos=True),
                     ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
    assert encode(b"\xe2\x96") == [262, 259, 227, 151]
    rnd = random.Random(2)
    pieces = [b"<s>", b"<m>", b" ", b"\xe2\x96\x81", b"\xe2\x96", b"\xff", b"a", b"b"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) for _ in range(rnd.randrange(12)))
        assert isinstance(encode(text), list)


def test_invalid_utf8_char_bpe(encoder):
    """BPE over characters: an invalid byte is one character of its own
    (byte fallback), also an overlong form, a surrogate and a lead byte
    above F4; no out-of-bounds access with any bytes."""
    tokenizer = _char_tokenizer("ab" + _SP, [f"{_SP} a"], normalizer=_PHI3_NORM, unk=True,
                                fuse=True, fallback=True, drop=[0xFF],
                                added=[("<m>", {"lstrip": True, "rstrip": True})])
    encode = encoder(tokenizer, ["-g", "-fsanitize=address,undefined",
                                 "-fno-sanitize-recover=all"])
    assert encode(b"a\xc1\xa5\xed\xa0\x80\xffb") == [
        259, 194, 166, 238, 161, 129, 0, 257]
    assert encode(b"\xf8\x90\x80\x80") == [258, 249, 145, 129, 129]
    rnd = random.Random(1)
    pieces = [b"<m>", b" ", b"\xe2\x96\x81", b"\xe2\x96", b"\xf0", b"\x80", b"ab", b"\xff",
              b"\xc1\xa5", b"\xed\xa0\x80", b"\xf4\x90\x80\x80"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


_DECODE_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>

/* argv: skip_special cap id...; prints the text, exit 3 when cap is too small. */
int main(int argc, char **argv)
{
    static uint32_t ids[64];
    static char text[4096];
    size_t n = 0, m;
    int i;
    for (i = 3; i < argc; i++)
        ids[n++] = (uint32_t)strtoul(argv[i], NULL, 10);
    m = tok_decode(ids, n, atoi(argv[1]) != 0, text, (size_t)atoi(argv[2]));
    if (m == (size_t)-1)
        return 3;
    fwrite(text, 1, m, stdout);
    return 0;
}
"""


@pytest.fixture
def decoder(tmp_path):
    """Compile a tokenizer (keyword arguments: of generate); returns
    decode(ids, skip=True, cap=4096) -> str or -1."""

    builds = itertools.count()

    def build(tokenizer, **kwargs):
        n = next(builds)
        c, exe = tmp_path / f"dec{n}.c", tmp_path / f"dec{n}"
        c.write_text(generate(tokenizer, **kwargs) + _DECODE_DRIVER, encoding="utf-8")
        subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)

        def decode(ids, skip=True, cap=4096):
            run = subprocess.run([str(exe), str(int(skip)), str(cap), *map(str, ids)],
                                 capture_output=True)
            if run.returncode == 3:
                return -1
            assert run.returncode == 0
            return run.stdout.decode("utf-8")

        return decode

    return build


def _decoding(tokenizer, decoder):
    return {**tokenizer, "decoder": decoder}


_BYTE_LEVEL_DEC = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True,
                   "use_regex": True}
_SP_DEC = [_replace(_SP, " "), {"type": "ByteFallback"}, {"type": "Fuse"},
           {"type": "Strip", "content": " ", "start": 1, "stop": 0}]


def _sp_decoding(decoders=_SP_DEC):
    """unk 0, <0xHH> 1 + HH, a 257, b 258, U+2581 259, <s> 260, U+2581<e> 261
    (special)."""
    return _decoding(_char_tokenizer("ab" + _SP, unk=True, fallback=True,
                                     added=[("<s>", {}), (_SP + "<e>", {})]),
                     {"type": "Sequence", "decoders": decoders})


_FFFD = "�"

# name: (tokenizer, [(ids, text without special tokens, text with them)]),
# recorded with tokenizers 0.23.3.
DECODE_CASES = {
    # String::from_utf8_lossy over all bytes: U+FFFD per maximal subpart.
    # 256: "ab", 257: <s>, 258: "x y" (not special; not all bytes mapped:
    # its UTF-8 as is); 9999: no token.
    "byte_level": (
        lambda: _decoding(_tokenizer(["a b"], added=[("<s>", {}), ("x y", {"special": False})]),
                          _BYTE_LEVEL_DEC),
        [([0xC3, 0xA9, 257, 97], "éa", "é<s>a"),
         ([0xE0, 0x80, 0x41], 2 * _FFFD + "A", None),
         ([0xF0, 0x90, 0x80], _FFFD, None),
         ([0xED, 0xA0, 0x80], 3 * _FFFD, None),
         ([0xC3, 257, 0xA9], "é", f"{_FFFD}<s>{_FFFD}"),
         ([0xF4, 0x90], 2 * _FFFD, None),
         ([0xFF, 0xC0, 0xF5], 3 * _FFFD, None),
         ([9999, 97], "a", None),
         ([258, 256], "x yab", None),
         ([0xE2, 0x82], _FFFD, None),
         ([0xF0, 0x9F, 0x98, 0x80], "\U0001f600", None),
         ([0xE0, 0xA0, 0x80, 0xC2], "ࠀ" + _FFFD, None)],
    ),
    # Replace, ByteFallback (a run that is no UTF-8: U+FFFD per byte), Fuse,
    # Strip of one leading space.
    "sentencepiece": (
        _sp_decoding,
        [([259, 257, 259, 259, 258], "a  b", None),
         ([259, 259, 257], " a", None),
         ([1 + 0xC3, 1 + 0xA9, 257], "éa", None),
         ([1 + 0xC3, 257], _FFFD + "a", None),
         ([1 + 0xE0, 1 + 0x80], 2 * _FFFD, None),
         ([1 + 0xC3], _FFFD, None),
         ([260, 259, 257], "a", "<s> a"),
         ([0, 257], "<unk>a", None),
         ([1 + 0x20, 257], "a", None),
         ([1 + 0xC3, 260, 1 + 0xA9], "é", f"{_FFFD}<s>{_FFFD}"),
         ([9999, 259, 257], "a", None),
         # Special by its content before Replace.
         ([257, 261, 258], "ab", "a <e>b"),
         ([261, 257], "a", "<e>a"),
         ([], "", None)],
    ),
    # gemma: no Strip.
    "sentencepiece_no_strip": (
        lambda: _sp_decoding(_SP_DEC[:3]),
        [([259, 257], " a", None), ([1 + 0xC3, 1 + 0xA9], "é", None),
         ([260, 259], " ", "<s> ")],
    ),
    # No decoder: the tokens joined by " ".
    "none": (
        lambda: _char_tokenizer("ab" + _SP, unk=True, fallback=True, added=[("<s>", {})]),
        [([257, 9999, 258], "a b", None), ([260, 257], "a", "<s> a"),
         ([1 + 0x41, 259], f"<0x41> {_SP}", None), ([], "", None)],
    ),
    "none_byte_level": (
        lambda: _tokenizer(["a b"]),
        [([256, 32], f"ab {_B2U[32]}", None), ([97], "a", None)],
    ),
}


@pytest.mark.parametrize("name", DECODE_CASES)
def test_decode(decoder, name):
    build, cases = DECODE_CASES[name]
    decode = decoder(build())
    for ids, text, special in cases:
        assert decode(ids) == text, (ids, "skip")
        assert decode(ids, skip=False) == (text if special is None else special), ids


def test_decode_cap(decoder):
    decode = decoder(_decoding(_tokenizer(["a b"]), _BYTE_LEVEL_DEC))
    # The bound, 3 * max token bytes (2) * n, suffices; what the text needs too.
    assert decode([0xFF, 256], cap=12) == _FFFD + "ab"
    assert decode([0xFF, 256], cap=5) == _FFFD + "ab"
    assert decode([0xFF, 256], cap=4) == -1
    assert decode([0xE2, 0x82], cap=3) == _FFFD  # the cut sequence is overwritten
    assert decode([0xE2, 0x82], cap=2) == -1
    decode = decoder(_sp_decoding())
    assert decode([1 + 0xE0, 1 + 0x80, 1 + 0x41], cap=9) == 3 * _FFFD  # U+FFFD per byte
    assert decode([1 + 0xE0, 1 + 0x80, 1 + 0x41], cap=8) == -1
    assert decode([259, 257], cap=2) == "a"  # before the Strip: " a"
    assert decode([259, 257], cap=1) == -1
    assert decode([260, 259, 257], skip=False, cap=4) == -1
    decode = decoder(_char_tokenizer("ab", added=[("<s>", {})]))
    assert decode([0, 1], cap=3) == "a b"
    assert decode([0, 1], cap=2) == -1


def test_decode_any_ids_are_safe(decoder):
    rnd = random.Random(2)
    for tokenizer in (_decoding(_tokenizer(["a b"]), _BYTE_LEVEL_DEC), _sp_decoding()):
        decode = decoder(tokenizer)
        for _ in range(30):
            ids = [rnd.choice([rnd.randrange(263), rnd.randrange(1 << 32), 1 + 0xE0, 1 + 0x80])
                   for _ in range(rnd.randrange(20))]
            text = decode(ids, skip=rnd.random() < 0.5, cap=rnd.randrange(64))
            assert text == -1 or isinstance(text, str)


_STREAM_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>

/* argv: skip_special window cap id...; per id the text after its length,
 * or "cap" / "invalid prefix". */
int main(int argc, char **argv)
{
    static uint32_t win[64];
    static char text[4096];
    struct tok_stream st = {win, 0, 0, 0, false};
    int i;
    st.skip_special = atoi(argv[1]) != 0;
    st.cap = (size_t)atoi(argv[2]);
    for (i = 4; i < argc; i++) {
        size_t m = tok_decode_step(&st, (uint32_t)strtoul(argv[i], NULL, 10), text,
                                   (size_t)atoi(argv[3]));
        if (m == (size_t)-1)
            printf("cap\n");
        else if (m == (size_t)-2)
            printf("invalid prefix\n");
        else {
            printf("%lu\n", (unsigned long)m);
            fwrite(text, 1, m, stdout);
        }
    }
    return 0;
}
"""


@pytest.fixture
def streamer(tmp_path):
    """Compile a tokenizer (keyword arguments: of generate); returns
    stream(ids, skip=True, window=64, cap=4096) -> per id the new text, None,
    "cap" or "invalid prefix"."""

    builds = itertools.count()

    def build(tokenizer, **kwargs):
        n = next(builds)
        c, exe = tmp_path / f"stream{n}.c", tmp_path / f"stream{n}"
        c.write_text(generate(tokenizer, **kwargs) + _STREAM_DRIVER, encoding="utf-8")
        subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)

        def stream(ids, skip=True, window=64, cap=4096):
            out = subprocess.run([str(exe), str(int(skip)), str(window), str(cap),
                                  *map(str, ids)], capture_output=True, check=True).stdout
            steps = []
            while out:
                line, out = out.split(b"\n", 1)
                if not line.isdigit():
                    steps.append(line.decode())
                    continue
                steps.append(out[:int(line)].decode("utf-8") or None)
                out = out[int(line):]
            return steps

        return stream

    return build


_INVALID = "invalid prefix"

# name: (tokenizer, [(ids, steps without special tokens, steps with them)]),
# recorded with DecodeStream of tokenizers 0.23.3.
STREAM_CASES = {
    # 256: "ab", 257: <s>, 9999: no token.
    "byte_level": (
        lambda: _decoding(_tokenizer(["a b"], added=[("<s>", {})]), _BYTE_LEVEL_DEC),
        [([0xC3, 0xA9, 97], [None, "é", "a"], None),
         # Text that ends in U+FFFD waits; <s> cuts the sequence only with it.
         ([0xFF, 97, 0xF0, 0x9F, 257, 0x98, 0x80],
          [None, _FFFD + "a", None, None, None, None, "\U0001f600"],
          [None, _FFFD + "a", None, None, _FFFD + "<s>", None, None]),
         ([257, 97, 9999, 98], [None, "a", None, "b"], ["<s>", "a", None, "b"]),
         ([0xE2, 0x82, 0x41], [None, None, _FFFD + "A"], None)],
    ),
    # unk 0, <0xHH> 1 + HH, a 257, b 258, U+2581 259, <s> 260.
    "sentencepiece": (
        _sp_decoding,
        # The Strip removes the first space; the context keeps it removed.
        [([259, 257, 259, 258], [None, "a", " ", "b"], None),
         ([259, 259, 257], [None, " ", "a"], None),
         ([260, 259, 257], [None, None, "a"], ["<s>", " ", "a"]),
         ([1 + 0xC3, 1 + 0xA9, 259, 1 + 0xC3, 257], [None, "é", " ", None, _FFFD + "a"], None),
         # <0x41> joins the run of <0xFF>: "A" turns into U+FFFD, which
         # DecodeStream reports from then on.
         ([1 + 0x41, 1 + 0xFF, 257, 260, 258], ["A", None, _INVALID, _INVALID, _INVALID],
          None)],
    ),
}


@pytest.mark.parametrize("name", STREAM_CASES)
def test_decode_stream(streamer, name):
    build, cases = STREAM_CASES[name]
    stream = streamer(build())
    for ids, steps, special in cases:
        assert stream(ids) == steps, (ids, "skip")
        assert stream(ids, skip=False) == (steps if special is None else special), ids


def test_decode_stream_cap(streamer):
    stream = streamer(_sp_decoding())
    # A step that does not fit adds nothing: the next one goes on as if it
    # had not been made.  Bound: 2 * 3 * (window + 1).
    assert stream([259, 257, 258], cap=1) == [None, "cap", "cap"]
    assert stream([259, 257, 258], cap=2) == [None, "a", "cap"]
    # The context "a" and the window " ab" before its Strip.
    assert stream([259, 257, 258], cap=3) == [None, "a", "cap"]
    assert stream([259, 257, 258], cap=4) == [None, "a", "b"]
    # <0xC3> waits in the window; it stays full.
    assert stream([1 + 0xC3, 1 + 0xA9, 257], window=1) == [None, "cap", "cap"]
    # The context of "a" is the two ids of "é".
    assert stream([1 + 0xC3, 1 + 0xA9, 257], window=2) == [None, "é", "cap"]
    assert stream([1 + 0xC3, 1 + 0xA9, 257], window=3) == [None, "é", "a"]
    # Skipped and unknown ids take no room in the window.
    assert stream([260, 9999, 257], window=1) == [None, None, "a"]


@pytest.mark.skipif(shutil.which("nm") is None, reason="needs nm")
def test_only_the_api_is_external(tmp_path):
    # Rule 7: two tokenizers, each with regex splits over bytes and over
    # characters, in one translation unit; only their API is external.
    split = _seq(_split("x", "Isolated")["pretokenizers"][0], _byte_level())
    a = _tokenizer(["a b"], pre=split)
    b = _sp_decoding()
    b["pre_tokenizer"] = _split(" ", "Isolated", kind="String")["pretokenizers"][0]
    c = tmp_path / "two.c"
    # c: with the clean-up (static decode_raw, clean and its tables).
    # d: with a chat template (struct d_chat, its static helpers).
    c.write_text(generate(a, prefix="a") + generate(b, prefix="b")
                 + generate(_BYTES, prefix="c", config=_CLEAN, clean_up_bpe=True)
                 + generate(_BYTES, prefix="d", chat_template=_CHAT),
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-c", "-o", str(tmp_path / "two.o"), str(c)], check=True)
    out = subprocess.run(["nm", "-g", "--defined-only", str(tmp_path / "two.o")],
                         capture_output=True, text=True, check=True).stdout
    assert sorted(line.split()[-1] for line in out.splitlines()) == sorted(
        [f"{p}_{f}" for p in "abcd" for f in ("encode", "decode", "decode_step")]
        + [f"d_chat_{f}" for f in ("init", "add", "set", "set_json", "render")])


@pytest.mark.parametrize("prefix", ["gguf", "most", "ntok"])
def test_prefix_with_placeholder(prefix, tmp_path):
    # Prefixes whose upper case contains a placeholder of the generator.
    c = tmp_path / "p.c"
    c.write_text(generate(_sp_decoding(), prefix=prefix), encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-c", "-o", str(tmp_path / "p.o"), str(c)], check=True)
    assert f"return {prefix.upper()}_NONE;" in c.read_text(encoding="utf-8")



def _clean_up_tokenization(text):
    """transformers' PreTrainedTokenizerBase.clean_up_tokenization (5.25.1)."""
    return (text.replace(" .", ".").replace(" ?", "?").replace(" !", "!")
            .replace(" ,", ",").replace(" ' ", "'").replace(" n't", "n't")
            .replace(" 'm", "'m").replace(" 's", "'s").replace(" 've", "'ve")
            .replace(" 're", "'re"))


_BYTES = _decoding(_tokenizer([]), _BYTE_LEVEL_DEC)  # byte b: id b
_CLEAN = {"clean_up_tokenization_spaces": True}


def test_cleanup(decoder):
    decode = decoder(_BYTES, config=_CLEAN, clean_up_bpe=True)
    rnd = random.Random(5)
    texts = ["I 'm sure it 's fine , is n't it ? a ' b", " ' ' ", "  ..", " n'tn't",
             "x  , y", "", " "]
    texts += ["".join(rnd.choice(" .?!,'ntmsvera") for _ in range(rnd.randrange(40)))
              for _ in range(150)]
    for text in texts:
        assert decode(list(text.encode())) == _clean_up_tokenization(text), text


@pytest.mark.parametrize("config, clean_up_bpe, cleaned", [
    (_CLEAN, False, False),  # transformers 5: not for BPE
    ({**_CLEAN, generator._FORCE_BPE: True}, False, True),  # unless the config forces it
    ({"clean_up_tokenization_spaces": False}, True, False),
    (None, True, False),
])
def test_cleanup_when(decoder, config, clean_up_bpe, cleaned):
    decode = decoder(_BYTES, config=config, clean_up_bpe=clean_up_bpe)
    assert decode(list(b"a , b")) == ("a, b" if cleaned else "a , b")


def test_cleanup_not_bpe():
    wordpiece = {"model": {"type": "WordPiece", "vocab": {}}}
    assert generator.cleanup(wordpiece, _CLEAN)
    assert not generator.cleanup(wordpiece, None)


def test_cleanup_cap(decoder):
    # The text is decoded first, then cleaned up: cap is that of the decode.
    decode = decoder(_BYTES, config=_CLEAN, clean_up_bpe=True)
    assert decode(list(b"a , b"), cap=4) == -1
    assert decode(list(b"a , b"), cap=5) == "a, b"


def test_cleanup_not_streaming(streamer):
    # DecodeStream has no clean-up.
    stream = streamer(_BYTES, config=_CLEAN, clean_up_bpe=True)
    assert stream(list(b"a , b !")) == ["a", " ", ",", " ", "b", " ", "!"]

def _constants(tmp_path, tokenizer, config, prefix="tok"):
    """The special token constants of the generated code (name: value), the
    code compiled and its driver's "<role> <id>" / "id <id>" lines checked."""
    src = generate(tokenizer, prefix=prefix, emit_main=True, config=config)
    found = dict(re.findall(rf"^#define ({prefix.upper()}_(?:[A-Z]+_ID|ID_\w+)) (\d+)u ",
                            src, re.M))
    c, exe = tmp_path / "s.c", tmp_path / "s"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)
    out = subprocess.run([str(exe), "special"], capture_output=True, text=True,
                         check=True).stdout
    roles = {f"{prefix.upper()}_{r.upper()}_ID": i for r, i in
             (line.split() for line in out.splitlines()) if r != "id"}
    assert roles == {k: v for k, v in found.items() if not k.startswith(f"{prefix.upper()}_ID_")}
    assert sorted(line.split()[1] for line in out.splitlines() if line.startswith("id ")) == \
        sorted(v for k, v in found.items() if k.startswith(f"{prefix.upper()}_ID_"))
    return {k: int(v) for k, v in found.items()}


# ab 256, then the added tokens from 257 on.
_NAMED = _tokenizer(["a b"], added=[
    ("<s>", {}), ("</s>", {}), ("[/INST]", {}), ("<|x|>", {}), ("<x>", {}),
    ("\u20ac\u20ac", {}), ("*/??/", {}), ("xyz", {"special": False})])


def test_special_constants(tmp_path):
    config = {"bos_token": "<s>",
              "eos_token": {"__type": "AddedToken", "content": "</s>", "special": True},
              "unk_token": None,     # no token: no constant
              "pad_token": "ab",     # a token of the model, not added
              "mask_token": "<m>"}   # not in the tokenizer: no constant
    assert _constants(tmp_path, _NAMED, config) == {
        "TOK_BOS_ID": 257, "TOK_EOS_ID": 258, "TOK_PAD_ID": 256,
        "TOK_ID_S": 257, "TOK_ID_END_S": 258, "TOK_ID_END_INST": 259, "TOK_ID_X": 260,
        "TOK_ID_X_261": 261,      # the name of 260: the id appended
        "TOK_ID_TOKEN_262": 262,  # no ASCII letter or digit
        "TOK_ID_TOKEN_263": 263,  # comment end and trigraph in the comment are safe
    }  # xyz is not special


def test_special_constants_config_text_and_prefix(tmp_path):
    assert _constants(tmp_path, _NAMED, '{"eos_token": "<x>"}', prefix="m") == {
        "M_EOS_ID": 261, "M_ID_S": 257, "M_ID_END_S": 258, "M_ID_END_INST": 259,
        "M_ID_X": 260, "M_ID_X_261": 261, "M_ID_TOKEN_262": 262, "M_ID_TOKEN_263": 263}


def test_special_constants_without_config(tmp_path):
    assert _constants(tmp_path, _tokenizer(["a b"]), None) == {}

def test_decode_stream_any_ids_are_safe(streamer):
    rnd = random.Random(4)
    for tokenizer in (_decoding(_tokenizer(["a b"]), _BYTE_LEVEL_DEC), _sp_decoding()):
        stream = streamer(tokenizer)
        for _ in range(30):
            ids = [rnd.choice([rnd.randrange(263), rnd.randrange(1 << 32), 1 + 0xE0, 0xE0])
                   for _ in range(rnd.randrange(20))]
            steps = stream(ids, skip=rnd.random() < 0.5, window=rnd.randrange(8),
                           cap=rnd.randrange(64))
            assert len(steps) == len(ids)


@pytest.mark.parametrize("change, reason", [
    (lambda t: t.update(normalizer={"type": "Sequence", "normalizers": [
        {"type": "NFC"}, {"type": "Lowercase"}]}), "normalizer Lowercase"),
    (lambda t: t.update(normalizer=_replace(" ", "_")), "byte-level BPE with normalizer"),
    (lambda t: t.update(normalizer={"type": "Sequence", "normalizers": [
        {"type": "NFC"}, _replace(" ", "_")]}), "byte-level BPE with normalizer Replace"),
    (lambda t: t.update(normalizer=_replace("ab", "_")),
     "Replace of a regex, a string or by nothing \\(Unigram only"),
    (lambda t: t.update(pre_tokenizer=None, normalizer={"type": "NFC"}),
     "characters with NFC"),
    (lambda t: t.update(pre_tokenizer=_split("x", "Isolated")["pretokenizers"][0],
                        normalizer=_replace(" ", "_")), "splits with normalizer Replace"),
    # An inverted Split at a replaced-away string is no no-op (Removed: all).
    (lambda t: t.update(normalizer=_replace(" ", "_"), pre_tokenizer={
        **_split(" ", "Removed", invert=True, kind="String")["pretokenizers"][0]}),
     "splits with normalizer Replace"),
    (lambda t: t.update(added_tokens=[{"id": 300, "content": "ab"}]),
     "added token with another id than in the vocabulary"),
    (lambda t: t.update(pre_tokenizer=None) or t["model"].update(unk_token="<u>"),
     "unk_token not in the vocabulary"),
    (lambda t: t["pre_tokenizer"].update(add_prefix_space=True), "add_prefix_space"),
    (lambda t: t.update(post_processor=_template("$A", "$B")), "single with"),
    (lambda t: t.update(post_processor={"type": "Sequence", "processors": [
        _template("$A"), _template("$A")]}), "two post-processors"),
    (lambda t: t.update(post_processor={"type": "Custom"}), "post-processor Custom"),
    (lambda t: t["model"].update(byte_fallback=True), "byte-level BPE with byte_fallback"),
    (lambda t: t.update(truncation=_trunc(4, strategy="OnlySecond")),
     "truncation strategy OnlySecond"),
    # (tokenizers panics when it cuts a text with stride >= max_length less
    # the special tokens)
    (lambda t: t.update(truncation=_trunc(4, stride=4)), "truncation stride"),
    (lambda t: t.update(pre_tokenizer={"type": "Metaspace", "replacement": "_", "split": True}),
     "Metaspace with split"),
    (lambda t: t.update(pre_tokenizer={"type": "Metaspace", "replacement": "_", "split": False},
                        normalizer=_replace("x", "y")), "Metaspace with a normalizer"),
    (lambda t: t.update(pre_tokenizer=_seq(_split("x", "Isolated")["pretokenizers"][0], {
        "type": "Metaspace", "replacement": "_", "split": False})),
     "Metaspace with other pre-tokenizers"),
    (lambda t: t.update(pre_tokenizer=_seq(_punct("MergedWithNext"), _byte_level())),
     "Punctuation behavior MergedWithNext"),
    (lambda t: t.update(pre_tokenizer=_seq(_byte_level(), _split(r"\s", "Isolated")[
        "pretokenizers"][0])), "Split after ByteLevel"),
    (lambda t: t.update(pre_tokenizer=_seq(_byte_level(), _byte_level())), "ByteLevel .* twice"),
    (lambda t: t.update(pre_tokenizer=_seq(_byte_level(), _split("*a", "Isolated")[
        "pretokenizers"][0])), "Split after ByteLevel: "),
    (lambda t: t.update(pre_tokenizer=_split("x", "Contiguous")), "Split behavior Contiguous"),
    (lambda t: t.update(decoder={"type": "WordPiece", "prefix": "##", "cleanup": True},
                        model={**t["model"], "vocab": {**t["model"]["vocab"], "do not": 300}}),
     "decoder WordPiece cleanup across a token's spaces"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "ByteFallback"}]}), "decoder Sequence order"),
    # After ByteFallback a run's text is rewritten in place: no longer.
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "ByteFallback"}, _replace("_", "  ")]}),
     "decoder Replace after ByteFallback .*not longer"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "ByteFallback"}, _replace("ab", "a")]}),
     "decoder Replace after ByteFallback .*character"),
    (lambda t: t.update(decoder={"type": "Replace", "pattern": {"Regex": "_+"}, "content": " "}),
     "decoder Replace with a regex"),
    # After Fuse the whole text: only a character at its start removed.
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, _replace(" ", "")]}), "decoder Replace after Fuse"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Replace", "pattern": {"Regex": "^ "}, "content": ""}]}),
     "decoder Replace after Fuse"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Replace", "pattern": {"Regex": "\\A "}, "content": "x"}]}),
     "decoder Replace after Fuse"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Replace", "pattern": {"Regex": "\\Aab"}, "content": ""}]}),
     "decoder Replace after Fuse"),
    # U+FFFD after ByteFallback: the stream decode differs (DecodeStream's
    # windows lose theirs).
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "ByteFallback"}, _replace("\ufffd", "")]}),
     "decoder Replace after ByteFallback of U\\+FFFD"),
    # A U+FFFD at the start: the stream decode differs (its windows).
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Replace", "pattern": {"Regex": "\\A\ufffd"}, "content": ""}]}),
     "decoder Strip of U\\+FFFD"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Strip", "content": "\ufffd", "start": 1, "stop": 0}]}),
     "decoder Strip of U\\+FFFD"),
    (lambda t: t.update(decoder={"type": "Strip", "content": " ", "start": 1, "stop": 0}),
     "decoder Strip without Fuse"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 0, "stop": 1}]}),
     "decoder Strip without Fuse or at the end"),
    (lambda t: t.update(decoder={"type": "Sequence", "decoders": [
        {"type": "Fuse"}, {"type": "Strip", "content": "ab", "start": 1, "stop": 0}]}),
     "decoder Strip of no single character"),
])
def test_unsupported(change, reason):
    tokenizer = _tokenizer(["a b"])
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)


# --- chat template ---------------------------------------------------------

_CHAT = ("{% for m in messages %}<{{ m['role'] }}>{{ m.content }}{% endfor %}"
         "{% if add_generation_prompt %}!{% endif %}")

_CHAT_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* argv: add_generation_prompt, cap, text cap, max messages, the date
 * "<year> <month> <day>" of strftime_now (year 0: none)[, the tools' JSON
 * text]; per message on
 * stdin "<role length> <content length> <reasoning_content length> <more>\n
 * <role><content><reasoning>" (-1: the field left out), then per more field
 * "<name length> <value length> <json>\n<name><value>" (tok_chat_set's,
 * json 1: tok_chat_set_json's).
 * Prints "full <k>" per message k tok_chat_add rejects, "full <k>.<j>" per
 * field j tok_chat_set rejects, then the prompt's length (-1: cap too
 * small, -2: the template's error) and the prompt. */
int main(int argc, char **argv)
{
    static struct tok_chat_msg msgs[65537];
    static char text[1 << 17], out[4096], buf[4096];
    struct tok_chat st;
    struct tok_date date;
    unsigned long rl, k = 0, more, j, nl, js;
    long cl, tl, vl;
    size_t m, v;
    bool ok;
    if (argc < 8)
        return 1;
    date.year = atoi(argv[5]);
    date.month = atoi(argv[6]);
    date.day = atoi(argv[7]);
    tok_chat_init(&st, msgs, (size_t)atol(argv[4]), text, (size_t)atol(argv[3]));
    while (scanf("%lu %ld %ld %lu", &rl, &cl, &tl, &more) == 4 && getchar() == '\n') {
        size_t c = cl > 0 ? (size_t)cl : 0, t = tl > 0 ? (size_t)tl : 0, n = rl + c + t;
        if (n > sizeof buf || fread(buf, 1, n, stdin) != n)
            return 1;
        ok = tok_chat_add(&st, buf, rl, cl < 0 ? NULL : buf + rl, c,
                          tl < 0 ? NULL : buf + rl + c, t);
        if (!ok)
            printf("full %lu\n", k);
        for (j = 0; j < more; j++) {
            if (scanf("%lu %ld %lu", &nl, &vl, &js) != 3 || getchar() != '\n')
                return 1;
            v = vl > 0 ? (size_t)vl : 0;
            if (nl >= sizeof buf || v > sizeof buf - nl - 1 || fread(buf, 1, nl, stdin) != nl
                || fread(buf + nl + 1, 1, v, stdin) != v)
                return 1;
            buf[nl] = '\0';
            if (ok && !(js ? tok_chat_set_json : tok_chat_set)(&st, buf,
                                                            vl < 0 ? NULL : buf + nl + 1, v))
                printf("full %lu.%lu\n", k, j);
        }
        k++;
    }
    m = tok_chat_render(&st, argv[1][0] == '1', date.year ? &date : NULL,
                        argc > 8 ? argv[8] : NULL, argc > 8 ? strlen(argv[8]) : 0, out,
                        (size_t)atol(argv[2]));
    if (m >= TOK_CHAT_ERROR) {
        printf("%d\n", m == TOK_CHAT_ERROR ? -2 : -1);
        return 0;
    }
    printf("%lu\n", (unsigned long)m);
    fwrite(out, 1, m, stdout);
    return 0;
}
"""


@pytest.fixture
def chat(tmp_path):
    """Compile a chat template (keyword arguments: of generate); returns
    render(messages, agp=False, cap=4096, text_cap=4096, max_msgs=64,
    date=DATE, tools=None): the prompt, -1 or -2, after "full <k>" lines for
    rejected messages, fields (date: (year, month, day) of strftime_now, None:
    NULL; tools: passed as JSON (str, bytes: the JSON text), None: NULL).  A
    message: (role, content[, reasoning_content][, {field: value}]), the
    dict's fields set by chat_set (a str; else by chat_set_json: bytes the
    JSON text, another value as JSON)."""

    builds = itertools.count()

    def build(template, **kwargs):
        n = next(builds)
        c, exe = tmp_path / f"chat{n}.c", tmp_path / f"chat{n}"
        c.write_text(generate(_BYTES, chat_template=template, **kwargs) + _CHAT_DRIVER,
                     encoding="utf-8")
        subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)

        def render(messages, agp=False, cap=4096, text_cap=4096, max_msgs=64, date=DATE,
                   tools=None):
            data = b""
            for role, *fields in messages:  # content[, reasoning_content][, more]
                more = fields.pop() if fields and isinstance(fields[-1], dict) else {}
                fields = (fields + [None])[:2]
                fields = [f.encode() if isinstance(f, str) else f for f in fields]  # (bytes: as is)
                lens = [-1 if f is None else len(f) for f in fields]
                body = b"".join(b"" if f is None else f for f in fields)
                data += (f"{len(role.encode())} {lens[0]} {lens[1]} {len(more)}\n".encode()
                         + role.encode() + body)  # (lengths in bytes)
                for name, value in more.items():
                    js = value is not None and not isinstance(value, str)
                    value = (None if value is None else value if isinstance(value, bytes)
                             else value.encode() if isinstance(value, str)
                             else json.dumps(value, ensure_ascii=False).encode())
                    data += (f"{len(name.encode())} {-1 if value is None else len(value)} "
                             f"{int(js)}\n".encode() + name.encode() + (value or b""))
            out = subprocess.run([str(exe), str(int(agp)), str(cap), str(text_cap),
                                  str(max_msgs), *map(str, date or (0, 0, 0)),
                                  *([] if tools is None else [
                                      tools if isinstance(tools, (str, bytes))
                                      else json.dumps(tools, ensure_ascii=False)])],
                                 input=data, capture_output=True, check=True).stdout
            full = ""
            while out.startswith(b"full"):
                line, out = out.split(b"\n", 1)
                full += line.decode() + ";"
            size, out = out.split(b"\n", 1)
            result = int(size) if int(size) < 0 else out[:int(size)].decode()
            return full + result if full else result

        return render

    return build


def test_chat_render(chat):
    render = chat(_CHAT)
    assert render([("user", "Hi"), ("assistant", "Yo")]) == "<user>Hi<assistant>Yo"
    assert render([("user", "Hi")], agp=True) == "<user>Hi!"
    assert render([]) == ""


def test_chat_cap(chat):
    render = chat(_CHAT)
    assert render([("user", "Hi")], agp=True, cap=9) == "<user>Hi!"
    assert render([("user", "Hi")], agp=True, cap=8) == -1
    assert render([("user", "Hi")], cap=0) == -1


def test_chat_add_full(chat):
    # A message that does not fit is rejected; the state stays valid.
    render = chat(_CHAT)
    assert render([("user", "abc"), ("x", "defg"), ("y", "z")], text_cap=9) == \
        "full 1;<user>abc<y>z"
    assert render([("user", "a"), ("b", "c")], max_msgs=1) == "full 1;<user>a"


def test_chat_set(chat):
    # A field of the last message (tok_chat_set): any the template reads,
    # as transformers passes the message's keys (NULL: left out); another
    # one is ignored; one set again replaces the value.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.thinking }}|{{ m['tool_call_id'] is defined }}|"
                "{{ 'name' in m }}|{{ m.role }}{{ m.content }};{% endfor %}")
    render = chat(template)
    for msgs in ([("user", "a", {"thinking": "t\u00e9", "name": "n"})],
                 [("user", "a", {"tool_call_id": "", "thinking": None}),
                  ("tool", "b", None, {"name": "x", "other": "y"})],
                 [("user", "a")],
                 [("user", "a", {"content": "c2", "role": "r"})]):
        assert render(msgs) == _reference(template, msgs, False)
    # The text buffer full: rejected, the message unchanged.
    assert render([("user", "a", {"thinking": "x" * 20})], text_cap=10) == \
        "full 0.0;|False|False|usera;"


_TOOL_CALLS = [{"id": "abc123XYZ", "type": "function",
                "function": {"name": "get_weather",
                             "arguments": {"city": "París \"x\"\n", "days": [1, 2.5],
                                           "ok": True, "no": None}}},
               {"type": "function", "function": {"name": "f", "arguments": "{}"}}]


def test_chat_set_json(chat):
    # A JSON field of the last message (tok_chat_set_json): tool_calls (the
    # HF message schema's), read as a JSON value as the tools are.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.role }}:{% if m.tool_calls is defined %}"
                "{% for c in m.tool_calls %}{{ c.function.name }}"
                "({{ c.function.arguments | tojson }}){% if c.id is defined %}#{{ c.id }}"
                "{% endif %},{% endfor %}{{ m.tool_calls | length }}{% endif %}"
                "{{ m.tool_calls | tojson if 'tool_calls' in m }};{% endfor %}")
    render = chat(template)
    for msgs in ([("assistant", None, {"tool_calls": _TOOL_CALLS}),
                  ("tool", "sunny", {"tool_call_id": "abc123XYZ", "name": "get_weather"})],
                 [("assistant", "", {"tool_calls": []})],
                 [("assistant", "a", {"tool_calls": _TOOL_CALLS[1:], "name": "n"})],
                 [("user", "a")]):
        assert render(msgs) == _reference(template, msgs, False)
    # JSON text: white space around it; null none (set: defined).
    assert render([("a", None, {"tool_calls": b" \n[ ]\t"})]) == "a:0[];"
    assert chat("{% for m in messages %}{{ m.tool_calls is none }}{{ m.tool_calls is defined }}"
                "{% endfor %}")([("a", None, {"tool_calls": b"null"})]) == "TrueTrue"
    # Not JSON the render handles: the render's error (as of the tools),
    # also where the template does not reach it.
    for bad in (b"", b"[", b"[1,]", b"{'a': 1}", b"[1e400]", b"[" * 70 + b"]" * 70):
        assert render([("a", None, {"tool_calls": bad})]) == -2
        assert chat("{% if messages[0].role == 'x' %}{{ messages[0].tool_calls | length }}"
                    "{% endif %}")([("a", None, {"tool_calls": bad})]) == -2


def test_chat_json_items(chat):
    # for k, v in x.items() of a JSON value (a tool call's arguments, the
    # tools): an object's members in order, the key a string, the value a
    # JSON value; of another value (an array, a string, none) Jinja's error.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{% for c in m.tool_calls %}"
                "{% for k, v in c.function.arguments.items() %}<{{ k }}={{ v | tojson }}"
                "{{ '' if v is string else '!' }}{{ loop.index }}>{% endfor %}"
                "{% endfor %}{% endfor %}"
                "{% if tools %}{% for name, f in tools[0].items() %}{{ name }};{% endfor %}"
                "{% endif %}")
    render = chat(template)
    tools = [{"type": "function", "function": {"name": "f"}}]
    for msgs in ([("a", None, {"tool_calls": _TOOL_CALLS[:1]})],
                 [("a", None, {"tool_calls": [{"function": {"arguments": {}}}]})],
                 [("a", None, {"tool_calls": [{"function": {"arguments": {"x": {"y": [1]}}}}]})]):
        assert render(msgs) == _reference(template, msgs, False)
        assert render(msgs, tools=tools) == _reference(template, msgs, False, tools=tools)
    for bad in ([1], "s", None):
        msgs = [("a", None, {"tool_calls": [{"function": {"arguments": bad}}]})]
        assert render(msgs) == _reference(template, msgs, False) == -2


def test_chat_items_of_string(chat):
    # for k, v in x.items() / x | items of a string, none, undefined: Jinja's
    # error (a string's attribute items undefined, called); of undefined
    # | items no items (a content left out: undefined).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.role }}{% if m.role == 's' %}"
                "{% for k, v in m.content.items() %}{{ k }}{% endfor %}{% endif %}"
                "{% if m.role == 'n' %}{% for k, v in none.items() %}{{ k }}{% endfor %}{% endif %}"
                "{% if m.role == 'u' %}{% for k, v in m.x.items() %}{{ k }}{% endfor %}{% endif %}"
                "{% if m.role == 'f' %}{% for k, v in m.content | items %}{{ k }}{% endfor %}"
                "{% endif %}{% if m.role == 'g' %}{% for k, v in none | items %}{{ k }}{% endfor %}"
                "{% endif %}{% for k, v in m.x | items %}{{ k }}{% endfor %};{% endfor %}")
    render = chat(template)
    for msgs, failing in (([("a", "b"), ("c", None)], False), ([("a", "b"), ("s", "x")], True),
                          ([("s", "")], True), ([("n", "x")], True), ([("u", "x")], True),
                          ([("f", "x")], True), ([("f", None)], False), ([("g", "x")], True)):
        ref = _reference(template, msgs, False)
        assert (ref == -2) == failing
        assert render(msgs) == ref


def test_chat_json_slice(chat):
    # x[a:b:c] of a value of the tools (Python's subscript, not Jinja's
    # getitem): of an array, a list the list of its items (Python's
    # slice.indices: bounds negative from the end, clamped; a step, also
    # negative); of a string its code points a to b; of another value
    # (an object, a number, none) and a step 0 Python's error, of
    # undefined Jinja's.  TwIL-LM3: for t in xml_tools[:].
    from test_chat_differential import _reference
    template = ("{% for t in tools[:] %}{{ t.n }};{% endfor %}|{{ tools[1:] | length }}|"
                "{% if tools %}{{ tools[0].l[1:-1] | tojson }}{{ tools[0].l[::-1] | tojson }}"
                "{{ tools[0].l[-2::-2] | tojson }}{{ tools[0].l[5:] | tojson }}"
                "{{ tools[0].l[:-9] | tojson }}{{ tools[0].s[1:3] }}{{ tools[0].s[-2:] }}"
                "{{ (tools[0].l[1:] + [9]) | tojson }}{% for x in tools[0].l[::2] %}"
                "{{ x }}{{ loop.length }}{% endfor %}{% endif %}")
    render = chat(template)
    tools = [{"n": "a", "l": [1, [2], {"k": 3}, "x"], "s": "a\u00e9\U0001F600z"},
             {"n": "b"}]
    for t in (tools, [tools[0]], []):
        assert render([], tools=t) == _reference(template, [], False, tools=t)
    a = 2
    for x, b in ((a, 3), (-1, None), (None, -1), (7, 1)):
        t = ("{% set l = tools[0].l %}{{ l[" + ("" if x is None else str(x)) + ":"
             + ("" if b is None else str(b)) + "] | tojson }}")
        assert chat(t)([], tools=tools) == _reference(t, [], False, tools=tools)
    # A step of a string's code points (forward, back), an inner array.
    t = ("{{ tools[0].s[::-1] }}|{{ tools[0].s[::2] }}|{{ tools[0].s[-1:0:-2] }}|"
         "{{ tools[0].s[5::-3] }}|{{ tools[0].l[1][:] | tojson }}|{{ tools[0].l[1][::-1] }}")
    assert chat(t)([], tools=tools) == _reference(t, [], False, tools=tools)
    for t in ("{{ tools[0].s[::-1] }}", "{{ tools[0].l[::2] | length }}"):  # scratch too small
        assert chat(t)([], tools=tools, text_cap=3) == -1
        assert chat(t)([], tools=tools) == _reference(t, [], False, tools=tools)
    for bad in ("{{ tools[0][1:] }}", "{{ tools[0].n.x[1:] }}", "{{ tools[0].l[::0] }}",
                "{{ tools[0].l[0][:] }}", "{{ tools[0].s[::0] }}"):
        # an object, undefined, a step 0, a number
        assert chat(bad)([], tools=tools) == _reference(bad, [], False, tools=tools) == -2
    for v in (None, 1, {"a": 1}):
        t = [{"l": v}]
        assert chat("{{ tools[0].l[1:] }}")([], tools=t) \
            == _reference("{{ tools[0].l[1:] }}", [], False, tools=t) == -2


def test_chat_min_max(chat):
    # min / max of a list literal of ints (MiniCPM: [tool_calls_count,
    # tool_sep_count] | min): Python's min / max of them; of an empty
    # list undefined; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ [m.content | length, 3] | min }},"
                "{{ [loop.index, m.role | length, -2] | max }},{{ [loop.index0] | min }},"
                "{{ [m.content | length - 5, loop.length] | min | string }};{% endfor %}"
                "{{ [] | min is defined }}{{ [7, 2] | max }}")
    render = chat(template)
    for msgs in ([("u", "")], [("user", "abcdefg"), ("a", "xy"), ("s", "\u00e9\u00e9\u00e9")]):
        assert render(msgs) == _reference(template, msgs, False)
    # Not translated: other items, arguments.
    for t, reason in (("{{ [messages, 1] | min }}", "filter min of"),
                      ("{{ [1, 2] | max(attribute=messages[0].role) }}", "filter max of other")):
        with pytest.raises(UnsupportedError, match=reason):
            chat(t)


def test_chat_min_max_values(chat):
    """min / max (docs: min / max) of a value of the tools, of a list
    literal of such values, numbers, bools (also of known ones, folded):
    Python's of them (numbers by value, lists by their items), the first of
    equal ones; of an empty list undefined; of items Python does not order
    (a string and a number, none, dicts) its error."""
    from test_chat_differential import _reference

    raw = ('[[2.5, 1, -3.5, 7, 1e-7], [1, 1.0, true], [], [[1, 2], [1, 3], [0, 9]], ["a"],'
           ' [null], [-0.0, 0], [false, 0, -1e-7]]')
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t | max }},{{ t | min }},{{ (t | max) is defined }},"
                "{{ t | min is number }}|{% endfor %}"
                "{{ [tools[0][0], 2] | max }}{{ [tools[0][0], 2.0, tools[1][2]] | min }}"
                "{{ [tools[0][1], messages | length] | max }}{{ [1.5, 2] | max }}"
                "{{ [1.5, 2.5, true] | min }}{{ tools[0][:2] | max }}{{ (tools[0] | max) == 7 }}"
                "{{ tools[3] | max | tojson }}{{ [tools[0][3], 7.0] | max is float }}")
    msgs = [("user", "abc")]
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    # Python's error: not ordered.
    for r in ('[[1, "a"]]', "[[{}, {}]]", "[[null, 1]]", '[[[1], 2]]'):
        assert _reference("{{ tools[0] | max }}", [], False, tools=json.loads(r)) == -2
        assert chat("{{ tools[0] | max }}")([], tools=r) == -2, r
    # Undefined items (Jinja's: one undefined, compared its error), known
    # strings (by their lower case), none and string literals beside values
    # of the tools (Python's).
    for t, r in (("{{ ([nope] | max) is defined }}{{ [nope] | max }}|", "[]"),
                 ("{{ [nope, 1] | max }}", "[]"), ("{{ [1, nope] | min }}", "[]"),
                 ("{{ ['a', 'B'] | max }}{{ ['a', 'B'] | min }}{{ ['b', 'A', 'a'] | min }}", "[]"),
                 ("{{ [tools[0][0], none] | max }}", "[[0]]"),
                 ("{{ [tools[0][0], none] | max }}", "[[null]]"),
                 ("{{ [tools[0][0]] | max }}{{ [tools[0][0], 'a'] | min }}", "[[0]]"),
                 ("{{ [tools[0][0], 'a'] | min }}", '[[[1]]]'),
                 ("{{ [tools[0][1], 'a'] | min }}", '[["b"]]')):
        ref = _reference(t, [], False, tools=json.loads(r))
        assert chat(t)([], tools=r) == ref, (t, r)
    # Scratch full (the items of the list): the render returns -1.
    t, r = "{{ tools[0] | max }}", "[[1, 2, 3, 4, 5, 6, 7, 8]]"
    assert chat(t)([], tools=r, text_cap=3) == -1
    assert chat(t)([], tools=r) == "8"


def test_chat_min_max_strings(chat):
    """min / max (docs: min / max) of strings: Jinja's, by their lower case
    (Python's str.lower, the full case mapping), the first of equal keys,
    the item itself; of a string its characters, of a dict its keys."""
    from test_chat_differential import _reference

    raw = json.dumps([["a", "B"], ["b", "A", "a"], ["A", "a"], ["a", "A"], "Hello",
                      {"b": 1, "A": 2, "a": 3}, ["\u00c9", "e", "f"], ["\u0130", "i"],
                      ["\u00df", "SS", "ss", "st"], [["a"], ["B"]], ["\u03a3", "\u03c3"],
                      [], "", ["Zz", "zZ", "zz"]])
    template = ("{% for t in tools %}{{ t | max }},{{ t | min }}|{% endfor %}"
                "{{ messages[0].content | max }}{{ messages[0].content | min }}"
                "{{ [messages[0].content, 'B'] | min }}"
                "{{ [messages[0].content, tools[0][1]] | max }}"
                "{{ [tools[0][1], 'a'] | min }}{{ (tools[4] | max) is string }}")
    for msgs in ([("user", "cAbD")], [("user", "\u00c9t\u00e9")], [("user", "")]):
        ref = _reference(template, msgs, False, tools=json.loads(raw))
        assert ref != -2
        assert chat(template)(msgs, tools=raw) == ref, msgs
    # Python's error: a string and a number; not iterable.
    for r in ('[["x", 1]]', "[null]", "[5]", "[true]"):
        assert _reference("{{ tools[0] | max }}", [], False, tools=json.loads(r)) == -2
        assert chat("{{ tools[0] | max }}")([], tools=r) == -2, r
    # Scratch full (the lower cases): the render returns -1.  Items of the
    # same bytes lower case already (no scratch for their keys) render at a
    # cap where the lower cases do not fit.
    t = "{{ tools[0] | max }}"
    r = json.dumps([["\u00c9" * 8, "\u00e9" * 9]], ensure_ascii=False)
    same = json.dumps([["aa" * 8, "bb" * 9]])
    assert chat(t)([], tools=r) == _reference(t, [], False, tools=json.loads(r))
    cap = next(c for c in range(0, 4096, 4) if chat(t)([], tools=same, text_cap=c) != -1)
    assert chat(t)([], tools=same, text_cap=cap) == "bb" * 9
    assert chat(t)([], tools=r, text_cap=cap) == -1


def test_chat_min_max_arguments(chat):
    """min / max (docs: min / max) with case_sensitive, attribute: Jinja's,
    the key of each item its attribute (Jinja's getitem), a string's lower
    case unless case_sensitive; of a call min does not take Python's
    error."""
    from test_chat_differential import _reference

    raw = json.dumps([["a", "B", "b", "A"],
                      [{"n": 3, "s": "b"}, {"n": 7, "s": "C"}, {"n": 7, "s": "a"}],
                      [[1, "x"], [0, "Y"], [2, "y"]], [{"a": {"b": 2}}, {"a": {"b": -1}}],
                      [{"m": 1}], [], "aBcA"])
    template = ("{{ tools[0] | max(true) }},{{ tools[0] | min(case_sensitive=true) }},"
                "{{ tools[0] | max(false) }},{{ tools[0] | min(attribute=none) }},"
                "{{ tools[1] | max(attribute='n') | tojson }},"
                "{{ tools[1] | min(attribute='s') | tojson }},"
                "{{ tools[1] | min(true, 's') | tojson }},"
                "{{ tools[2] | max(attribute=1) | tojson }},"
                "{{ tools[2] | max(attribute='1', case_sensitive=true) | tojson }},"
                "{{ tools[3] | min(attribute='a.b') | tojson }},"
                "{{ tools[4] | max(attribute='x') | tojson }},"
                "{{ (tools[5] | min(attribute='n')) is defined }},{{ tools[6] | max(true) }},"
                "{{ [messages[0].content, 'b', 'B'] | max(case_sensitive=true) }},"
                "{{ ['a', 'B'] | max(true) }}{{ ['a', 'B'] | max(case_sensitive=0) }},"
                "{{ [3, 1, 2] | min(true) }},{{ (nope | max(attribute='x')) is defined }},"
                "{{ [tools[4][0]] | max(attribute='m') | tojson }},"
                "{{ [tools[1][0], tools[1][1]] | max(attribute='n') | tojson }}")
    for msgs in ([("user", "Z")], [("user", "a")]):
        ref = _reference(template, msgs, False, tools=json.loads(raw))
        assert ref != -2
        assert chat(template)(msgs, tools=raw) == ref, msgs
    # Python's error: keys not ordered (undefined attributes compared), a
    # call min does not take.
    for t, r in (("{{ tools[0] | max(attribute='x') }}", '[[{"m": 1}, {"m": 2}]]'),
                 ("{{ tools[0] | max(attribute='m') }}", '[[{"m": 1}, {"m": "a"}]]'),
                 ("{{ tools[0] | max(true, 'm', 1) }}", "[[1]]"),
                 ("{{ tools[0] | max(true, case_sensitive=false) }}", "[[1]]"),
                 ("{{ tools[0] | max(key='m') }}", "[[1]]"),
                 ("{{ [1, 2] | max(attribute='x') }}", "[]"),
                 ("{{ [nope] | max(attribute='x') }}", "[]"),
                 ("{{ tools[0] | max(attribute='a.b') }}", "[[{}]]"),
                 ("{{ tools[0] | min(attribute='a.0') }}", '[[{"b": 1}]]'),
                 ("{{ (messages | length) | max }}", "[]"), ("{{ none | min(true) }}", "[]"),
                 ("{{ (tools | length) | max(attribute='x') }}", "[]")):
        assert _reference(t, [], False, tools=json.loads(r)) == -2, t
        assert chat(t)([], tools=r) == -2, (t, r)


def test_chat_min_max_generator(chat):
    """min / max (docs: min / max) of a generator (map, selectattr, unique
    of a value): Jinja's, Python's min (max) of its items as of its list;
    of none undefined; of keys Python does not order its error."""
    from test_chat_differential import _reference

    raw = json.dumps([{"type": "function", "function": {"name": "now", "d": "b"}},
                      {"type": "function", "function": {"name": "Weather", "d": "a"}},
                      {"type": "x", "function": {"name": "z", "d": "c"}}])
    template = ("{{ tools | map(attribute='function.name') | max }},"
                "{{ tools | map(attribute='function.name') | min(true) }},"
                "{{ tools | map(attribute='function') | min(attribute='d') | tojson }},"
                "{{ tools[0].function | map('upper') | max }},"
                "{{ tools | selectattr('type', 'eq', 'function') "
                "| max(attribute='function.name') | tojson }},"
                "{{ tools[1].function | unique | min }},"
                "{{ (tools | selectattr('type', 'eq', 'y') | max) is defined }},"
                "{{ (tools | map(attribute='nope') | list | first | default('u')) }},"
                "{{ tools[0].keys() | max }},{{ tools[1].function.values() | min }}")
    for msgs in ([("user", "Z")],):
        ref = _reference(template, msgs, False, tools=json.loads(raw))
        assert ref != -2
        assert chat(template)(msgs, tools=raw) == ref, msgs
    # Python's error: keys not ordered (undefined items compared).
    for t, r in (("{{ tools | map(attribute='x') | max }}", "[{}, {}]"),
                 ("{{ tools | map(attribute='a') | min }}", '[{"a": 1}, {"a": "b"}]')):
        assert _reference(t, [], False, tools=json.loads(r)) == -2, t
        assert chat(t)([], tools=r) == -2, (t, r)
    # Of no tools (undefined: no items) undefined.
    t = "{{ (tools | selectattr('type') | max) is defined }}{{ tools | map(attribute='a') | min }}"
    assert _reference(t, [], False) != -2
    assert chat(t)([]) == _reference(t, [], False)
    # A generator of dict items (| items as a value) not translated.
    for t in ("{{ tools[0] | items | max }}", "{{ tools[0] | items | min(attribute=1) }}"):
        with pytest.raises(UnsupportedError, match="generator"):
            chat(t)


def test_chat_generator_operand(chat):
    """A generator (map, selectattr, unique of a value) as the operand of a
    filter taking Python's list of it (map, selectattr, unique, sort, list,
    join, min / max), of a for: Jinja's, as of its list; of in, of a for
    with break (Jinja's: up to the first equal item, the break) not
    translated (docs: A generator)."""
    from test_chat_differential import _reference

    raw = json.dumps([{"type": "function", "function": {"name": "now", "d": "b"}},
                      {"type": "function", "function": {"name": "Weather", "d": "a"}},
                      {"type": "x", "function": {"name": "z", "d": "c"}}])
    template = ("{{ tools | map(attribute='type') | unique | list | tojson }},"
                "{{ tools | map(attribute='function') | map(attribute='name') | list | tojson }},"
                "{{ tools | map(attribute='function.name') | map('upper') | list | tojson }},"
                "{{ tools | selectattr('type', 'eq', 'function') | map(attribute='function.d') "
                "| list | tojson }},"
                "{{ tools | map(attribute='function') | rejectattr('d', 'eq', 'a') | list "
                "| tojson }},"
                "{{ tools | map(attribute='function.name') | sort | tojson }},"
                "{{ tools | map(attribute='function.name') | join(', ') }},"
                "{{ 'now' in tools | map(attribute='function.name') | list }},"
                "{% for n in tools | map(attribute='function.name') %}{{ n }}{{ loop.length }}"
                "{% endfor %},{{ tools | map(attribute='type') | unique | max }},"
                "{{ tools | map(attribute='type') | unique | sort | join }}")
    for tools in (json.loads(raw), [], None):
        ref = _reference(template, [("user", "Z")], False, tools=tools)
        assert ref != -2
        assert chat(template)([("user", "Z")], tools=None if tools is None
                              else json.dumps(tools)) == ref, tools
    # in of a generator: Jinja's stops at the first equal item (a later
    # item's error not raised), not translated.
    for t in ("{{ 1 in tools | map(attribute='a.b') }}", "{{ 'a' not in tools | unique }}",
              "{{ 1.5 in tools | map(attribute='a') }}"):
        with pytest.raises(UnsupportedError, match="in of a generator"):
            chat(t)
    # A for with break over a generator: Jinja's stops there (a later
    # item's error not raised), not translated.
    t = "{% for n in tools | map(attribute='a.b') %}{{ n }}{% break %}{% endfor %}"
    with pytest.raises(UnsupportedError, match="for with break over a generator"):
        chat(t)


def test_chat_generator_first(chat):
    """first of a generator (map, selectattr, unique of a value; docs: A
    generator): Jinja's next(iter(...)), up to its first item (a later
    item's error not raised); of none undefined."""
    from test_chat_differential import _reference

    template = ("{% if tools %}{{ (tools | selectattr('type', 'eq', 'function') "
                "| first).function.name }}{% endif %},"
                "{{ tools | map(attribute='function.name') | first }},"
                "{{ tools | map(attribute='type') | map('upper') | list | first }},"
                "{{ tools | map(attribute='type') | first | upper }},"
                "{{ (tools | rejectattr('type', 'eq', 'function') | first) is defined }},"
                "{% if tools %}{{ tools[0].function | unique | first }}{% endif %},"
                "{{ (tools | map(attribute='x') | first) is defined }},"
                "{% if tools %}{{ tools[0].function | map('upper') | first }}{% endif %}")
    good = [{"type": "function", "function": {"name": "now"}},
            {"type": "function", "function": {"name": "w"}}]
    # (a later item fails: Jinja's first never reaches it)
    lazy = [{"type": "function", "function": {"name": "now"}}, {"type": 1, "function": 2}]
    for tools in (good, lazy, [], None):
        ref = _reference(template, [("user", "Z")], False, tools=tools)
        assert ref != -2, tools
        assert chat(template)([("user", "Z")], tools=None if tools is None
                              else json.dumps(tools)) == ref, tools
    # (of a string: its first character)
    t = ("{{ tools[0].type | unique | first }}{{ ('a' ~ tools[0].type) | map('upper') | first }}"
         "{{ (tools[0].type | map(attribute='a') | first) is defined }}")
    assert chat(t)([], tools=json.dumps(good)) == _reference(t, [], False, tools=good) \
        == "fAFalse"
    t = ("{{ tools | map(attribute='a.b') | first }},{{ tools[2] | unique | first }},"
         "{{ tools | selectattr('a.b') | first }}")
    r = [{"a": {"b": 1}}, {}, ["x", [1]]]
    assert _reference(t, [], False, tools=r) == "1,x,{'a': {'b': 1}}"
    assert chat(t)([], tools=json.dumps(r)) == "1,x,{'a': {'b': 1}}"
    # Python's error: a first item unhashable (unique), its attribute of
    # undefined (map).
    for t, r in (("{{ tools | unique | first }}", "[[1], 2]"),
                 ("{{ tools | map(attribute='a.b') | first }}", "[{}, 1]")):
        assert _reference(t, [], False, tools=json.loads(r)) == -2, t
        assert chat(t)([], tools=r) == -2, (t, r)


def test_chat_count(chat):
    """count (docs: count): Jinja's alias of length, as length of the
    messages, a string, a split, a value of the tools, a list."""
    from test_chat_differential import _reference

    t = ("{{ messages | count }},{{ messages[0].content | count }},"
         "{{ messages[0].content.split('b') | count }},"
         "{% if tools is not none %}{{ tools | count }}{% endif %},{{ [1, 2, 3] | count }},"
         "{{ messages | selectattr('role', 'eq', 'user') | list | count }},"
         "{% if tools %}{{ tools[0] | count }}{% endif %}")
    msgs = [("user", "abc"), ("assistant", "b")]
    for tl in ([{"a": 1}, {"b": 2}], [], None):
        ref = _reference(t, msgs, False, tools=tl)
        assert ref != -2, tl
        assert chat(t)(msgs, tools=None if tl is None else json.dumps(tl)) == ref, tl
    # Python's len of a number: its error, as length's.
    t = "{{ tools[0].a | count }}"
    assert _reference(t, msgs, False, tools=[{"a": 1}]) == -2
    assert chat(t)(msgs, tools='[{"a": 1}]') == -2


def test_chat_generator_length_last(chat):
    """length, last of a generator (selectattr of the messages, map,
    selectattr, unique of a value; docs: A generator): Jinja's error
    (Python's len, reversed of a generator), the render fails where
    reached; of its list translated."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    tools = [{"a": 1}, {"a": 2}]
    for t in ("{{ messages | selectattr('role', 'eq', 'user') | length }}",
              "{{ messages | rejectattr('role', 'eq', 'user') | last }}",
              "{{ tools | map(attribute='a') | length }}",
              "{{ tools | map(attribute='a') | last }}",
              "{{ tools | selectattr('a') | last }}",
              "{{ tools | unique | last }}",
              "{{ tools | map(attribute='a') | count }}",
              "{% macro m(x) %}{{ x | map('upper') | length }}{% endmacro %}a{{ m(['a']) }}"):
        for tl in (tools, None):
            assert _reference(t, msgs, False, tools=tl) == -2, (t, tl)
            assert chat(t)(msgs, tools=None if tl is None else json.dumps(tl)) == -2, (t, tl)
    t = ("x{% if messages | length > 5 %}{{ messages | selectattr('role') | length }}"
         "{{ tools | map(attribute='a') | last }}{% endif %},"
         "{{ messages | selectattr('role', 'eq', 'user') | list | length }},"
         "{{ tools | map(attribute='a') | list | last }}")
    for tl in (tools, None):
        ref = _reference(t, msgs, False, tools=tl)
        assert ref != -2, tl
        assert chat(t)(msgs, tools=None if tl is None else json.dumps(tl)) == ref, tl


def test_chat_sum(chat):
    """sum (docs: sum): Jinja's, Python's sum of Python's list of the value
    (of the items' attribute) from start: of ints, bools an int; of an
    empty list, undefined start; of items Python does not add its error; of
    floats, beyond 32 bits not translated, the render fails."""
    from test_chat_differential import _reference

    raw = json.dumps([[1, 2, 3], [True, 5, False], [], [-7], "", [{"n": 2}, {"n": 40}],
                      [[1, 2], [3, 4]], [2147483647, 0], [-2147483647, 0]])
    template = ("{{ tools[0] | sum }},{{ tools[1] | sum }},{{ tools[2] | sum }},"
                "{{ tools[3] | sum(start=10) }},{{ tools[4] | sum }},"
                "{{ tools[5] | sum(attribute='n') }},{{ tools[6] | sum(attribute=1) }},"
                "{{ tools[6] | sum('0', 5) }},{{ nope | sum }},"
                "{{ [messages | length, 2, true] | sum }},"
                "{{ [1, 2, 3] | sum }},{{ [1, 2.5] | sum }},{{ (tools[0] | sum) + 1 }},"
                "{{ (tools[0] | sum) is number }},"
                "{{ [tools[0][0], messages | length] | sum(start=messages | length) }},"
                "{{ tools[7] | sum }},{{ tools[8] | sum }},{{ [] | sum }},"
                "{{ tools[2] | sum(start=-3) }}{{ [0.1, 0.2, 0.3] | sum }}")
    for msgs in ([("user", "a")], [("user", "a"), ("assistant", "b"), ("user", "c")]):
        ref = _reference(template, msgs, False, tools=json.loads(raw))
        assert ref != -2
        assert chat(template)(msgs, tools=raw) == ref, msgs
    # Python's error: items it does not add (a string, none, a list, a
    # dict's keys, an undefined attribute).
    for t, r in (("{{ tools[0] | sum }}", '[[1, "a"]]'), ("{{ tools[0] | sum }}", "[[null]]"),
                 ("{{ tools[0] | sum }}", "[[[1]]]"), ("{{ tools[0] | sum }}", '[{"a": 1}]'),
                 ("{{ tools[0] | sum }}", '["ab"]'), ("{{ tools[0] | sum }}", "[5]"),
                 ("{{ tools[0] | sum(attribute='n') }}", '[[{"m": 1}]]')):
        assert _reference(t, [], False, tools=json.loads(r)) == -2
        assert chat(t)([], tools=r) == -2, (t, r)
    # Partial sums beyond 32 bits, the sum within: Python's.
    big = 2147483647
    for r in (f"[[{big}, 1, -1]]", f"[[-{big}, -2, 3, {big}, {big}, -{big}]]",
              f"[[{big}, {big}, {big}, -{big}, -{big}, -{big}]]"):
        t = "{{ tools[0] | sum }}{{ tools[0] | sum(start=-5) }}"
        assert chat(t)([], tools=r) == _reference(t, [], False, tools=json.loads(r)), r
    # Not translated (the render fails): floats, beyond 32 bits.
    for r in ("[[1.5]]", "[[2147483647, 1]]", "[[-2147483647, -1]]",
              "[[2147483647, 2147483647, -1]]", "[[-2147483647, -2147483647, 2147483647, -2]]"):
        t = "{{ tools[0] | sum }}"
        assert _reference(t, [], False, tools=json.loads(r)) != -2
        assert chat(t)([], tools=r) == -2, r
    # Python's error: a call sum does not take.
    for t in ("{{ tools[0] | sum('n', attribute='m') }}", "{{ tools[0] | sum(none, 0, 1) }}",
              "{{ tools[0] | sum(begin=1) }}"):
        assert _reference(t, [], False, tools=[[]]) == -2
        assert chat(t)([], tools="[[]]") == -2, t
    # Not translated: a start of another kind.
    with pytest.raises(UnsupportedError, match="filter sum"):
        chat("{{ tools[0] | sum(start=[]) }}")
    # Scratch full (the items of the list): the render returns -1.
    t, r = "{{ tools[0] | sum }}", "[[1, 2, 3, 4, 5, 6, 7, 8]]"
    assert chat(t)([], tools=r) == "36"
    assert chat(t)([], tools=r, text_cap=3) == -1


def test_chat_sum_of_a_list_built(chat):
    # sum of a list built at the render (a list set in a for, appended
    # to, of strings; a selection of it; outputs: jinja2's): as of a value
    # of the tools (see test_chat_sum).
    from test_chat_differential import _reference
    templates = [
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [m.content | length] %}{% endfor %}{{ ns.l | sum }}|"
        "{{ ns.l | sum(start=-2) }}",
        "{% set l = [messages | length, 2] + [messages[0].content | length] %}{{ l | sum }}",
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [loop.index, m.content | length] %}{% endfor %}"
        "{{ ns.l | reject('equalto', 1) | list | sum }}|{{ (ns.l + [true]) | sum }}",
        "{{ (messages | map(attribute='content') | select('none') | list) | sum(start=4) }}",
        # (a generator: its list)
        "{% set ns = namespace(l=[0]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [loop.index, 2] %}{% endfor %}{{ ns.l | select | sum }}|"
        "{{ ns.l | unique | sum }}|{{ ns.l | reject('equalto', 2) | sum(start=1) }}",
    ]
    for msgs in ([("user", "hello")], [("user", "ab"), ("assistant", "c"), ("user", "")]):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert ref != -2, t
            assert chat(t)(msgs) == ref, (t, msgs)
    # Python's error: items it does not add (strings, dicts).
    for t in ("{{ messages | map(attribute='content') | list | sum }}",
              "{% set l = messages | map(attribute='role') | list %}{{ l | sum }}",
              "{{ [{'a': 1}] | sum }}"):
        assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2, t
    # (| items as a value: its pairs iterated not translated, see
    # test_chat_items_value; of an empty dict Jinja's 0)
    for d in ("{'a': 1}", "{}"):
        with pytest.raises(UnsupportedError, match="generator"):
            chat("{% set d = " + d + " %}{% if messages %}{{ (d | items) | sum }}{% endif %}x")
    # Not translated, the render fails (as of a value of the tools): of
    # floats, of a sum beyond 32 bits.
    for t in ("{% set ns = namespace(l=[]) %}{% for m in messages %}"
              "{% set ns.l = ns.l + [0.5] %}{% endfor %}{{ ns.l | sum }}",
              "{% set ns = namespace(l=[]) %}{% for m in messages %}"
              "{% set ns.l = ns.l + [2147483647] %}{% endfor %}{{ ns.l | sum }}"):
        assert _reference(t, [("user", "a"), ("user", "b")], False) != -2
        assert chat(t)([("user", "a"), ("user", "b")]) == -2, t
    # Not translated: an attribute of messages as values (the fields it
    # reads).
    for t in ("{% set l = [messages[0]] + [] %}{{ l | sum(attribute='content') }}",
              "{% set ns = namespace(l=[]) %}{% for m in messages %}{% set ns.l = ns.l + [m] %}"
              "{% endfor %}{{ ns.l | sum(attribute='role') }}"):
        with pytest.raises(UnsupportedError, match="sum"):
            chat(t)


def test_chat_recursive_macro_in_if(chat):
    # A macro calling itself defined in an if (Hermes 3's tool_use:
    # json_to_python_type): its function's body as in that branch (every
    # call is there), so it calls itself and the macros defined there;
    # outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- if tools %}{% macro w(x) %}<{{ x }}>{% endmacro %}"
                "{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}{{ w(n) }}{% endif %}{% endmacro %}"
                "{% for t in tools %}{{ r(t.n) }}{% endfor %}{% else %}-{% endif %}")
    render = chat(template)
    for tools in (None, [], [{"n": 2}, {"n": 0}]):
        assert render([("u", "x")], tools=None if tools is None else json.dumps(tools)) \
            == _reference(template, [("u", "x")], False, tools), tools
    # Not translated: one of it maybe not defined (in a branch in its if; a
    # function reads no variable of the template, see _guarded_call), called
    # in that branch or after it.
    for end in ("{{ r(1) }}{% endif %}{% endif %}", "{% endif %}{{ r(1) }}{% endif %}"):
        with pytest.raises(UnsupportedError, match="macro w maybe not defined"):
            chat("{% if messages %}{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}{{ w() }}"
                 "{% endif %}{% endmacro %}{% if messages[0].content %}"
                 "{% macro w() %}a{% endmacro %}" + end)


def test_chat_macro_reading_template_variables(chat):
    # A macro reads (sets an attribute of) a template variable: Jinja's the
    # top level's at the call (not a for's; an if's at the top level),
    # its own set starting from it; outputs: jinja2's (Qwen3.6's
    # process_thinking_toggles setting ns.enable_thinking).
    from test_chat_differential import _reference
    template = ("{% set ns = namespace(e=true, n=0) %}{% set x = 'a' %}"
                "{% macro t(c) %}{% if 'off' in c %}{% set ns.e = false %}"
                "{% elif 'on' in c %}{% set ns.e = true %}{% endif %}"
                "{% set ns.n = ns.n + 1 %}{{ c | trim }}{% endmacro %}"
                "{% macro r() %}{{ x }}{% set x = x ~ '!' %}{{ x }}{% endmacro %}"
                "{% macro g() %}<{{ x }}>{% endmacro %}"
                "{% macro h(x) %}{{ g() }}{{ x }}{% endmacro %}"
                "{{ r() }}{{ h('p') }}"
                "{% for m in messages %}{% set x = 'loop' %}{{ t(m.content) }}"
                "{{ ns.e }}{{ g() }}{% endfor %}"
                "{% if messages | length > 1 %}{% set x = 'b' %}{% endif %}{{ g() }}{{ r() }}"
                "{{ ns.n }}{{ x }}")
    for messages in ([("user", " on ")], [("user", "off"), ("assistant", " x "), ("user", "on")]):
        for agp in (False, True):
            assert chat(template)(messages, agp) == _reference(template, messages, agp), \
                (messages, agp)
    # A set in the macro maybe not run: its own copy starts from the top
    # level's value at the call (also in a set block, also a value known
    # only at run time).
    for template in (
            "{% set x = 'a' %}{% macro f(c) %}{% if c %}{% set x = 'z' %}{% endif %}"
            "[{{ x }}]{% endmacro %}{{ f(messages | length > 1) }}",
            "{% set x = messages[0].role %}{% macro f(c) %}{% if c %}{% set x = 'z' %}"
            "{% endif %}[{{ x }}]{% endmacro %}{{ f(false) }}{{ f(messages | length > 1) }}",
            "{% set x = messages[0].role %}{% set y %}{% if messages | length > 1 %}"
            "{% set x = 'z' %}{% endif %}[{{ x }}]{% endset %}{{ y }}{{ x }}",
            # (a concatenation: its parts copied)
            "{% set x = messages[0].role ~ 'q' %}{% macro f(c) %}{% if c %}"
            "{% set x = x ~ 'z' %}{% endif %}[{{ x }}]{% endmacro %}{{ f(messages | length > 1) }}",
            "{% set x = messages[0].role %}{% macro g(c) %}{% if c %}{% set x = x ~ 'g' %}"
            "{% endif %}<{{ x }}>{% endmacro %}{% macro f(c) %}{{ g(c) }}{% endmacro %}"
            "{{ f(messages | length > 1) }}{% set y %}{{ g(messages | length > 1) }}{% endset %}"
            "{{ y }}",
            "{% set x = messages[0].role ~ 'q' %}{% macro f(c) %}{% if c %}{% set x = 'z' %}"
            "{% endif %}[{{ x }}]{% endmacro %}{{ f(messages | length > 1) }}"):
        for messages in ([("user", "a")], [("user", "a"), ("assistant", "b")]):
            assert chat(template)(messages) == _reference(template, messages, False), \
                (template, messages)


def test_chat_message_or_none(chat):
    # A variable of a message or none (MiniMax-M2.5: system_message = none,
    # messages[0] in an if; LFM3: messages[i + 1] if not loop.last else
    # none): its truth value, tests, attributes (of none undefined), also
    # where narrowed (x and x.a, x is not none and ...), a macro's
    # argument; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set s = none %}{% set c = messages %}"
                "{%- if messages and messages[0].role == 'system' %}{% set s = messages[0] %}"
                "{% set c = messages[1:] %}{% endif %}"
                "{%- macro b(x) %}{% if x and x.content %}<{{ x.content }}>{% else %}d{% endif %}"
                "{% if x and x.date %}{{ x.date }}{% endif %}{% endmacro %}"
                "{{- b(s) }}|{{ s is none }}{{ s is not none }}{{ s is defined }}"
                "{{ s is undefined }}{{ s is mapping }}{% if s %}S{% endif %}"
                "{% if not s %}N{% endif %}"
                "|{{ s.role }}|{{ s.role if s else '-' }}|{{ c | length }}|"
                "{%- for m in messages %}{% set nx = messages[loop.index0 + 1] if not loop.last "
                "else none %}{% if nx is not none and nx.role == 'tool' %}T{% endif %}"
                "{{ nx is none }}{{ nx.role }}{% if nx %}{{ nx.content }}{% endif %},{% endfor %}")
    # (a for's own variable of the name; set to undefined too; a message
    # set to none in a for, its outer one a message)
    template2 = ("{% set s = none %}{% if messages %}{% set s = messages[0] %}{% endif %}"
                 "{% if messages | length > 2 %}{% set s = undefined_name %}{% endif %}"
                 "{% for m in messages %}{% set s = m.role %}{{ s }}{% endfor %}"
                 "[{{ s.role }}]{{ s is none }}{{ s is defined }}"
                 "{% set t = messages[0] if messages else none %}"
                 "{% for m in messages %}{% if loop.last %}{% set t = none %}{% endif %}"
                 "{{ t.role }}{{ t is none }}{% endfor %}")
    for msgs in ([], [("user", "x")], [("system", "p"), ("user", "x")], [("system", "")],
                 [("user", "x"), ("tool", "r"), ("assistant", "y")]):
        for agp in (False, True):
            for t in (template, template2):
                assert chat(t)(msgs, agp) == _reference(t, msgs, agp), (t, msgs, agp)


def test_chat_case_and_sameas_tests(chat):
    # is lower / is upper: Python's str(x).islower() / isupper() (Jinja's);
    # is sameas none / true / false: Python's identity, as is none / true /
    # false.
    from test_chat_differential import _reference

    templates = [
        "{% for m in messages %}{{ m.role is lower }}{{ m.content is upper }}"
        "{{ m.content is lower }}{% endfor %}",
        "{{ 'AB1' is upper }}{{ 'ab1' is lower }}{{ '1' is lower }}{{ none is lower }}"
        "{{ true is upper }}{{ 12 is lower }}{{ x is lower }}{{ 1.5 is lower }}",
        "{{ '\u00c4\u00df' is upper }}{{ '\u00e4\u00df' is lower }}",
        "{% for m in messages %}{{ m.content is sameas none }}{{ m.role is sameas true }}"
        "{{ (m.role == 'user') is sameas false }}{{ x is sameas none }}{% endfor %}",
        "{{ none is sameas none }}{{ true is sameas true }}{{ 1 is sameas true }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "YO")], [("system", "\u00dc")],
                     [("user", "Boom")]):
            ref = _reference(template, msgs, False)
            assert render(msgs) == ref, (template, msgs)
        assert _reference(template, [("user", "hi"), ("assistant", "YO")], False) != -2
    # Of values of the tools (their str: Python's repr of a dict, a list)
    template = ("{% for t in tools %}{% for k in ['d', 'l', 'f', 'b', 'n', 's', 'z'] %}"
                "{{ t[k] is lower }}{{ t[k] is upper }}{{ t[k] is sameas true }}"
                "{{ t[k] is sameas false }}{{ t[k] is sameas none }}{% endfor %}|{% endfor %}")
    render = chat(template)
    tools = [{"d": {"k": "V"}, "l": ["a"], "f": 1.5, "b": True, "n": None, "s": "AB"},
             {"d": {"K": 1}, "l": [], "f": 0.0, "b": False, "n": 1, "s": "ab"}]
    for t in (tools, []):
        ref = _reference(template, [], False, tools=t)
        assert ref != -2 and render([], tools=t) == ref
    # (sameas of another value: Python's identity, not translated)
    with pytest.raises(UnsupportedError):
        chat("{{ 1 is sameas 1 }}")


def test_chat_set_block_filter(chat):
    # {% set x | f(...) | g %}body{% endset %}: x the filters of the body's
    # output (of any kind: Jinja's value, not written).
    from test_chat_differential import _reference

    templates = [
        "{% set x | trim %}  {% for m in messages %}{{ m.role }} {% endfor %} {% endset %}"
        "[{{ x }}]",
        "{% set x | length %}{{ messages[0].content }}{% endset %}{{ x + 1 }}",
        "{% for m in messages %}{% set x | upper | replace('S', '$') %}{{ m.role }}"
        "{% endset %}{{ x }}|{% endfor %}",
        "{% set x | list %}{{ messages | length }}{% endset %}{{ x | length }}{{ x[0] }}",
        "{% macro f() %}{% set x | title %}{{ messages[-1].content }}{% endset %}<{{ x }}>"
        "{% endmacro %}{{ f() }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "yo")], [("system", "s")],
                     [("user", "boom")]):
            ref = _reference(template, msgs, False)
            assert render(msgs) == ref, (template, msgs)
        assert _reference(template, [("user", "hi"), ("assistant", "yo")], False) != -2
    # (an argument reading a name the body sets: Jinja's the body's, read
    # after it)
    for template in ["{% set x | replace('a', y) %}{% set y = 'q' %}ab{% endset %}{{ x }}",
                     "{% set x | replace('a', y) %}{% macro y() %}{% endmacro %}ab{% endset %}"
                     "{{ x }}",
                     "{% filter replace('a', y) %}{% macro y() %}{% endmacro %}ab{% endfilter %}",
                     # (Jinja's compiler fails: a name only the filter reads)
                     "{% set x | replace('s', bos_token) %}{{ messages[0].role }}{% endset %}"
                     "{{ x }}"]:
        with pytest.raises(UnsupportedError):
            chat(template)


def test_chat_macro_set_of_a_list(chat):
    # {% set x = [...] %} in a macro's body: x the list (Jinja's), its str,
    # items, filters where read.
    from test_chat_differential import _reference

    templates = [
        "{% macro f() %}{% set x = ['a', 'b'] %}{{ x }}{% endmacro %}{{ f() }}",
        "{% macro f() %}{% set x = 'ab' | list %}{{ x | length }}{% endmacro %}{{ f() }}",
        "{% macro f() %}{% set x = [1, 2] %}{{ x[1] }}|{{ x | join('-') }}{% endmacro %}"
        "{% for m in messages %}{{ f() }}{% endfor %}",
        "{% macro f() %}{% set x = messages | map(attribute='role') | list %}"
        "{{ x | join(',') }}{% endmacro %}{% set y = f() %}[{{ y }}]",
        "{% macro f(a) %}{% set x = [a, a] %}{{ x }}{% endmacro %}{{ f(messages[0].content) }}",
        "{% macro f() %}{% set x = {'a': 1} %}{{ x.a }}{% endmacro %}{{ f() }}",
        "{% macro f() %}{% if messages | length > 1 %}{% set x = ['a'] %}{% endif %}"
        "{{ x }}{% endmacro %}{{ f() }}",
        # (read often: the list built once per call)
        "{% macro g(v) %}[{{ v }}|{{ v | length }}]{% endmacro %}{% macro f() %}"
        "{% set x = messages | map(attribute='role') | list %}{{ g(x) }}{% endmacro %}"
        "{{ f() | trim }}",
        "{% macro f() %}{% set x = messages | map(attribute='role') | list %}{{ x }}"
        "{% endmacro %}{% for m in messages %}{{ f() }}{{ f() }}{% endfor %}",
        "{% macro f() %}{% set x = tools[0].function %}{{ x.name }}{{ x }}{% endmacro %}"
        "{{ f() }}{% set y = f() %}{{ y | length }}",
        # (a value of the tools read again, a call not evaluated first)
        "{% macro f(a) %}{% set x = tools[0].function %}{{ a }}{{ x }}{% endmacro %}"
        "{{ f('q') ~ f('r') }}{{ 'a' if messages | length > 2 else f('s') }}",
    ]
    tools = [{"type": "function", "function": {"name": "get", "description": "d"}}]
    many = [("user", "hello there"), ("assistant", "hi"), ("user", "more")]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "yo")], [("system", "s")], many):
            ref = _reference(template, msgs, False, tools=tools)
            assert ref != -2
            assert render(msgs, tools=json.dumps(tools)) == ref, (template, msgs)
    # (a list, a dict built in the body of a call not evaluated first: its
    # value would be built at each read)
    for call in ["{{ f('q') ~ f('r') }}", "{{ 'a' if messages else f('q') }}",
                 "{{ [f('q'), f('r')] | join('|') }}"]:
        for value in ["['z', a]", "{'k': a}", "messages | map(attribute='role') | list"]:
            with pytest.raises(UnsupportedError):
                chat("{% macro f(a) %}{% set x = " + value + " %}{{ a }}{{ x }}{% endmacro %}"
                     + call)


def test_chat_filter_block(chat):
    # {% filter f(...) | g %}body{% endfilter %}: the filters of the body's
    # output (Jinja's), the body's sets its own.
    from test_chat_differential import _reference

    templates = [
        "{% for m in messages %}{% filter upper %}{{ m.role }}:{{ m.content }}"
        "{% endfilter %}|{% endfor %}",
        "{% filter replace('a', 'b') | trim %}  {% for m in messages %}{{ m.role }}"
        "{% endfor %}  {% endfilter %}",
        "{% set x = 5 %}{% filter upper %}{% set x = 'q' %}{{ x }}{% endfilter %}{{ x }}",
        "{% filter reverse | join('-') %}{{ messages[0].content }}{% endfilter %}",
        "{% filter upper %}{% filter replace('s', 'z') %}{{ messages[-1].role }}"
        "{% endfilter %}{% endfilter %}",
        "{% macro f(a) %}<{{ a }}>{% endmacro %}{% filter center(12) %}{{ f(messages | length) }}"
        "{% endfilter %}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "yo")], [("system", "s")],
                     [("user", "boom")]):
            ref = _reference(template, msgs, False)
            assert render(msgs) == ref, (template, msgs)
        assert _reference(template, [("user", "hi"), ("assistant", "yo")], False) != -2
    # (leaving its loop: Jinja drops the body's output; not translated)
    with pytest.raises(UnsupportedError):
        chat("{% for m in messages %}{% filter upper %}a{% continue %}{% endfilter %}{% endfor %}")
    # (an argument reading a name the body sets: Jinja's the body's, read
    # after it)
    for template in ["{% set y = 'Z' %}{% filter replace('a', y) %}{% set y = 'b' %}aa"
                     "{% endfilter %}",
                     "{% for m in messages %}{% filter replace('a', y) %}{% set y = m.role %}a"
                     "{% endfilter %}{% endfor %}"]:
        with pytest.raises(UnsupportedError):
            chat(template)
    # (a filter of other than a string: Jinja's join of the output fails)
    with pytest.raises(UnsupportedError):
        chat("{% filter length %}{{ messages[0].content }}{% endfilter %}")


def test_chat_with(chat):
    # {% with a = x, ... %}body{% endwith %}: the values in order seeing
    # the scope around (b = a: the outer a), the body's sets its own.
    from test_chat_differential import _reference

    templates = [
        "{% with a = 1 %}{{ a }}{% endwith %}{{ a is defined }}",
        "{% set a = 'o' %}{% with a = 'i', b = a %}{{ a }}{{ b }}{% endwith %}{{ a }}",
        "{% for m in messages %}{% with r = m.role, i = loop.index %}{{ i }}{{ r }}"
        "{% set r = 'x' %}{{ r }}{% endwith %}{{ m.role }}{% endfor %}",
        "{% set x = 1 %}{% with %}{% set x = 2 %}{{ x }}{% endwith %}{{ x }}",
        "{% set ns = namespace(n=0) %}{% for m in messages %}{% with c = m.content %}"
        "{% set ns.n = ns.n + c | length %}{% endwith %}{% endfor %}{{ ns.n }}",
        "{% with c = messages[0].content %}{% if c == 'boom' %}{{ raise_exception('b') }}"
        "{% endif %}{{ c }}{% endwith %}",
        "{% with a = messages[5] %}{{ a is defined }}{% endwith %}{% with %}{% endwith %}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "yo")], [("system", "s")],
                     [("user", "boom")]):
            ref = _reference(template, msgs, False)
            assert render(msgs) == ref, (template, msgs)
        assert _reference(template, [("user", "hi"), ("assistant", "yo")], False) != -2
    # A value reading a namespace attribute the body sets (also in a for, in a
    # macro it calls; of a macro's argument too): Jinja's the value at the
    # start, not translated.
    for template in ["{% set ns = namespace(n=0) %}{% with a = ns.n %}{% set ns.n = 5 %}"
                     "{{ a }}{% endwith %}",
                     "{% set ns = namespace(n=0) %}{% for m in messages %}{% with a = ns.n %}"
                     "{% set ns.n = ns.n + 1 %}{{ a }}{% endwith %}{% endfor %}",
                     "{% set ns = namespace(n=0) %}{% macro g() %}{% set ns.n = 1 %}{% endmacro %}"
                     "{% with a = ns.n + 1 %}{{ g() }}{{ a }}{% endwith %}",
                     "{% set ns = namespace(n=0) %}{% macro f(a) %}{% set ns.n = 5 %}{{ a }}"
                     "{% endmacro %}{{ f(ns.n) }}",
                     "{% set ns = namespace(s='') %}{% macro f(a) %}{% for m in messages %}"
                     "{% set ns.s = ns.s + m.role %}{% endfor %}[{{ a }}]"
                     "{% endmacro %}{{ f(ns.s) }}",
                     "{% with a, b = (1, 2) %}{{ a }}{% endwith %}",
                     # (Jinja's: the for's loop lost after it)
                     "{% for m in messages %}{% with loop = 1 %}{{ loop }}{% endwith %}"
                     "{{ loop.index }}{% endfor %}",
                     "{% for m in messages %}{% with %}{% break %}{% endwith %}{% endfor %}"]:
        with pytest.raises(UnsupportedError):
            chat(template)


def test_chat_call_block(chat):
    # {% call f(...) %}body{% endcall %}: the output of macro f, its
    # caller(...) the body as a macro of the call's parameters (defaults,
    # keyword arguments) seeing the scope of the call (a for's item, its
    # sets its own); called twice, twice.  Of a macro not reading caller
    # Jinja's error.
    from test_chat_differential import _reference

    templates = [
        "{% macro f() %}[{{ caller() }}]{% endmacro %}{% for m in messages %}"
        "{% call f() %}{{ m.role }}:{{ m.content }}{% endcall %}{% endfor %}",
        "{% macro f(a) %}{{ caller(a, 2) }}{{ caller(y=a) }}{% endmacro %}"
        "{% for m in messages %}{% call(x, y=5, z=m.role) f(loop.index) %}"
        "{{ x }}{{ y }}{{ z }}|{% endcall %}{% endfor %}",
        "{% macro f() %}{% set x = 1 %}{{ caller() }}{{ x }}{% endmacro %}{% set x = 9 %}"
        "{% call f() %}{{ x }}{% set x = 4 %}{{ x }}{% endcall %}{{ x }}",
        "{% macro f() %}{{ caller() }}{{ caller() }}{% endmacro %}"
        "{% set ns = namespace(i=0) %}{% call f() %}{% set ns.i = ns.i + 1 %}{{ ns.i }}"
        "{% endcall %}{{ ns.i }}",
        "{% macro g(t) %}<{{ t }}>{% endmacro %}{% macro f() %}{{ g(caller() | trim) }}"
        "{% endmacro %}{% for m in messages %}{% call f() %} {{ m.content }} {% endcall %}"
        "{% endfor %}",
        "{% macro f() %}{% if messages | length > 1 %}{{ caller() }}{% endif %}{% endmacro %}"
        "{% call f() %}{{ messages[-1].role }}{% endcall %}",
        "{% macro f() %}x{% endmacro %}{% for m in messages %}{{ m.role }}"
        "{% if m.content == 'boom' %}{% call f() %}b{% endcall %}{% endif %}{% endfor %}",
        # caller set before read: not Jinja's caller (the call fails)
        "{% macro f() %}{% set caller = 'q' %}{{ caller }}{% endmacro %}"
        "{% for m in messages %}{{ m.role }}{% if m.content == 'boom' %}"
        "{% call f() %}x{% endcall %}{% endif %}{% endfor %}",
        # a set in the block's body: its own (not the template's)
        "{% if messages %}{% macro g() %}G{% endmacro %}{% endif %}"
        "{% macro f() %}{{ caller() }}{% endmacro %}{% call f() %}{% set g = 1 %}{{ g }}"
        "{% endcall %}{{ g() }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi"), ("assistant", "yo")], [("system", "s")],
                     [("user", "boom")]):
            ref = _reference(template, msgs, False)
            assert render(msgs) == ref, (template, msgs)
        assert _reference(template, [("user", "hi"), ("assistant", "yo")], False) != -2
    for template in ["{% call g() %}x{% endcall %}",
                     "{% macro f() %}{{ caller() }}{% endmacro %}{{ f() }}",
                     "{% macro f() %}{{ caller(1) }}{% endmacro %}{% call f() %}x{% endcall %}",
                     "{% macro f(n) %}{% if n %}{{ f(n - 1) }}{% endif %}{{ caller() }}"
                     "{% endmacro %}{% call f(2) %}x{% endcall %}",
                     # (Jinja's caller, kwargs as parameters, a caller in the body)
                     "{% macro f(caller=none) %}[{% if caller %}A{% endif %}]{% endmacro %}"
                     "{% call f() %}x{% endcall %}",
                     "{% macro f() %}x{% if kwargs %}K{% endif %}{% endmacro %}"
                     "{% call f() %}y{% endcall %}",
                     "{% macro f() %}[{{ caller(1) }}]{% endmacro %}"
                     "{% call(caller=2) f() %}{{ caller }}{% endcall %}",
                     "{% macro f() %}[{{ caller() }}]{% endmacro %}"
                     "{% call f() %}{{ kwargs }}{% endcall %}"]:
        with pytest.raises(UnsupportedError):
            chat(template)


def test_chat_macro_special_names(chat):
    # caller, kwargs, varargs read in a macro: its own (Jinja's special
    # parameters), never a template variable of the name (refused: a
    # caller not of a call block, kwargs {}, varargs ()); a template Jinja
    # cannot compile (a parameter caller without a default the body reads)
    # refused as a syntax error.
    for template in ["{% set caller = 'T' %}{% macro q() %}{{ caller }}{% endmacro %}{{ q() }}",
                     "{% set kwargs = 7 %}{% macro q() %}{{ kwargs }}{% endmacro %}{{ q() }}",
                     "{% set varargs = 7 %}{% macro q() %}{{ varargs }}{% endmacro %}{{ q() }}"]:
        with pytest.raises(UnsupportedError, match="reading"):
            chat(template)
    with pytest.raises(UnsupportedError, match="syntax error"):
        chat("{% macro q(caller) %}{{ caller }}{% endmacro %}{{ q(1) }}")
    # A parameter caller the body does not read as Jinja's caller: a parameter.
    render = chat("{% macro q(caller) %}x{% endmacro %}{{ q(1) }}{{ messages | length }}")
    assert render([("user", "a")]) == "x1"
    # Set before read (Jinja's order, also in an if): a variable, the
    # template's where not set.
    from test_chat_differential import _reference

    template = ("{% set kwargs = 7 %}{% macro q(x) %}{% if x %}{% set kwargs = 1 %}{% endif %}"
                "{{ kwargs }}{% endmacro %}{{ q(0) }}{{ q(1) }}{{ messages | length }}")
    render = chat(template)
    assert render([("user", "a")]) == _reference(template, [("user", "a")], False) == "711"
    # Python's limits of Jinja's code (21 nested blocks): Jinja cannot compile it.
    with pytest.raises(UnsupportedError, match="syntax error"):
        chat("{% for a in messages %}" * 21 + "x" + "{% endfor %}" * 21)


def test_chat_macro_in_if(chat):
    # A macro defined in an if (GLM 5: tool_to_json in {% if tools %}):
    # defined where that branch ran, so a call in the branch after it, also
    # in a nested if / for or another macro's body called there, is its
    # expansion; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- macro top(t) %}{{ j(t) }}!{% endmacro %}"
                "{%- if tools %}{% macro j(t) %}<{{ t.name }}>{% endmacro %}"
                "{% macro k(t) %}[{{ j(t) }}]{% endmacro %}"
                "{% for t in tools %}{% if t.name %}{{ j(t) }}{% endif %}{{ k(t) }}{{ top(t) }}"
                "{% endfor %}"
                "{% elif messages %}{% macro j(t) %}({{ t }}){% endmacro %}{{ j(1) }}"
                "{% else %}-{% endif %}"
                "{% for m in messages %}{{ m.role }}{% endfor %}")
    render = chat(template)
    for msgs, tools in (([("u", "x")], None), ([], None), ([("u", "x")], []),
                        ([("u", "x")], [{"name": "a"}, {"name": ""}])):
        assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
            == _reference(template, msgs, False, tools)
    # A call where the branch maybe did not run: the expansion where it
    # ran, else the render fails (Jinja: undefined called; see
    # test_chat_macro_maybe_defined).
    for template in (
            "{% if messages %}{% macro f() %}a{% endmacro %}{% endif %}{{ f() }}",
            "{% if messages %}{% macro f() %}a{% endmacro %}{% else %}{{ f() }}{% endif %}"):
        render = chat(template)
        for msgs in ([], [("u", "x")]):
            assert render(msgs) == _reference(template, msgs, False), (template, msgs)
    # Not translated: a macro defined in a for; in a macro calling itself (one
    # function for all its calls, reading no variable of the template) a
    # call of one maybe not defined.
    for t, reason in (
            ("{% for m in messages %}{% macro f() %}a{% endmacro %}{{ f() }}{% endfor %}",
             "macro f not defined at the top level"),
            ("{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}{% else %}{{ j() }}{% endif %}"
             "{% endmacro %}{% if messages | length == 1 %}{% macro j() %}A{% endmacro %}"
             "{{ r(1) }}{% else %}{% macro j() %}B{% endmacro %}{{ r(1) }}{% endif %}",
             "macro j maybe not defined"),
            ("{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}{% else %}{{ j() }}{% endif %}"
             "{% endmacro %}{% if messages %}{% macro j() %}A{% endmacro %}{{ r(1) }}"
             "{% endif %}{{ r(1) }}", "macro j maybe not defined")):
        with pytest.raises(UnsupportedError, match=reason):
            chat(t)


def test_chat_statements_call_argument_unread(chat):
    """A call of a macro of statements as an argument the called macro
    never reads: still made (its effects, its output dropped), its captured
    text unread (compiles under -Werror); outputs: jinja2's."""
    from test_chat_differential import _reference

    msgs = [("user", "a")]
    h = "{% macro h(n) %}{% set n.c = n.c + 1 %}x{% endmacro %}"
    for template in (
            h + "{% macro u(a, b) %}{{ a }}{% endmacro %}"
            "{% set ns = namespace(c=0) %}{{ u(1, h(ns)) }}{{ ns.c }}",
            h + "{% macro u(a, b) %}{{ a }}{% endmacro %}{% set ns = namespace(c=0) %}"
            "{% for m in messages %}{{ u(1, h(ns)) }}{% endfor %}{{ ns.c }}",
            h + "{% macro u(a, b) %}{% if a %}{{ b }}{% endif %}{% endmacro %}"
            "{% set ns = namespace(c=0) %}{{ u(0, h(ns)) }}{{ u(1, h(ns)) }}{{ ns.c }}"):
        ref = _reference(template, msgs + [("assistant", "b")], False)
        assert ref != -2
        assert chat(template)(msgs + [("assistant", "b")]) == ref, template


def test_chat_macro_and_variable_of_one_name(chat):
    """A macro and a variable the template sets of one name at the top
    level: Jinja's one name, bound in the order written (a call where the
    macro is bound, its expansion; a read where the variable is, the
    variable); outputs: jinja2's."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    g = "{% macro g(a) %}<{{ a }}>{% endmacro %}"
    for template in (
            g + "{{ g(1) }}{% set g = 'v' %}{{ g }}",
            "{% set g = 'v' %}{{ g }}" + g + "{{ g(1) }}",
            g + "{% for m in messages %}{{ g(m.role) }}{% endfor %}{% set g = none %}"
            "{{ g is none }}",
            g + "{% set g = g(2) %}{{ g }}{{ g | length }}",  # (the call first)
            # read in a macro at its call: the binding then
            g + "{% macro h() %}{{ g(3) }}{% endmacro %}{{ h() }}{% set g = 'v' %}{{ g }}",
            # set in a for: its own (not the template's) name
            g + "{% for m in messages %}{% set g = m.role %}{{ g }}{% endfor %}{{ g(4) }}",
            g + "{% set g %}w{% endset %}{{ g }}{% if messages %}{% set g = 'x' %}{% endif %}"
            "{{ g }}"):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref, template


def test_chat_eq_float_constant(chat):
    """== / != of a float constant and a value built at the render (docs:
    Floats): an int, a bool by value (Python's 1 == 1.0), a string, a
    message, the messages, none, undefined never equal; the operand still
    evaluated (one that fails: the render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "Hi"), ("assistant", "a")]
    for template in ("{{ (messages | length) == 2.0 }}{{ (messages | length) != 2.5 }}"
                     "{{ 1.0 == messages | length }}{{ (messages | length) == 1e300 }}",
                     "{% for m in messages %}{{ loop.index == 1.0 }}{{ loop.index0 != 0.0 }}"
                     "{{ m.content == 2.5 }}{{ m.role != 1.0 }}{{ m == 2.0 }}{% endfor %}",
                     "{{ messages == 2.5 }}{{ messages[0].content ~ 'x' != 2.5 }}",
                     "{{ x == 2.5 }}{{ none != 1.0 }}{{ messages[5] == 1.0 }}",
                     "{{ (messages | length > 1) == 1.0 }}{{ (messages | length > 5) != 0.0 }}",
                     "{{ messages[0].content in ['Hi', 2.5] }}",
                     # (beyond every int at the render: never equal)
                     "{{ (messages | length) == 2147483648.0 }}{{ (messages | length) != 1e10 }}"
                     "{{ (messages | length) == -2147483648.0 }}",
                     # (an int or a bool: by value)
                     "{{ (messages | length > 1 if messages else 3) == 1.0 }}"
                     "{{ (messages | length > 1 if messages else 3) != 3.0 }}",
                     # (-0.0 equal to 0, False; a bool never 2.0)
                     "{{ (messages | length) - 2 == -0.0 }}{{ (messages | length > 5) == -0.0 }}"
                     "{{ (messages | length > 1) != 2.0 }}{{ (messages | length > 1) == 2.0 }}",
                     # (a message or none)
                     "{% set m = messages[0] if messages | length > 5 else none %}"
                     "{{ m == 2.5 }}{{ m != 0.0 }}{% set m = messages[1] if messages else none %}"
                     "{{ m == 1.0 }}"):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref, template
    for template in ("{{ messages[5].content == 2.5 }}",  # (fails in jinja2: here too)
                     "{{ (messages[7].content ~ 'a') != 2.5 }}",
                     "{{ (messages | length) % ((messages | length) - 2) != 1.5 }}"):
        assert _reference(template, msgs, False) == -2
        assert chat(template)(msgs) == -2, template


def test_chat_eq_bool_int(chat):
    """== / != and the orderings of a bool and an int built at the render, a
    constant (docs: Comparisons): Python's (the bool an int 0 / 1: True ==
    1, False < 1; another int never equal); both operands evaluated (one
    that fails: the render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "Hi"), ("assistant", "a")]
    for template in ("{{ (messages | length > 1) == 1 }}{{ (messages | length > 1) != 0 }}"
                     "{{ 0 == (messages | length > 5) }}{{ (messages | length > 1) == 2 }}",
                     "{{ (messages | length > 1) == messages | length - 1 }}"
                     "{{ messages | length != (messages | length > 5) }}",
                     "{% for m in messages %}{{ loop.first == loop.index0 }}"
                     "{{ loop.last != loop.index }}{{ (m.role == 'user') == 1 }}{% endfor %}",
                     "{{ (messages | length > 1) == x | default(1) }}",
                     # (an ordering: of 0 / 1)
                     "{{ (messages | length > 1) < 2 }}{{ 1 >= (messages | length > 5) }}"
                     "{{ (messages | length > 1) > messages | length }}"):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref, template
    template = "{{ (messages | length > 1) == 1 % ((messages | length) - 2) }}"
    assert _reference(template, msgs, False) == -2
    assert chat(template)(msgs) == -2
    # (of plain operands an ordering cannot fail: no failure path)
    from emx_tokenizer_cgen.chat import _ENV
    from emx_tokenizer_cgen.chat.analyze import analyze
    from emx_tokenizer_cgen.chat.lower import Lowering
    stmts = Lowering(None).lower(_ENV.parse(
        "{% for m in messages %}{{ loop.first < loop.index }}{{ 2 >= loop.last }}{% endfor %}"))
    values, _ = analyze(stmts, ("role",))
    orders = [v.err for e, v in values.items() if type(e).__name__ == "Compare"]
    assert orders == [False, False]


def test_chat_in_messages(chat):
    """`x in messages` of a number, a string, a bool (docs: Comparisons):
    Python's, never (a message a dict: no item equal), x evaluated (it may
    fail); in a message (a dict: its keys) a number never."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    for template in ("{{ 2.5 in messages }}{{ 2.5 not in messages }}{{ 1 in messages }}",
                     "{{ 'user' in messages }}{{ messages[0].role not in messages }}"
                     "{{ (messages | length) in messages[1:] }}{{ true in messages }}",
                     "{% for m in messages %}{{ 2.5 in m }}{{ 0.0 not in m }}"
                     "{{ loop.index in messages }}{% endfor %}",
                     "{{ (messages[0].role ~ 'x') in messages }}{{ (1 % 1) in messages }}"
                     "{{ 2.5 in messages[0].role.split(' ') }}{{ 2.5 not in messages[1:] }}"):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref, template
    # (the left operand fails: the render fails, as Jinja)
    template = "{{ (1 % (messages | length - 2)) in messages }}"
    assert _reference(template, msgs, False) == chat(template)(msgs) == -2
    # (a message in the messages, a float in a string: not translated)
    for template, what in (("{{ messages[0] in messages }}", "comparison in of msg and msgs"),
                           ("{{ 2.5 in messages[0].content }}", "float known only")):
        with pytest.raises(UnsupportedError, match=what):
            chat(template)


def test_chat_eq_bool_str(chat):
    """== / != of a bool and a string, none, undefined, a message, the
    messages (docs: Comparisons): never equal (Python's); both operands
    evaluated (one that fails: the render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "Hi"), ("assistant", "a")]
    for template in ("{{ (messages | length > 1) == y }}{{ (messages | length > 1) != y }}"
                     "{{ none == (messages | length > 5) }}{{ (messages | length > 1) != none }}",
                     "{% for m in messages %}{{ loop.first == m.role }}{{ m.content != loop.last }}"
                     "{{ loop.first == 'True' }}{{ (m.role ~ 'x') == loop.last }}"
                     "{{ loop.first == m }}{{ messages != loop.last }}{% endfor %}",
                     "{{ (messages | length > 1) == messages[5] }}"
                     "{{ (messages | length > 1) != messages[0].foo }}"):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref, template
    for template in ("{{ (messages | length > 1) == messages[5].content }}",
                     "{{ (messages[7].content ~ 'a') != (messages | length > 1) }}"):
        assert _reference(template, msgs, False) == -2
        assert chat(template)(msgs) == -2, template
    # (a value of the tools: Python's == of it and the bool, True == 1)
    tools = [1, True, "a", 5, None, [1], {"a": 1}, 0, False, 1.0, "True"]
    template = ("{% for t in tools %}{{ (messages | length > 1) == t }}"
                "{{ t != (messages | length > 5) }}{{ loop.first == t }}|{% endfor %}")
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=json.dumps(tools)) == ref


def test_chat_first_last_tools(chat):
    """`| first` / `| last` of a value of the tools, a list, a dict (docs:
    first / last): Jinja's next(iter(v)), next(reversed(v)): of an array,
    a list its item 0 / -1, of an object, a dict its first / last key, of a
    string its code point; of an empty one, of undefined undefined; of
    none, a number, a bool Python's error."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    both = "{{ tools | first }}|{{ tools | last }}"
    item = "{{ tools[0] | first }}|{{ tools[0] | last }}"
    cases = [([1, 2], both), ([True], both), (["ab", "c"], both), ([[1, "x"]], both),
             ([{"a": 1}, {"b": 2}], both), ([None, 1.0], both), ([], both),
             ([[1, "x"], 2], item), (["héllo"], item), ([{"a": 1, "b": [2]}], item),
             ([[]], item), ([""], item), ([{}], item), ([[{"k": None}, [3]]], item),
             ([True], "{{ (messages | length > 0) == tools | first }}"
                      "{{ tools | last != (messages | length > 5) }}"),
             ([1], "{{ tools[5] | first }}|{{ tools[5] | last }}"),
             ([1, 2], "{% set x = [tools | length, 'b'] %}{{ x | first }}|{{ x | last }}"
                      "|{{ (tools + x) | last }}|{{ tools[1:] | first }}"),
             ([{"a": 1, "b": 2}], "{% for k in tools %}{{ k | first }}|{{ k | last }}"
                                  "{% endfor %}"),
             ([{"type": 1, "x": 2}], "{{ dict(tools[0], type=5) | first }}"  # (a dict)
                                     "|{{ dict(tools[0], y=5) | last }}"
                                     "|{{ dict(tools[0], type=5) | last }}")]
    for tools, template in cases:
        ref = _reference(template, msgs, False, tools=tools)
        assert ref != -2, (tools, template)
        assert chat(template)(msgs, tools=json.dumps(tools)) == ref, (tools, template)
    # (of a number, a bool, none: the render fails, as Jinja)
    for tools, template in (([1], item), ([True], item), ([None], item), ([2.5], item),
                            (None, both), ([{"a": 1}], "{{ tools[0].items | first }}")):
        ref = _reference(template, msgs, False, tools=tools)
        assert ref == -2, (tools, template)
        got = chat(template)(msgs, tools=None if tools is None else json.dumps(tools))
        assert got == -2, (tools, template)
    # (a message as a value, a value holding one: its fields' order not
    # kept; a selection)
    for template, what in (("{{ [messages[0]] | last }}", "filter last of a message as a value"),
                           ("{{ {'a': messages[0]}.a | first }}",
                            "filter first of a message as a value"),
                           ("{{ dict(messages[0]) | last }}",
                            "filter last of a message as a value"),
                           ("{{ messages | selectattr('role', 'equalto', 'user') | first }}",
                            "output of msg")):
        with pytest.raises(UnsupportedError, match=what):
            chat(template)


def test_chat_json_exponent(chat):
    """JSON numbers with an exponent, decimals beyond [0.0001, 1e16) (docs:
    values of the tools): Python's floats (json.loads), printed as
    Python's repr (1e+20, 1e-05), compared, tested, true by value; beyond
    the normal range, more than 15 significant digits, from 1e16 one not
    exactly a double (Python's int compare: not translated): the render
    fails."""
    from test_chat_differential import _reference

    msgs = [("user", "a")]
    raw = ("[1e20, 1.5E-7, 2e0, -3.25e2, 1e16, 1e15, 0.0001e0, 1E-5, 12345e-2, 1e+2, 0e5,"
           " -0e0, 1.0e-4, 1234567890e10, 100000000000000000.0, 0.00000125, 1e-307,"
           " 2.5E-100, -1.25e-300, 1e22, 4e22]")
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t }}|{{ t | tojson }}|{{ t is float }}{{ t is integer }}"
                "{{ t == 100 }}{{ t > 1 }}{{ t < 1 }}{{ t == 1e20 }}{{ t != 1.5e-7 }}"
                "{% if t %}T{% endif %}|{{ t | string }};{% endfor %}"
                "{{ tools | tojson }}{{ tools }}{{ tools | sort | join(',') }}"
                "{{ tools[0] == tools[0] }}{{ tools[3] != -325 }}")
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    # A message's JSON field (as the tools), tojson(sort_keys=true).
    template = ("{% for m in messages %}{% for k, v in m.tool_calls[0] | dictsort %}{{ k }}="
                "{{ v }}|{{ v | tojson }}|{{ v < 1 }};{% endfor %}"
                "{{ m.tool_calls | tojson(sort_keys=true) }}{% endfor %}"
                "{{ tools | tojson(sort_keys=true) }}")
    msgs = [("assistant", None, {"tool_calls": [{"b": 1e20, "a": -1.5e-7, "c": 1e-307}]})]
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    # (not a float the render handles exactly: the render fails)
    for bad in ("[1e400]", "[1e-400]", "[1.2345678901234567e5]", "[1e23]", "[1e309]"):
        assert chat("{{ tools | length }}")(msgs, tools=bad) == -2, bad


def test_chat_float_order(chat):
    """<, <=, >, >= of a float constant (docs: Comparisons): Python's, by
    value: of a value of the tools (a number, a bool; else Python's error:
    the render fails), of an int, a bool known at the render."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    raw = ("[0.0001, 1e-3, 0.001, 0.0011, 1.5, 1.4999, 2, 2.0, true, false,"
           " 99999999999999991611392, 99999999999999991611393, 1e22, -3e-7, -2.5e-7, 0,"
           " -0.0, 0.1, 1e16, 9007199254740993, -1]")
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t < 0.001 }}{{ t >= 1.5 }}{{ 0.1 > t }}"
                "{{ t <= 1e23 }}{{ t > -2.5e-7 }}{{ t < 2.0 }}{{ 9007199254740992.0 < t }}"
                "{{ -0.5 >= t }};{% endfor %}"
                "{% set n = messages | length %}{{ n > 0.5 }}{{ n < 1.5 }}{{ n >= 2.0 }}"
                "{{ 2.5 <= n }}{{ n < 1e300 }}{{ -1e300 > n }}{{ (n == 2) < 0.5 }}"
                "{{ (n == 2) > 0.5 }}")
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    # Not a number (Python's TypeError): the render fails.
    render = chat("{% for t in tools %}{{ t < 0.5 }}{% endfor %}")
    for bad in ('["a"]', "[null]", "[[1]]", '[{"a": 1}]'):
        assert _reference("{% for t in tools %}{{ t < 0.5 }}{% endfor %}", msgs, False,
                          tools=json.loads(bad)) == -2
        assert render(msgs, tools=bad) == -2, bad
    # Maybe undefined (Python's error where undefined), a folded float
    # variable, beyond every int.
    raw = '[{"a": 1.5, "b": "x"}, {"a": -2}, {"b": null}]'
    for template in (
            "{% if messages | length > 5 %}{% set q = 3 %}{% endif %}{{ q < 0.5 }}",
            "{% if messages | length > 1 %}{% set q = 3 %}{% endif %}{{ q < 0.5 }}",
            "{% set c = 1.5 %}{{ messages | length > c }}{{ c >= messages | length }}",
            "{% for x in tools %}{{ x.a is defined and x.a < 0.5 }}{% endfor %}",
            "{% for x in tools %}{{ x.a < 0.5 }}{% endfor %}",
            "{{ 2147483647.5 > messages | length }}{{ -2147483648.0 < messages | length }}"
            "{{ messages | length <= -2147483647.5 }}{{ messages | length >= 3e9 }}"):
        ref = _reference(template, msgs, False, tools=json.loads(raw))
        assert chat(template)(msgs, tools=raw) == ref, template
    # Only undefined: Jinja's error where it is reached.
    for template in ("{{ nope < 0.5 }}",
                     "{% if messages | length > 5 %}{{ nope < 0.5 }}{% endif %}x"):
        assert chat(template)(msgs) == _reference(template, msgs, False), template


def test_chat_float_items(chat):
    """A float constant as an item of a list, a dict built at render time
    (docs: Floats): Python's float (its repr, tojson, ==, order, sort, in,
    tests); one from 2^53 not its repr's value (1e23): not translated."""
    from test_chat_differential import _reference

    msgs = [("user", "a")]
    raw = '[{"a": 1.5, "l": [1, 2.0], "e": 1e-7}, 2, 0.5, 1e16, 9007199254740992, 9007199254740993]'
    tools = json.loads(raw)
    template = ("{% set l = [1.5, 2.0, -0.0, 1e-7, 0.1 + 0.2, 1e16, 1e22, 2.5e-300, 0.5] %}"
                "{{ l }}{{ l | tojson }}{% for x in l %}{{ x }}|{{ x | string }}|{{ x is float }}"
                "{{ x == 2 }}{{ x < 1 }}{{ x > 2 }}{{ x == tools[0].e }};{% endfor %}"
                "{{ l | sort | join(',') }}{{ 2 in l }}{{ tools[0].a in l }}{{ l[4] in tools }}"
                "{{ [1.5] == [tools[0].a] }}{{ [1, 2.0] == tools[0].l }}"
                "{{ tools[0] == {'a': 1.5, 'l': [1, 2], 'e': 1e-7} }}"
                "{{ {'a': 1.5, 'b': [0.25]} | tojson }}{{ l[5] == tools[3] }}"
                "{{ l | unique | list }}{{ l | tojson(indent=1) }}{{ l | sort(reverse=true) }}"
                "{% set b = [9007199254740992.0] %}{{ b }}{{ b == [tools[4]] }}"
                "{{ b == [tools[5]] }}")
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    for bad in ("[1e23]", "[1152921504606846976.0]", "[1e100]"):  # (from 2^53 not exactly its repr)
        with pytest.raises(UnsupportedError, match="float known only at the render"):
            chat("{{ %s }}" % bad)


def test_chat_value_order(chat):
    """<, <=, >, >= of strings and values of the tools (docs: Comparisons):
    Python's: strings by code point, numbers and bools by value, lists
    item by item (the first unequal pair ordered, else by length); else
    Python's error (the render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "abc"), ("assistant", "b\u00e9")]
    raw = ('[{"n": "b", "v": 2}, {"n": "a\\u00e9", "v": 1.5}, 3, "x", [1, 2], [1, 2], [1, 3],'
           ' [1], [1, "a"], [1, "b"], true, ["b\\u00e9"], "\\ud83d\\ude00", "\\uffff",'
           ' [[1, [2, 3]], [1, [2, 4]], [1, [2]]], {"k": [true, 2.5]}]')
    tools = json.loads(raw)
    template = ("{{ messages[0].role < 'b' }}{{ messages[0].content < messages[1].content }}"
                "{{ messages[1].content >= 'b' }}{{ 'c' > messages[0].content }}"
                "{{ tools[0].n < 'c' }}{{ tools[0].n < tools[1].n }}{{ tools[0].v < tools[1].v }}"
                "{{ tools[2] >= tools[0].v }}{{ tools[3] < 'y' }}{{ 'x' <= tools[3] }}"
                "{{ tools[0].n > messages[1].content }}{{ tools[10] < tools[0].v }}"
                "{{ tools[4] <= tools[5] }}{{ tools[4] < tools[5] }}{{ tools[4] < tools[6] }}"
                "{{ tools[7] < tools[4] }}{{ tools[6] > tools[7] }}{{ tools[8] < tools[9] }}"
                "{{ tools[11] > [messages[1].content] }}{{ tools[12] > tools[13] }}"
                "{{ (messages[0].content ~ 'd') > messages[0].content }}"
                "{{ tools[14][0] < tools[14][1] }}{{ tools[14][2] < tools[14][0] }}"
                "{{ tools[15].k >= [1, 2.5] }}{{ tools[15].k > [1] }}")
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    # Its scratch freed after each comparison (P_jlist's copies of arrays).
    raw2 = json.dumps([list(range(60)), list(range(59)) + [99]])
    template = ("{% for m in messages %}{{ tools[0] < tools[1] }}{{ tools[1] <= tools[0] }}"
                "{% endfor %}")
    msgs4 = msgs * 2
    ref = _reference(template, msgs4, False, tools=json.loads(raw2))
    assert ref != -2
    assert chat(template)(msgs4, tools=raw2) == ref
    # Scratch full (an operand not built): -1 as of ==, not the error.
    raw3 = json.dumps([[[i, "s%d" % i] for i in range(40)]] * 2)
    msgs60 = [("user", "a%d" % i) for i in range(60)]
    for op in ("<", "=="):
        template = ("{%% for m in messages %%}{{ (tools[0] + [m.content]) %s "
                    "(tools[1] + [m.content]) }}{%% endfor %%}" % op)
        assert _reference(template, msgs60, False, tools=json.loads(raw3)) != -2
        assert chat(template)(msgs60, tools=raw3) == -1, op
    # Not ordered by Python (TypeError): the render fails.
    for a, b in (("tools[3]", "tools[2]"), ("tools[0]", "tools[1]"), ("tools[4]", "tools[3]"),
                 ("tools[8]", "[1, 2]"), ("messages[0].content", "tools[2]"),
                 ("tools[14][0]", "[1, 2]"), ("tools[15]", "tools[15]")):
        template = "{{ %s < %s }}" % (a, b)
        assert _reference(template, msgs, False, tools=tools) == -2, template
        assert chat(template)(msgs, tools=raw) == -2, template


def test_chat_list_equality(chat):
    """== / != of two lists, dicts (docs: Comparisons): Python's, deep (built
    at render time, of the tools, mixed): a list item by item, a dict its
    keys in any order, the items by Python's == (1 == 1.0, True == 1, a
    string decoded); a list never equal to a dict; also as `in`."""
    from test_chat_differential import _reference

    msgs = [("user", "a")]
    tools = ('[{"l": [1, 2], "f": 2.5, "d": {"a": 1, "b": [true, "\\u00e9"]}}, '
             '{"l": [1,  2.0], "d": {"b": [1, "\u00e9"], "a": 1.0}}, {"l": [3], "d": {"a": 1}}, '
             '{"ll": [[1, 2], [3]], "m": [4], "e": [], "o": {}}, '
             '{"k": {"\\u00e9": [1.0]}}]')
    for template in (
            "{% set l = ['a', messages[0].role] %}{{ l == l }}{{ l != l }}",
            "{{ ['a', 'b'] == ['a', 'b'] }}{{ ['a', 'b'] == ['b', 'a'] }}{{ [1] != [1, 1] }}",
            "{% set l = [1, 2] %}{{ l != [1] }}{{ l == tools[0].l }}{{ tools[1].l == l }}",
            "{% for t in tools[:3] %}{{ t.l == [1, 2] }}{{ t.l == tools[0].l }}{% endfor %}",
            "{{ tools[0].d == tools[1].d }}{{ tools[0].d != tools[2].d }}"
            "{{ tools[0].d == {'b': [1, 'é'], 'a': true} }}{{ {'a': 1} == tools[2].d }}",
            "{{ tools[3].ll == [tools[0].l, [3]] }}{{ tools[3].ll == [[1, tools[1].l[1]], [3]] }}"
            "{{ tools[3].ll != [[1, 2], [3, 4]] }}{{ [tools[3].ll] == [[[1, 2], [3]]] }}",
            "{{ tools[3].e == [] }}{{ tools[3].o == {} }}{{ tools[3].e == tools[3].o }}"
            "{% set a = {} %}{{ [] == a }}{{ [] == [] }}{{ a == {} }}",
            "{{ tools | list == tools | list }}{{ tools[0:1] == tools[0:1] }}"
            "{{ tools[0:1] == tools[1:2] }}",
            "{{ [x] == [y] }}{{ [x] == [none] }}{{ {'a': x} == {'a': y} }}{{ {'a': x} == {} }}"
            "{{ {'a': x} == {'b': x} }}{{ {'a': x} == {'b': 1} }}",
            "{{ tools[4].k == {'é': [1]} }}{{ {'é': [true]} == tools[4].k }}"
            "{{ tools[4].k != {'e': [1]} }}{{ tools[4].k == tools[4] }}",
            "{{ [tools[0].l, 'a'] == [[1, 2], 'a'] }}{{ [[1, 2]] == [tools[0].d] }}",
            "{{ tools[0].l in [[1, 2]] }}{{ tools[3].m in tools[3].ll }}"
            "{{ tools[1].l in tools[3].ll }}{{ tools[2].l in [tools[0].l, 5] }}"
            "{{ tools[2].l not in [5, tools[0].l] }}",
            "{{ tools[0].l == tools[0].f }}{{ tools[0] != tools[0].f }}{{ tools[0].l == 'a' }}"):
        ref = _reference(template, msgs, False, tools=json.loads(tools))
        assert ref != -2
        assert chat(template)(msgs, tools=tools) == ref, template
    # 62 arrays of the tools (64 containers deep), 18 lists around: 80 deep,
    # compared; 19: deeper than the comparison's stack, not translated
    deep = '[{"d": %s}, {"d": %s}]' % ("[" * 62 + "]" * 62, "[" * 62 + "]" * 62)
    # (the innermost two empty: no frame; 20: 81 compared deep, not translated)
    for n, out in ((18, "True"), (19, "True"), (20, -2)):
        template = "{{ %stools[0].d%s == %stools[1].d%s }}" % ("[" * n, "]" * n, "[" * n, "]" * n)
        assert _reference(template, msgs, False, tools=json.loads(deep)) == "True"
        assert chat(template)(msgs, tools=deep) == out
    # (at the stack's depth, the counts differ: not equal, no frame)
    deep = '[{"d": %s}, {"d": %s}]' % ("[" * 62 + "]" * 62, "[" * 62 + "1" + "]" * 62)
    template = "{{ %stools[0].d%s == %stools[1].d%s }}" % ("[" * 19, "]" * 19, "[" * 19, "]" * 19)
    assert _reference(template, msgs, False, tools=json.loads(deep)) == "False"
    assert chat(template)(msgs, tools=deep) == "False"
    # Two arrays of the tools of 21000 items each: each walked once (not from
    # its start per item: 2.2e8 steps)
    big = '[{"a": [%s], "b": [%s]}]' % (", ".join(["1"] * 21000), ",".join(["1"] * 21000))
    render = chat("{{ tools[0].a == tools[0].b }}{{ tools[0].b != tools[0].a }}")
    start = time.monotonic()
    assert render(msgs, tools=big) == "TrueFalse"
    assert time.monotonic() - start < 0.4  # (from its start per item: 1.2 s)
    # A message as a value: a dict of the fields the template reads (the C
    # API drops the others: Python's == of two of them, of one and another
    # dict not known): a message's dict against another dict, not itself,
    # not translated
    two = [("user", "a"), ("user", "a", {"name": "x"})]
    for template in ("{{ [messages[0]] == [messages[1]] }}",
                     "{{ {'m': messages[0]} != {'m': messages[1]} }}",
                     "{{ [messages[0]] == [{'role': 'user', 'content': 'a'}] }}",
                     "{{ [[messages[1]]] != [[messages[1]]] }}"):
        assert _reference(template, two, False) != -2
        assert chat(template)(two) == -2, template
    # (a message's dict against a list, a scalar: never equal; itself equal;
    # other dicts of the template compared)
    for template in ("{{ [messages[0]] == [[1]] }}{{ [messages[0]] != ['a'] }}",
                     "{% set l = [messages[1]] %}{{ l == l }}{{ l[0] == l[0] }}",
                     "{{ {'a': 1} == {'a': 1} }}{{ {'role': 'user'} != {'role': 'x'} }}"
                     "{{ [messages[0]] | length }}"):
        ref = _reference(template, two, False)
        assert ref != -2
        assert chat(template)(two) == ref, template
    # (a list of the tools against the messages: Python's, see
    # test_chat_tools_value_vs_messages)
    template = "{{ tools[0].l == messages }}"
    ref = _reference(template, msgs, False, tools=json.loads(tools))
    assert ref != -2
    assert chat(template)(msgs, tools=tools) == ref
    # (a dict of the tools against a message's dict: the render fails)
    template = "{{ tools[0] == messages[0] }}"
    assert _reference(template, msgs, False, tools=json.loads(tools)) != -2
    assert chat(template)(msgs, tools=tools) == -2


def test_chat_macro_name_before_definition(chat):
    # Before its definition, and after the block of a local one, a macro's
    # name is undefined (else: refused, test_chat_unsupported); outputs:
    # jinja2's.
    from test_chat_differential import _reference
    msgs = [("user", "x")]
    for template, want in (
            ("{{ j is defined }}{% for m in messages %}{{ j is undefined }}{% endfor %}"
             "{% macro j() %}x{% endmacro %}{{ j() }}", "FalseTruex"),
            # (after the block of its definition: undefined again)
            ("{% for m in messages %}{% macro j() %}x{% endmacro %}{% endfor %}"
             "{{ j is defined }}", "False"),
            ("{% macro f() %}{% macro j() %}x{% endmacro %}{% endmacro %}{{ f() }}"
             "{{ j is defined }}", "False"),
            ("{% set x %}{% macro j() %}x{% endmacro %}{% endset %}{{ j is defined }}",
             "False")):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert chat(template)(msgs) == ref == want, template


def test_chat_macro_maybe_defined(chat):
    # A macro defined in an if, called (in an output) where that branch
    # maybe did not run (GLM-5.3: tool_references_to_response in
    # {% if tools %}, called in a macro defined after the if): Jinja binds
    # the name when the definition runs, a call reads it then (also in a
    # macro defined before the definition), so the call is the macro's
    # expansion where its definition ran, else the render fails (calling
    # undefined); outputs: jinja2's.
    from test_chat_differential import _reference
    f = ("{% macro f(n) %}{% for t in tools %}{% if t.name == n %}<{{ t.name }}>{% endif %}"
         "{% endfor %}{% endmacro %}")
    for template in (
            "{% if messages | length > 1 %}{% macro f(x) %}<{{ x }}>{% endmacro %}{% endif %}"
            "[{{ f(messages[0].role) }}]",
            "{% if tools %}" + f + "{% endif %}"
            "{% macro g(m) %}{% if m.role == 'tool' %}{{ f(m.content) }}{% else %}{{ m.role }}"
            "{% endif %}{% endmacro %}{% for m in messages %}{{ g(m) }};{% endfor %}",
            "{% macro g(m) %}{% if m.role == 'tool' %}{{ f(m.content) }}{% else %}{{ m.role }}"
            "{% endif %}{% endmacro %}{% if tools %}" + f + "{% endif %}"
            "{% for m in messages %}{{ g(m) }};{% endfor %}",
            "{% if tools %}{% macro f() %}A{% endmacro %}{% else %}{% macro f() %}B"
            "{% endmacro %}{% endif %}{% macro g() %}{{ f() }}{% endmacro %}{{ g() }}{{ f() }}",
            "{% if tools %}{% macro f() %}A{% endmacro %}{% elif messages | length > 1 %}"
            "{% macro f() %}B{% endmacro %}{% endif %}{{ messages[0].role }}{{ f() }}",
            "{% if tools %}{% macro f() %}A{% endmacro %}{% endif %}"
            "{% for m in messages %}{% if m.role == 'tool' %}{{- f() -}}{% endif %}"
            "{{ m.role }}{% endfor %}"):
        render = chat(template)
        for msgs in ([("user", "x"), ("tool", "a")], [("user", "x")]):
            for tools in (None, [], [{"name": "a"}, {"name": "b"}]):
                assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
                    == _reference(template, msgs, False, tools), (template, msgs, tools)
    # The arguments as at the call (a macro defined in its branch), the
    # body as at the definition.
    template = ("{% if messages %}{% macro f(a) %}{{ a }}{% endmacro %}{% endif %}"
                "{% if tools %}{% macro h() %}H{% endmacro %}{{ f(h()) }}{% endif %}")
    for msgs in ([], [("u", "x")]):
        for tools in (None, [{"name": "a"}]):
            assert chat(template)(msgs, tools=None if tools is None else json.dumps(tools)) \
                == _reference(template, msgs, False, tools), (msgs, tools)
    # Not translated: a call before the definition ran (Jinja: undefined),
    # one not in an output, two such macros calling each other.
    for t, reason in (("{% macro g() %}{{ f() }}{% endmacro %}{{ g() }}"
                       "{% if messages %}{% macro f() %}a{% endmacro %}{% endif %}",
                       "expression Call"),
                      ("{% if messages %}{% macro f() %}a{% endmacro %}{% endif %}"
                       "{{ f() | upper }}", "macro f maybe not defined")):
        with pytest.raises(UnsupportedError, match=reason):
            chat(t)
    # Two calling each other (where both maybe defined: the tools' render
    # not translated, the render fails; without tools g is undefined).
    template = ("{% if messages %}{% macro f(n) %}{% if n %}{{ g(n - 1) }}{% endif %}"
                "{% endmacro %}{% endif %}{% if tools %}{% macro g(n) %}{{ f(n) }}"
                "{% endmacro %}{% endif %}{{ f(3) }}")
    assert "tools not translated: macro f calling itself through one maybe not defined" \
        in generate(_BYTES, chat_template=template)
    for msgs in ([], [("u", "x")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs


def test_chat_default_filter(chat):
    # x | default(d) (d alias; d '' if not given): x unless undefined (none
    # kept); with boolean true: x unless false. Of the messages' fields,
    # values of the tools, variables maybe set; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% if messages | length > 1 %}{% set v = 'set' %}{% endif %}"
                "{{ v | default('dv') }}{{ v | d }}|{{ ns_x | default(none) }}|"
                "{% for m in messages %}{{ m.reasoning_content | default('-') }}"
                "{{ m.content | default('E', true) }}{{ m.content | d('F', boolean=false) }};"
                "{% endfor %}{% for t in tools %}{{ t.n | default('N') }}"
                "{{ t.n | default('B', true) }}{{ (t.l | default([])) | length }}"
                "{{ t.l | default('x', boolean=true) | tojson }},{% endfor %}")
    tools = [{"n": "a", "l": [1]}, {"n": "", "l": []}, {"n": None}, {}]
    render = chat(template)
    for msgs in ([("u", "a")], [("u", "", "r"), ("a", "b")]):
        assert render(msgs, tools=tools) == _reference(template, msgs, False, tools=tools)
    # d evaluated also where x is taken (Jinja's argument): failing, the
    # render fails.
    template = ("{% for m in messages %}{{ m.role | default(m.zz.y) }}"
                "{{ m.content | default(m.zz.y, true) }}{% endfor %}")
    for msgs in ([("u", "a")], [("u", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False) == -2


def test_chat_json_order_int(chat):
    # < <= > >= of a value of the tools and an int (also an argument of a
    # macro function): numbers and bools by value (Python's), another value
    # Python's error; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% for t in tools %}{{ t.n < 2 }}{{ t.n >= -3 }}{{ 0 > t.n }}{{ 7 <= t.n }}"
                ";{% endfor %}")
    for n in (2, 1.5, -3, -3.5, 0, -0.0, 7, 7.25, 123456789012345, -123456789012345,
              True, False, 0.001, 10**25, -10**25):
        tools = [{"n": n}]
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    for n in ("1", None, [1], {"a": 1}):
        tools = [{"n": n}]
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools) \
            == -2
    tools = [{}]  # (undefined)
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools) == -2
    template = ("{% macro f(l, d) %}x{% if d < 2 %}[{{ f(l, 2) }}]{% endif %}{% endmacro %}"
                "{% for t in tools %}{{ f(t.l, 0) }}{% endfor %}")
    tools = [{"l": [1]}]
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    # an int that may be undefined (iu): undefined Jinja's error
    template = "{% for t in tools %}{{ t.n < [1, 0][messages | length - 1] }};{% endfor %}"
    tools = [{"n": 0}, {"n": -1}]
    for messages in ([], [("user", "a")], [("user", "a")] * 3):
        assert chat(template)(messages, tools=tools) \
            == _reference(template, messages, False, tools=tools)


def test_chat_json_add_int(chat):
    # + / - of a value of the tools and an int (also an argument of a macro
    # function): of an int or a bool the int (Python's); of a decimal or an
    # int beyond a long not translated (the error flag); another value
    # Python's error; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% for t in tools %}{{ t.n + 1 }},{{ -2 + t.n }},{{ t.n + 1 - 3 }},"
                "{{ t.n - 1 }},{{ 5 - t.n }};{% endfor %}")
    for n in (2, -3, 0, -0, 123456789, True, False):
        tools = [{"n": n}]
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    for n in (1.5, 2.0, 10**25, -10**25):  # (Python: a float, an int)
        assert chat(template)([], tools=[{"n": n}]) == -2
    for n in ("1", None, [1], {"a": 1}):
        tools = [{"n": n}]
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools) \
            == -2
    tools = [{}]  # (undefined)
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools) == -2
    template = ("{% macro f(d) %}{{ d + 1 }}{% endmacro %}{% for t in tools %}{{ f(t.d) }}"
                "{{ f(1) }};{% endfor %}")  # (a macro's argument a value or an int)
    tools = [{"d": 0}, {"d": True}, {"d": -5}]
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    template = "{% for t in tools %}{{ t.n + 1 }};{% endfor %}"  # (JSON text: -0)
    assert chat(template)([], tools='[{"n": -0}, {"n": -1}]') == "1;0;"
    # an int that may be undefined (iu): undefined Jinja's error
    template = "{% for t in tools %}{{ t.n + [1, 0][messages | length - 1] }};{% endfor %}"
    tools = [{"n": 3}]
    for messages in ([], [("user", "a")], [("user", "a")] * 3):
        assert chat(template)(messages, tools=tools) \
            == _reference(template, messages, False, tools=tools)


def test_chat_value_plus_value(chat):
    # a + b of values of the tools: Python's + (numbers, bools: their sum;
    # strings: joined; lists: joined), else Jinja's error; outputs: jinja2's.
    from test_chat_differential import _reference
    tools = [{"a": 1, "b": 2}, {"a": "x", "b": "y\\n"}, {"a": True, "b": True},
             {"a": -2147483647, "b": 5}, {"a": [1], "b": ["s"]}, {"a": 1, "b": "y"},
             {"a": None, "b": None}, {"a": {"k": 1}, "b": {}}, {"b": 1}]
    for body in ("{{ t.a + t.b }}", "{{ (t.a + t.b + t.b) | tojson }}",
                 "{% set x = t.a + t.b %}{{ x | tojson }}{{ x | length if x is string }}",
                 "{{ [t.a + t.b] | tojson }}", "{% set x = t.a + t.b %}{{ (x + t.b) | tojson }}"):
        template = "{% for t in tools %}" + body + ";{% endfor %}"
        for i in range(len(tools)):
            if body == "{{ t.a + t.b }}" and isinstance(tools[i].get("a"), list):
                continue  # (str of a list: not translated, see P_jput)
            one = tools[i:i + 1]
            assert chat(template)([], tools=one) == _reference(template, [], False, tools=one), \
                (body, one)
    template = "{% for t in tools %}{{ (t.a + t.b) | length }};{% endfor %}"
    assert chat(template)([], tools=tools[1:2] + tools[4:5]) \
        == _reference(template, [], False, tools=tools[1:2] + tools[4:5])
    # written: of strings each (no copy in scratch), else the sum
    template = "{% for t in tools %}{{ t.a + t.b }};{% endfor %}"
    one = [{"a": "x" * 2000, "b": "y" * 2000}]
    assert chat(template)([], cap=8192, text_cap=256, tools=one) \
        == _reference(template, [], False, tools=one)
    # a decimal (Python's float): not translated, the render fails
    template = "{% for t in tools %}{{ t.a + t.b }};{% endfor %}"
    assert chat(template)([], tools=[{"a": 1.5, "b": 1}]) == -2


def test_chat_test_number(chat):
    # is number (Jinja's: an int, a float, a bool): of an int, a bool, a
    # string, none, an int maybe undefined, a value of the tools, a message;
    # outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% if messages | length > 1 %}{% set x = messages | length %}{% endif %}"
                "{{ x is number }}{{ 3 is number }}{{ true is number }}{{ 'a' is number }}"
                "{{ none is number }}{{ messages[0] is number }}{{ (messages | length) is number }}"
                "{{ messages[0].content is number }}{{ x is not number }}"
                "{% for t in tools %}{{ t is number }}{{ t.a is number }};{% endfor %}")
    tools = [1, -2.5, True, None, "3", [1], {"a": 0}, {"a": "x"}, {"a": False}]
    for messages in ([("user", "a")], [("user", "a")] * 3):
        assert chat(template)(messages, tools=tools) \
            == _reference(template, messages, False, tools=tools)


def test_chat_test_true_false(chat):
    # is true / is false (Jinja's: the value is True / False, Python's
    # identity): of a bool (a namespace attribute's, a comparison's,
    # add_generation_prompt), an int, a string, none, undefined, an int maybe
    # undefined, the messages, a message, a value of the tools (a JSON true,
    # false; 1, 0 not); outputs: jinja2's (NVIDIA-Nemotron-Nano-9B-v2's
    # ns.enable_thinking is false).
    from test_chat_differential import _reference
    template = ("{% set ns = namespace(e=true, f=messages | length > 1) %}"
                "{% if messages | length > 1 %}{% set x = messages | length %}"
                "{% set ns.e = false %}{% endif %}"
                "{{ add_generation_prompt is true }}{{ add_generation_prompt is false }}"
                "{{ ns.e is false }}{{ ns.e is not false }}{{ ns.f is true }}"
                "{{ true is true }}{{ false is false }}{{ 1 is true }}{{ 0 is false }}"
                "{{ 'a' is true }}{{ '' is false }}{{ none is false }}{{ u is false }}"
                "{{ x is false }}{{ messages is false }}{{ messages[0] is true }}"
                "{{ messages[0].content is false }}{{ (messages | length > 1) is true }}"
                "{% for t in tools %}{{ t is true }}{{ t is false }};{% endfor %}"
                "{% if ns.e is defined and ns.e is false %}<f>{% else %}<t>{% endif %}")
    tools = [True, False, 1, 0, None, "true", [True], {"a": False}]
    for messages in ([("user", "a")], [("user", "a")] * 3):
        for agp in (False, True):
            assert chat(template)(messages, agp, tools=tools) \
                == _reference(template, messages, agp, tools=tools), (messages, agp)
    # Of a bool known when translating: folded (a branch not taken not
    # translated: | first refused).
    assert chat("{% set f = false %}{% if f is true %}{{ messages | first }}{% endif %}"
                "{% if f is not false %}{{ messages | first }}{% endif %}x")([("u", "")]) == "x"


def test_chat_filter_first_last(chat):
    # | first, | last (Jinja's: the first, the last item, undefined of none)
    # of a split's pieces, the messages (a slice of them too, maybe empty),
    # a string (its code points); outputs: jinja2's (Qwen3's
    # (content.split('</think>') | last).lstrip('\\n')).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}"
                "{{ (m.content.split('</think>') | last).lstrip('\\n') }}|"
                "{{ m.content.split('</think>') | first }}|"
                "{{ m.content | first }}{{ m.content | last }}"
                "{{ m.content | first is defined }};{% endfor %}"
                "{{ (messages | first).role }}{{ (messages | last).content }}"
                "{{ (messages[1:] | first).role }}{{ messages[2:] | last is defined }}"
                "{{ messages[:0] | first is defined }}{{ (messages[:-1] | last).role }}"
                "{{ u | first is defined }}{{ u | last is defined }}{{ '' | first is defined }}"
                "{{ (messages[0].content ~ '!') | last }}{{ ('xy' ~ messages[0].role) | first }}"
                "{{ (messages | last).content | last is defined }}")
    for messages in ([("user", "")], [("user", "a</think>\\nb"), ("assistant", "ä</think>c")],
                     [("system", "s"), ("user", "x</think>"), ("assistant", "</think>\\n\\ny")]):
        for agp in (False, True):
            assert chat(template)(messages, agp) == _reference(template, messages, agp), \
                (messages, agp)
    # Of none: Python's error (iter, reversed of None).
    for f in ("first", "last"):
        t = "{{ none | %s }}{{ (messages[0].content or none) | %s }}" % (f, f)
        for messages in ([("user", "")], [("user", "a")]):
            assert chat(t)(messages, False) == _reference(t, messages, False) == -2, \
                (f, messages)
    # Of a value of the tools (a dict: its first key): Python's (see
    # test_chat_first_last_tools).
    t = "{% if tools %}{% for t in tools %}{{ t | first }}{% endfor %}{% endif %}x"
    render = chat(t)
    assert render([("user", "a")], False) == "x"
    ref = _reference(t, [("user", "a")], False, tools=[{"a": 1}])
    assert ref != -2
    assert render([("user", "a")], False, tools=[{"a": 1}]) == ref


def test_chat_mixed_kinds_as_value(chat):
    # a if c else b, a or b, a and b of operands of different kinds (strings,
    # ints, an int maybe undefined, bools): a value (an int's JSON text, see
    # _as_jv); of ints and ints maybe undefined such an int; outputs: jinja2's.
    from test_chat_differential import _reference
    pre = ("{% if messages | length > 1 %}{% set x = messages | length %}"
           "{% set z = messages | length - 2 %}{% endif %}")
    for body in ("{{ x or 'n' }}", "{{ z or x }}", "{{ (x and z) + 1 }}",
                 "{{ x or 7 }}", "{{ (x or 7) + 1 }}", "{{ x and 'y' }}",
                 "{{ x if x is defined else 'u' }}", "{{ 'a' if x else x }}",
                 "{% set y = x or 0 %}{{ y + 1 }}",
                 "{{ [x or 'n', true or 1, 0 or false] | tojson }}",
                 "{{ (messages | length) if x else 'none' }}", "{{ (x or 'n') == 'n' }}",
                 "{{ messages[0].content or (messages | length) }}",
                 "{{ (messages[1].content if x else none) or 0 }}",
                 "{{ (true if x else 'f') }}", "{{ (x or false) is number }}",
                 "{% for m in messages %}{{ m.content or 1 }}{% endfor %}",
                 "{% for m in messages %}{% if (m.content or 1) == 1 %}y{% endif %}{% endfor %}",
                 "{{ (messages[0].role and 1) is mapping }}"):
        template = pre + body
        for messages in ([("user", "")], [("user", "a"), ("user", "")] * 2):
            assert chat(template)(messages) == _reference(template, messages, False), body


def test_chat_string_of_value(chat):
    # ~ and | string of a value of the tools or a value of mixed kinds:
    # Python's str (a number as Python prints it, True, False, None, "");
    # of an array or an object Python's repr.
    from test_chat_differential import _reference
    tools = [{"a": 1}, {"a": -7}, {"a": True}, {"a": False}, {"a": None}, {"a": "s"},
             {"a": 0}, {"a": 2.50}, {"a": -0.0}, {"a": 12345678901234567890}, {}]
    for template in ("{% for t in tools %}{{ t.a ~ '|' }}{{ t.a | string }};{% endfor %}",
                     "{% for t in tools %}{% set s = t.a | string %}{{ s | length }}"
                     "{{ s + '.' }}{{ (s ~ t.a) | trim }};{% endfor %}",
                     "{% for t in tools %}{{ ((t.a or 'n') | string) ~ (t.a if t.a else 0) }}"
                     "{{ (t.a or 0) | string }};"
                     "{% endfor %}",
                     "{% for t in tools %}{{ (messages[3].role or t.a) | string }}{% endfor %}"):
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    template = "{% for t in tools %}{{ t.a ~ '|' }}{% endfor %}"
    for tools in ([{"a": [1]}], [{"a": {"b": 1}}]):
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)


def test_chat_join_of_string_and_object(chat):
    # join of a string: its characters; of an object of the tools, a dict:
    # its keys; of a string of parts one string; of none Python's error.
    from test_chat_differential import _reference
    tools = [{"s": "a\u00e9\U0001f600", "o": {"x": 1, "y": [2]}, "e": "", "n": None}]
    for template in ("{{ messages[0].content | join(',') }}|{{ messages[0].role | join }}",
                     "{{ (messages[0].role ~ 'x') | join('-') }}",
                     "{% set d = {'k': 1, 'l': 2} %}{{ d | join('+') }}",
                     "{{ tools[0].s | join('.') }}{{ tools[0].o | join(';') }}"
                     "{{ tools[0].e | join('.') }}{{ tools[0].z | join('.') }}",
                     "{{ tools[0].n | join('.') }}",
                     "{{ messages[5].content | join(',') }}"):
        for msgs in ([("user", "hi\u00e9")], [("assistant", "")], [("u", None)]):
            assert chat(template)(msgs, tools=tools) == _reference(
                template, msgs, False, tools=tools), (template, msgs)


def test_chat_str_join(chat):
    """sep.join(iterable) (docs: String methods): Python's str.join, the
    items of Python's list of the iterable (a list, an array of the tools, a
    string's characters, a dict's or an object's keys), each a string (any
    other item: Python's TypeError), sep between them; of none, a number
    Python's error, of undefined (an empty iteration) ""; of a separator
    none, undefined Jinja's error."""
    from test_chat_differential import _reference

    tools = [{"req": ["city", "unit\u00e9"], "one": ["x"], "none": [], "mix": ["a", 1],
              "nul": ["a", None], "o": {"k": 1, "l": [2]}, "s": "ab\U0001f600", "n": None,
              "num": 3, "nest": [["a"]], "b": [True]}]
    for template in ("<{{ ', '.join(tools[0].req) }}|{{ '-'.join(tools[0].one) }}|"
                     "{{ '-'.join(tools[0].none) }}|{{ '.'.join(tools[0].o) }}|"
                     "{{ '.'.join(tools[0].s) }}|{{ ''.join(tools[0].req) }}|"
                     "{{ '+'.join(tools[0].zz) }}>",
                     "{{ messages[0].content.join(tools[0].req) }}",
                     "{{ (messages[0].role ~ '|').join(['a', messages[0].content]) }}",
                     "{% for m in messages %}{{ m.role.join(m.content) }};{% endfor %}",
                     "{{ ','.join(tools[0].mix) }}", "{{ ','.join(tools[0].nul) }}",
                     "{{ ','.join(tools[0].n) }}", "{{ ','.join(tools[0].num) }}",
                     "{{ ','.join(tools[0].nest) }}", "{{ ','.join(tools[0].b) }}",
                     "{{ ','.join([1, 2]) }}",
                     "{% set s = messages[0].content if messages | length > 1 else none %}"
                     "{{ s.join(['a', 'b']) }}"):
        for msgs in ([("user", "hi\u00e9")], [("user", ""), ("assistant", "ab")]):
            ref = _reference(template, msgs, False, tools=tools)
            assert chat(template)(msgs, tools=tools) == ref, (template, msgs)
    t = "{{ '-'.join(['a', 'b\u00e9']) }}{{ ''.join('xy') }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "a-b\u00e9xy"
    assert _reference("{{ ', '.join(tools[0].req) }}", [("user", "a")], False,
                      tools=tools) == "city, unit\u00e9"


def test_chat_join_separator_of_value(chat):
    # join with a separator of any value: Python's str of it between the
    # items (a number, a bool, none; an array or object its repr).
    from test_chat_differential import _reference
    tools = [{"arr": ["a", "b"], "num": 7, "s": "-", "b": False, "z": None, "o": {"k": 1},
              "l": [1]}]
    for template in ("{{ tools[0].arr | join(tools[0].num) }}|{{ tools[0].arr | join(tools[0].s) }}"
                     "|{{ tools[0].arr | join(tools[0].b) }}|{{ tools[0].arr | join(tools[0].z) }}"
                     "|{{ tools[0].arr | join(tools[0].q) }}",
                     "{{ tools[0].arr | join(tools[0].o) }}|{{ tools[0].arr | join(tools[0].l) }}",
                     "{{ ['x', 'y'] | join(tools[0].num) }}"
                     "{{ messages[0].role | join(tools[0].s) }}",
                     "{{ tools[0].arr | join(tools[0].q.r) }}",
                     "{% for m in messages %}{{ ['a', 'b'] | join(loop.index) }}{% endfor %}"
                     "{{ ['a', 'b'] | join(messages | length) }}"
                     "{{ ['a', 'b'] | join(messages[0].role ~ '!') }}"):
        for t in (tools, None):
            msgs = [("user", "hi")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)


def test_chat_length_of_parts(chat):
    # length of a string of parts (a ~ b, a + b of strings; of values
    # Python's str of each): the code points of the whole string.
    from test_chat_differential import _reference
    tools = [{"o": {"x": "\u00e9"}, "n": 12}]
    for template in ("{{ ('a' ~ messages[0].role) | length }}"
                     "{{ (messages[0].role + 'xy') | length }}"
                     "{{ ('\u00e9' ~ messages[0].role ~ 5) | length }}",
                     "{{ (tools[0].o ~ '') | length }}{{ (tools[0].n ~ tools[0].o) | length }}",
                     "{{ (messages[0].content ~ messages[3].role) | length }}",
                     "{{ ((messages[0].role | safe) ~ '<&') | length }}"):  # (Markup escapes)
        for t in (tools, None):
            for msgs in ([("user", "hi")], [("u\u00e9", None)], [("<a", "")]):
                assert chat(template)(msgs, tools=t) == _reference(
                    template, msgs, False, tools=t), (template, t, msgs)


def test_chat_item_of_value_by_key(chat):
    # v[k] of a value of the tools, k known at the render: of an object its
    # member (else, k a method's name, the method: Jinja's getitem tries
    # the attribute), of an array, a string by an int (a bool) its item,
    # else undefined; of undefined Jinja's error.
    from test_chat_differential import _reference
    tools = [{"o": {"a": 1, "b": [2, "x"], "c": "s", "items": 5, "e": None},
              "arr": ["p", "q", "r"], "s": "xyz", "ks": ["a", "c", "zz", "keys", "items", "pop"],
              "ns": [0, -1, 2, 7, True, 1.5, "1", None, 99999999999999, -99999999999999, -0,
                     [0], {"a": 0}]}]
    for template in ("{% for k in tools[0].o %}{{ k }}={{ tools[0].o[k] }},{% endfor %}",
                     "{% for k in tools[0].ks %}{{ tools[0].o[k] is defined }}"
                     "{{ tools[0].arr[k] is defined }}{{ tools[0].s[k] is defined }},{% endfor %}",
                     "{% for k in tools[0].ns %}{{ tools[0].arr[k] }}|{{ tools[0].s[k] }}|"
                     "{{ tools[0].o[k] is defined }},{% endfor %}",
                     "{% for k in tools[0].o %}{{ k ~ tools[0].o[k] }}{% endfor %}",
                     "{% for m in messages %}{{ tools[0].o[m.role] }}{% endfor %}",
                     "{{ tools[0].o[tools[0].ks[0]] }}{{ tools[0].q[tools[0].ks[0]] }}",
                     "{% set d = {'a': 1, 'items': 2} %}{% for m in messages %}{{ d[m.role] }}"
                     "{{ d[m.role] is defined }}{% endfor %}"):
        for t in (tools, None):
            for msgs in ([("a", "hi")], [("c", "x"), ("zz", "y")]):
                assert chat(template)(msgs, tools=t) == _reference(
                    template, msgs, False, tools=t), (template, t, msgs)


def test_chat_keys_values_of_value(chat):
    # x.keys() / x.values() of an object of the tools, a dict built at the
    # render: their keys / values in a for, in, length, list, join (of an
    # array, a string, none, undefined: Jinja's error).
    from test_chat_differential import _reference
    tools = [{"o": {"a": 1, "b": [2], "c": "s"}, "e": {}, "arr": [1], "s": "x", "z": None}]
    for template in ("{% for k in tools[0].o.keys() %}{{ k }}={{ tools[0].o[k] }},{% endfor %}"
                     "{% for v in tools[0].o.values() %}{{ v }};{% endfor %}",
                     "{{ 'a' in tools[0].o.keys() }}{{ 'q' in tools[0].o.keys() }}"
                     "{{ 's' in tools[0].o.values() }}"
                     "{{ tools[0].o.c not in tools[0].o.values() }}",
                     "{{ tools[0].o.keys() | length }}{{ tools[0].e.values() | length }}"
                     "{{ tools[0].o.keys() | list }}{{ tools[0].o.values() | list }}"
                     "{{ tools[0].o.keys() | join(',') }}",
                     "{% set d = {'x': 1, 'y': 'z'} %}{% for k in d.keys() %}{{ k }}{% endfor %}"
                     "{% for v in d.values() %}{{ v }}{% endfor %}{{ d.keys() | list }}"
                     "{{ 'x' in d.keys() }}{{ 'z' in d.values() }}{{ d.values() | length }}",
                     "{% for k in tools[0].o.keys() if k != 'a' %}{{ k }}{{ loop.length }}"
                     "{{ loop.last }}{% endfor %}{{ tools[0].o.values() | join('|') }}",
                     "{% for k in tools[0].arr.keys() %}{{ k }}{% endfor %}",
                     "{% for k in tools[0].s.values() %}{{ k }}{% endfor %}",
                     "{{ tools[0].z.keys() | length }}", "{{ tools[0].q.keys() | list }}"):
        for t in (tools, None):
            msgs = [("user", "hi")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)


def test_chat_items_filter_of_value(chat):
    # x | items of an object of the tools, a dict built at the render: its
    # members in a for k, v (of undefined no items; of an array, a string,
    # none: Jinja's error), as in Qwen3.5's tool calls.
    from test_chat_differential import _reference
    tools = [{"o": {"a": 1, "b": [2], "c": {"d": "e"}}, "e": {}, "arr": [1], "s": "x",
              "z": None}]
    for template in ("{% for k, v in tools[0].o | items %}<{{ k }}>{{ v }}"
                     "{{ loop.index }}{{ loop.last }}{% endfor %}",
                     "{% for k, v in tools[0].e | items %}{{ k }}{% endfor %}-"
                     "{% for k, v in tools[0].q | items %}{{ k }}{% endfor %}.",
                     "{% set d = {'x': 1, 'y': 'z'} %}{% for k, v in d | items %}{{ k }}={{ v }}"
                     "{% endfor %}",
                     "{% for k, v in tools[0].o | items if k != 'b' %}{{ k }}"
                     "{{ v | tojson }}{% endfor %}",
                     "{% for k, v in tools[0].arr | items %}{{ k }}{% endfor %}",
                     "{% for k, v in tools[0].s | items %}{{ k }}{% endfor %}",
                     "{% for k, v in tools[0].z | items %}{{ k }}{% endfor %}",
                     "{% for k, v in nothing | items %}{{ k }}{% endfor %}."):
        for t in (tools, None):
            msgs = [("user", "hi")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)
    # a message's tool calls, the call rebound to its function (Qwen3.5)
    template = ("{% for m in messages %}{% for tc in m.tool_calls %}"
                "{% if tc.function is defined %}{% set tc = tc.function %}{% endif %}"
                "{% for k, v in tc.arguments | items %}<{{ k }}>{{ v }}{% endfor %}"
                "{% endfor %}{% endfor %}")
    call = {"type": "function", "function": {"name": "f", "arguments": {"city": "Paris",
                                                                        "n": [1]}}}
    msgs = [("user", "hi"), ("assistant", "", {"tool_calls": [call, call["function"]]})]
    assert chat(template)(msgs) == _reference(template, msgs, False)


def test_chat_for_over_dictsort(chat):
    """for k, v in x | dictsort: an object's (a dict's) members sorted by
    key (lowered unless case_sensitive; equal keys in their order; reverse),
    as Jinja's; of a non-mapping the render fails."""
    from test_chat_differential import _reference

    msgs = [("user", "u")]
    tools = [{"o": {"b": 1, "B": 2, "a": [3], "C": "x", "_": None, "a\u00e9": 0},
              "p": {"zeta": 1, "Alpha": {"q": 2}, "beta": "s"}, "e": {}, "l": [1], "n": None}]
    for template in ("{% for k, v in tools[0].p | dictsort %}{{ k }}={{ v | tojson }};"
                     "{{ loop.index }}/{{ loop.length }}{% endfor %}",
                     "{% for k, v in tools[0].p | dictsort(reverse=true) %}{{ k }},{% endfor %}",
                     "{% for k, v in tools[0].p | dictsort(true) %}{{ k }},{% endfor %}",
                     "{% for k, v in tools[0].p | dictsort(case_sensitive=true, reverse=true) %}"
                     "{{ k }},{% endfor %}",
                     "{% for k, v in tools[0].o | dictsort(true) %}{{ k }}={{ v }},{% endfor %}",
                     "{% for k, v in tools[0].o | dictsort %}{{ k }},{% endfor %}",
                     "{% for k, v in tools[0].e | dictsort %}{{ k }}{% endfor %}x",
                     "{% for k, v in tools[0].l | dictsort %}{{ k }}{% endfor %}x",
                     "{% for k, v in tools[0].n | dictsort %}{{ k }}{% endfor %}x",
                     "{% for k, v in tools[0].u | dictsort %}{{ k }}{% endfor %}x",
                     "{% for k, v in {'b': 1, 'A': 2, 'a': 3} | dictsort %}{{ k }}{{ v }},"
                     "{% endfor %}",
                     "{% for k, v in tools[0].p | dictsort if k != 'beta' %}{{ k }}"
                     "{% if loop.last %}!{% endif %}{% endfor %}",
                     "{% for k, v in tools[0].p | dictsort %}{% for k2, v2 in tools[0].p"
                     " | dictsort(reverse=true) %}{{ k[0] }}{{ k2[0] }} {% endfor %}{% endfor %}"):
        for t in (tools, None):
            assert chat(template)([*msgs], tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)
    # keys first differing in a character not ASCII: lowered unknown, the render fails
    template = "{% for k, v in tools[0] | dictsort %}{{ k }},{% endfor %}"
    assert chat(template)([*msgs], tools=[{"\u00e9": 1, "\u00c9": 2}]) == -2
    assert chat(template)([*msgs], tools=[{"x\u00e9": 1, "a\u00c9": 2}]) == "a\u00c9,x\u00e9,"
    # keys with escapes (decoded in scratch): each step's scratch given back
    keys = {f"k{i:02}\n": i for i in range(60, 0, -1)}
    assert chat(template)([*msgs], tools=[keys]) == _reference(template, msgs, False, tools=[keys])
    # of a non-mapping (a string, a list, ...) Jinja's error, whatever its arguments
    for template in ("{% for k, v in 'ab' | dictsort(false, 'value') %}{{ k }}{% endfor %}x",
                     "{% for k, v in [1] | dictsort %}{{ k }}{% else %}e{% endfor %}x"):
        for t in (None, tools):
            assert chat(template)([*msgs], tools=t) == _reference(template, msgs, False, tools=t) \
                == -2, (template, t)
    # by the value not translated: as without the tools (undefined: Jinja's error)
    template = "{% for k, v in tools[0] | dictsort(false, 'value') %}{{ k }}{% endfor %}x"
    assert chat(template)([*msgs]) == _reference(template, msgs, False) == -2
    assert chat(template)([*msgs], tools=tools) == -2
    # the keys not fitting the scratch: the buffer too small
    template = "{% for k, v in tools[0] | dictsort %}{{ k }},{% endfor %}"
    keys = {f"k{i:03}" + "\n" * 30: i for i in range(200)}
    assert chat(template)([*msgs], tools=[keys]) == -1


def test_chat_add_of_values_maybe_ints(chat):
    """+ of operands each a value of the tools or an int (a bool, none):
    Python's + by their kinds at the render (ints, strings, lists; else the
    render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "u")]
    tools = [{"a": 3, "s": "x", "t": "y", "l": [1], "b": True, "z": None}, {}]
    for template in ("{{ (tools[0].a if tools else 5) + (tools[1].a if tools else 6) }}",
                     "{{ (tools[0].s if tools else 5) + (tools[0].t if tools else 6) }}",
                     "{{ (tools[0].l if tools else 5) + (tools[0].l if tools else 6) }}",
                     "{{ (tools[0].s if tools else 5) + (tools[0].a if tools else 6) }}",
                     "{{ (tools[0].b if tools else true) + (tools[0].a if tools else 1) }}",
                     "{{ (tools[0].z if tools else 1) + (tools[0].a if tools else 1) }}",
                     "{{ tools[0].get('a', 1) + tools[0].get('c', 2) + 3 }}",
                     "{% set x = (tools[0].a if tools else 5) + (tools[0].a if tools else 6) %}"
                     "{{ x }}|{{ x ~ '!' }}",
                     "{{(tools[0].get('q', 'd') if tools else 5) + (tools[1].a if tools else 6)}}",
                     "{{(tools[0].get('s', 'd') if tools else 5) + (tools[0].t if tools else 6)}}",
                     "{{(tools[0].get('q', 'd') if tools else [1]) + ([1] if tools else [2])}}"):
        for t in (tools, None):
            assert chat(template)([*msgs], tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)
    for template in ("{{ ([messages[0]] + tools) | tojson }}",
                     "{% for x in [messages[0]] + tools %}{{ x | tojson }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="of a message as a value"):
            chat(template)


def test_chat_add_of_maybe_value_and_int(chat):
    """+ of an int and a value of the tools maybe none or undefined (a
    get, a conditional): Python's + of ints (none, undefined, a string:
    the render fails)."""
    from test_chat_differential import _reference

    msgs = [("user", "u")]
    tools = [{"a": 3, "s": "x", "b": True, "z": None}, {}]
    for template in ("{{ tools[0].get('a') + 1 }}", "{{ 1 + tools[0].get('a') }}",
                     "{{ tools[1].get('a') + 1 }}", "{{ tools[0].get('s') + 1 }}",
                     "{{ tools[0].get('b', 0) + 2 }}", "{{ tools[0].get('z', 1) + 1 }}",
                     "{{ (tools[0].a if tools else none) + 1 }}",
                     "{{ (tools[0].a if tools) + 1 }}",
                     "{{ 2 + (tools[0].a if tools[0].a is defined else 5) + 1 }}",
                     "{% set n = tools[0].get('a', 0) + 1 %}{{ n * 2 }}",
                     "{{ tools[0].get('a') - 1 }}", "{{ 10 - tools[1].get('a', 4) }}",
                     "{% set x = tools[0].a if tools[0].s == 'x' else 7 %}{{ x + 1 }}",
                     "{{ (tools[0].a if tools else true) + 1 }}",
                     "{{ tools[0].get('a') + 1 + tools[0].get('a', 7) }}",
                     "{{ tools[0].get('s') + 1 + tools[0].get('a') }}"):
        for t in (tools, None):
            assert chat(template)([*msgs], tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)
    big = [{"a": 2147483647, "m": -2147483647}]  # (a sum beyond 32 bits: the render fails)
    for template in ("{{ tools[0].get('a', 0) + 1 }}", "{{ 1 + tools[0].get('a', 0) }}",
                     "{{ 2 + (tools[0].a if tools[0].a is defined else 5) + 1 }}",
                     "{{ tools[0].get('m', 0) - 1 }}", "{{ -2 + tools[0].get('m', 0) }}"):
        assert chat(template)([*msgs], tools=big) == -2, template


def test_chat_get_of_message_and_value(chat):
    # x.get(k, d) (Python's dict.get, d none if not given): of a message, an
    # object of the tools, a dict built at the render x[k] if k in x else d;
    # of a string, an array, none, undefined Jinja's error (Gemma 4).
    from test_chat_differential import _reference
    call = {"type": "function", "function": {"name": "f", "arguments": {"a": 1}}}
    msgs = [("system", "s"), ("user", "u", "r"),
            ("assistant", "", {"tool_calls": [call]}), ("user", "v")]
    tools = [{"a": 1, "n": None, "s": "x", "arr": [1], "user": "U"}]
    for template in ("{% for m in messages %}{{ m.get('content') }}|"
                     "{{ m.get('reasoning_content') }}|{{ m.get('x', 'd') }}|"
                     "{{ m.get('reasoning_content', 'r') }}|{{ m.get('role') == 'user' }};"
                     "{% endfor %}",
                     "{% for m in messages %}{% if m.get('tool_calls') %}"
                     "{% for tc in m.get('tool_calls') %}{{ tc.function.name }}{% endfor %}"
                     "{% endif %}{{ m.get('tool_calls') is none }}{% endfor %}",
                     "{{ tools[0].get('a') }}{{ tools[0].get('q', 5) }}{{ tools[0].get('n') }}"
                     "{{ tools[0].get('q') is none }}{{ tools[0].get('q') is defined }}",
                     "{% for m in messages %}{{ tools[0].get(m.role, '-') }}{% endfor %}",
                     "{% set d = {'a': 1, 'b': none} %}{{ d.get('a') }}{{ d.get('b', 'x') }}"
                     "{{ d.get('c', 'y') }}",
                     "{{ messages[0].get('content', messages[1].content) }}",
                     "{{ tools[0].s.get('a') }}", "{{ tools[0].arr.get(0) }}",
                     "{{ messages[9].get('role', 'x') }}", "{{ tools[0].q.get('a') }}",
                     "{% for m in messages %}{{ m.get('role', nothing.x) }}{% endfor %}",
                     "{% for m in messages %}{{ m.get('x', m.role ~ '!') }}{% endfor %}",
                     "{% macro f(x, n) %}{% if n > 0 %}{{ f(x, n - 1) }}{% endif %}"
                     "{{ x.get('a', 'B') }}{% endmacro %}{{ f(tools[0], 2) }}"
                     "{{ f(tools[0].s, 1) }}"):
        for t in (tools, None):
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)


def test_reference_render_error_only_range_s():
    """The reference counts range's own errors (step 0, more than MAX_RANGE)
    as the render's, not any ValueError."""
    from test_chat_differential import _reference

    with pytest.raises(ValueError):
        _reference("{{ '{:d}'.format('a') }}", [("user", "u")], False)
    assert _reference("{{ '{'.format() }}{{ '{}{0}'.format(1) }}", [], False) == -2
    assert _reference("{% for i in range(1, 2, 0) %}{% endfor %}", [], False) == -2
    assert _reference("{% for i in range(100001) %}{% endfor %}", [], False) == -2


def test_chat_for_over_range(chat):
    # for over range(stop) / range(start, stop[, step]) (Python's ints,
    # bools as 1 / 0, a value of the tools its int): an int per item, loop
    # counting them; a step 0, other arguments, more than the sandbox's
    # MAX_RANGE (100000) items: Jinja's error (Gemma 4's pre-scan).
    from test_chat_differential import _reference
    tools = [{"n": 3, "s": "x", "f": 1.5, "b": True}]
    for template in ("{% for i in range(messages | length) %}{{ i }}{{ messages[i].role }}"
                     "{{ loop.index }}{{ loop.last }},{% endfor %}",
                     "{% for i in range(2, 5) %}{{ i * 2 }}{% endfor %}|"
                     "{% for i in range(5, 0, -2) %}{{ i }}{{ loop.revindex }}{% endfor %}|"
                     "{% for i in range(0) %}x{% endfor %}{% for i in range(3, 1) %}y{% endfor %}"
                     "{% for i in range(-3, -1) %}{{ i }}{% endfor %}{% for i in range(true) %}"
                     "{{ i }}{% endfor %}",
                     "{% for m in messages %}{% for k in range(loop.index0 + 1, messages | length)"
                     " %}{{ messages[k].role[0] }}{% if loop.first %}^{% endif %}{% endfor %};"
                     "{% endfor %}",
                     "{% for i in range(10) if i % 3 == 0 %}{{ i }}/{{ loop.length }}"
                     "{% if i > 5 %}{% break %}{% endif %}{% endfor %}",
                     "{% set ns = namespace(last=-1) %}{% for i in range(messages | length) %}"
                     "{% if messages[i].role == 'user' %}{% set ns.last = i %}{% endif %}"
                     "{% endfor %}{{ ns.last }}",
                     "{% for i in range(tools[0].n) %}{{ i }}{% endfor %}"
                     "{% for i in range(tools[0].b, 3) %}{{ i }}{% endfor %}",
                     "{% for i in range(tools[0].s) %}{{ i }}{% endfor %}",
                     "{% for i in range(tools[0].f) %}{{ i }}{% endfor %}",
                     "{% for i in range(1, 5, 0) %}{{ i }}{% endfor %}",
                     "{% for i in range(nothing) %}{{ i }}{% endfor %}",
                     "{% for i in range(100000) %}{% endfor %}a"
                     "{% for i in range(-50000, 50000, 1) %}{% endfor %}b",
                     "{% for i in range(100001) %}{% endfor %}x",
                     "{% for i in range(0, 2147483647, 300000000) %}{{ i }},{% endfor %}",
                         "{% for i in range(2147483647, -2147483647, -1000000000) %}{{ i }},"
                         "{% endfor %}",
                         "{% for i in range(0) %}{% for k in range(0, 3, 2) %}{{ k }}{% endfor %}"
                         "{% endfor %}ok",
                         "{% for i in range(3,1) %}{% for k in range(0, 3, 2) %}{{ k }}{% endfor %}"
                         "{% endfor %}ok",
                         "{% for i in range(0, 3, true) %}{{ i }}{% endfor %}"):
        for t in (tools, None):
            msgs = [("system", "s"), ("user", "u"), ("assistant", "a"), ("user", "v")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)


def test_chat_items_length(chat):
    """length of x.items() (docs: keys() / values()): its count, as of
    keys(); of a list, a string, a number Python's error."""
    from test_chat_differential import _reference

    t = ("{{ tools[0].items() | length }},{{ tools[0].function.parameters.items() | count }},"
         "{{ (tools[0].function.items() | length) > 1 }}")
    msgs = [("user", "a")]
    tl = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    ref = _reference(t, msgs, False, tools=tl)
    assert ref == "2,1,True"
    assert chat(t)(msgs, tools=json.dumps(tl)) == ref
    for r in ([[1]], ["ab"], [1]):  # (no items())
        t = "{{ tools[0].items() | length }}"
        assert _reference(t, msgs, False, tools=r) == -2, r
        assert chat(t)(msgs, tools=json.dumps(r)) == -2, r


def test_chat_str_count(chat):
    """str.count of a constant string (docs: String methods): Python's
    count of non-overlapping occurrences in code points, of an empty one
    the length + 1; of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    t = ("{{ %s.count('a') }},{{ %s.count('aa') }},{{ %s.count('') }},"
         "{{ %s.count('\u00e4') }},{{ (%s + 'a').count('a') + 1 }},"
         "{{ %s.count('x') == 0 }}") % ((c,) * 6)
    for content, want in (("aaa\u00e4b\u00e4", "3,1,7,2,5,True"), ("", "0,0,1,0,2,True")):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref == want
        assert chat(t)(msgs) == ref
    msgs = [("user", "a")]
    for t in ("{{ messages[0].nope.count('a') }}", "{{ messages[0].nope.count('') }}"):
        ref = _reference(t, msgs, False)
        assert ref == -2, t
        assert chat(t)(msgs) == ref, t
    # of a value of the tools not translated (of a list Python's list.count):
    # the tools refused, rendering with them fails
    for t in ("{% for t in tools %}{{ t.name.count('a') }}{% endfor %}",
              "{% for t in tools %}{{ t.name.count('a') + 1 }}{% endfor %}"):
        assert "tools not translated: method count of a value of the tools" \
            in generate(_BYTES, chat_template=t)
        for tl in ([{"name": ["a"]}], [{"name": "abca"}]):
            assert _reference(t, msgs, False, tools=tl) in ("1", "2", "3"), tl
            assert chat(t)(msgs, tools=json.dumps(tl)) == -2, tl
    # none on one path (the C helper's error flag), a string on the other
    t = "{% set s = messages[0].content if messages | length > 1 else none %}{{ s.count('a') }}"
    for msgs, want in (([("user", "a")], -2), ([("user", "aaaa"), ("user", "b")], "4")):
        ref = _reference(t, msgs, False)
        assert ref == want
        assert chat(t)(msgs) == ref


def test_chat_case_methods(chat):
    """upper() / lower() / capitalize() of a string (docs: String methods):
    as the filters (Python's, of the C's case data); of none, undefined
    Jinja's error (not "NONE"); of a value of the tools translated (see
    test_chat_str_methods_of_tools_values)."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    t = ("{{ %s.upper() }}|{{ %s.lower() }}|{{ %s.capitalize() }}|"
         "{{ (%s ~ 'x').upper() }}|{{ %s.lower().startswith('a') }}|"
         "{{ %s.upper() == 'ABC' }}") % ((c,) * 6)
    for content in ("abc", "\u00dfa \u01c6B \u0130x", "aBC dEF", ""):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    t = "{% set s = messages[0].content if messages | length > 1 else none %}{{ s.M }}"
    for m in ("upper()", "lower()", "capitalize()"):
        for msgs, want in (([("user", "a")], -2), ([("user", "aB"), ("user", "b")], None)):
            ref = _reference(t.replace("M", m), msgs, False)
            assert ref != -2 if want is None else ref == want
            assert chat(t.replace("M", m))(msgs) == ref
        assert _reference("{{ messages[0].nope.%s }}" % m, [("user", "a")], False) == -2
        assert chat("{{ messages[0].nope.%s }}" % m)([("user", "a")]) == -2
        t2 = "{% for t in tools %}{{ t.name.M }}{% endfor %}".replace("M", m)
        assert "tools not translated" not in \
            generate(_BYTES, chat_template=t2)


def test_chat_title_method(chat):
    """title() of a string (docs: String methods): Python's str.title (a
    code point after a cased one its lower, else its title case), not
    Jinja's title filter; of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    t = ("{{ messages[0].content.title() }}|{{ messages[0].content | title }}|"
         "{{ (messages[0].content ~ ' x').title() == 'X' }}")
    for content in ("they're bill's 1st-class (x) a_b", "\u01c6emal \u01c4x \u01c5Y",
                    "\u03a3\u0391\u03a3 \u03c3\u03b1\u03c2 \u03a3", "\u00df x \ufb01sh",
                    "aBc1dEF g2H", "", "\u0130stanbul \u1f80 \u1fb3",
                    # (cased and case-ignorable: a code point after them lower)
                    "a\u02b0b \u0345b x\u1d2cY\u03a3 \u02b0\u03a3 1\u02b0B"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    t = "{{ 'they\\'re ǆx'.title() }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "They'Re ǅx"
    t = "{% set s = messages[0].content if messages | length > 1 else none %}{{ s.title() }}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "ab cD"), ("user", "")]) == "Ab Cd"
    t = "{% for t in tools %}{{ t.name.title() }}{% endfor %}"
    assert "tools not translated" not in \
        generate(_BYTES, chat_template=t)


def test_chat_removeprefix_removesuffix(chat):
    """removeprefix / removesuffix of a constant string (docs: String
    methods): Python's (the string without it if it starts / ends with it,
    else itself); of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    t = ("{{ %s.removeprefix('<s>') }}|{{ %s.removesuffix('</s>') }}|{{ %s.removeprefix('') }}|"
         "{{ %s.removesuffix('\u00e4') | length }}|{{ (%s ~ '</s>').removesuffix('</s>') }}|"
         "{{ %s.removeprefix('<s>').removesuffix('</s>').strip() }}") % ((c,) * 6)
    for content in ("<s> hi </s>", "<s>", "</s>", "", "a\u00e4", "<s<s>>", "x</s></s>"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    t = ("{% set s = messages[0].content if messages | length > 1 else none %}"
         "{{ s.removeprefix('a') }}")
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "ab"), ("user", "")]) == "b"
    t = "{{ messages[0].nope.removesuffix('a') }}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    t = "{{ 'abc'.removeprefix('ab') ~ 'abc'.removesuffix('bc') }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "ca"
    t = "{% for t in tools %}{{ t.name.removeprefix('a') }}{% endfor %}"
    assert "tools not translated" not in \
        generate(_BYTES, chat_template=t)


def test_chat_str_find_index(chat):
    """find / rfind / index / rindex of a constant string (docs: String
    methods): Python's index in code points of its first (last) occurrence,
    find / rfind -1 if none, index / rindex Python's ValueError (the render
    fails); of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    t = ("{{ %s.find('a') }},{{ %s.rfind('a') }},{{ %s.find('') }},{{ %s.rfind('') }},"
         "{{ %s.find('\u00e4b') }},{{ %s.rfind('aa') }},{{ (%s ~ 'a').find('a') + 1 }},"
         "{{ %s.find('zz') < 0 }}") % ((c,) * 8)
    for content in ("xa\u00e4b\U0001f600aaa", "", "a", "\u00e4\u00e4\u00e4b", "aaaa"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    t = "{{ %s.index('b') }},{{ %s.rindex('\u00e4') }},{{ %s.index('') }}" % ((c,) * 3)
    for content, ok in (("\u00e4b\u00e4b", True), ("b", False), ("\u00e4", False)):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert (ref != -2) == ok
        assert chat(t)(msgs) == ref, content
    for m in ("find('a')", "index('a')", "rfind('a')", "rindex('a')"):
        t = ("{% set s = messages[0].content if messages | length > 1 else none %}{{ s.M }}"
             .replace("M", m))
        assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
        assert chat(t)([("user", "ba"), ("user", "")]) == "1"
        t = "{% for t in tools %}{{ t.name.M }}{% endfor %}".replace("M", m)
        # (index: of a list Python's list.index, not translated)
        assert ("tools not translated: method index of a value of the tools"
                in generate(_BYTES, chat_template=t)) == (m == "index('a')")
    t = "{{ 'abcb'.find('b') }}{{ 'abcb'.rindex('b') }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "13"
    t = "{{ 'abc'.index('z') }}"  # (folded: Python's ValueError, the render fails)
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2


def test_chat_str_class_methods(chat):
    """isspace / isalpha / isdecimal / isdigit / isnumeric / isalnum /
    isascii (docs: String methods): Python's, each code point in the class
    (Unicode of the oracle's Python), of an empty string false (isascii
    true); of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    names = ("isspace", "isalpha", "isdecimal", "isdigit", "isnumeric", "isalnum", "isascii")
    t = ",".join("{{ messages[0].content.%s() }}" % m for m in names)
    for content in ("", " \t\n\x1c\x85\u3000", "ab\u00e4\u01c5\u02b0\U00020000",
                    "0123\u0663\U0001d7ce", "\u00b2\u2460", "\u00bd\u2155\u4e00\u216b",
                    "a1\u00bd", "a b", "abc", "\U0001f600", "\u0345", "\u00aa\u00ba"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    for m in names:
        t = ("{% set s = messages[0].content if messages | length > 1 else none %}{{ s.M() }}"
             .replace("M", m))
        assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
        assert chat(t)([("user", "a"), ("user", "")]) == str(getattr("a", m)())
        t = "{% for t in tools %}{{ t.name.M() }}{% endfor %}".replace("M", m)
        assert "tools not translated" not in \
            generate(_BYTES, chat_template=t)
    t = "{{ '\u0663'.isdecimal() }}{{ ' '.isspace() }}{{ ''.isalpha() }}{{ ''.isascii() }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) \
        == "TrueTrueFalseTrue"


def test_chat_split_as_list(chat):
    """A split's pieces (split, rsplit, of white space, splitlines,
    partition, rpartition) as a value: a list of strings (docs: String
    methods), e.g. joined, listed, as JSON, reversed, sorted, mapped; of
    none, undefined Jinja's error."""
    from test_chat_differential import _reference

    msgs_sets = ([("user", "a,b,,c"), ("assistant", " x  y\tz ")],
                 [("user", ""), ("assistant", "l1\nl2\r\n\nl3\n")],
                 [("user", "k: v: w"), ("assistant", "é,😀")])
    pieces = ("m.content.split(',')", "m.content.split(',', 1)", "m.content.rsplit(',', 1)",
              "m.content.split()", "m.content.split(None, 1)", "m.content.rsplit(None, 1)",
              "m.content.splitlines()", "m.content.splitlines(True)",
              "m.content.partition(':')", "m.content.rpartition(':')")
    filters = ("| join('|')", "| list | length", "| tojson", "| unique | join('/')",
               "| sort | join('+')", "| map('upper') | join(',')", "| list | string")
    for x in pieces:
        for f in filters:
            t = "{% for m in messages %}[{{ " + x + " " + f + " }}]{% endfor %}"
            for msgs in msgs_sets:
                ref = _reference(t, msgs, False)
                assert ref != -2, (t, msgs)
                assert chat(t)(msgs) == ref, (t, msgs)
    for t in ("{% set p = messages[0].content.split(',') %}{{ p | join('-') }}{{ p | tojson }}",
              "{{ '-'.join(messages[0].content.split(',')) }}",
              "{{ messages[0].content.split(',') | length }}{{ messages[0].content.split(',')"
              " | first }}",
              "{{ [messages[0].content.split(','), 1] | tojson }}",
              "{{ {'p': messages[0].content.split(',')} | tojson }}"):
        for msgs in ([("u", "a,b")], [("u", "a")]):
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs) == ref, (t, msgs)
    # a partition's pieces a tuple (its repr not a list's): but joined,
    # listed, as JSON, sorted, unique, mapped not translated
    for t in ("{{ messages[0].content.partition(',') | string }}",
              "{{ [messages[0].content.rpartition(',')] | string }}",
              "{{ {'k': messages[0].content.partition(',')} | tojson }}"):
        with pytest.raises(UnsupportedError, match="a partition's pieces"):
            generate(_BYTES, chat_template=t)
    t = "{{ messages[0].content.partition(',') | list | string }}"
    assert chat(t)([("u", "a,b")]) == _reference(t, [("u", "a,b")], False)
    # too many pieces for scratch: the render returns (size_t)-1
    t = "{{ messages[0].content.split(',') | join('-') }}"
    assert chat(t)([("u", "," * 60)], text_cap=200) == -1
    assert chat(t)([("u", "," * 60)]) == "-" * 60
    # of none, undefined: Jinja's error
    for t in ("{{ messages[0].content.split(',') | join }}",
              "{{ [messages[0].content.split(',')] | tojson }}",
              "{% set n = none %}{{ n.split(',') | join }}"):
        assert chat(t)([("u", None)]) == -2


def test_chat_split_slice_reverse(chat):
    """A split's pieces sliced (Python's subscript of their list, a step
    too) or reversed where iterated (a for's iterable, the operand of a
    filter iterating it): a list of strings (docs: String methods); of a
    partition (a tuple) where its repr is not taken."""
    from test_chat_differential import _reference

    msgs_sets = ([("user", "a,b,,c"), ("assistant", " x  y\tz ")],
                 [("user", ""), ("assistant", "l1\nl2\r\n\nl3\n")],
                 [("user", "k: v: w"), ("assistant", "é,😀")])
    pieces = ("m.content.split(',')", "m.content.rsplit(',', 1)", "m.content.split()",
              "m.content.splitlines()", "m.content.partition(':')")
    uses = ("X[1:] | join('|')", "X[:-1] | join('|')", "X[::2] | join('|')",
            "X[-2:] | tojson", "X[::-1] | join('/')", "X | reverse | join('/')",
            "X | reverse | list | tojson", "X | reverse | first")
    for x in pieces:
        for u in uses:
            t = ("{% for m in messages %}[{{ " + u.replace("X", x) + " }}]"
                 "{% for y in " + x + " | reverse %}<{{ y }}>{% endfor %}"
                 "{% for y in " + x + "[1:] %}({{ loop.index }}{{ y }}){% endfor %}"
                 "{% endfor %}")
            for msgs in msgs_sets:
                ref = _reference(t, msgs, False)
                assert ref != -2, (t, msgs)
                assert chat(t)(msgs) == ref, (t, msgs)
    for t in ("{{ messages[0].content.split(',')[1:] | string }}",
              "{{ messages[0].content.partition(',')[1:] | first }}"
              "{{ messages[0].content.partition(',')[::-1][0] }}"
              "{{ messages[0].content.rpartition(',')[1:] | last }}"):
        for msgs in ([("u", "a,b,c")], [("u", "")]):
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs) == ref, (t, msgs)
    # a for over them with else (see test_chat_for_else)
    t = "{% for y in messages[0].content.split(',') | reverse %}{{ y }}{% else %}e{% endfor %}"
    for msgs in ([("u", "a,b,c")], [("u", "")]):
        assert chat(t)(msgs) == _reference(t, msgs, False), msgs
    # a bound not an int nor none, a step 0: Python's error
    with pytest.raises(UnsupportedError, match="by str"):  # (a constant string)
        generate(_BYTES, chat_template="{{ messages[0].content.split(',')['a':] | join }}")
    for t in ("{{ messages[0].content.split(',')[::0] | join }}",
              "{{ messages[0].content.split(',')[::messages[0].role | length - 1] | join }}",
              "{% for y in messages[0].content.split(',')[::0] %}{{ y }}{% endfor %}"):
        assert _reference(t, [("u", "a,b")], False) == -2
        assert chat(t)([("u", "a,b")]) == -2
    # a partition's slice a tuple: its repr not translated
    with pytest.raises(UnsupportedError, match="a partition's pieces"):
        generate(_BYTES, chat_template="{{ messages[0].content.partition(',')[1:] | string }}")
    # of none, undefined: Jinja's error
    for t in ("{{ messages[0].content.split(',')[1:] | join }}",
              "{% for y in messages[0].content.split(',') | reverse %}{{ y }}{% endfor %}"):
        assert chat(t)([("u", None)]) == -2


def test_chat_tools_value_vs_messages(chat):
    """A value of the tools ==, in a message, the messages (also from an
    index on) and they in it: Python's (a scalar never equal to a dict, a
    key of a message its field set; docs: Comparisons); in undefined
    false; a dict of the tools against a message's dict: the render
    fails."""
    from test_chat_differential import _reference

    msgs = [("user", "a,b,,c"), ("assistant", "x")]
    tools = [{"type": "function", "function": {"name": "user", "role": "role", "l": ["a", 1],
                                               "e": [], "n": 3, "z": None}}]
    lefts = ("name", "role", "l", "e", "n", "z", "nokey", "l[0]", "l[1]")
    rights = ("messages", "messages[0]", "messages[1:]", "messages[5]", "absent",
              "messages[:1]")
    for x in lefts:
        for r in rights:
            for op in ("==", "!=", "in", "not in"):
                for a, b in (("tools[0].function." + x, r), (r, "tools[0].function." + x)):
                    t = "{{ " + a + " " + op + " " + b + " }}"
                    ref = _reference(t, msgs, False, tools=tools)
                    got = chat(t)(msgs, tools=tools)
                    if r != "messages[:1]" or ("in" in op and a.startswith("tools")
                                               and x in ("name", "role", "z", "nokey", "l[0]")):
                        assert got == ref or ref == -2, t
                    else:  # (a slice with an end as a value: docs, not translated)
                        assert got in (ref, -2), t
    # the messages' list (dict) in scratch given back after each comparison
    many = [("user", "u")] * 60
    t = ("{% for m in messages %}{{ tools[0].function.l == messages }}"
         "{{ messages[0] in tools[0].function.l }}{{ tools[0].function.l in messages }}"
         "{% endfor %}")
    assert chat(t)(many, tools=tools, text_cap=4096) == "FalseFalseFalse" * 60
    # (a list of the messages' length: each compared, the first unequal decides)
    two = [("user", "a"), ("assistant", "b")]
    for x in ('[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]',
              '[{"role": "user", "content": "a"}, 1]', '[1, 2]'):
        tl = [{"type": "function", "function": {"l": json.loads(x)}}]
        for t in ("{{ tools[0].function.l == messages }}",
                  "{{ tools[0].function.l[0] in messages }}"):
            assert chat(t)(two, tools=tl) in (_reference(t, two, False, tools=tl), -2), t
    t = "{{ tools[0].function.d == messages[0] }}"
    d = [{"type": "function", "function": {"d": {"role": "user"}}}]
    assert chat(t)(msgs, tools=d) == -2


def test_chat_number_vs_string(chat):
    """A number ==, != a string, a + b of strings, none, undefined, a
    message, the messages, a split's piece (also x in a list of constants
    with numbers): never equal (Python's), both evaluated (docs:
    Comparisons)."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "1")]
    numbers = ("1", "0", "messages | length", "loop.index")
    others = ("messages[1].content", "messages[0].role", "messages[1].content | trim",
              "messages[0].content ~ 'x'", "'x' ~ messages[1].content", "messages[1].nokey",
              "messages[1].content.split(',')[0]", "messages[0]", "messages", "absent",
              "none", "messages[1].content.split(',')")
    for n in numbers:
        for x in others:
            for op in ("==", "!="):
                for a, b in ((n, x), (x, n)):
                    t = "{% for m in messages %}{{ " + a + " " + op + " " + b + " }}{% endfor %}"
                    ref = _reference(t, msgs, False)
                    assert ref != -2 and chat(t)(msgs) == ref, t
    # a number maybe undefined: equal to undefined only; a failing operand
    # fails the render; a message beyond the end
    many = msgs * 3
    for x in others:
        if x == "messages[0]":
            continue  # (below)
        for op in ("==", "!="):
            t = ("{% if messages | length > 2 %}{% set n = 1 %}{% endif %}{{ n " + op + " "
                 + x + " }}{{ " + x + " " + op + " n }}")
            for m in (msgs, many):
                ref = _reference(t, m, False)
                assert ref != -2 and chat(t)(m) == ref, t
    # (a message maybe beyond the end, undefined: not translated)
    t = "{% if messages | length > 1 %}{% set n = 1 %}{% endif %}[{{ messages[-1] == n }}]"
    for m in ([], msgs):
        with pytest.raises(UnsupportedError, match="msg and iu"):
            chat(t)(m)
    for t in ("{{ 1 == messages[0].nokey.x }}", "{{ messages[0].nokey.x != 1 }}",
              "{{ 2 == messages[5] }}{{ messages[1] != messages | length }}"):
        assert chat(t)(msgs) == _reference(t, msgs, False), t
    for x in others[:7]:
        for c in ("['a', 1, none]", "['xa', 1]", "[1, 2]", "('1', 0)"):
            for op in ("in", "not in"):
                t = "{{ " + x + " " + op + " " + c + " }}"
                ref = _reference(t, msgs, False)
                assert ref != -2 and chat(t)(msgs) == ref, t


def test_chat_cat_in_value(chat):
    """A + b of strings in / not in, == / != a value (a list, a dict, a
    string of the tools, a split's pieces as a list): joined in scratch,
    Python's in, == of it (a list, a dict never equal; docs:
    Comparisons)."""
    from test_chat_differential import _reference

    msgs = [("user", "a,b,,c"), ("assistant", "x")]
    pre = ("{% set l = ['x'] + ['a,b,,cb', 'ax'] %}{% set d = {'ax': 1} %}"
           "{% set s = ['a,b,,cbz'][0] %}")
    lefts = ("messages[0].content ~ 'b'", "messages[0].content + 'b'", "'a' ~ messages[1].content")
    rights = ("(messages[0].content.split(',') | list)", "messages[0].content.split(',')[:1]",
              "l", "d", "s", "tools", "tools[0].function.name")
    tools = [{"type": "function", "function": {"name": "ax"}}]
    for x in lefts:
        for r in rights:
            for op in ("in", "not in", "==", "!="):
                t = pre + "{{ " + x + " " + op + " " + r + " }}"
                ref = _reference(t, msgs, False, tools=tools)
                assert ref != -2, t
                assert chat(t)(msgs, tools=tools) == ref, t
    # the join's scratch given back after each comparison
    msgs = [("user", "x" * 200)] * 30
    for op in ("==", "in"):
        t = ("{% for m in messages %}{{ m.content ~ 'b' " + op
             + " tools[0].function.name }}{% endfor %}")
        assert chat(t)(msgs, tools=tools, text_cap=9000) == "False" * 30, t
    # against a string (none, undefined) by the parts: no join, no scratch
    msgs = [("user", "x" * 1200 + ",b"), ("assistant", "y" * 1200)]
    tools = [{"type": "function", "function": {"name": "ab", "l": ["x"]}}]
    for r in ("tools[0].function.name", "tools[0].function.nokey", "none"):
        for op in ("==", "!=", "in", "not in"):
            t = "{{ 'a' + messages[1].content " + op + " " + r + " }}"
            ref = _reference(t, msgs, False, tools=tools)
            if ref != -2:
                assert chat(t)(msgs, tools=tools, text_cap=2800) == ref, t


def test_chat_tuple_literal(chat):
    """A tuple literal (a for's iterable, the right of in / not in, the
    operand of a filter iterating it, length, last, tojson; indexed): as a
    list of its items (Python's, the same items in order); else (output,
    ==, string, ~, set but read for its items: see
    test_chat_tuple_variable) not translated (its repr not a list's; docs:
    Expressions)."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "b")]
    tools = [{"type": "function", "function": {"name": "a"}}]
    shapes = ("{{{{ messages[0].role in {t} }}}}{{{{ messages[1].content not in {t} }}}}",
              "{{{{ messages[0].role ~ 'x' in {t} }}}}{{{{ tools[0].function.name in {t} }}}}",
              "{{% for x in {t} %}}[{{{{ x }}}}]{{{{ loop.length }}}}{{% endfor %}}",
              "{{% for x in {t} | reverse %}}{{{{ x }}}}{{% endfor %}}",
              "{{{{ {t} | join(',') }}}}{{{{ {t} | length }}}}{{{{ {t} | count }}}}",
              "{{{{ {t} | first }}}}{{{{ {t} | last }}}}{{{{ {t} | list }}}}",
              "{{{{ {t} | tojson }}}}{{{{ {t} | map('upper') | join }}}}",
              "{{{{ {t} | min }}}}{{{{ {t} | sort | join }}}}",
              "{{{{ {t} | unique | join }}}}{{{{ {t} | reverse | join }}}}",
              "{{{{ {t}[1] }}}}{{{{ {t}[-1] }}}}{{{{ {t}[messages | length] }}}}")
    tuples = ("('user', messages[1].role)", "(messages[1].content, 'x', messages[0].content)",
              "('a',)", "('b', 'a', 'b')")
    for shape in shapes:
        for tup in tuples:
            t = shape.format(t=tup)
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2 and chat(t)(msgs, tools=tools) == ref, t
    t = "{{ () | length }}{% for x in () %}x{% endfor %}{{ 'a' in () }}"
    assert chat(t)(msgs) == _reference(t, msgs, False) == "0False"
    for t in ("{{ ('a', 'b') }}", "{{ messages[0].role == ('user',) }}",
              "{{ ('a', 'b') | string }}", "{% set t = ('a', 'b') %}{{ t }}",
              "{{ ('a', 'b')[0:1] | join }}"):
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_for_unpack(chat):
    """A for over a value of the tools or a list (tuple) literal with a
    tuple of names as target: each item unpacked (an array's, a list's,
    a tuple's elements, an object's keys, a string's characters; their
    count not the names': Python's error, also of an item not iterable);
    loop.previtem, nextitem not translated (docs: Statements)."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "bc")]
    tools = [{"type": "function", "function": {"name": "f", "p": [["k", 1], ["l", 2]]}}]
    iters = ("[['x', 1], ['y', 2]]", "[('x', messages[0].role), ('y', 2)]",
             "(('x', 'y'), ['z', messages[1].content])", "['ab', messages[1].content]",
             "[{'p': 1, 'q': 2}]", "tools", "tools[0].function.p", "[]",
             "[['x', 1, 2]]", "[['x']]", "[1]", "['abc']", "[none]")
    shapes = ("{{% for a, b in {i} %}}{{{{ a }}}}-{{{{ b }}}}|{{{{ loop.index }}}}{{% endfor %}}",
              "{{% for a, b in {i} if a != 'y' %}}{{{{ b }}}}{{{{ loop.length }}}}{{% endfor %}}",
              "{{% for a, b in {i} %}}x{{% endfor %}}",
              "{{% for a, a in {i} %}}{{{{ a }}}}{{% endfor %}}")
    for shape in shapes:
        for it in iters:
            t = shape.format(i=it)
            ref = _reference(t, msgs, False, tools=tools)
            assert (ref != -2) == (it in iters[:8]) and chat(t)(msgs, tools=tools) == ref, t
    t = "{% for a, b, c in [[1, 2, 3], 'xyz'] %}{{ c }}{{ b }}{{ a }}{% endfor %}"
    ref = _reference(t, msgs, False)
    assert ref != -2 and chat(t)(msgs) == ref
    # (its rows sorted: Python's order of lists, see test_chat_sort_lists)
    t = "{% for a, b in [['y', 1], ['x', 2], ['x', 1]] | sort %}{{ a }}{{ b }}{% endfor %}"
    assert chat(t)(msgs) == _reference(t, msgs, False) == "x1x2y1"
    for t in ("{% for a, b in [[1, 2]] %}{{ loop.previtem }}{% endfor %}",
              "{% for a, b in [[1, 2]] %}{{ loop.nextitem }}{% endfor %}",
              "{% for a, (b, c) in [[1, [2, 3]]] %}{{ a }}{% endfor %}",
              "{% for a, b in [((1, 2), 3)] %}{{ a }}{% endfor %}"):
        with pytest.raises(UnsupportedError):
            chat(t)

def test_chat_sort_lists(chat):
    """sort of lists (of the tools, list literals; also min, max): Python's
    order of lists, the first elements not == compared (of them a list, a
    dict: the render fails, not translated), else the shorter first; keys
    Python cannot compare: the render fails (docs: Filters)."""
    from test_chat_differential import _reference

    msgs = [("user", "a"), ("assistant", "bc")]
    tools = [{"type": "function", "function": {"p": [["l", 2], ["k", 1], ["k"], ["l", 1, 0]],
                                               "q": [[1, "b"], [True, "a"], [0, "z"]]}}]
    for t in ("{{ tools[0].function.p | sort | tojson }}",
              "{{ tools[0].function.p | sort(reverse=true) | tojson }}",
              "{{ tools[0].function.q | sort | tojson }}",
              "{{ [['b', 1], ['a', 2], ['a', 1], ['a']] | sort | tojson }}",
              "{{ [[messages[1].content, 1], ['b', 0]] | sort | tojson }}",
              "{{ [['B'], ['a']] | sort | tojson }}{{ [[1, 2], [1, 2]] | sort | tojson }}",
              "{{ tools[0].function.p | max | tojson }}{{ tools[0].function.q | min | tojson }}",
              "{{ [[1], ['a']] | sort | tojson }}", "{{ [[1], [none]] | sort | tojson }}",
              "{{ [[1], 1] | sort | tojson }}", "{{ [[], [0]] | sort | tojson }}"):
        ref = _reference(t, msgs, False, tools=tools)
        assert chat(t)(msgs, tools=tools) == ref, t
    t = "{{ [[1], ['a']] | sort | tojson }}"
    assert _reference(t, msgs, False) == -2

def test_chat_split_eq(chat):
    """A split's pieces ==, != a list (a constant, of the tools, another
    split's pieces): Python's, piece by piece (the pieces in scratch, given
    back after); a string, a number, a bool, none, undefined, a message,
    the messages never equal; a partition's (a tuple) never equal to a list
    (docs: Comparisons)."""
    from test_chat_differential import _reference

    msgs = [("user", "a,b,,c"), ("assistant", "a b  c")]
    tools = [{"type": "function", "function": {"l": ["a", "b", "", "c"], "w": ["a", "b", "c"],
                                               "s": "a,b,,c", "n": 1}}]
    lefts = ("messages[0].content.split(',')", "messages[1].content.split()",
             "messages[0].content.rsplit(',', 1)", "messages[0].content.splitlines()",
             "messages[0].content.split(',', 1)", "messages[0].content.partition(',')")
    rights = ("['a', 'b', '', 'c']", "['a', 'b', 'c']", "['a,b,,c']", "[]", "['a', 1]",
              "tools[0].function.l", "tools[0].function.w", "tools[0].function.s",
              "tools[0].function.n", "tools[0].function.nokey", "messages[1].content.split()",
              "messages[0].content.split(',')", "'a,b,,c'", "none", "absent", "1", "true",
              "messages", "messages[0]", "messages[0].content ~ ''", "messages | length")
    for x in lefts:
        for r in rights:
            for op in ("==", "!="):
                for a, b in ((x, r), (r, x)):
                    t = "{{ " + a + " " + op + " " + b + " }}"
                    if "partition" in t and r.endswith(")"):
                        continue  # (a tuple against a split's pieces: below)
                    ref = _reference(t, msgs, False, tools=tools)
                    assert ref != -2 and chat(t)(msgs, tools=tools) == ref, t
    t = "{{ messages[0].content.partition(',') == messages[1].content.partition(' ') }}"
    with pytest.raises(UnsupportedError):
        chat(t)
    # of none Jinja's error; the pieces' list given back after each comparison
    for t in ("{{ messages[0].content.split(',') == ['a'] }}",
              "{{ messages[0].content.split(',') == 1 }}",
              "{{ 'x' != messages[0].content.split(',') }}",
              "{{ messages[0].content.partition(',') == ['a'] }}"):
        assert chat(t)([("user", None)]) == _reference(t, [("user", None)], False) == -2, t
    for t in ("{{ messages[0].content.split(',') | reverse | list == ['c', '', 'b', 'a'] }}",
              "{{ messages[0].content.split(',')[1:] == ['b', '', 'c'] }}",
              "{% set p = messages[0].content.split(',') %}{{ p == tools[0].function.l }}",
              "{% for m in messages %}{{ m.content.split(',') == ['a', 'b', '', 'c'] }}"
              "{% endfor %}"):
        ref = _reference(t, msgs, False, tools=tools)
        assert ref != -2 and chat(t)(msgs, tools=tools) == ref, t
    many = [("user", "a,b,,c")] * 60
    t = ("{% for m in messages %}{{ m.content.split(',') == tools[0].function.l }}"
         "{{ m.content.split(',') != m.content.split(',') }}{% endfor %}")
    assert chat(t)(many, tools=tools, text_cap=4096) == "TrueFalse" * 60


def test_chat_split_in(chat):
    """``x in`` a split's pieces (``not in`` too): Python's in of their list
    (an item equal: of a string the same string, of a number, a bool,
    none never; docs: String methods); of a partition (a tuple) the same;
    of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    msgs_sets = ([("user", "a,b,,c"), ("assistant", " x  y\tz ")],
                 [("user", ""), ("assistant", "l1\nl2\r\n\nl3\n")],
                 [("user", "k: v: w"), ("assistant", "é,😀")])
    pieces = ("m.content.split(',')", "m.content.rsplit(',', 1)", "m.content.split()",
              "m.content.splitlines()", "m.content.partition(':')",
              "m.content.split(',')[1:]")
    lefts = ("'b'", "''", "'x'", "m.role", "'l2'", "':'", "1", "none", "true", "1.5",
             "messages[0].content", "[1]", "{'a': 1}", "['b']")
    for x in pieces:
        t = "{% for m in messages %}["
        for left in lefts:
            t += "{{ " + left + " in " + x + " }}{{ " + left + " not in " + x + " }}"
        t += "]{% endfor %}"
        for msgs in msgs_sets:
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, msgs)
            # (a slice's list in scratch per in: 28 of them per message)
            cap = 65536 if x.endswith("]") else 4096
            assert chat(t)(msgs, text_cap=cap) == ref, (t, msgs)
    t = "{% if 'b' in messages[0].content.split(',') %}y{% else %}n{% endif %}"
    assert chat(t)([("u", "a,b")]) == "y"
    assert chat(t)([("u", "a,c")]) == "n"
    for t in ("{{ 'a' in messages[0].content.split(',') }}",
              "{% set n = none %}{{ 'a' in n.split(',') }}"):
        assert chat(t)([("u", None)]) == -2


def test_chat_expandtabs(chat):
    """expandtabs([tabsize]) of a string (docs: String methods): Python's
    str.expandtabs (a tab: spaces to the next column a multiple of tabsize,
    tabsize <= 0 none; the column in code points from the last \\n, \\r);
    tabsize an int or a bool; of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    msgs_sets = ([("user", "a\tb\t\tc"), ("assistant", "\t")],
                 [("user", "é😀\tx\ny\tz\r\tw"), ("assistant", "")],
                 [("user", "no tab"), ("assistant", "1234567\t8\t")],
                 [("user", "\t\t"), ("assistant", "　\t|")])
    for template in ("{% for m in messages %}[{{ m.content.expandtabs() }}]{% endfor %}",
                     "{% for m in messages %}[{{ m.content.expandtabs(4) }}|"
                     "{{ m.content.expandtabs(1) }}|{{ m.content.expandtabs(0) }}|"
                     "{{ m.content.expandtabs(-3) }}|{{ m.content.expandtabs(true) }}]"
                     "{% endfor %}",
                     "{% for m in messages %}{{ m.content.expandtabs(loop.index * 3) }}"
                     "{{ m.content.expandtabs() | length }}{% endfor %}",
                     "{{ (messages[0].content ~ '\t!').expandtabs(2) }}"
                     "{{ 'ab\tc'.expandtabs() }}{{ 'ab\tc'.expandtabs(3) }}",
                     "{% for m in messages %}{{ m.role.expandtabs().upper() }}{% endfor %}"):
        for msgs in msgs_sets:
            ref = _reference(template, msgs, False)
            assert ref != -2, (template, msgs)
            assert chat(template)(msgs) == ref, (template, msgs)
    # of none, undefined (content None: not set): Jinja's error
    for template, msgs in (("{{ messages[0].content.expandtabs() }}", [("u", None)]),
                           ("{{ messages[0].foo.expandtabs() }}", [("u", "a")])):
        assert _reference(template, msgs, False) == chat(template)(msgs) == -2, template
    # a tabsize never an int (Python's TypeError): Jinja's error
    t = "{{ messages[0].content.expandtabs('2') }}"
    assert _reference(t, [("u", "a")], False) == chat(t)([("u", "a")]) == -2
    # not translated: by keyword
    with pytest.raises(UnsupportedError, match="expandtabs"):
        chat("{{ messages[0].content.expandtabs(tabsize=2) }}")
    # too wide for scratch: the render returns (size_t)-1
    t = "{{ messages[0].content.expandtabs(3000) }}"
    assert chat(t)([("u", "\t")], text_cap=100) == -1
    assert chat(t)([("u", "\t")]) == " " * 3000
    # of a value of the tools (a string's kind at the render)
    t = "{% for t in tools or [] %}{{ t.type.expandtabs(2) }}|{% endfor %}"
    assert "tools not translated" not in generate(_BYTES, chat_template=t)
    tools = [{"type": "fun\tction"}, {"type": "\tx"}, {"type": "a"}]
    ref = _reference(t, [("u", "a")], False, tools=tools)
    assert ref == "fun ction|  x|a|"
    assert chat(t)([("u", "a")], tools=tools) == ref


def test_chat_swapcase(chat):
    """swapcase() of a string (docs: String methods): Python's
    str.swapcase (an Uppercase code point its lower, a capital sigma's
    context too; a Lowercase one its upper; others, titlecase ones too,
    themselves); of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    t = ("{{ messages[0].content.swapcase() }}|{{ (messages[0].content ~ 'X').swapcase() }}|"
         "{{ messages[0].content.swapcase().swapcase() == messages[0].content }}")
    for content in ("aBc 1_d", "", "\u00df\ufb01 \u0130x", "\u01c5 \u01c4\u01c6",
                    "\u24b6\u24d0 \u02b0A", "\u0391\u03a3 \u03a3 a\u03a3\u02b0 \u03c3\u03c2",
                    "\u1f80\u1f88 \u0149"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2, content
        assert chat(t)(msgs) == ref, content
    t = "{{ 'aB\u00df'.swapcase() }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "AbSS"
    t = "{% set s = messages[0].content if messages | length > 1 else none %}{{ s.swapcase() }}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "aB"), ("user", "")]) == "Ab"
    assert _reference("{{ messages[0].nope.swapcase() }}", [("user", "a")], False) == -2
    assert chat("{{ messages[0].nope.swapcase() }}")([("user", "a")]) == -2
    t2 = "{% for t in tools %}{{ t.name.swapcase() }}{% endfor %}"
    assert "tools not translated" not in \
        generate(_BYTES, chat_template=t2)
    # invalid UTF-8: its bytes kept as they are (a lead byte its end cuts
    # off, a continuation byte)
    render = chat("{% for m in messages %}{{ m.content.swapcase() == m.content }}"
                  "{{ m.content.swapcase() | length }}{% endfor %}")
    for content in (b"\xf0", b"1\xe2\x82", b"\xc3", b"\xf0\x9f\x98", b"\x80"):
        assert render([("u", content)]).startswith("True"), content
        assert render([("u", content), ("v", b"aB")]).endswith("False2"), content


def test_chat_casefold(chat):
    """casefold() of a string (docs: String methods): Python's str.casefold
    (Unicode's full case folding of each code point, no context: a final
    sigma too to a small one); of none, undefined Jinja's error."""
    from test_chat_differential import _reference

    t = ("{{ messages[0].content.casefold() }}|{{ (messages[0].content ~ 'X').casefold() }}|"
         "{{ messages[0].content.casefold() == messages[0].content.lower() }}")
    for content in ("aBc 1_d", "", "\u00df\u1e9e\ufb01 \u0130x", "\u01c5 \u01c4\u01c6",
                    "\u24b6 \u0391\u03a3 \u03c2 \u03a3", "\u1f80\u1f88 \u0149 \u13f8\uab70",
                    "\U00010400\U0001e900 \u00b5"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2, content
        assert chat(t)(msgs) == ref, content
    t = "{{ 'Stra\u00dfe \u03a3'.casefold() }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "strasse \u03c3"
    t = "{% set s = messages[0].content if messages | length > 1 else none %}{{ s.casefold() }}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "aB"), ("user", "")]) == "ab"
    assert _reference("{{ messages[0].nope.casefold() }}", [("user", "a")], False) == -2
    assert chat("{{ messages[0].nope.casefold() }}")([("user", "a")]) == -2
    t2 = "{% for t in tools %}{{ t.name.casefold() }}{% endfor %}"
    assert "tools not translated" not in \
        generate(_BYTES, chat_template=t2)
    # invalid UTF-8: its bytes kept as they are (a lead byte its end cuts
    # off, a continuation byte)
    render = chat("{% for m in messages %}{{ m.content.casefold() == m.content }}"
                  "{{ m.content.casefold() | length }}{% endfor %}")
    for content in (b"\xf0", b"1\xe2\x82", b"\xc3", b"\xf0\x9f\x98", b"\x80"):
        assert render([("u", content)]).startswith("True"), content
        assert render([("u", content), ("v", b"aB")]).endswith("False2"), content


def test_chat_str_methods_of_tools_values(chat):
    """A str method of a value of the tools (docs: String methods): of a
    string Python's, of any other value (a list, a dict, a number, a bool,
    none, undefined) Jinja's error; count / index not translated (of a list
    Python's list.count / list.index)."""
    from test_chat_differential import _reference

    tools = [{"s": " a\u00dfB-\u01c5 x\"\u0130 ", "e": "", "w": " \t", "d9": "\u0663",
              "v": ["a", "b"], "o": {"upper": "x", "k": 1}, "i": 3, "b": True, "n": None}]
    methods = ("upper()", "lower()", "capitalize()", "title()", "swapcase()", "casefold()",
               "removeprefix(' a')", "removesuffix(' ')", "find('B')", "rfind('-')",
               "rindex('')", "isspace()", "isalpha()", "isdecimal()", "isdigit()",
               "isnumeric()", "isalnum()", "isascii()", "islower()", "isupper()",
               "istitle()", "join(['1', '2'])")
    fields = ("s", "e", "w", "d9", "v", "o", "i", "b", "n", "zz")
    for m in methods:
        t = "".join("<{{ tools[0].%s.%s }}>" % (f, m) for f in ("s", "e", "w", "d9"))
        ref = _reference(t, [("user", "a")], False, tools=tools)
        assert ref != -2, m
        assert chat(t)([("user", "a")], tools=tools) == ref, m
        for f in fields[4:]:
            t = "{{ tools[0].%s.%s }}" % (f, m)
            assert _reference(t, [("user", "a")], False, tools=tools) == -2, (f, m)
            assert chat(t)([("user", "a")], tools=tools) == -2, (f, m)
    t = ("{% for t in tools %}{{ t.s.upper() }}|{{ t.s.join(t.v) }}|"
         "{{ t.s.lower().strip() }}|{{ t.s.title() == t.s }}{% endfor %}")
    ref = _reference(t, [("user", "a")], False, tools=tools)
    assert ref != -2
    assert chat(t)([("user", "a")], tools=tools) == ref
    for m in ("count('a')", "index('a')"):
        t2 = "{%% for t in tools %%}{{ t.name.%s }}{%% endfor %%}" % m
        assert f"tools not translated: method {m[:5]} of a value of the tools" \
            in generate(_BYTES, chat_template=t2)


def test_chat_str_case_predicates(chat):
    """islower / isupper / istitle (docs: String methods): Python's (cased
    code points: Lowercase, Uppercase, titlecase Lt; Unicode of the oracle's
    Python), of a string without a cased one false; of none, undefined
    Jinja's error."""
    from test_chat_differential import _reference

    names = ("islower", "isupper", "istitle")
    t = ",".join("{{ messages[0].content.%s() }}" % m for m in names)
    for content in ("", "abc", "ABC", "Abc", "aBc", "Abc Def", "Abc dEf", "1a", "1A", "A1b",
                    "\u01c5abc", "\u01c4\u01c6", "\u02b0", "\u00aa", "\u2160", "\u2170",
                    "ss \u00df", "\u03a3\u03c3", "Hello, World!", "123", "a\U0001d41a",
                    "\U0001d400\U0001d41a", "\u24b6\u24d0", "\u0130i"):
        msgs = [("user", content)]
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, content
    for m in names:
        t = ("{% set s = messages[0].content if messages | length > 1 else none %}{{ s.M() }}"
             .replace("M", m))
        assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
        assert chat(t)([("user", "Ab"), ("user", "")]) == str(getattr("Ab", m)())
        t = "{% for t in tools %}{{ t.name.M() }}{% endfor %}".replace("M", m)
        assert "tools not translated" not in \
            generate(_BYTES, chat_template=t)
    t = "{{ 'Ab Cd'.istitle() }}{{ 'ab'.islower() }}{{ '1'.isupper() }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) \
        == "TrueTrueFalse"


def test_chat_str_split_whitespace(chat):
    """split() / split(None) / split(maxsplit=m) (docs: String methods):
    Python's split of whitespace (str.isspace), runs of it one separator,
    none at the ends, no pieces of a string of whitespace; at most m split
    off, the last the rest (its whitespace before skipped).  Indexed (out
    of range undefined), first / last, length, in a for; of none,
    undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    for t in ("{% for p in M.split() %}<{{ p }}>{{ loop.length }}{% endfor %}|"
              "{{ M.split() | length }}|{{ M.split()[0] is defined }}|{{ M.split()[-1] }}",
              *("{{ M.split()[K] }};{{ M.split(None, 1)[K] }};{{ M.split(maxsplit=0)[K] }};"
                "{{ M.split(None, -1)[K] }};{{ M.split()[K] is defined }}".replace("K", k)
                for k in ("0", "1", "2", "-1", "-2", "-3")),
              "{% for p in M.split(None, 1) %}[{{ p }}]{% endfor %}{{ M.split(None, 2) | length }}"
              "{{ M.split(maxsplit=0) | length }}{{ M.split() | first }}{{ M.split() | last }}",
              "{% set w = M.split() %}{{ w | length }}{% for p in w %}{{ p }}.{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "   ", "a", " a b  c ", "a\tb\nc\u3000d\u0085e", "x  y",
                        "\u00e4 \U0001f600\u2003z ", "\x1cA\x1fB"):
            msgs = [("user", content)]
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, content)
            assert chat(t)(msgs) == ref, (t, content)
    t = "{% set s = M if messages | length > 1 else none %}{{ s.split()[0] }}".replace("M", c)
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", " b c"), ("user", "")]) == "b"
    t = "{{ ' a  b '.split()[1] }}{{ ' a  b '.split(None, 0)[0] }}{{ ''.split() | length }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "ba  b 0"


def test_chat_str_rsplit(chat):
    """rsplit(sep[, maxsplit]) / rsplit() (docs: String methods): Python's
    split from the right: the separators found right to left (not
    overlapping: "aaa".rsplit("aa") is ['a', '']), at most m split off from
    the end, the first the rest (of whitespace: its whitespace before kept).
    Indexed, first / last, length, in a for; of none, undefined Jinja's
    error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    for t in ("{% for p in M.rsplit('aa') %}<{{ p }}>{{ loop.length }}{% endfor %}|"
              "{% for p in M.rsplit('aa', 1) %}[{{ p }}]{% endfor %}|"
              "{% for p in M.rsplit(None, 1) %}({{ p }}){% endfor %}|"
              "{% for p in M.rsplit() %}{{ p }},{% endfor %}",
              *("{{ M.rsplit('aa')[K] }};{{ M.rsplit('aa', 1)[K] }};{{ M.rsplit(',', 2)[K] }};"
                "{{ M.rsplit()[K] }};{{ M.rsplit(None, 1)[K] }};{{ M.rsplit(maxsplit=0)[K] }};"
                "{{ M.rsplit(',')[K] is defined }}".replace("K", k)
                for k in ("0", "1", "2", "-1", "-2", "-3")),
              "{{ M.rsplit('aa') | length }}{{ M.rsplit(',', 1) | length }}"
              "{{ M.rsplit(None, 2) | length }}{{ M.rsplit(maxsplit=0) | length }}"
              "{{ M.rsplit(',', -1) | first }}{{ M.rsplit('aa', 1) | last }}"
              "{{ M.rsplit() | first }}",
              "{% set w = M.rsplit(None, 1) %}{{ w | length }}"
              "{% for p in w %}{{ p }}.{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "   ", "a", "aaa", "aaaaa", "xaaay aa", " a b  c ", "a,b,,c",
                        ",a,", "a\tb\nc\u3000d\u0085e ", "\u00e4 aa\U0001f600\u2003z,"):
            msgs = [("user", content)]
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, content)
            assert chat(t)(msgs) == ref, (t, content)
    for t in ("{% for p in M.rsplit('aa') %}{{ loop.length }}{% endfor %}",  # (p not read)
              "{% for p in M.rsplit(None, 1) %}x{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "aaa", " a b c"):
            assert chat(t)([("user", content)]) == _reference(t, [("user", content)], False)
    t = "{% set s = M if messages | length > 1 else none %}{{ s.rsplit(',')[0] }}".replace("M", c)
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "b,c"), ("user", "")]) == "b"
    t = "{{ ' a  b '.rsplit(None, 1)[0] }}{{ 'aaa'.rsplit('aa')[0] }}{{ ''.rsplit() | length }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == " aa0"


def test_chat_str_splitlines(chat):
    """splitlines() / splitlines(keepends) (docs: String methods): Python's
    lines (at \\n, \\r, \\r\\n, \\v, \\f, \\x1c-\\x1e, \\x85, U+2028,
    U+2029; none after the last break; of "" none), their breaks kept if
    keepends.  Indexed, first / last, length, in a for; of none, undefined
    Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    for t in ("{% for p in M.splitlines() %}<{{ p }}>{{ loop.length }}{% endfor %}|"
              "{% for p in M.splitlines(True) %}[{{ p }}]{% endfor %}|"
              "{% for p in M.splitlines(keepends=False) %}{{ loop.index }}{% endfor %}",
              *("{{ M.splitlines()[K] }};{{ M.splitlines(True)[K] }};"
                "{{ M.splitlines()[K] is defined }}".replace("K", k)
                for k in ("0", "1", "2", "-1", "-2", "-3")),
              "{{ M.splitlines() | length }}{{ M.splitlines(1) | length }}"
              "{{ M.splitlines() | first }}{{ M.splitlines(True) | last }}",
              "{% set w = M.splitlines() %}{{ w | length }}"
              "{% for p in w %}{{ p }}.{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "a", "\n", "a\nb", "a\r\nb\r\n", "\r\r\n\n", "a\rb\x0bc\x0cd",
                        "\x1c\x1d\x1ex\x1f", "\u00e4\x85\u2028b\u2029\u2027 \t\n\n"):
            msgs = [("user", content)]
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, content)
            assert chat(t)(msgs) == ref, (t, content)
    t = "{% set s = M if messages | length > 1 else none %}{{ s.splitlines()[0] }}"
    t = t.replace("M", c)
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "b\nc"), ("user", "")]) == "b"
    t = "{{ 'a\\nb\\r\\n'.splitlines(True)[1] }}{{ ''.splitlines() | length }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "b\r\n0"


def test_chat_str_partition(chat):
    """partition(sep) / rpartition(sep) (docs: String methods): Python's
    (head, sep, tail) at the first (last) separator; none found: (s, '', '')
    / ('', '', s).  Indexed, first / last, length, in a for; of none,
    undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    for t in ("{% for p in M.partition('aa') %}<{{ p }}>{{ loop.length }}{% endfor %}|"
              "{% for p in M.rpartition('aa') %}[{{ p }}]{% endfor %}|"
              "{% for p in M.rpartition(',') %}{{ loop.index }}{% endfor %}",
              *("{{ M.partition('aa')[K] }};{{ M.rpartition('aa')[K] }};"
                "{{ M.partition(',')[K] }};{{ M.rpartition(',')[K] is defined }}".replace("K", k)
                for k in ("0", "1", "2", "3", "-1", "-2", "-3", "-4")),
              "{{ M.partition(',') | length }}{{ M.rpartition(',') | first }}"
              "{{ M.partition(',') | last }}",
              "{% set w = M.rpartition(',') %}{{ w | length }}"
              "{% for p in w %}{{ p }}.{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "a", "aa", "aaa", "xaaay aa", "a,b,,c", ",", "\u00e4,\U0001f600,"):
            msgs = [("user", content)]
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, content)
            assert chat(t)(msgs) == ref, (t, content)
    t = "{% set s = M if messages | length > 1 else none %}{{ s.partition(',')[0] }}"
    t = t.replace("M", c)
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "b,c"), ("user", "")]) == "b"
    t = "{{ 'a,b,c'.rpartition(',')[0] }}{{ 'abc'.partition(',')[0] }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == "a,babc"


def test_chat_str_pad(chat):
    """ljust / rjust / center(width[, fillchar]) and zfill(width) (docs:
    String methods): Python's padding to width code points (none if the
    string is as long; center's extra one left if both the margin and the
    width are odd; zfill's zeros after a leading sign).  Width an int (a
    bool, loop.index, a length), fillchar a constant code point; of none,
    undefined Jinja's error."""
    from test_chat_differential import _reference

    c = "messages[0].content"
    for t in ("<{{ M.ljust(6) }}|{{ M.rjust(6, '*') }}|{{ M.center(7, '\u00e4') }}|"
              "{{ M.center(6) }}|{{ M.zfill(5) }}|{{ M.ljust(0) }}|{{ M.rjust(-3) }}|"
              "{{ M.center(True) }}|{{ M.zfill(M | length + 2) }}>",
              "{% for m in messages %}[{{ m.content.center(loop.index * 3, '-') }}]"
              "[{{ m.role.rjust(loop.index + 7) }}]{% endfor %}"):
        t = t.replace("M", c)
        for content in ("", "a", "ab", "abc", "-1", "+12", "1-", "\u00e4\U0001f600", "-",
                        "abcdefgh"):
            msgs = [("user", content), ("assistant", "xy")]
            ref = _reference(t, msgs, False)
            assert ref != -2, (t, content)
            assert chat(t)(msgs) == ref, (t, content)
    t = "{% set s = M if messages | length > 1 else none %}{{ s.zfill(3) }}".replace("M", c)
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    assert chat(t)([("user", "7"), ("user", "")]) == "007"
    t = "{{ '-5'.zfill(4) }}{{ 'ab'.center(5, '.') }}{{ 'x'.ljust(3, '\u00e4') }}"
    want = "-005..ab.x\u00e4\u00e4"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == want


def test_chat_keys_views_without_scratch(chat):
    # in, length of x.keys() / x.values() read the object itself: in a for
    # over the messages no scratch per test (the text buffer would not hold
    # a list of the keys per message).
    from test_chat_differential import _reference
    tools = [{"o": {f"k{i}": i for i in range(40)}}]
    template = ("{% for m in messages %}{{ 'k3' in tools[0].o.keys() }}"
                "{{ m.role not in tools[0].o.keys() }}{{ tools[0].o.values() | length }}"
                "{{ tools[0].o.keys() | length }}{% endfor %}")
    msgs = [("user", "hi")] * 60
    assert chat(template)(msgs, tools=tools) == _reference(template, msgs, False, tools=tools)


def test_chat_mul_of_ints(chat):
    # a * b of ints (a count, loop.index, a value of the tools: Python's int
    # of an int, a bool; beyond 32 bits, of another value the render fails).
    from test_chat_differential import _reference
    tools = [{"n": 3, "b": True, "m": -7, "big": 65536, "s": "ab", "z": None}]
    for template in ("{{ tools[0].n * 2 }}{{ 2 * tools[0].n }}{{ tools[0].n * tools[0].m }}"
                     "{{ tools[0].b * 5 }}{{ (tools[0].n * 2) is number }}",
                     "{{ tools | length * 4 }}{% for m in messages %}{{ loop.index * -3 }},"
                     "{{ (messages | length) * loop.index0 * 1000 }};{% endfor %}",
                     "{{ tools[0].z * 2 }}",
                     "{{ tools[0].big * 32767 }}{{ tools[0].m * tools[0].big * 4096 }}"):
        for t in (tools, None):
            msgs = [("user", "hi"), ("assistant", "yo")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)
    # beyond 32 bits; of a string (Python's repetition): not translated
    for template in ("{{ tools[0].big * tools[0].big }}", "{{ tools[0].big * -32768 * 2 }}",
                     "{{ tools[0].s * 2 }}"):
        assert chat(template)([("user", "hi")], tools=tools) == -2


def test_chat_arithmetic_of_bools(chat):
    # A bool in int arithmetic (+, -, *, %, unary -): Python's int 1 / 0.
    from test_chat_differential import _reference
    for template in ("{% for m in messages %}{{ loop.first * 10 }}{{ loop.last + 1 }}"
                     "{{ 2 - loop.first }}{{ -loop.last }}{{ loop.first % 2 }},{% endfor %}",
                     "{{ (messages | length > 1) * 3 }}{{ true + 1 }}{{ false - true }}"
                     "{{ (messages[0].role == 'user') + (messages[1].role == 'user') }}",
                     "{{ 7 % (messages | length > 5) }}",
                     "{% set ns = namespace(n=0, f=0) %}{% for m in messages %}"
                     "{% set ns.n = ns.n + (m.role == 'user') %}"
                     "{% set ns.f = ns.f + loop.first * 2 %}"
                     "{% endfor %}{{ ns.n }},{{ ns.f }}"):
        msgs = [("user", "hi"), ("assistant", "yo"), ("user", "x")]
        assert chat(template)(msgs) == _reference(template, msgs, False), template
    tools = [{"n": 5, "b": False}]
    template = ("{% for m in messages %}{{ loop.first + tools[0].n }}{{ tools[0].n - loop.last }}"
                "{{ loop.first * tools[0].n }}{{ loop.last + tools[0].b }},{% endfor %}")
    for t in (tools, None):
        msgs = [("user", "hi"), ("assistant", "yo")]
        assert chat(template)(msgs, tools=t) == _reference(template, msgs, False, tools=t), t


def test_chat_in_of_int(chat):
    # An int, a bool in a value (a list, an array: an item equal by value,
    # 1 == True == 1.0; an object, a dict: no key; a string: Python's error).
    from test_chat_differential import _reference
    tools = [{"l": [1, 2, "3", True, 1.0, None], "o": {"1": 2}, "s": "a1", "e": []}]
    for template in ("{{ 1 in tools[0].l }}{{ 3 in tools[0].l }}{{ 0 in tools[0].l }}"
                     "{{ 1 not in tools[0].l }}{{ 5 not in tools[0].e }}",
                     "{% for m in messages %}{{ loop.index in tools[0].l }}"
                     "{{ loop.first in tools[0].l }}{{ (loop.index * 2) in tools[0].l }}"
                     "{% endfor %}",
                     "{{ true in tools[0].l }}{{ false in tools[0].l }}{{ 1 in tools[0].o }}",
                     "{% set d = {'a': 1, 'b': 'x'} %}{% for m in messages %}"
                     "{{ loop.index in d.values() }}{{ loop.index in d }}{% endfor %}",
                     "{% if messages | length > 1 %}{% set q = 1 %}{% endif %}"
                     "{% if messages | length > 5 %}{% set r = 2 %}{% endif %}"
                     "{{ q in tools[0].l }}{{ r in tools[0].l }}{{ r in tools[0].e }}",
                     "{{ 1 in tools[0].s }}"):
        for t in (tools, None):
            msgs = [("user", "hi"), ("assistant", "yo")]
            assert chat(template)(msgs, tools=t) == _reference(
                template, msgs, False, tools=t), (template, t)


def test_chat_in_of_int_without_scratch(chat):
    # An int known at the render in a value: compared by value, in no
    # scratch (a for over many messages fits the text buffer).
    from test_chat_differential import _reference
    tools = [{"l": [1, 2.0, "3", True, None, [4]]}]
    template = "{% for m in messages %}{{ loop.index in tools[0].l }}{% endfor %}"
    msgs = [("user", "x")] * 3000
    assert chat(template)(msgs, max_msgs=4096, cap=20000, text_cap=20000,
                          tools=tools) == _reference(
        template, msgs, False, tools=tools)


def test_chat_loop_previtem_nextitem(chat):
    # loop.previtem / loop.nextitem of a for over the messages: the message
    # before / after (of a slice, reversed, a for ... if: the items it
    # passes); at the first / last undefined (its fields Jinja's error).
    from test_chat_differential import _reference
    for template in ("{% for m in messages %}"
                     "{% if loop.previtem and loop.previtem.role != 'tool' %}"
                     "[{{ loop.previtem.role }}]{% endif %}{{ m.role }}"
                     "{% if loop.nextitem is defined %}>{{ loop.nextitem.content }}{% endif %},"
                     "{% endfor %}",
                     "{% for m in messages[1:] %}{{ loop.previtem.role | default('-') }}"
                     "{{ loop.nextitem.role | default('+') }};{% endfor %}",
                     "{% for m in messages[::-1] %}{{ loop.previtem.content | d('-') }}"
                     "{{ loop.nextitem.content | d('+') }};{% endfor %}",
                     "{% for m in messages if m.role != 'tool' %}"
                     "{{ loop.previtem.content | d('-') }}{{ m.content }};{% endfor %}",
                     "{% for m in messages %}{% for k in messages %}"
                     "{{ loop.previtem.role | d('.') }}"
                     "{% endfor %}{{ loop.previtem is undefined }}{% endfor %}",
                     "{% for m in messages %}{{ loop.previtem.role }}{% endfor %}",
                     "{% for m in messages[::-1] if m.role != 'tool' %}"
                     "{% if loop.previtem is defined %}{{ loop.previtem.content }}{% endif %}"
                     "{% if m.role == 'assistant' %}{% break %}{% endif %}{% endfor %}",
                     "{% for m in messages if m.role != 'tool' %}"
                     "{% for k in messages if k.role == 'tool' %}"
                     "{% if loop.previtem is defined %}{{ loop.previtem.content }}{% endif %}"
                     "{% endfor %}{% if loop.previtem is defined %}<{{ loop.previtem.content }}>"
                     "{% endif %}{% endfor %}"):
        for msgs in ([("user", "a"), ("assistant", "b"), ("tool", "c"), ("tool", "d"),
                      ("user", "e")], [("user", "x")]):
            assert chat(template)(msgs) == _reference(template, msgs, False), (template, msgs)


def test_chat_for_else(chat):
    """for ... else (docs: Statements): the else block where no iteration
    reached the end of the body (Jinja's iteration indicator: a break, a
    continue skip it; no items, none passing the test); over the messages,
    a list, undefined, the tools, a string, a split's pieces, a range,
    items(); nested, in a macro, with set in either block."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}]
    for template in ("{% for m in messages %}{{ m.role }}{% else %}none{% endfor %}",
                     "{% for m in messages if m.role == 'tool' %}{{ m.role }}{% else %}"
                     "none{% endfor %}",
                     "{% for x in [1, 2] %}{{ x }}{% else %}E{% endfor %}",
                     "{% for x in [] %}{{ x }}{% else %}E{% endfor %}",
                     "{% for x in zz %}{{ x }}{% else %}E{% endfor %}",
                     "{% for t in tools %}{{ t.type }}{% else %}E{% endfor %}",
                     "{% for t in tools if t.type == 'q' %}{{ t.type }}{% else %}E{% endfor %}",
                     "{% for c in messages[0].content %}{{ c }}{% else %}E{% endfor %}",
                     "{% for c in messages[0].content.split(',') if c %}{{ c }}{% else %}E"
                     "{% endfor %}",
                     "{% for i in range(messages | length - 1) %}{{ i }}{% else %}E{% endfor %}",
                     "{% for k, v in tools[0].items() %}{{ k }}{% else %}E{% endfor %}",
                     "{% for m in messages %}{% if loop.first %}{% break %}{% endif %}"
                     "{{ m.role }}{% else %}E{% endfor %}",
                     "{% for m in messages %}{% if m.role == 'user' %}{% continue %}{% endif %}"
                     "{{ m.role }}{% else %}E{% endfor %}",
                     "{% for m in messages %}{% for k in messages if k.role == 'x' %}{{ k.role }}"
                     "{% else %}[{{ m.role }}{{ loop is defined }}]{% endfor %}{% else %}N"
                     "{% endfor %}",
                     "{% set a = 1 %}{% for m in messages if m.role == 'x' %}{% set a = 3 %}"
                     "{% else %}{% set a = 2 %}{{ a }}{% endfor %}{{ a }}",
                     "{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + 1 %}"
                     "{% else %}{% set ns.n = 9 %}{% endfor %}{{ ns.n }}",
                     "{% macro f(xs) %}{% for x in xs %}{{ x.role }}{% else %}-{% endfor %}"
                     "{% endmacro %}{{ f(messages) }}{{ f(messages[5:]) }}",
                     "{% for m in messages | reverse %}{{ m.role }}{% else %}E{% endfor %}",
                     "{% set a = 'o' %}{% for m in messages %}{% for k in [] %}{% else %}"
                     "{{ a }}{% set a = m.role %}{{ a }};{% endfor %}{{ a }}{% endfor %}{{ a }}",
                     "{% for m in messages %}{% set a = m.role %}"
                     "{% for k in m.content if k == 'q' %}{% else %}{{ a }}{% set a = 'e' %}"
                     "{{ a }}{% endfor %}{{ a }}{% endfor %}",
                     "{% macro g() %}G{% endmacro %}{% for x in [] %}{% else %}{% set g = 1 %}"
                     "{{ g }}{% endfor %}{{ g() }}"):
        for msgs in ([("user", "a,b"), ("assistant", "b")], [("user", "")]):
            for tl in (tools, [], None):
                ref = _reference(template, msgs, False, tools=tl)
                assert chat(template)(msgs, tools=tl) == ref, (template, msgs, tl)
    t = ("{% for m in messages %}{{ m.role }}{% for c in m.tool_calls | d([]) %}"
         "{% for k, v in c.function.arguments.items() %}{{ k }}{% else %}-{% endfor %}"
         "{% endfor %}{% endfor %}")
    for msgs in ([("u", "a")], [("a", None, {"tool_calls": [{"function": {"arguments": {"x": 1}}},
                                                           {"function": {"arguments": {}}}]})]):
        ref = _reference(t, msgs, False)
        assert ref != -2
        assert chat(t)(msgs) == ref, msgs
    # a macro read as a value before its set in the else, a macro defined in
    # it (as in a for body): not translated
    for t in ("{% macro g() %}G{% endmacro %}{% for x in [] %}{% else %}{{ g }}"
              "{% set g = 1 %}{% endfor %}",
              "{% for x in [] %}{% else %}{% macro g() %}g{% endmacro %}{{ g() }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="macro g"):
            chat(t)


def test_chat_loop_cycle(chat):
    """loop.cycle(a, ...) (docs: Statements): its argument at loop.index0
    modulo their count, all of them evaluated (Jinja's call: an argument's
    error fails also where another is taken); of a for over the messages, a
    for ... if, a list, the tools, nested, in a macro; with no arguments,
    keywords: not translated."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}, "s"]
    for template in ("{% for m in messages %}{{ loop.cycle('x', 'y') }}{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle('a', m.role, 3, none) }}|"
                     "{% endfor %}",
                     "{% for m in messages if m.role != 'tool' %}"
                     "{{ loop.cycle('<', '>') ~ m.content }}{% endfor %}",
                     "{% for m in messages %}{% for k in [1, 2, 3] %}"
                     "{{ loop.cycle(k, m.role[0]) }}{% endfor %};{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle(m.content) }}{% endfor %}",
                     "{% for m in messages %}{% if loop.cycle(true, false) %}{{ m.role }}"
                     "{% endif %}{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle('o', m.foo.bar) }}{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle(m.content.foo.bar, 'e') }}"
                     "{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle('o', m.foo.bar ~ 'x') }}{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle(m.role ~ 'x', m.content) }}{% endfor %}",
                     "{% for m in messages %}{{ loop.cycle('o', m.content ~ m.foo.bar) }}"
                     "{% endfor %}",
                     "{% macro f(xs) %}{% for x in xs %}{{ loop.cycle('-', '+') }}{{ x.role }}"
                     "{% endfor %}{% endmacro %}{{ f(messages) }}",
                     "{% for m in messages | reverse %}{% set c = loop.cycle(1, 2) %}"
                     "{{ c * 2 }}{% endfor %}"):
        for msgs in ([("user", "a"), ("assistant", "b"), ("tool", "c"), ("user", "e")],
                     [("user", "x")]):
            ref = _reference(template, msgs, False)
            assert chat(template)(msgs) == ref, (template, msgs)
    t = "{% for t in tools %}{{ loop.cycle('[', t.type, ']') }}{% endfor %}"
    for tl in (tools, [], None):
        ref = _reference(t, [("user", "a")], False, tools=tl)
        assert ref != -2 or tl is None
        assert chat(t)([("user", "a")], tools=tl) == ref, tl
    for t in ("{% for m in messages %}{{ loop.cycle() }}{% endfor %}",
              "{% for m in messages %}{{ loop.cycle('a', b='c') }}{% endfor %}",
              "{% for m in messages %}{{ loop.cycle(*['a']) }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="cycle"):
            chat(t)


def test_chat_for_reverse_filter(chat):
    """for x in X | reverse (docs: Filters): of the messages (a slice of
    them too), a list: its items last to first, as X[::-1] (loop variables,
    a test, a break too); of undefined no items; of none Python's error; of
    a string, a value of the tools see test_chat_for_reverse_value; | reverse
    elsewhere not translated."""
    from test_chat_differential import _reference

    for template in ("{% for m in messages | reverse %}{{ loop.index }}{{ m.role }}:"
                     "{{ m.content }}{{ loop.last }};{% endfor %}",
                     "{% for m in messages[1:] | reverse %}{{ m.role }}"
                     "{{ loop.previtem is defined }}{{ loop.revindex }};{% endfor %}",
                     "{% for m in messages | reverse if m.role != 'tool' %}{{ m.content }}"
                     "{% if m.role == 'assistant' %}{% break %}{% endif %}{% endfor %}",
                     "{% set ns = namespace(s='') %}{% for m in messages | reverse %}"
                     "{% set ns.s = ns.s + m.role[0] %}{% endfor %}{{ ns.s }}",
                     "{% for x in [1, 'a', none] | reverse %}{{ x }}{{ loop.length }},"
                     "{% endfor %}",
                     "{% for x in zz | reverse %}{{ x }}{% endfor %}|"
                     "{% for m in messages %}{% for k in messages | reverse %}{{ k.role[0] }}"
                     "{% endfor %};{% endfor %}"):
        for msgs in ([("user", "a"), ("assistant", "b"), ("tool", "c"), ("user", "e")],
                     [("user", "x")]):
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert chat(template)(msgs) == ref, (template, msgs)
    for template in ("{{ messages | reverse | length }}", "{{ (messages | reverse)[0] }}"):
        with pytest.raises(UnsupportedError, match="reverse"):
            chat(template)
    # of none: Python's error (list(None))
    t = "{% set n = none %}{% for x in n | reverse %}{{ x }}{% endfor %}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2
    # of an undefined whose evaluation fails (an attribute of undefined, of
    # none): Jinja's error, not no items
    for t in ("{% for x in messages[0].foo.bar | reverse %}{{ x }}{% endfor %}Z",
              "{% for x in messages[0].content.foo | reverse %}{{ x }}{% endfor %}Z",
              "{% for m in messages | reverse %}{% for y in m.foo.z | reverse %}{{ y }}"
              "{% endfor %}{% endfor %}Z"):
        for msgs in ([("user", None), ("assistant", "b")], [("user", "x")]):
            assert _reference(t, msgs, False) == chat(t)(msgs), (t, msgs)
        assert _reference(t, [("user", None)], False) == -2
    t = "{% for t in tools | reverse %}{{ t.type }}{% endfor %}"
    assert _reference(t, [("user", "a")], False) == chat(t)([("user", "a")]) == -2


def test_chat_for_reverse_value(chat):
    """for x in X | reverse of a value of the tools (maybe undefined, none):
    Jinja's reversed of Python's list of it (an array's elements, an
    object's keys, a string's characters, last to first; of undefined no
    items; of none, a number, a bool Python's error); of a template's string
    (maybe none) its code points last to first (docs: Filters)."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "fé🙂", "n": 3, "b": True, "z": None,
                                               "p": [["k", 1], ["l", 2]],
                                               "o": {"x": 1, "y": 2, "a": 3}, "e": []}}]
    msgs = [("user", "añ🙂b"), ("assistant", "")]
    for x in ("tools", "tools[0].function.p", "tools[0].function.o", "tools[0].function.name",
              "tools[0].function.e", "tools[0].function.n", "tools[0].function.b",
              "tools[0].function.z", "tools[0].function.q", "tools[0]", "tools[3]",
              "messages[0].content", "messages[1].content", "(messages[0].role ~ 'x')"):
        for t in ("{{% for v in {x} | reverse %}}[{{{{ v | tojson }}}}]{{{{ loop.index }}}}"
                  "{{{{ loop.last }}}}{{% endfor %}}",
                  "{{% for v in {x} | reverse if v != 'l' %}}{{{{ v | tojson }}}}"
                  "{{{{ loop.length }}}}{{% endfor %}}",
                  # (the operand of a filter iterating it: the same items)
                  "{{{{ {x} | reverse | join(',') }}}}|{{{{ {x} | reverse | list | length }}}}",
                  "{{% for v in {x} | reverse | list %}}{{{{ v | tojson }}}}{{% endfor %}}"):
            t = t.format(x=x)
            for tl in (tools, None):
                ref = _reference(t, msgs, False, tools=tl)
                fails = x[-2:] in (".n", ".b", ".z")  # (a number, a bool, none)
                assert tl is None or (ref != -2) != fails, (t, tl)
                assert chat(t)(msgs, tools=tl) == ref, (t, tl)
    t = "{% for k in tools[0].function.o | reverse %}{{ k }}{% endfor %}"
    assert chat(t)(msgs, tools=tools) == _reference(t, msgs, False, tools=tools) == "ayx"
    t = "{% for c in messages[0].content | reverse %}{{ c }},{% endfor %}"
    assert chat(t)(msgs) == _reference(t, msgs, False) == "b,🙂,ñ,a,"


def test_chat_reverse_filter_of_str(chat):
    from test_chat_differential import _reference
    # x | reverse outside a for's iterable: of a string its code points last
    # to first (Jinja's value[::-1]); of none Jinja's error; of anything else
    # (a list, undefined: Jinja's reversed iterator, its repr) not translated.
    msgs_sets = ([("user", "aé€😀"), ("assistant", "xy")], [("user", "")],
                 [("system", "abc"), ("user", None)], [("user", None)])
    for template in ("{{ messages[0].content | reverse }}|",
                     "{{ (messages[0].role + messages[-1].role) | reverse }}",
                     "{{ messages[0].role | reverse | upper }}{{ messages[0].role | reverse"
                     " | length }}{{ messages[0].role | reverse | first }}",
                     "{% set s = 'abc' %}{{ s | reverse }}{{ 'xé' | reverse }}",
                     "{{ (messages[0].role | reverse) == messages[0].role }}",
                     "{% for m in messages %}{{ m.role | reverse }}{% endfor %}",
                     "{% for m in messages %}{% if m.content is string %}{{ m.content"
                     " | reverse }}{% endif %}{% endfor %}"):
        for msgs in msgs_sets:  # (content None: not set, undefined)
            ref = _reference(template, msgs, False)
            if isinstance(ref, str) and "reversed object" in ref:  # (see below)
                ref = -2
            assert chat(template)(msgs) == ref, (template, msgs)
        assert _reference(template, msgs_sets[0], False) != -2, template
    t = "{% set x = messages[0].content if messages[0].content else none %}{{ x | reverse }}"
    assert _reference(t, [("user", "")], False) == chat(t)([("user", "")]) == -2
    assert _reference(t, [("user", "ab")], False) == chat(t)([("user", "ab")]) == "ba"
    t = "{{ messages[0].content | reverse | reverse }}"
    assert _reference(t, [("user", "aé😀")], False) == chat(t)([("user", "aé😀")]) == "aé😀"
    assert _reference(t, [("user", None)], False) == "[]"  # (of undefined: see below)
    assert chat(t)([("user", None)]) == -2
    # invalid UTF-8: its bytes kept, as code points a lead byte with the
    # continuation bytes after it (continuation bytes first: one of their own)
    render = chat("{{ messages[0].content | reverse == messages[1].content }}")
    for content, expected in ((b"\x80a", b"a\x80"), (b"\x80\x80", b"\x80\x80"),
                              (b"1\xe2\x82", b"\xe2\x821"), (b"\xc3", b"\xc3"),
                              (b"a\xf0\x9f\x98b", b"b\xf0\x9f\x98a"), (b"a\x80b", b"ba\x80"),
                              (b"\x80", b"\x80"), (b"\x80\x80a\xc3", b"\xc3a\x80\x80")):
        assert render([("u", content), ("v", expected)]) == "True", content
    t = "{% set n = none %}{{ n | reverse }}"
    assert _reference(t, [("user", "")], False) == chat(t)([("user", "")]) == -2
    # of undefined (maybe): Jinja's reversed iterator, its address: the render fails
    t = "{% set x = messages[0].content if messages[0].content else foo %}{{ x | reverse }}"
    assert chat(t)([("user", "ab")]) == _reference(t, [("user", "ab")], False) == "ba"
    assert "reversed object" in _reference(t, [("user", "")], False)
    assert chat(t)([("user", "")]) == -2
    for template in ("{{ messages | reverse }}", "{{ foo | reverse }}",
                     "{{ messages[0].role | reverse(1) }}"):
        with pytest.raises(UnsupportedError, match="reverse"):
            chat(template)


def test_chat_reverse_tools_value(chat):
    """x | reverse (not iterated) of a value of the tools where Jinja takes
    its str (output, ~): of a string its code points last to first; of
    anything else (a list, an object: Jinja's reversed iterator, its
    address; a number, none, undefined: Python's error) the render fails.
    Elsewhere (the iterator used: a test, in, reversed again, set and
    iterated, a filter of it) the tools refused."""
    from test_chat_differential import _reference
    tools = [{"s": "a b c", "u": "\u00e4\u00f6\U0001f600", "e": "", "q": 'x"y\\z\n\u00e9',
              "n": 12, "f": 1.5, "b": True, "z": None, "l": [1, 2, 3], "d": {"x": 1}}]
    msgs = [("user", "a")]
    for t in ("{{ tools[0].s | reverse }}", "{{ tools[0].u | reverse }}",
              "{{ tools[0].e | reverse }}|", "{{ (tools[0].s | reverse) ~ '!' }}",
              "{{ '<' ~ tools[0].u | reverse ~ '>' }}",
              "{% for t in tools %}{{ t.s | reverse }}{% endfor %}",
              "{{ (tools[0].s if tools else messages[0].role) | reverse }}",
              "{{ tools[0].q | reverse }}"):
        ref = _reference(t, msgs, False, tools=tools)
        assert ref != -2 and chat(t)(msgs, tools=tools) == ref, t
    for k in ("n", "f", "b", "z", "l", "d", "nope"):
        t = "{{ tools[0].%s | reverse }}" % k
        ref = _reference(t, msgs, False, tools=tools)  # (of a list, a dict: its address)
        assert ref == -2 or "reverse" in ref and "object at 0x" in ref, k
        assert chat(t)(msgs, tools=tools) == -2, k
    # the iterator used (not its str): the tools refused
    for t in ("{% if tools[0].l | reverse %}y{% endif %}",
              "{{ tools[0].l | reverse | reverse }}",
              "{% set r = tools[0].l | reverse %}{% for x in r %}{{ x }}{% endfor %}",
              "{{ 1 in (tools[0].l | reverse) }}", "{{ tools[0].s | reverse | length }}",
              "{{ tools[0].s | reverse | upper }}"):
        assert "tools not translated: filter reverse of " \
            in generate(_BYTES, chat_template=t), t
        assert _reference(t, msgs, False, tools=tools) != -2, t
        assert chat(t)(msgs, tools=tools) == -2, t

def test_chat_reverse_filter_consumed(chat):
    # x | reverse consumed by a filter that iterates it (list, join, first,
    # map, select, sort, ...): Jinja's reversed iterator, as x[::-1] of a
    # list; where an iterator differs from a list (length, last, [k], its
    # repr, ==) not translated.
    from test_chat_differential import _reference

    build = ("{% set ns = namespace(l=[]) %}{% for m in messages %}"
             "{% set ns.l = ns.l + [m.role] %}{% endfor %}")
    msgs_sets = ([("system", "s"), ("user", "a"), ("assistant", "b")], [("user", "a")], [])
    for template in ("{% set l = ['a', 'b', 'c'] %}{{ l | reverse | join(',') }}"
                     "{{ l | reverse | list }}{{ l | reverse | first }}",
                     "{% set l = ['a', 'b', 'c'] %}{{ l | reverse | map('upper') | join }}"
                     "{{ l | reverse | map('lower') | list }}{{ l | reverse | sort | list }}",
                     "{% set l = ['b', 'a', 'b'] %}{{ l | reverse | unique | list }}"
                     "{{ l | reverse | min }}{{ l | reverse | max }}",
                     build + "{{ ns.l | reverse | join('|') }}{{ ns.l | reverse | first }}",
                     build + "{% for r in ns.l | reverse | list %}{{ r }}{{ loop.index }}"
                     "{% endfor %}",
                     "{% set l = [] %}{{ l | reverse | join(',') }}{{ l | reverse | list }}"):
        for msgs in msgs_sets:
            ref = _reference(template, msgs, False)
            assert chat(template)(msgs) == ref, (template, msgs)
        assert _reference(template, msgs_sets[0], False) != -2, template
    for template in ("{% set l = ['a'] %}{{ l | reverse | length }}",
                     "{% set l = ['a'] %}{{ l | reverse | last }}",
                     "{% set l = ['a'] %}{{ l | reverse | tojson }}",
                     "{% set l = ['a'] %}{{ (l | reverse)[0] }}"):
        with pytest.raises(UnsupportedError, match="reverse|last"):
            chat(template)


def test_chat_loop_previtem_json(chat):
    # loop.previtem / loop.nextitem of a for over a value of the tools (an
    # array's elements, a string's characters; LFM3: a tool response's
    # items): the item before / after, at the first / last undefined.
    from test_chat_differential import _reference
    template = ("{% for t in tools or [] %}{{ loop.previtem is defined }}"
                "{% if not loop.first %}{{ loop.previtem.name }}{% endif %}>{{ t.name }}>"
                "{% if not loop.last %}{{ loop.nextitem.name }}{% endif %}"
                "{{ loop.nextitem is undefined }}{% if t.name is string %}{% for c in t.name %}"
                "{{ loop.previtem | d('.') }}{{ c }}{{ loop.nextitem | d('$') }}{% endfor %}"
                "{% endif %}"
                "{% if loop.previtem is mapping and loop.previtem.get('type') == 'r' %}R"
                "{% endif %}{{ loop.previtem | tojson if not loop.first }};{% endfor %}")
    render = chat(template)
    for tools in (None, [], [{"name": "f"}], [{"name": "ab", "type": "r"}, {"name": 3},
                                              {"name": "xyz"}, "s"]):
        kw = {} if tools is None else {"tools": tools}
        ref = _reference(template, [("u", "a")], False, **kw)
        assert ref != -2
        assert render([("u", "a")], **kw) == ref
    # Read again: the next item once per item (an object's key in scratch).
    template = "{% for k in tools[0] %}" + "{{ loop.nextitem | length }}" * 40 + ";{% endfor %}"
    tools = [{"a\n" * 20: 1, "b\n" * 20: 2, "c": 3}]
    assert chat(template)([("u", "a")], tools=tools, cap=1000, text_cap=1000) == _reference(
        template, [("u", "a")], False, tools=tools)


def test_chat_trim_of_value(chat):
    # trim of any value: Python's str of it stripped (of a list, a dict, an
    # array, an object their repr; of a number, a bool, none Python's str).
    from test_chat_differential import _reference
    tools = [{"a": [" x ", None], "o": {"k": " v "}, "n": 12, "b": True, "z": None,
              "s": "  s  "}]
    for template in ("{% set x = [] %}{% for m in messages %}{% set x = x + [m.role] %}"
                     "{% endfor %}{{ x | trim }}",
                     "{{ ['  a', 1, [none]] | trim }}|{{ {'k': ' b '} | trim }}",
                     "{{ tools[0].a | trim }}|{{ tools[0].o | trim }}|{{ tools[0].n | trim }}"
                     "|{{ tools[0].b | trim }}|{{ tools[0].z | trim }}|{{ tools[0].s | trim }}"
                     "|{{ tools[0].q | trim }}",
                     "{{ (messages | length) | trim }}{{ (messages | length > 1) | trim }}"
                     "{{ 7 | trim }}{{ true | trim }}"):
        for msgs in ([("user", " hi ")], [("a", "x"), ("b", "y")]):
            assert chat(template)(msgs, tools=tools) == _reference(
                template, msgs, False, tools=tools), (template, msgs)


def test_chat_macro_argument_of_tools(chat):
    # A value of the tools as a macro argument: the macro reads it as a
    # value (an array, an object, a number, ...), not as a string; a read
    # that fails still fails the render (Jinja evaluates it at the call).
    from test_chat_differential import _reference
    tools = [{"arr": ["a", "b"], "o": {"x": 1}, "n": 3, "s": "t"}]
    for template in ("{% macro f(x) %}{{ x | join('.') }}{{ x | length }}{% endmacro %}"
                     "{{ f(tools[0].arr) }}|{{ f(tools[0].o) }}|{{ f(tools[0].s) }}",
                     "{% macro g(x) %}<{{ x }}>{% endmacro %}{{ g(tools[0].o) }}{{ g(tools[0].n) }}"
                     "{{ g(tools[0].q) }}",
                     "{% macro h(x) %}-{% endmacro %}{{ h(tools[0].arr) }}{{ h(tools[0].o.x) }}",
                     "{% macro k(x) %}{% if x %}{{ x | tojson }}{% endif %}{% endmacro %}"
                     "{{ k(tools[0].o) }}{{ k(tools[5]) }}",
                     "{% macro m(x) %}{% for i in x %}{{ i }},{% endfor %}{% endmacro %}"
                     "{{ m(tools[0].arr) }}{{ m(tools[0].o) }}",
                     "{% macro m(x) %}{% for i in x %}{{ i }}{% endfor %}{% endmacro %}"
                     "{{ m(tools[0].q.z) }}"):
        for msgs in ([("user", "hi")],):
            for t in (tools, None):
                assert chat(template)(msgs, tools=t) == _reference(
                    template, msgs, False, tools=t), (template, t)


def test_chat_repr_of_value(chat):
    # ~, | string and the output of an array, an object of the tools, a list
    # or dict built at render time: Python's repr (strings quoted, escaped
    # where not printable, None, True, False, numbers as Python prints them).
    from test_chat_differential import _reference
    strings = ["a'b", 'q"', "x'\"y", "\n\t\\\r", "\x01\x1f\x7f", "\u00e9", "\u00a0",
               "\u200b", "\u0378", "\U0001f600", "\U000e0001", "\ud7ff\ue000", ""]
    tools = [{"a": [1, -0, 2.50, None, True, False, strings, {"k": [], "l": {}}]},
             {"a": {"s'": "v", 'd"': None, "n": {"x": [1, {"y": 2}]}}}, {"a": []}, {"a": {}},
             {"a": 1}, {}]
    for template in ("{% for t in tools %}{{ t.a ~ '|' }}{{ t.a | string }}{{ t.a }};"
                     "{{ (t.a | string) | length }};{% endfor %}",
                     "{% for t in tools %}{{ [1, 'a\\'', none, true, t.a] ~ '' }}"
                     "{{ {'k': t.a, 'e': []} | string }};{% endfor %}",
                     "{% for t in tools %}{{ [[1, 'a'], {'k': none}, t.a, x] | join('|') }};"
                     "{% endfor %}"):
        assert chat(template)([], tools=tools, text_cap=65536) \
            == _reference(template, [], False, tools=tools), template


def test_chat_int_value_at_render(chat):
    # an int known only at the render as a value (an argument of a macro
    # function, an item of a list or dict): its JSON text in scratch; of an
    # int maybe undefined (iu) undefined; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% macro f(l, d) %}{{ d }}{% if d < 2 %}[{{ f(l, d + 1) }}]{% endif %}"
                "{% endmacro %}{% for t in tools %}{{ f(t.l, t.d) }};{% endfor %}")
    tools = [{"l": [1], "d": 0}, {"l": [], "d": True}, {"l": 1, "d": 5}, {"l": 1, "d": -7}]
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    template = ("{% for t in tools %}{{ [t.d + 1, t.d - 2147483647] | tojson }}"
                "{{ {'k': messages | length - 3} | tojson }};{% endfor %}")
    for messages in ([], [("user", "a")] * 5):  # (-2147483647 the least int: see _LONG_MAX)
        assert chat(template)(messages, tools=tools[:3]) \
            == _reference(template, messages, False, tools=tools[:3])
    template = "{% set l = [[1, 0][messages | length - 1]] %}{{ l | tojson }}{{ l[0] is defined }}"
    for messages in ([], [("user", "a")], [("user", "a")] * 3):
        assert chat(template)(messages) == _reference(template, messages, False)
    # appended in a for: scratch linear in the items (as of strings)
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + [loop.index] %}{% endfor %}{{ ns.l | length }}")
    assert render([("u", "")] * 200, max_msgs=256, text_cap=8192) == "200"


def test_chat_int_of_value(chat):
    """Jinja's int of a value of the tools (docs: int): of a number its int
    (a float truncated toward 0, exactly), of a bool 1 / 0, of a string, none
    as of a string, of a list or a dict the default 0; of undefined Jinja's
    error; beyond 32 bits the render fails."""
    from test_chat_differential import _reference

    raw = ('[2.5, -2.5, 3.7, 1e-7, -0.0, 2, true, false, "12", " 7 ", "2.5", "x", null, [1],'
           ' {"a": 1}, 2147483647.9, -2147483647.5, 1E3, 12.5e-1, 0.0, 99999.99999]')
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t | int }},{% endfor %}"
                "{% for i in range(tools[0] | int) %}{{ i }}{% endfor %}{{ (tools[2] | int) + 1 }}"
                "{{ [2.9999999999999996][0] | int }}{{ [-1.5][0] | int }}"
                "{{ (tools[0] if tools else 1) | int }}{{ (tools[2] if tools else true) | int }}"
                "{{ (tools[5] if tools else messages | length) | int }}"
                "{{ (tools[0] ~ '') | int }}{{ ('1' ~ tools[5]) | int }}")
    ref = _reference(template, [], False, tools=tools)
    assert ref != -2
    assert chat(template)([], tools=raw) == ref
    # Of undefined Jinja's error; beyond 32 bits the render fails.
    template = "{{ tools[0].nope | int }}"
    assert _reference(template, [], False, tools=[{}]) == -2
    assert chat(template)([], tools="[{}]") == -2
    for r in ("[2147483648.5]", "[-2147483648.5]", "[1e10]", "[1e300]", "[2147483648]"):
        assert _reference("{{ tools[0] | int }}", [], False, tools=json.loads(r)) != -2
        assert chat("{{ tools[0] | int }}")([], tools=r) == -2, r


def test_chat_abs(chat):
    """Jinja's abs (docs: abs): Python's abs of an int (built at render
    time), a bool, a number of the tools (its decimal without its sign:
    a float stays a float); of another value Python's error."""
    from test_chat_differential import _reference

    raw = '[-2.5, 3, -0.0, -0, -1e-7, 1E3, true, false, -2147483647, 12.5e-1, -7]'
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t | abs }},{% endfor %}"
                "{{ (messages | length - 5) | abs }}{{ (messages | length > 0) | abs }}"
                "{{ tools[0] | abs == 2.5 }}{{ tools[0] | abs > 2 }}{{ [tools[0] | abs] }}"
                "{{ tools[10] | abs + 1 }}{{ ([tools[0], 1][0] | abs) | tojson }}"
                "{{ (tools[0] if tools else 1) | abs }}{{ (-2.5) | abs }}{% set f = -0.0 %}"
                "{{ f | abs }}{{ (0.1 - 0.3) | abs }}{{ -(true | abs) }}")
    msgs = [("user", "a")]
    ref = _reference(template, msgs, False, tools=tools)
    assert ref != -2
    assert chat(template)(msgs, tools=raw) == ref
    for t in ("'x'", "none", "[tools[0]]", "tools[0].nope", "{'a': 1}"):
        template = "{{ (%s if tools else 1) | abs }}" % t
        assert _reference(template, msgs, False, tools=tools) == -2, t
        assert chat(template)(msgs, tools=raw) == -2, t


def test_chat_float_of_value(chat):
    """Jinja's float of a value of the tools (docs: float): of a float
    itself, of an int below 1e16 of at most 15 significant digits its float
    (exact), of a bool 1.0 / 0.0, of none, a list, a dict the default 0.0;
    of undefined Jinja's error; of a string, a larger int the render fails."""
    from test_chat_differential import _reference

    raw = ('[2.5, -2, 0, -0, 1e-7, 1E3, true, false, null, [1], {"a": 1}, 123456789012345,'
           ' -9999999999999990, 2147483648, -0.0]')
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t | float }},{% endfor %}"
                "{{ tools[1] | float == -2 }}{{ (tools[1] | float) is float }}"
                "{{ [tools[1] | float] | tojson }}{{ tools[11] | float > 1e14 }}"
                "{{ (tools[1] if tools else 1) | float }}{{ (tools[6] | float) | int }}"
                "{{ ([3][0]) | float }}")
    ref = _reference(template, [], False, tools=tools)
    assert ref != -2
    assert chat(template)([], tools=raw) == ref
    template = "{{ tools[0].nope | float }}"
    assert _reference(template, [], False, tools=[{}]) == -2
    assert chat(template)([], tools="[{}]") == -2
    for r in ('["2.5"]', "[10000000000000000]", "[1234567890123456]"):
        assert _reference("{{ tools[0] | float }}", [], False, tools=json.loads(r)) != -2
        assert chat("{{ tools[0] | float }}")([], tools=r) == -2, r
    # Of a value of the tools or a list, a dict built at render time: a value.
    template = ("{% set x = (tools[0] if tools[0] < 5 else [1]) | float %}"
                "{{ x | abs }}{{ x | int }}{{ x is float }}"
                "{% set y = (tools[0] if tools[0] > 5 else {'a': 1}) | float %}{{ y | int }}")
    ref = _reference(template, [], False, tools=[-7])
    assert ref != -2
    assert chat(template)([], tools="[-7]") == ref
    # Scratch full (its text and ".0"): -1, not the error.
    render = chat("{{ tools[0] | float }}")
    assert render([], tools="[123456789012345]", text_cap=17) == "123456789012345.0"
    assert render([], tools="[123456789012345]", text_cap=16) == -1


def test_chat_float_default(chat):
    """``x | float(d)`` (``float(default=d)``) of a value of the tools, d a
    constant int of 32 bits or a float: Jinja's float, d itself (not as a
    float) where no float is read (none, a list, a dict)."""
    from test_chat_differential import _reference

    raw = '[2.5, -2, 0, true, null, [1], {"a": 1}, 7, -0.0, 1e-7]'
    tools = json.loads(raw)
    for t in ("{% for x in tools %}{{ x | float(7) }},{{ x | float(default=-1.5) }},"
              "{{ (x | float(3)) is float }},{{ (x | float(2)) | int }};{% endfor %}",
              "{% for x in tools %}{{ [x | float(0)] | tojson }}{% endfor %}",
              "{{ (tools[4] if tools else [1]) | float(4) }}"
              "{{ (tools[5] if tools else 1) | float(4) }}"):
        ref = _reference(t, [], False, tools=tools)
        assert ref != -2 and chat(t)([], tools=raw) == ref, t
    assert chat("{{ tools[0] | float(5) }}")([], tools='[{}]') == "5"
    # Of undefined: Jinja's error.
    assert _reference("{{ tools[0].q | float(1) }}", [], False, tools=[{}]) == -2
    assert chat("{{ tools[0].q | float(1) }}")([], tools='[{}]') == -2
    # Of a string, a larger int: the render fails (as without a default).
    assert chat("{{ tools[0] | float(5) }}")([], tools='["x"]') == -2
    # Defaults at a float's ends: d itself (its repr), also as a value.
    t = ("{% for x in tools %}{{ x | float(d) }},{{ [x | float(d)] | tojson }},"
         "{{ (x | float(d)) is float }},{{ (x | float(d)) | round(3) }},{{ (x | float(d)) | abs }};"
         "{% endfor %}")
    for d in ("5e-324", "1.7976931348623157e+308", "1e+16", "-0.0", "-2147483647", "1e-07"):
        ref = _reference(t.replace("(d)", "(" + d + ")"), [], False, tools=tools)
        assert ref != -2 and chat(t.replace("(d)", "(" + d + ")"))([], tools=raw) == ref, d
    # Another default (a string, none, a bool, beyond 32 bits): not translated.
    for d in ("'a'", "none", "true", "false", "2147483648", "1e400"):
        with pytest.raises(UnsupportedError):
            chat("{{ tools[0] | float(" + d + ") }}")


def test_chat_indent(chat):
    """Jinja's indent of a string (width an int or a string, first, blank
    constants): Python's splitlines of it and "\\n" joined by "\\n", a line
    after the first (blank: an empty one too; first: the first too) after
    the indention; of none, undefined Jinja's error."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}[{{ m.content | indent }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | indent(2, true) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | indent('> ', blank=true) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | indent(width=-1, first=1, blank=0) }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ (m.role ~ ':' ~ m.content) | indent(true, true, true) }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ (m.content | indent(3)) | length }}]{% endfor %}"]
    contents = ["", "a", "a\nb", "a\n", "a\n\nb\n\n", "\n", "a\r", "a\r\n", "a\rb\r\nc",
                "x\x0by\x0cz\x1c\u2028w\u0085", "\u00e4\n\u00f6 ", " \t\n  "]
    for t in templates:
        for c in contents:
            msgs = [("user", c), ("assistant", "k")]
            ref = _reference(t, msgs, False)
            assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    # An indention of a C literal's most (LITERAL_MAX bytes).
    t = "{% for m in messages %}{{ m.content | indent(4000, true) }}{% endfor %}"
    assert chat(t)([("user", "a\\nb")]) == _reference(t, [("user", "a\\nb")], False)
    # Of none, undefined: Jinja's error.
    for t in ("{{ messages[0].nope | indent }}", "{{ none | indent }}"):
        assert _reference(t, [("user", "a")], False) == -2
        assert chat(t)([("user", "a")]) == -2
    # Arguments not constants (or a width not an int, a string; undefined;
    # a Markup: Jinja escapes the lines): not translated.
    for t in ("{{ messages[0].content | indent(messages | length) }}",
              "{{ messages[0].content | indent(1.5) }}",
              "{{ messages[0].content | indent(2, first=nope) }}",
              "{{ 'a\\nb' | indent(2, blank=nope) }}",
              "{{ messages[0].content | indent('> ' | safe) }}",
              "{{ 'a<b\\nc' | indent('> ' | safe) }}",
              "{{ messages[0].content | indent(4001, true) }}",
              "{{ messages[0].content | indent('" + "\u00e4" * 2001 + "') }}"):
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_center(chat):
    """Jinja's center: of the value as a string (soft_str: none "None",
    undefined "") Python's str.center(width), width 80 if not given."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}[{{ m.content | center }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | center(7) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | center(width=messages | length * 3) }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ (m.content | center(6)) | length }}]{% endfor %}",
        "{% for m in messages %}[{{ m.nope | center(4) }}|{{ none | center(6) }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ loop.index | center(5) }}{{ true | center(true) }}]"
        "{% endfor %}"]
    contents = ["", "a", "ab", "abc", "äö", "\U0001f600x", " \t", "abcdefghij"]
    for t in templates:
        for c in contents:
            msgs = [("user", c), ("assistant", "k")]
            ref = _reference(t, msgs, False)
            assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    # A width not an int (Python's TypeError): Jinja's error.
    for t in ("{{ messages[0].content | center('3') }}",
              "{{ messages[0].content.ljust('3') }}",
              "{{ messages[0].content.expandtabs(none) }}"):
        assert _reference(t, [("user", "a")], False) == -2
        assert chat(t)([("user", "a")]) == -2
    # A width of the tools (an int at the render): not translated (the
    # tools refused, rendering with them fails), not Jinja's error.
    tools = [{"type": "function", "function": {"name": "f"}, "n": 5, "b": True}]
    for t, m in (("{{ messages[0].content | center(tools[0].n) }}", "center"),
                 ("{{ messages[0].content.ljust(tools[0].n) }}", "ljust"),
                 ("{{ messages[0].content.zfill(tools[0].b) }}", "zfill"),
                 ("{{ messages[0].content.expandtabs(tools[0].n) }}", "expandtabs")):
        assert _reference(t, [("user", "a\tb")], False, tools=tools) != -2
        assert f"tools not translated: method {m} with a" \
            in generate(_BYTES, chat_template=t), t
    # Other arguments: not translated.
    for t in ("{{ messages[0].content | center(3, 4) }}",
              "{{ messages[0].content | center(fillchar='-') }}"):
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_wordcount(chat):
    """Jinja's wordcount: of the value as a string (soft_str) the count of
    Python's \\w+ runs (\\w: str.isalnum's code points and "_")."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}[{{ m.content | wordcount }}]{% endfor %}",
        "{% for m in messages %}[{{ (m.role ~ ' ' ~ m.content) | wordcount + 1 }}]{% endfor %}",
        "{% for m in messages %}[{{ m.nope | wordcount }}{{ none | wordcount }}"
        "{{ loop.index | wordcount }}{{ 1.5 | wordcount }}]{% endfor %}",
        "{% if messages[0].content | wordcount > 2 %}many{% else %}few{% endif %}",
        "{{ (messages[0].content | safe) | wordcount + 1 }}"]
    contents = ["", "a", "a b", "  a_b  c-d ", "foo.bar,baz!", "\u00e4\u00f6\u00fc x",
                "\u0663\u00b2\u2167 \u0301a", "\U0001f600 x\U0001f600y", "a\tb\nc\u3000d",
                "__ _ 9", "\u4e2d\u6587 \u65e5\u672c", "\u00bd \u2460 \u0e51"]
    for t in templates:
        for c in contents:
            msgs = [("user", c), ("assistant", "k")]
            ref = _reference(t, msgs, False)
            assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    # Of a value of the tools: Python's str of it.
    tools = [{"type": "function", "function": {"name": "get_x", "d": "a b"}}]
    t = "{{ tools[0].function | wordcount }}{{ tools[0].function.d | wordcount }}"
    ref = _reference(t, [("user", "a")], False, tools=tools)
    assert ref != -2 and chat(t)([("user", "a")], tools=tools) == ref
    # Arguments: Jinja's error (wordcount takes none).
    t = "{{ messages[0].content | wordcount(1) }}"
    assert _reference(t, [("user", "a")], False) == -2
    with pytest.raises(UnsupportedError):
        chat(t)


def test_chat_truncate(chat):
    """Jinja's truncate (constant arguments; leeway the policy's 5 if not
    given): the string if its length is at most length + leeway, else its
    first length - len(end) code points (killwords false: up to its last
    space, rsplit's) and end."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}[{{ m.content | truncate(9) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | truncate(9, true) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | truncate(11, false, '...', 0) }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | truncate(4, end='\u00bb', leeway=1) }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ m.content | truncate(length=3, killwords=1, end='') }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ m.content | truncate }}]{% endfor %}",
        "{% for m in messages %}[{{ (m.role ~ ':' ~ m.content) | truncate(8) | length }}]"
        "{% endfor %}",
        "{% for m in messages %}[{{ m.nope | truncate(3) }}]{% endfor %}"]
    contents = ["", "abc", "foo bar baz qux", "foo  bar   baz", "abcdefghijklmno",
                " leading space here", "\u00e4\u00f6\u00fc \u00e4\u00f6\u00fc \u00e4\u00f6\u00fc",
                "\U0001f600 \U0001f600\U0001f600 \U0001f600 x", "a\tb c\nd e f g h",
                "word " * 60, "x" * 300]
    for t in templates:
        for c in contents:
            msgs = [("user", c), ("assistant", "k")]
            ref = _reference(t, msgs, False)
            assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    # The operand evaluated once (a long one cut where the output is near full)
    t = "{% for m in messages %}{{ (m.role ~ m.content) | truncate(5) }}{% endfor %}"
    msgs = [("user", "a" * 1300)]
    assert chat(t)(msgs, cap=4096) == _reference(t, msgs, False) == "us..."
    # A + of strings bound elsewhere (format) not joined: written as before
    t = "{% for m in messages %}{{ '{0}-{0}'.format(m.content ~ m.role) }}{% endfor %}"
    msgs = [("user", "a" * 450), ("assistant", "b" * 450), ("user", "c" * 360)]
    ref = _reference(t, msgs, False)
    assert ref != -2 and chat(t)(msgs, cap=4096) == ref
    # Of a value of the tools, arguments not translated: the filter's refusal
    # (the tools refused, Jinja's error too)
    t = "{{ tools[0].s | truncate('x') }}"
    tools = [{"s": "abc"}]
    assert _reference(t, [("user", "a")], False, tools=tools) == -2
    assert chat(t)([("user", "a")], tools=tools) == -2
    # A bool argument: its int (as Jinja's)
    for t in ("{% for m in messages %}[{{ m.content | truncate(true, end='') }}]{% endfor %}",
              "{% for m in messages %}[{{ m.content | truncate(4, leeway=false) }}]"
              "{% endfor %}"):
        for c in ("", "ab cd ef", "abcdef"):
            ref = _reference(t, [("user", c)], False)
            assert ref != -2 and chat(t)([("user", c)]) == ref, (t, c)
    # Of none, a number, a bool: Jinja's error (Python's len of it); a
    # conditional of such a test fails too (neither branch evaluated).
    for t in ("{{ none | truncate(3) }}", "{{ messages | length | truncate(3) }}",
              "{{ 1.5 | length }}", "{{ true | length }}",
              "{{ 'y' if (none | length) else 'x' }}"):
        assert _reference(t, [("user", "a")], False) == -2
        assert chat(t)([("user", "a")]) == -2
    # Arguments not constants (or failing Jinja's asserts): not translated.
    for t in ("{{ messages[0].content | truncate(messages | length) }}",
              "{{ messages[0].content | truncate(2, end='...') }}",
              "{{ messages[0].content | truncate(5, leeway=-1) }}",
              "{{ messages[0].content | truncate(5, end=messages[0].role) }}"):
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_urlencode(chat):
    # Jinja's urlencode of a string, a number, a bool, none: Python's str
    # quoted (UTF-8; but letters, digits, _ . - ~ and / as %XX); of
    # undefined "" (an iterable: no items); of a list, a dict, a value of
    # the tools (maybe a container: a query string of its items) refused.
    from test_chat_differential import _reference

    template = ("{% for m in messages %}{% set c = m.content %}[{{ c | urlencode }}|"
                "{{ (m.role ~ ' /' ~ loop.index) | urlencode }}|{{ m.role.zz | urlencode }}|"
                "{{ (c | safe) | urlencode }}|{{ loop.index | urlencode }}|"
                "{{ m.role | urlencode }}]{% endfor %}"
                "{{ none | urlencode }}{{ 1.5 | urlencode }}{{ true | urlencode }}"
                "{{ 'a b&c' | urlencode }}")
    render = chat(template)
    for msgs in ([("us er/\u00e9", "a b/c?&=\u00e9~_.-+%\U0001f642\n\t\"'<>#[]@!$()*,;:")],
                 [("u", ""), ("assistant", "AZaz09")]):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert render(msgs) == ref
    # Strings, bools known at the render: a + b with a part none, a
    # namespace's growing string, a macro's output.
    template = ("{% set ns = namespace(s='') %}{% set v = none %}"
                "{% macro f(x) %}<{{ x }}>{% endmacro %}"
                "{% for m in messages %}{% set ns.s = ns.s ~ m.role ~ ' ' %}"
                "[{{ (m.role == 'user') | urlencode }}|{{ (v ~ m.role) | urlencode }}|"
                "{{ ns.s | urlencode }}|{{ f(m.content) | urlencode }}]"
                "{% endfor %}")
    render = chat(template)
    msgs = [("user", "a b"), ("x/\u00e9", "?")]
    ref = _reference(template, msgs, False)
    assert ref != -2
    assert render(msgs) == ref
    for template in ["{{ messages | urlencode }}", "{{ messages[0] | urlencode }}",
                     "{{ ['a'] | urlencode }}", "{{ {'a': 1} | urlencode }}",
                     "{{ messages[0].role | urlencode('x') }}"]:
        with pytest.raises(UnsupportedError):
            chat(template)
    t = "{% for t in tools %}{{ t.type | urlencode }}{% endfor %}"
    assert "tools not translated: " in generate(_BYTES, chat_template=t)


def test_chat_escape(chat):
    """Jinja's escape (e) / forceescape: a Markup of its str with & < > " '
    as &amp; &lt; &gt; &#34; &#39; (markupsafe's); escape of a Markup the
    Markup itself."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}[{{ m.content | e }}|{{ m.content | escape | length }}|"
        "{{ (m.content | e) ~ '<' }}|{{ m.content | forceescape }}]{% endfor %}",
        "{% for m in messages %}[{{ m.content | e | e }}|{{ m.content | safe | e }}|"
        "{{ m.content | safe | forceescape }}|{{ m.content | e | forceescape }}]{% endfor %}",
        "{% for m in messages %}{{ loop.index | e }}{{ m.nope | e }}{% endfor %}"
        "{{ none | e }}{{ true | escape }}{{ 1.5 | e }}{{ foo | e }}",
        "{% for m in messages %}{% if (m.content | e) == m.content %}={% endif %}"
        "{{ (m.content | e).upper() }}{{ ['<', m.content | e] | join('&') }}{% endfor %}"]
    contents = ["", "abc", "a<b>&\"'c", "&amp;", "\u00e4<\U0001f600>", "<<>>&&\"\"''"]
    for t in templates:
        for c in contents:
            msgs = [("user", c), ("assistant", "k&")]
            ref = _reference(t, msgs, False)
            assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    tools = [{"s": "x<y>&'\"", "n": 12, "l": ["<", 1], "z": None}]
    t = "{{ tools[0].s | e }}|{{ tools[0].n | e }}|{{ tools[0].l | e }}|{{ tools[0].z | e }}"
    ref = _reference(t, [("user", "a")], False, tools=tools)
    assert ref != -2 and chat(t)([("user", "a")], tools=tools) == ref
    # A list of Markups joined: their strings
    t = "{% for m in messages %}{{ [m.content | e, '<'] | join(',') }}{% endfor %}"
    msgs = [("user", "a<b"), ("assistant", "&")]
    ref = _reference(t, msgs, False)
    assert ref != -2 and chat(t)(msgs) == ref
    # A conditional of a value of the tools and a Markup: no container of one
    t = ("{% for m in messages %}{% for c in m.tool_calls %}{% set g = c.function.arguments %}"
         "{% set g = g if g is string else g | tojson | e %}{{ g }}{% endfor %}{% endfor %}")
    assert "container of a Markup" not in generate(_BYTES, chat_template=t)
    # An item of a container of Markups read (not the container's repr):
    # translated
    for t in ("{{ {'a': '<' | safe}.a }}",
              "{% for k, v in {'a': '<' | safe}.items() %}{{ k }}{{ v }}{% endfor %}",
              "{% for k, v in {'a': '<' | safe, 'b': 'x'} | dictsort %}{{ k }}{{ v }}{% endfor %}",
              "{% set d = {'a': '<' | e} %}{{ d.a }}{{ d.a ~ 'x' }}{{ d | length }}",
              "{{ ['<' | safe] | first }}{{ ['<' | e] | last | upper }}",
              "{{ (['<' | safe] | first) ~ '&' }}",
              "{% set l = ['<' | e, 'x'] %}{{ l | join(',') }}{{ l | length }}{{ l[0] }}",
              "{{ (messages[0].content | safe).split() | join('|') }}",
              "{{ (messages[0].content | e).splitlines() | join('|') }}",
              "{% for x in [[messages[0].content | e]] %}{{ x[0] }}{% endfor %}"):
        ref = _reference(t, msgs, False)
        assert ref != -2 and chat(t)(msgs) == ref, t
    # A Markup's + escapes the other operand; in a container its repr is
    # Markup('...') (of safe's too): not translated
    for t in ("{{ (messages[0].content | e) + '<' }}", "{{ [messages[0].content | e] }}",
              "{{ [messages[0].content | e] | string }}",
              "{{ [messages[0].content | e] | forceescape }}",
              "{{ {'a': messages[0].content | e} }}",
              "{{ [messages[0].content | e] + ['<'] }}", "{{ [messages[0].content | safe] }}",
              "{{ 'x' ~ [messages[0].content | e] }}",
              "{{ ([messages[0].content | e] if messages else none) }}",
              "{{ [[messages[0].content | e]][0] }}", "{{ {'a': [messages[0].content | e]}.a }}",
              "{% for x in [[messages[0].content | e]] %}{{ x }}{% endfor %}",
              "{{ {'a': messages[0].content | e}.items() | list }}",
              "{{ [[messages[0].content | e]] | join(',') }}"):
        assert "Markup(" in str(_reference(t, msgs, False)) or "+" in t, t
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_invalid_utf8_code_points(chat):
    """Of the string classes (isalpha, islower, wordcount, ...) a code point
    is UTF-8's (RFC 3629): an overlong form, a surrogate's, one beyond
    U+10FFFF not one (each byte of it not one)."""
    t = ("{% for m in messages %}[{{ m.content | wordcount }}{{ m.content.isalpha() }}"
         "{{ ('a' ~ m.content).islower() }}]{% endfor %}")
    render = chat(t)
    for content in (b"\xc1\x81", b"\xc1\xa1", b"\xe0\x81\x81", b"\xf0\x80\x81\x81",
                    b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xc0\xb0"):
        assert render([("u", content)]) == "[0FalseTrue]", content
    # valid: as Python's
    for content, ref in (("A", "[1TrueFalse]"), ("\u00e9", "[1TrueTrue]"),
                         ("\U0010ffff", "[0FalseTrue]")):
        assert render([("u", content.encode())]) == ref, content
    # valid at the boundaries: as Jinja's
    from test_chat_differential import _reference
    t2 = ("{% for m in messages %}[{{ m.content | wordcount }}{{ m.content.isalpha() }}"
          "{{ m.content.isascii() }}{{ m.content.istitle() }}{{ m.content | upper }}"
          "{{ m.content | int(-1) }}]{% endfor %}")
    for c in ("\u0080", "\u00aa", "\u0800", "\ud7ff", "\ue000", "\uffff", "\U00010000",
              "\U0001d7ce", "\U0010ffff", "\u07ff\u0800x"):
        ref = _reference(t2, [("user", c)], False)
        assert ref != -2 and chat(t2)([("user", c)]) == ref, c
    # a byte not of a code point: none of a word, of no class, not cased
    render = chat("{% for m in messages %}[{{ m.content | wordcount }}"
                  "{{ m.content.isascii() }}{{ ('A' ~ m.content).istitle() }}]{% endfor %}")
    assert render([("u", b"a\xc1\x81b")]) == "[2FalseFalse]"  # (as "Aa?b")
    assert render([("u", b"\xf5\x80\x80\x80")]) == "[0FalseTrue]"
    assert render([("u", b"\xf8\x90\x80\x80")]) == "[0FalseTrue]"
    # upper, lower, title, ...: such a byte kept as it is (not mapped)
    render = chat("{% for m in messages %}{{ (m.content | upper) == m.content }}"
                  "{{ m.content.lower() == m.content }}{{ m.content.title() == m.content }}"
                  "{{ m.content.swapcase() == m.content }}{% endfor %}")
    for content in (b"\xc1\xa1", b"\xc1\x81", b"\xf8\x90\x80\x80", b"\xfc\x80\x80\x80",
                    b"\xed\xa0\x80", b"\xe0\x81\x81"):
        assert render([("u", content)]) == "TrueTrueTrueTrue", content
    # int: such a byte not a space, not a digit (Python's of "?")
    render = chat("{% for m in messages %}[{{ m.content | int(-1) }}]{% endfor %}")
    for content in (b"\xe0\x82\x857", b"7\xc1\xa0", b"\xf0\x80\x80\xb7"):
        assert render([("u", content)]) == "[-1]", content


def test_chat_lone_surrogate(chat):
    """A string with a lone surrogate (Python's, not UTF-8: an escape of a
    literal, the template's text, a special token of the config) where the
    C gets it: not translated (not a crash); elsewhere as Jinja's."""
    from test_chat_differential import _reference
    for t in ("{{ '\\ud800' }}", "{{ messages[0].content ~ '\\udfff' }}",
              "a\ud800b{{ messages | length }}", "{{ ['\\ud800'] | string }}",
              "{% if messages[0].role == '\\ud800' %}x{% endif %}"):
        with pytest.raises(UnsupportedError, match="surrogate"):
            chat(t)
    with pytest.raises(UnsupportedError, match="surrogate"):
        chat("{{ bos_token }}x", config={"bos_token": "<s\ud800>"})
    # Not reaching the C (folded, a branch never taken, a token not read):
    # as Jinja's.
    for t in ("{{ '\\ud83d\\ude00' | length }}", "{% if false %}{{ '\\ud800' }}{% endif %}k",
              "{{ '\\u00e4\\U0001f600' ~ messages[0].role }}"):
        assert chat(t)([("user", "x")]) == _reference(t, [("user", "x")], False), t
    t = "{{ bos_token }}x"
    assert chat(t, config={"bos_token": "<s>", "pad_token": "<\ud800>"})([]) == "<s>x"


def test_chat_round(chat):
    """Jinja's round (docs: round): of a constant folded; of an int itself,
    of a bool 1 / 0; of a float of the tools Python's (the decimal rounded
    to the precision, a tie to the even digit: exact where the double is the
    tie, else not translated, the render fails); of none, a string, a list,
    a dict, undefined Python's error."""
    from test_chat_differential import _reference

    raw = ("[2.5, 3.5, -2.5, 0.5, 1.5, 1.25, 1.2345, 9.96, 99.5, -0.4, 0.004, 1e-7, 1E3,"
           " 123456789.987654, 1e22, 0.125, 0.375, 7, -0, true, false, 12345678901234567890]")
    tools = json.loads(raw)
    template = ("{% for t in tools %}{{ t | round }},{{ t | round(1) }},{{ t | round(2) }},"
                "{{ t | round(precision=2, method='common') }},{{ (t | round) is float }}"
                "{{ [t | round(1)] | tojson }}{{ t | round == t }}|{% endfor %}"
                "{{ (tools[0] if tools else 2) | round }}{{ tools[6] | round(2) > 1.2 }}"
                "{{ 2.5 | round }}{{ 7 | round(2) }}{{ 2.675 | round(2) }}{{ -0.5 | round }}"
                "{{ 3.7 | round(0, 'floor') }}{{ true | round }}")
    ref = _reference(template, [], False, tools=tools)
    assert ref != -2
    assert chat(template)([], tools=raw) == ref
    # Python's error (none, a string, a list, a dict, undefined).
    for r in ("[null]", '["2.5"]', "[[1]]", '[{"a": 1}]'):
        assert _reference("{{ tools[0] | round }}", [], False, tools=json.loads(r)) == -2
        assert chat("{{ tools[0] | round }}")([], tools=r) == -2, r
    assert chat("{{ tools[0].nope | round }}")([], tools="[{}]") == -2
    # A tie of the text the double is not (2.675 is below it, 0.95 too):
    # by the double's side of it (its digits D / 5^q to 53 bits).
    ties = ("[[0.5, 1.5, 2.5, -3.5], [0.95, 0.05, 99.95, -0.15, 1.45],"
            " [2.675, 2.345, -2.155, 0.125, 1.005, 0.005], [1.2345, 0.0005, 8.0005],"
            " [4.00005, 0.00005], [1.5e-05, 123456789.123455, 0.000005]]")
    template = "".join("{%% for t in tools[%d] %%}{{ t | round(%d) }},{%% endfor %%}|" % (p, p)
                       for p in range(6))
    ref = _reference(template, [], False, tools=json.loads(ties))
    assert ref != -2
    assert chat(template)([], tools=ties) == ref
    # Ties of random digits, 2 to 15 of them, at each precision.
    rnd = random.Random(5)
    for p in range(7):
        vals = []
        for _ in range(60):
            d = rnd.randrange(1, 10 ** rnd.randrange(1, 14)) * 10 + 5
            vals.append(float(f"{'-' if rnd.random() < 0.3 else ''}{d}e-{p + 1}"))
        template = "{%% for t in tools %%}{{ t | round(%d) }},{%% endfor %%}" % p
        ref = _reference(template, [], False, tools=vals)
        assert ref != -2
        assert chat(template)([], tools=json.dumps(vals)) == ref, p
    # Of 5^q beyond 63 bits (q > 27): not translated.
    assert _reference("{{ tools[0] | round(28) }}", [], False, tools=[1.5e-28]) != -2
    assert chat("{{ tools[0] | round(28) }}")([], tools="[1.5e-28]") == -2
    # Scratch full ("0.<digits>e<x>": k + 12 bytes): -1, not the error.
    render = chat("{{ tools[0] | round(2) }}")
    assert render([], tools="[123.456]", text_cap=17) == "123.46"
    assert render([], tools="[123.456]", text_cap=16) == -1


def test_chat_list_append_containers_linear(chat):
    # a list appended in a for with items built at the render (dicts, lists:
    # their items in scratch too): scratch linear in the items, not
    # quadratic (the list copied at each append); outputs: jinja2's.
    from test_chat_differential import _reference
    messages = [("user", "a"), ("assistant", "b")] * 100
    for item in ("{'c': m.content}", "[m.role, m.content]", "{'l': [m.role]}",
                 "f(m.content)", "[{'r': m.role}][0]", "{'s': [m.role] + [m.content]}"):
        template = ("{% macro f(s) %}<{{ s }}>{% endmacro %}{% set ns = namespace(l=[]) %}"
                    "{% for m in messages %}{% set ns.l = ns.l + [" + item + "] %}{% endfor %}"
                    "{{ ns.l | tojson }}")
        assert chat(template)(messages, cap=16384, max_msgs=256, text_cap=65536) \
            == _reference(template, messages, False)


def test_json_helper_name_once():
    # A JSON helper's name names one helper: a second one is an error (it
    # would replace the first's C silently).
    from emx_tokenizer_cgen.chat import jsonrt
    with pytest.raises(ValueError, match="jsp"):
        jsonrt._helper("jsp", (), "")
    assert "static const char *P_jsp(" in jsonrt._C["jsp"][0]


def test_chat_json_and_or(chat):
    # a or b / a and b of values of the tools (lists, dicts, strings: also
    # literals) as a value (an argument, an item, set): Jinja's operand (a
    # evaluated again for it); outputs: jinja2's.
    from test_chat_differential import _reference
    tools = [{"n": "s"}, {"r": ["a", "b"]}, {"r": [], "n": ""}, {"r": {"k": 1}, "n": None}]
    f = ("{% macro f(s, l, d=0) %}{% if d %}{{ l | length }}/{{ s in l }}{% else %}"
         "{{ f(s, l, 1) }}{% endif %}{% endmacro %}")
    for body in ("{{ f('a', t.r or []) }}",
                 "{{ f('s', t.r and t.n) }},{{ [t.n or 'd', t.r or t.n] | tojson }},"
                 "{% set x = t.r or ['x'] %}{{ x | length }}"):
        template = f + "{% for t in tools %}" + body + ";{% endfor %}"
        assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    # in of a value (Jinja's): a substring of a string, an item of a list
    # equal (none, numbers, bools by value), a key of a dict, undefined in
    # none; or of a value and a string: a string (set to a string variable).
    template = ("{% set d = '' %}{% for t in tools %}{{ t.n in t.s }}{{ 'x' in t.s }}"
                "{{ t.u in t.l }}{{ t.k in t.l }}{{ t.k in t.m }}{{ t.u in t.m }}"
                "{{ t.u in [t.u] }}{% set d = t.s or 'none' %}{{ d }};{% endfor %}")
    tools = [{"n": "ab", "s": "xabc", "l": [1, None, "q", True], "k": None, "m": {"q": 1}},
             {"n": "z", "s": "", "l": [], "k": 1.0, "m": {}},
             {"n": "", "s": "y", "l": ["a", 2], "k": 2, "m": {"2": 0}},
             {"n": "q", "s": "q", "l": [False], "k": 0, "m": {"q": None}}]
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)
    render = chat("{% if messages and tools %}x{% endif %}{% if messages[0] or 1 %}y{% endif %}"
                  "{% if messages[0].content or tools %}z{% endif %}")
    assert render([("u", "a")], tools=[]) == "yz"
    assert render([("u", "")], tools=[{"a": 1}]) == "xyz"


def test_chat_json_methods(chat):
    # obj.key / obj['key'] of a value of the tools where key names a method
    # of a dict, list or string (Jinja's sandbox: a dict's item first for
    # obj['key'], the method first for obj.key; a mutating one undefined):
    # the method a value of its own (true, defined, no attributes or items;
    # its output, length, tojson, for, in: the error flag, as Jinja's
    # repr or Python's error); of a number not translated (the error flag).
    from test_chat_differential import _reference
    template = ("{% for k, p in tools[0].function.parameters.properties.items() %}{{ k }}:"
                "{{ p['items'] is defined }}{{ 'y' if p['items'] else 'n' }}"
                "{{ p['items']['type'] is defined }}"
                "{{ p['items'].type if p['items'].type is defined else 'any' }}"
                "{{ p.items is defined }}{{ p.items.type is defined }}"
                "{{ p['pop'] is defined }}{{ p.pop is defined }}{{ p['keys'] is none }}"
                "{{ p['items'] is mapping }}{{ p['items'] is string }}{{ p.get is iterable }}"
                "{{ p.enum['count'] is defined }}{{ p.enum.append is defined }}"
                "{{ p.type.upper is defined }}{{ p.type['startswith'] is defined }}"
                "{{ p.z.upper is defined }}{{ p['items'] == 'x' }}{{ not p.values }};"
                "{% endfor %}")
    render = chat(template)
    props = {"a": {"type": "array", "enum": [1], "z": None},
             "b": {"type": "array", "items": {"type": "string"}, "enum": [], "pop": 1, "z": 0},
             "c": {"type": "object", "keys": None, "enum": [2, 3], "z": "s"}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": props}}}]
    want = _reference(template, [], False, tools=tools)
    assert want != -2
    assert render([], tools=tools) == want
    for expr in ("p['items'] | length", "p['items'] | tojson", "'x' in p.items",
                 "p.items | list", "p.n.real", "p.n['bit_length'] is defined",
                 "p['items'] ~ ''", "p['items'] == p['items']"):
        template = ("{% for k, p in tools[0].function.parameters.properties.items() %}"
                    f"{{{{ {expr} }}}}{{% endfor %}}")
        props = {"a": {"type": "array", "n": 1}}
        tools = [{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": props}}}]
        # (Jinja's repr of a method, its equal: not translated)
        assert chat(template)([], tools=tools) == -2, expr
    # Of a dict built at render time too (d.items: the method).
    template = ("{% set d = {'items': [tools[0].n]} %}{{ d['items'] | length }}"
                "{{ d.items is defined }}{{ d.items.x is defined }}")
    assert chat(template)([], tools=[{"n": 1}]) == "1TrueFalse"
    assert chat("{% set d = {'items': [tools[0].n]} %}{{ d.items | length }}")(
        [], tools=[{"n": 1}]) == -2
    # A dict's member undefined: itself, not the method.
    template = ("{% set d = {'items': tools[0].n} %}{{ d['items'] is defined }}"
                "{{ 'y' if d['items'] else 'n' }}{{ d.items is defined }}")
    assert chat(template)([], tools=[{}]) == _reference(template, [], False, tools=[{}])
    # Any attribute of a number (a method too: the attributes of int and
    # float differ between Python versions, is_integer from 3.12).
    for attr in ("conjugate", "is_integer", "hex"):
        assert chat(f"{{{{ tools[0].n.{attr} is defined }}}}")([], tools=[{"n": 1}]) == -2
    template = "{{ tools[0].n.real is defined }}"
    tools = [{"n": {"real": 1}}]
    assert chat(template)([], tools=tools) == _reference(template, [], False, tools=tools)


@pytest.mark.parametrize("loop", [
    "{% for a, b, d in c.function.arguments.items() %}{{ a }}{% endfor %}",
    "{% for k, v in c.function.arguments.items() %}{{ k }}{% endfor %}"
    "{{ (c.function.arguments.items() | first) }}",
])
def test_chat_json_items_refused(chat, loop):
    # A for over items() with three names, a pair as a value: not
    # translated; a message with the arguments set is the
    # render's error, one without renders.
    render = chat("{% for m in messages %}{{ m.role }}{% if m.tool_calls is defined %}"
                  "{% for c in m.tool_calls %}" + loop + "{% endfor %}{% endif %}{% endfor %}")
    assert render([("u", "a")]) == "u"
    assert render([("a", None, {"tool_calls": [{"function": {"arguments": {"x": 1}}}]})]) == -2

def test_chat_set_json_refused(chat):
    # A template whose reads of a JSON field are not translated: translated
    # as if it were never set (undefined); a message with it set makes the
    # render fail (as tools refused), left out (NULL) not.
    # (pprint: a stand-in for a read not translated)
    render = chat("{% for m in messages %}{{ m.role }}{% if m.tool_calls is defined %}"
                  "{{ m.tool_calls | pprint }}{% endif %}{% endfor %}")
    assert render([("u", "a"), ("v", "b", {"tool_calls": None})]) == "uv"
    assert render([("u", "a"), ("v", "b", {"tool_calls": []})]) == -2
    src = generate(_BYTES, chat_template="{% if messages[0].tool_calls %}"
                                         "{{ messages[0].tool_calls | pprint }}"
                                         "{% endif %}")
    assert "#define TOK_CHAT_JSON_REFUSED 1\n" in src
    assert "#define TOK_CHAT_JSON_FIELDS(X)\n" in src
    assert "#define TOK_CHAT_JSON_REFUSED 0\n" in generate(
        _BYTES, chat_template="{{ messages[0].tool_calls | length }}")


def test_chat_set_json_refused_reset(tmp_path):
    # A refused JSON field set again, left out (NULL): the render renders
    # (pprint: a stand-in for a read not translated).
    src = generate(_BYTES, chat_template="{% if messages[0].tool_calls %}"
                                         "{{ messages[0].tool_calls | pprint }}"
                                         "{% endif %}x") + r"""
#include <stdio.h>
int main(void)
{
    static struct tok_chat_msg msgs[2];
    static char text[64], out[16];
    struct tok_chat st;
    size_t n;
    tok_chat_init(&st, msgs, 2, text, sizeof text);
    tok_chat_add(&st, "u", 1, NULL, 0, NULL, 0);
    tok_chat_set_json(&st, "tool_calls", "[]", 2);
    n = tok_chat_render(&st, false, NULL, NULL, 0, out, sizeof out);
    printf("%d ", n == TOK_CHAT_ERROR);
    tok_chat_set_json(&st, "tool_calls", NULL, 0);
    n = tok_chat_render(&st, false, NULL, NULL, 0, out, sizeof out);
    printf("%.*s\n", (int)n, out);
    return 0;
}
"""
    c, exe = tmp_path / "rs.c", tmp_path / "rs"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)
    assert subprocess.run([str(exe)], capture_output=True, check=True).stdout == b"1 x\n"


def test_chat_set_json_contract(tmp_path):
    # tok_chat_set_json: false without a message, of a NULL field name,
    # where the text buffer is full and of a string field (tok_chat_set's;
    # tok_chat_set of a JSON field too); true of a field the template does
    # not read (ignored).  TOK_CHAT_JSON_FIELDS: the JSON fields read.
    src = generate(_BYTES, chat_template="{{ messages[0].tool_calls | tojson }}"
                                         "{{ messages[0].thinking }}") + r"""
#include <stdio.h>
int main(void)
{
    static struct tok_chat_msg msgs[2];
    static char text[8], out[16];
    struct tok_chat st;
    size_t n;
#define J(i, name) printf("%d %s,", i, name);
    TOK_CHAT_JSON_FIELDS(J)
    tok_chat_init(&st, msgs, 2, text, sizeof text);
    printf("%d", tok_chat_set_json(&st, "tool_calls", "[]", 2));
    tok_chat_add(&st, "u", 1, NULL, 0, NULL, 0);
    printf("%d", tok_chat_set_json(&st, NULL, "[]", 2));
    printf("%d", tok_chat_set_json(&st, "other", "abcdefghij", 10));
    printf("%d", tok_chat_set_json(&st, "tool_calls", "[1,2,3,4]", 9));
    printf("%d", tok_chat_set_json(&st, "thinking", "1", 1));
    printf("%d", tok_chat_set(&st, "tool_calls", "[]", 2));
    printf("%d", tok_chat_set_json(&st, "tool_calls", " [1, 2] ", 8));
    n = tok_chat_render(&st, false, NULL, NULL, 0, out, sizeof out);
    printf(" %.*s\n", (int)n, out);
    return 0;
}
"""
    c, exe = tmp_path / "setj.c", tmp_path / "setj"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)
    assert subprocess.run([str(exe)], capture_output=True, check=True).stdout == \
        b"4 tool_calls,0010001 [1, 2]\n"


def test_chat_set_names(chat):
    # A name with a NUL is no field (chat_set's names end at it): a set
    # "a" is not m['a\0b'] (read alone, no field "a" before it).
    from test_chat_differential import _reference
    template = "{% for m in messages %}{{ m['a\\x00b'] is defined }}{% endfor %}"
    msgs = [("u", "x", {"a": "z"})]
    assert chat(template)(msgs) == _reference(template, msgs, False) == "False"


def test_chat_set_contract(tmp_path):
    # tok_chat_set: false without a message, of a NULL field name and
    # where the text buffer is full; true of a field the template does not
    # read (ignored).
    src = generate(_BYTES, chat_template="{{ messages[0].thinking }}") + r"""
#include <stdio.h>
int main(void)
{
    static struct tok_chat_msg msgs[2];
    static char text[8], out[16];
    struct tok_chat st;
    size_t n;
    tok_chat_init(&st, msgs, 2, text, sizeof text);
    printf("%d", tok_chat_set(&st, "thinking", "a", 1));
    tok_chat_add(&st, "u", 1, NULL, 0, NULL, 0);
    printf("%d", tok_chat_set(&st, NULL, "a", 1));
    printf("%d", tok_chat_set(&st, "other", "abcdefghij", 10));
    printf("%d", tok_chat_set(&st, "thinking", "abcdefgh", 8));
    printf("%d", tok_chat_set(&st, "thinking", "abcdefg", 7));
    printf("%d", tok_chat_set(&st, "thinkin", "x", 1));
    n = tok_chat_render(&st, false, NULL, NULL, 0, out, sizeof out);
    printf(" %.*s\n", (int)n, out);
    return 0;
}
"""
    c, exe = tmp_path / "set.c", tmp_path / "set"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)
    assert subprocess.run([str(exe)], capture_output=True, check=True).stdout == \
        b"001011 abcdefg\n"

@pytest.mark.parametrize("template, expected", [
    # The fields: chat_add's, then those read (a name no identifier: in
    # FIELDS only); tools, date and add_generation_prompt read.
    ("{{ tools | length }}{{ strftime_now('%d') }}{{ add_generation_prompt }}"
     "{{ messages[0].name }}{{ messages[0]['a-b\"\\\\'] }}",
     b"0 role,1 content,2 reasoning_content,3 a-b\"\\,4 name,|5 4 1 1 1 0 65536\n"),
    # None read; a folded add_generation_prompt is not read either.
    ("{{ messages[0].content }}{% if false %}{{ add_generation_prompt }}{% endif %}",
     b"0 role,1 content,2 reasoning_content,|3 - 0 0 0 0 65536\n"),
    # Set over in a for before every read there (the outer value not
    # taken): not read.
    ("{% for m in messages %}{% set add_generation_prompt = 1 %}{% set tools = 2 %}"
     "{{ add_generation_prompt + tools }}{% endfor %}",
     b"0 role,1 content,2 reasoning_content,|3 - 0 0 0 0 65536\n"),
    # The tools' reads not translated (pprint: a stand-in for a read not
    # translated): tools passed are the render's error.
    ("{% if tools %}{{ tools | pprint }}{% endif %}x",
     b"0 role,1 content,2 reasoning_content,|3 - 0 0 0 1 65536\n"),
])
def test_chat_macros(tmp_path, template, expected):
    # Macro reflection: what the template reads, for a generic driver
    # (#if-usable integer constants, an X macro of the fields).
    src = generate(_BYTES, chat_template=template) + r"""
#include <stdio.h>
#define SHOW(i, name) printf("%d %s,", i, name);
#define BIT(x) ((x) == 0 || (x) == 1)
#if !BIT(TOK_CHAT_USES_TOOLS) || !BIT(TOK_CHAT_USES_DATE) \
    || !BIT(TOK_CHAT_USES_GENERATION_PROMPT) || !BIT(TOK_CHAT_TOOLS_REFUSED)
#error not 0 / 1
#endif
int main(void)
{
    TOK_CHAT_FIELDS(SHOW)
    printf("|%d ", TOK_CHAT_NFIELDS);
#ifdef TOK_CHAT_FIELD_name
    printf("%d ", TOK_CHAT_FIELD_name);
#else
    printf("- ");
#endif
    printf("%d %d %d %d %lu\n", TOK_CHAT_USES_TOOLS, TOK_CHAT_USES_DATE,
           TOK_CHAT_USES_GENERATION_PROMPT, TOK_CHAT_TOOLS_REFUSED,
           (unsigned long)TOK_CHAT_MAX_MESSAGES);
    return TOK_CHAT_FIELD_role + TOK_CHAT_FIELD_content - 1
        + TOK_CHAT_FIELD_reasoning_content - 2;
}
"""
    c, exe = tmp_path / "macros.c", tmp_path / "macros"
    c.write_text(src, encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(exe), str(c)], check=True)
    assert subprocess.run([str(exe)], capture_output=True, check=True).stdout == expected


def test_chat_add_max_messages(chat):
    # chat_add refuses the 2^16 + 1st message, room or not: the analysis
    # bounds the int arithmetic over the message count by that.
    render = chat("{{ messages | length == 65536 }}")
    assert render([("u", "")] * 65537, text_cap=1 << 17, max_msgs=65537) == \
        "full 65536;True"


def test_chat_undefined_field(chat):
    # transformers drops None fields: undefined, rendered as "" but an
    # error in +; none (a template literal) is not undefined.
    assert chat(_CHAT)([("user", None)]) == "<user>"
    assert chat("{% for m in messages %}{{ m.content + 'x' }}{% endfor %}")(
        [("user", None)]) == -2
    assert chat("{% for m in messages %}{{ m.content is defined }}"
                "{{ m.content == none }}{% endfor %}")([("u", None), ("u", "")]) == \
        "FalseFalseTrueFalse"


def test_chat_raise_exception(chat):
    render = chat("{% for m in messages %}{% if m.role == 'x' %}"
                  "{{ raise_exception('no x') }}{% endif %}{{ m.role }}{% endfor %}")
    assert render([("a", ""), ("b", "")]) == "ab"
    assert render([("a", ""), ("x", "")]) == -2


def test_chat_special_tokens(chat):
    # From the config; one the config does not name is undefined ("").
    render = chat("{{ bos_token }}|{{ eos_token }}|{{ pad_token is defined }}",
                  config={"bos_token": "<s>", "eos_token": {"content": "</s>"}})
    assert render([]) == "<s>|</s>|False"


def test_chat_set_scope(chat):
    # As Jinja: a set in a for body holds for the rest of the iteration;
    # each iteration starts with the outer value, which the loop leaves.
    assert chat("{% set x = 'a' %}{% for m in messages %}{{ x }}{% set x = m.role %}"
                "{{ x }};{% endfor %}{{ x }}")([("b", ""), ("c", "")]) == "ab;ac;a"
    # A set not taken, or of an earlier iteration: undefined.
    assert chat("{% for m in messages %}{% if m.role == 'u' %}{% set y = m.content %}"
                "{% endif %}{{ y is defined }}{% endfor %}")([("u", "1"), ("v", "")]) == \
        "TrueFalse"
    assert chat("{% for m in messages %}{{ y is defined }}{% set y = 'a' %}{% endfor %}")(
        [("u", "1"), ("v", "")]) == "FalseFalse"
    # Set in every branch: surely set (a bool has no undefined value).
    assert chat("{% for m in messages %}{% if loop.first %}{% set z = true %}{% else %}"
                "{% set z = false %}{% endif %}{{ z }}{% endfor %}")(
        [("u", "1"), ("v", "")]) == "TrueFalse"
    assert chat("{% for m in messages %}{% if loop.first %}{% if m.role == 'u' %}"
                "{% set z = true %}{% else %}{% set z = false %}{% endif %}{% else %}"
                "{% set z = false %}{% endif %}{{ z }}{% endfor %}")(
        [("u", "1"), ("u", "")]) == "TrueFalse"


def test_chat_messages_index(chat):
    render = chat("{{ messages[0].role }}|{{ messages[-1].role }}|{{ messages[-2].role }}|"
                  "{{ messages[5] is defined }}|{{ messages[-3] is defined }}")
    assert render([("a", ""), ("b", "")]) == "a|b|a|False|False"
    # A field of a message out of range: an error (of undefined).
    assert chat("{{ messages[5].role }}")([("a", "")]) == -2
    assert chat("{{ messages[-1].role }}")([]) == -2
    assert chat("{% if messages[0] %}y{% endif %}")([]) == ""


def test_chat_messages_index_bool_iu(chat):
    # messages[k] of a bool (Python's int: 0 / 1) and of an int maybe
    # undefined (undefined: an undefined message, as Jinja's getitem; its
    # field Jinja's error); outputs: jinja2's.
    from test_chat_differential import _reference
    for template in ("{{ messages[messages | length > 1].role }}",
                     "{{ messages[messages | length > 2] is defined }}",
                     "{% set k = messages | length > 1 %}{{ messages[k].content }}",
                     "{{ messages[[1, 0][messages | length - 1]] is defined }}",
                     "{{ messages[[2, 1][messages | length - 1]].role }}",
                     "{{ messages[[1, 0][messages | length - 2]].content }}",
                     "{{ messages[messages | length > 0] is defined }}",  # (past the end)
                     "{{ messages[messages | length > 0].role }}",
                     "{{ messages[[0, 5][messages | length - 1]] is defined }}"):
        render = chat(template)
        for messages in ([], [("user", "a")], [("user", "a"), ("assistant", "b")],
                         [("user", "a"), ("assistant", "b"), ("system", "c")]):
            assert render(messages) == _reference(template, messages, False), (template, messages)


def test_chat_int_set_in_branch(chat):
    # An int set only in a branch (in a for: per iteration), read where it
    # may be unset: undefined there (as Jinja: its output "", arithmetic and
    # ordering Jinja's error, is defined false); outputs: jinja2's.
    from test_chat_differential import _reference
    for template in (
            "{% if messages %}{% set x = messages | length %}{% endif %}[{{ x }}]",
            "{% if messages | length > 1 %}{% set x = 2 %}{% endif %}{{ x is defined }}",
            "{% if messages %}{% set x = messages | length %}{% endif %}{{ x + 1 }}",
            "{% if messages %}{% set x = messages | length %}{% else %}{% set x = 0 %}{% endif %}"
            "{{ x - 1 }}",
            "{% for m in messages %}{% if loop.first %}{% set k = loop.index %}{% endif %}"
            "({{ k }}{{ k is defined }}){% endfor %}",
            "{% if messages %}{% set x = messages | length %}{% endif %}"
            "{% if x is defined and x > 1 %}many{% endif %}",
            "{% if messages %}{% set x = 1 %}{% endif %}{% if x %}y{% endif %}",
            "{% if messages %}{% if bos_token %}{% set x = 1 %}{% else %}{% set x = 2 %}"
            "{% endif %}{% endif %}{% if x %}y{% endif %}",
            "{% if messages %}{% if messages | length > 1 %}{% set x = 1 %}{% endif %}"
            "{% else %}{% set x = 2 %}{% endif %}{% if x %}y{% endif %}{{ x }}",
            "{% if messages | length > 1 %}{% set x = messages | length %}{% endif %}"
            "{{ [x] | tojson }}{% set ns = namespace(a=0) %}{% set ns.a = x %}{{ ns.a }}",
            "{% macro f() %}{% if messages | length > 1 %}{% set y = 2 %}{% endif %}"
            "{{ y is defined }}{{ y }}{% endmacro %}{{ f() }}"):
        render = chat(template)
        for messages in ([], [("user", "a")], [("user", "a"), ("assistant", "b")]):
            assert render(messages) == _reference(template, messages, False), (template, messages)


def test_chat_messages_slice(chat):
    render = chat("{% set rest = messages[1:] %}{% for m in rest %}{% if loop.first %}^"
                  "{% endif %}{{ m.role }}{% endfor %}|{{ rest[0].role }}|{{ rest[-1].role }}|"
                  "{{ rest | length > 1 }}|{{ messages[5:] | length == 0 }}")
    assert render([("a", ""), ("b", ""), ("c", "")]) == "^bc|b|c|True|True"
    assert chat("{% for m in messages[-0:] %}{{ m.role }}{% endfor %}")([("a", "")]) == "a"
    assert chat("{% for m in messages[1:] %}{% if loop.last %}^{% endif %}{{ m.role }}"
                "{% endfor %}")([("a", "")]) == ""
    # [k:] of an int known at the render, k < 0 from the end (Python's).
    render = chat("{% set lm = messages[1:] %}{% for m in lm %}{% for f in lm[loop.index:] %}"
                  "{{ f.role }}{% endfor %};{% endfor %}|{% for m in messages[-2:] %}{{ m.role }}"
                  "{% endfor %}|{% for m in messages[-9:] %}{{ m.role }}{% endfor %}|"
                  "{% for m in lm[-1:] %}{{ m.role }}{% endfor %}|{% for m in messages %}"
                  "{{ messages[loop.index0 - 2:] | length }}{% endfor %}")
    assert render([("a", ""), ("b", ""), ("c", ""), ("d", "")]) == "cd;d;;|cd|abcd|d|2143"
    assert render([]) == "||||"
    assert chat("{% for m in messages[none:] %}{{ m.role }}{% endfor %}")([("a", "")]) == "a"
    # Of an int maybe undefined (Jinja's error), of a bool (Python's int).
    from test_chat_differential import _reference
    template = ("{% for m in messages[[1, 0][messages | length - 1]:] %}{{ m.role }}"
                "{% endfor %}|"
                "{% for m in messages[messages | length > 2:] %}{{ m.role }}{% endfor %}")
    for msgs in ([], [("a", "")], [("a", ""), ("b", "")], [("a", ""), ("b", ""), ("c", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False)
    # A conditional of two of them: the one of the test (NVIDIA-Nemotron-
    # Nano-9B-v2's messages = messages[1:] if ... else messages).
    template = ("{% set messages = messages[1:] if messages and messages[0].role == 's' "
                "else messages %}{% for m in messages %}{{ m.role }}{% endfor %}|"
                "{{ messages | length }}{{ (messages[2:] if messages | length > 2 else "
                "messages[1:])[0].role | default('-') }}|"
                "{% for m in (messages if messages else messages[1:]) %}{{ loop.last }}"
                "{% endfor %}|{% for m in (messages[1:] if messages | length > 2 else messages)"
                "[::-1] %}{{ m.role }}{% endfor %}|{{ (messages[2:] if messages else messages)"
                " | selectattr('role', 'equalto', 'b') | list | length }}")
    for msgs in ([], [("s", "")], [("s", ""), ("u", ""), ("a", "")], [("u", ""), ("a", "")],
                 [("u", ""), ("a", ""), ("b", ""), ("c", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs
    # With an end ([:k], [a:b], k < 0 from the end, as Python's): Kimi-K2.5's
    # messages[:ns.k + 1], NVIDIA-Nemotron's messages = messages[:-1] in an if.
    template = ("{% set ns = namespace(k=-1) %}{% for m in messages %}{% if m.role == 'a' %}"
                "{% set ns.k = loop.index0 %}{% endif %}{% endfor %}"
                "{% set h = messages[:ns.k + 1] %}{% set t = messages[ns.k + 1:] %}"
                "{% for m in h %}{{ m.role }}{{ loop.length }}{{ loop.last }}{% endfor %}|"
                "{% for m in t %}{{ m.role }}{% endfor %}|{{ h | length }}{{ h[-1] is defined }}"
                "{{ h[5] is defined }}{{ h[0] is defined }}{{ h[-9] is defined }}|"
                "{% if h %}h{% endif %}|{% for m in messages[1:-1] %}{{ m.role }}"
                "{% if not loop.last %}{{ loop.nextitem.role }}{% endif %}{% endfor %}|"
                "{% for m in messages[2:1] %}x{% endfor %}{{ messages[2:1] | length }}"
                "{{ messages[-9:9] | length }}{{ messages[:-9] | length }}|"
                "{% for m in messages[:3][1:] %}{{ m.role }}{% endfor %}"
                "{% set m1 = messages[1:] %}{% for m in m1[:1] %}{{ m.role }}{% endfor %}"
                "{% for m in messages[:-1][::-1] %}{{ m.role }}{{ loop.index }}{% endfor %}|"
                "{% set messages = messages[1:] if messages and messages[0].role == 's' "
                "else messages %}{% if messages and messages[-1].role == 'a' %}"
                "{% set messages = messages[:-1] %}{% endif %}{% for m in messages %}"
                "{{ m.role }}{% endfor %}{{ messages | length }}")
    for msgs in ([], [("s", "")], [("a", "")], [("s", ""), ("u", ""), ("a", "")],
                 [("u", ""), ("a", ""), ("b", ""), ("c", "")],
                 [("s", ""), ("u", ""), ("a", ""), ("t", ""), ("a", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs
    # A variable of one set from its own (start and end of the old ones), in
    # a for; a for with a test over one (loop.previtem, loop.length); a
    # macro's argument.
    template = ("{% macro f(x) %}{{ x | length }}{% for m in x %}{{ m.role }}{% endfor %}"
                "{% endmacro %}{% set x = messages %}{% set x = x[1:-1] %}"
                "{% for m in x %}{{ m.role }}{% endfor %}|{% set x = x[1:] %}{{ x | length }}|"
                "{% for m in messages %}{% set y = messages[loop.index0:loop.index0 + 2] %}"
                "{{ y | length }}{{ y[-1].role }};{% endfor %}|"
                "{% for m in messages[:-1] if m.role != 'u' %}{{ m.role }}{{ loop.length }}"
                "{% if not loop.first %}{{ loop.previtem.role }}{% endif %}{% endfor %}|"
                "{{ f(messages[1:3]) }}|{{ f(messages[:0]) }}")
    for msgs in ([], [("s", "")], [("s", ""), ("u", ""), ("a", "")],
                 [("u", ""), ("a", ""), ("u", ""), ("c", ""), ("d", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs
    # Its list (of its end too); a variable of one set again in a for, as
    # the messages where an if did not run (the outer's end); one of a
    # slice of one (in a variable: no C expression of its bounds twice).
    template = ("{{ messages[:-1] | list | length }}{% for m in messages[1:3] | list %}"
                "{{ m.role }}{% endfor %}|{% set x = messages[:-1] %}{% for m in messages %}"
                "{% if m.role == 'z' %}{% set x = messages %}{% endif %}{{ x | length }}"
                "{% endfor %}|{% set y = messages[1:] %}{% for m in y[:1] %}{{ m.role }}"
                "{% endfor %}{% set z = messages[1:-1] %}{{ z[1:2] | length }}")
    for msgs in ([], [("s", "")], [("s", ""), ("u", ""), ("a", "")],
                 [("u", ""), ("a", ""), ("z", ""), ("c", ""), ("d", "")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs
    # A test of one evaluates its end too (a stop that fails: Jinja's error).
    for test in ("defined", "none", "iterable", "mapping"):
        for z in ("ns.z", "ns.z + 1"):  # (0: the render fails)
            template = ("{% set ns = namespace(z=0) %}{{ messages[:1 % (" + z + ")] is "
                        + test + " }}")
            for msgs in ([], [("a", "")]):
                assert chat(template)(msgs) == _reference(template, msgs, False), (test, msgs)


def test_chat_set_concat(chat):
    # A variable set to a + b: its parts, no memory of its own.
    render = chat("{% set s = 'a' + bos_token %}{% set s = s + '|' + s %}{{ s }}"
                  "{% if s == 'a<s>|a<s>' %}Y{% endif %}{{ s is string }}",
                  config={"bos_token": "<s>"})
    assert render([]) == "a<s>|a<s>YTrue"
    assert chat("{% for m in messages %}{% set p = m.role + ':' %}{{ p + m.content }};"
                "{% endfor %}")([("u", "1"), ("v", "2")]) == "u:1;v:2;"
    # Per iteration from the outer value, as any set in a for body.
    assert chat("{% set s = 'x' %}{% for m in messages %}{{ s }}{% set s = s + m.role %}"
                "{{ s }};{% endfor %}{{ s }}")([("u", "1"), ("v", "2")]) == "xxu;xxv;x"
    # + of undefined or none: Jinja's error.
    assert chat("{% for m in messages %}{% set s = m.content + '!' %}{{ s }}{% endfor %}")(
        [("u", None)]) == -2
    assert chat("{% if messages[0].content is defined %}{% set x = messages[0].content %}"
                "{% endif %}{% set y = x + 'b' %}{{ y }}")([("u", None)]) == -2
    assert chat("{% set y = none %}{% for m in messages %}{% set y = y + 'b' %}{% endfor %}"
                "{{ y }}")([]) == "None"


def test_chat_concat_compare(chat):
    # One value of a cat variable, the other a plain string; ==, truth.
    render = chat("{% if messages[0].role == 'system' %}{% set sys = messages[0].content %}"
                  "{% else %}{% set sys = 'def' + '.' %}{% endif %}{{ sys }}|"
                  "{{ sys == 'def.' }}|{{ sys != 'S' }}")
    assert render([("system", "S")]) == "S|False|False"
    assert render([("user", "S")]) == "def.|True|True"
    assert chat("{% set e = '' + '' %}{% if e %}T{% else %}F{% endif %}{% set f = '' + 'a' %}"
                "{% if f %}T{% endif %}{{ f == 'a' }}{{ 'a' == f }}{{ f == 'ab' }}"
                "{{ f + 'b' == 'a' + 'b' }}")([]) == "FTTrueTrueFalseTrue"
    # + of ints: their sum, also into a variable.
    assert chat("{% for m in messages %}{{ loop.index0 + 1 > 1 }}{% endfor %}")(
        [("u", "1"), ("v", "2")]) == "FalseTrue"
    assert chat("{% set k = 1 %}{% set n = k + messages | length %}{{ n == 3 }}")(
        [("u", "1"), ("v", "2")]) == "True"


def test_chat_tools_set_over(chat):
    # tools set over in a for (GLM-4: from a message field): the tools of
    # the call are parsed (bad JSON: an error) but not read (-Werror).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{% if m.tools is defined %}{% set tools = m.tools %}"
                "{{ tools }}{% endif %}{% endfor %}")
    render = chat(template)
    msgs = [("u", "a", {"tools": "t"}), ("v", "b")]
    assert render(msgs) == _reference(template, msgs, False) == "t"


def test_chat_no_tools(chat):
    # The C API has no tools: tools and documents are none, a message's
    # tool_calls undefined unless set; what that rules out is not
    # translated (here: filters not supported yet).
    assert chat("{{ tools }}|{{ tools is none }}|{{ tools | tojson }}|{{ documents is defined }}|"
                "{{ tools | tojson(indent=2) }}")([]) == "None|True|null|True|null"
    assert chat("{% if tools %}{{ tools | first }}{% elif not documents %}n{% else %}"
                "{{ x | first }}{% endif %}")([]) == "n"
    assert chat("{% for m in messages %}{{ m.tool_calls is defined }}"
                "{% for t in m.tool_calls %}{{ t.id }}{% endfor %}{% endfor %}")(
        [("u", "1")]) == "False"
    assert chat("{% if tools and tools | first %}a{% endif %}{% if documents or 1 %}b{% endif %}")(
        []) == "b"
    # Iterating none: Jinja's error; a field of a message out of range too.
    assert chat("{% for t in tools %}x{% endfor %}")([]) == -2
    assert chat("{{ messages[5].tool_calls is defined }}")([("u", "")]) == -2
    assert chat("{% for m in messages %}{{ m.x | tojson }}{% endfor %}")([("u", "")]) == -2


def test_chat_folding(chat):
    # Folded by the analysis: through variables and and / or; the C API
    # has no none field; after a raise (never runs: not translated).
    assert chat("{% set x = none %}{% for m in messages %}{% if x is none and m.content "
                "is not none %}{{ m.role }}{% endif %}{% if m.content is none %}{{ x | first }}"
                "{% endif %}{% endfor %}")([("u", "1")]) == "u"
    assert chat("{% for m in messages %}{% if m.role == 'x' %}{{ raise_exception('no') }}"
                "{% if false and foo() %}{% endif %}{% endif %}{{ m.role }}{% endfor %}")(
        [("u", "")]) == "u"


def test_chat_dead_stores(chat):
    # A set never read is removed (the C translation would refuse these);
    # one whose value may fail stays (it fails the render).
    assert chat("{% set x = 1 %}{% set x = 'a' %}{% for m in messages %}"
                "{% set ns = namespace(a=1) %}{% set ns.a = 'b' %}{{ m.role }}{% endfor %}")(
        [("u", "")]) == "u"
    assert chat("{% for m in messages %}{% set x = messages[5].role %}{% endfor %}x")(
        [("u", "")]) == -2  # the render's error
    # Kept as well (Jinja fails them): an order of a string and an int
    # (Jinja's error where reached), a slice by a string (not translated).
    render = chat("{% for m in messages %}{% set x = m.role < 1 %}{% endfor %}x")
    assert (render([("u", "")]), render([])) == (-2, "x")
    with pytest.raises(UnsupportedError):
        chat("{% set x = messages[bos_token:] %}")


def test_chat_narrowing(chat):
    # A test of a field narrows its kinds in the branches: the else of
    # "is string" has only undefined (the C API's fields), whose item
    # fails (Jinja too); so in a for over the messages (of its message).
    render = chat("{% if messages[0]['content'] is string %}{{ messages[0]['content'] }}"
                  "{% else %}{{ messages[0]['content'][0]['text'] }}{% endif %}"
                  "{% for m in messages %}{% if m.content is not defined %}"
                  "{{ m.content.text }}{% endif %}{{ m.role }}{% endfor %}")
    assert render([("u", "a")]) == "au"
    assert render([("u", None)]) == -2
    assert render([("u", "a"), ("v", None)]) == -2
    assert render([]) == -2  # messages[0]: undefined, its content fails
    # Narrowed by not, and (true), or (false); a variable too: its
    # attribute where undefined fails.
    render = chat("{% set c = messages[0].content %}"
                  "{% if not (c is defined or add_generation_prompt) %}{{ c.text }}{% endif %}"
                  "{% if c is not defined and add_generation_prompt %}{{ c[0] }}{% endif %}"
                  "{% if messages[0].role is defined %}{{ messages[0].role }}{% endif %}")
    assert render([("u", "a")], agp=False) == "u"
    assert render([("u", None)], agp=False) == -2
    assert render([("u", None)], agp=True) == -2
    assert render([("u", "a")], agp=True) == "u"
    assert chat("{% set c = messages[0].content %}"
                "{% if not (c is defined and add_generation_prompt) %}x"
                "{% elif c is string or c.text %}{{ c }}{% endif %}")(
        [("u", "a")], agp=True) == "a"


def test_chat_mod(chat):
    # Python's %: the sign of the divisor; by 0 the render fails.
    render = chat("{% for m in messages %}{% if (loop.index0 - 1) % 3 == 2 %}a{% endif %}"
                  "{% if loop.index % -2 == -1 %}b{% endif %}"
                  "{% if loop.index0 % (messages | length - 2) == 0 %}z{% endif %}"
                  "{% if (loop.index0 - 7) % 3 == 2 %}c{% endif %}|"
                  "{% endfor %}")
    assert render([("u", ""), ("v", ""), ("w", "")]) == "abzc|z|bz|"
    assert render([("u", ""), ("v", "")]) == -2  # % 0
    assert chat("{{ 7 % -3 == -2 and -7 % 3 == 2 }}")([]) == "True"


def test_chat_floordiv(chat):
    """a // b of ints (docs: Expressions): Python's (rounded toward minus
    infinity); by 0 the render fails; a bool as 1 / 0; known ones folded."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}]
    for t in ("{% for m in messages %}{{ loop.index0 // 2 }}{{ (loop.index0 - 3) // 2 }}"
              "{{ loop.index // -2 }}{{ -loop.index // -3 }};{% endfor %}",
              "{{ (messages | length) // 2 }}{{ 7 // 2 }}{{ -7 // 2 }}{{ 7 // -2 }}"
              "{{ true // 1 }}",
              "{{ 1 // (messages | length - 1) }}",
              "{% if (messages | length) // 2 == 1 %}one{% endif %}",
              "{{ tools | length == (messages | length) // 2 }}",
              "{% set ns = namespace(n=1) %}{% for m in messages %}{% set ns.n = ns.n * 7 %}"
              "{% endfor %}{{ ns.n // 3 }}{{ ns.n // -3 }}"):
        for msgs in ([("u", "a")], [("u", "a"), ("v", "b"), ("w", "c")]):
            ref = _reference(t, msgs, False, tools=tools)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    assert _reference("{{ 1 // (messages | length - 1) }}", [("u", "a")], False) == -2
    # of a value of the tools: Python's int of an int, a bool (else the
    # render fails), as for * (also %)
    t = ("{{ tools[0].n // 2 }}|{{ 2 // tools[1].n }}|{{ tools[0].n % 3 }}|"
         "{{ (messages | length) % tools[1].n }}|{{ tools[2] // 1 }}")
    tl = [{"n": 7}, {"n": -3}, True]
    for msgs in ([("u", "a")], [("u", "a"), ("v", "b")]):
        ref = _reference(t, msgs, False, tools=tl)
        assert ref != -2
        assert chat(t)(msgs, tools=tl) == ref, msgs
    for tl in ([{"n": 7}, {"n": 0}, 1], [{"n": "x"}, {"n": 1}, 1]):
        assert _reference(t, [("u", "a")], False, tools=tl) == -2
        assert chat(t)([("u", "a")], tools=tl) == -2, tl


def test_chat_even_odd_divisibleby(chat):
    """The tests even, odd, divisibleby(n) of ints known at the render:
    Jinja's value % 2 == 0, % 2 == 1, % n == 0 (Python's %: a negative
    value odd; of 0 Python's error)."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}, "n": -3}, {"type": "x", "n": 2}]
    ok = ("{% for m in messages %}{{ loop.index is even }}{{ loop.index is odd }}"
          "{{ loop.index is divisibleby 3 }}{{ loop.index0 is divisibleby(-2) }}{% endfor %}",
          "{{ messages | length is even }}{{ (messages | length - 4) is odd }}"
          "{{ 6 is divisibleby(messages | length) }}{{ (2 - messages | length) is even }}",
          "{% for t in tools %}{{ t.n is odd }}{{ 6 is divisibleby t.n }}{% endfor %}",
          "{{ true is odd }}{{ (messages | length > 1) is even }}{{ 7 is odd }}"
          "{{ messages | length is not divisibleby 2 }}"
          "{{ 6 is divisibleby(num=messages | length) }}")
    fails = ("{{ 3 is divisibleby(messages | length - 1) }}",)
    for t in ok + fails:
        for msgs in ([("u", "a")], [("u", "a"), ("v", "b"), ("w", "c")]):
            ref = _reference(t, msgs, False, tools=tools)
            if t in ok:
                assert ref != -2
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    assert _reference(fails[0], [("u", "a")], False) == -2  # (3 % 0)


def test_chat_pow(chat):
    """a ** b of ints (docs: Expressions): Python's int of an exponent
    surely >= 0 (beyond 32 bits: the render fails); a bool as 1 / 0; an
    exponent maybe negative (Python's float) not translated."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}]
    for t in ("{% for m in messages %}{{ loop.index ** 2 }},{{ 2 ** loop.index0 }},"
              "{{ (-2) ** loop.index }},{{ (loop.index0 - 1) ** 3 }},{{ 0 ** loop.index0 }},"
              "{{ (-1) ** loop.index0 }},{{ 1 ** loop.index }};{% endfor %}",
              "{{ (messages | length) ** 2 }}{{ 2 ** 10 }}{{ (-3) ** 3 }}{{ 0 ** 0 }}"
              "{{ true ** 5 }}{{ 3 ** false }}{{ 2 ** 31 - 1 }}",
              "{% if (messages | length) ** 2 == 9 %}nine{% endif %}",
              "{{ 2 * 3 ** 2 }}|{{ -2 ** 2 }}|{{ 2 ** 3 ** 2 }}",
              "{% set ns = namespace(n=1) %}{% for m in messages %}{% set ns.n = ns.n * 7 %}"
              "{% endfor %}{{ ns.n ** 2 }}{{ (-ns.n) ** 3 }}"):
        for msgs in ([("u", "a")], [("u", "a"), ("v", "b"), ("w", "c")]):
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # known ones folded (beyond 32 bits too: Python's int)
    t = ("{{ 3 ** 50 }}|{{ (-2) ** 65 }}|{{ 3 ** 50 > 1 }}|"
         "{% if 2 ** 70 > messages | length %}y{% endif %}")
    assert chat(t)([("u", "a")]) == _reference(t, [("u", "a")], False) != -2
    # of values known only at the render, beyond 32 bits: the render fails
    t = "{{ 10 ** (messages | length * 4) }}{{ 2 ** (messages | length + 29) }}"
    assert chat(t)([("u", "a")]) == _reference(t, [("u", "a")], False)
    assert chat(t)([("u", "a"), ("v", "b"), ("w", "c")]) == -2
    # of a value of the tools as base: Python's int of an int, a bool
    t = "{{ tools[0].n ** 2 }}|{{ tools[1] ** 3 }}"
    for tl in ([{"n": -7}, True], [{"n": 3}, False]):
        ref = _reference(t, [("u", "a")], False, tools=tl)
        assert ref != -2
        assert chat(t)([("u", "a")], tools=tl) == ref, tl
    for tl in ([{"n": "x"}, 1], [{"n": 1 << 20}, 1]):
        assert chat(t)([("u", "a")], tools=tl) == -2, tl
    # an exponent maybe negative: Python's float, not translated (of the
    # tools: translated as if none were passed, rendering with them fails)
    for t in ("{{ 2 ** (messages | length - 2) }}", "{{ 2 ** -1 }}"):
        with pytest.raises(UnsupportedError, match=r"\*\* of"):
            chat(t)
    # an exponent beyond a float's range: not translated (not Python's
    # OverflowError at the translation)
    with pytest.raises(UnsupportedError):
        chat("{{ (messages | length) ** (10 ** 400) }}")
    t = "{{ 2 ** tools[0].n }}"
    assert _reference(t, [("u", "a")], False, tools=[{"n": 2}]) == "4"
    assert chat(t)([("u", "a")], tools=[{"n": 2}]) == -2


def test_chat_str_times_int(chat):
    """s * n, n * s of a string and an int (docs: Expressions): Python's
    repetition (n <= 0: ""), a bool as 1 / 0; known ones folded."""
    from test_chat_differential import _reference

    for t in ("{{ '-' * 3 }}|{{ 2 * 'ab' }}|{{ 'x' * 0 }}|{{ 'x' * -2 }}|{{ 'ab' * true }}",
              "{{ '=' * (messages | length) }}|{{ (messages | length) * 'ab' }}"
              "|{{ 'x' * (messages | length - 2) }}|{{ '' * (messages | length) }}",
              "{% for m in messages %}{{ '  ' * loop.index0 }}{{ m.role * 2 }}"
              "{{ m.content * loop.index }};{% endfor %}",
              "{{ ('a' ~ messages[0].role) * 2 }}"
              "|{{ (messages[0].role + '.') * (messages | length) }}",
              "{% set s = '=' %}{% set n = messages | length %}{{ s * n }}{{ (s * n) | length }}"
              "{% if s * n == '===' %}three{% endif %}",
              "{{ 'é' * (messages | length > 1) }}|{{ ('x' * (messages | length)) | upper }}"):
        for msgs in ([("u", "a")], [("u", "a"), ("v", "bc"), ("w", "")]):
            ref = _reference(t, msgs, False)
            assert ref != -2
            assert chat(t)(msgs) == ref, (t, msgs)
    # an int maybe undefined (undefined: Jinja's error, the render fails)
    t = "{% if messages | length > 1 %}{% set n = 2 %}{% endif %}{{ n * 'a' }}{{ 'b' * n }}"
    for msgs in ([("u", "a")], [("u", "a"), ("v", "bc")]):
        assert chat(t)(msgs) == _reference(t, msgs, False), msgs
    # of none (a message's content none): Jinja's error, the render fails
    t = "{{ messages[0].content * 2 }}"
    assert _reference(t, [("u", None)], False) == -2
    assert chat(t)([("u", None)]) == -2


def test_chat_neg(chat):
    # -a of an int (of one checked at run time too: it fits).
    render = chat("{% for m in messages %}{{ -loop.index % 3 == 2 }}"
                  "{{ -(loop.index0 - 1) == 0 }}{{ -(loop.index0 - 1) < 0 }}|{% endfor %}")
    assert render([("u", "")] * 3) == "TrueFalseFalse|FalseTrueFalse|FalseFalseTrue|"
    render = chat("{% set ns = namespace(n=1) %}{% for m in messages %}"
                  "{% set ns.n = ns.n + ns.n %}{% endfor %}{{ (-ns.n) < 0 }}")
    assert render([("u", "")] * 2) == "True"
    assert render([("u", "")] * 30) == "True"


def test_chat_helper_unused(chat):
    # A helper asked for by a translation done for its kind only (the
    # branches of a conditional split per branch) is left out: an unused
    # static function fails -Werror.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{% set ns.s = ns.s + 'u' %}{% endfor %}"
                  "{{ messages[0].role if add_generation_prompt else ns.s + messages[-1].role }}")
    assert render([("a", "x"), ("b", "y")]) == "uub"
    assert render([("a", "x")], agp=True) == "a"
    assert render([], agp=True) == -2  # (an attribute of undefined)
    # A literal naming one calls none.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{% set ns.s = ns.s + 'u' %}{% endfor %}tok_s(\\\"tok_s(*/"
                  "{{ messages[0].role if add_generation_prompt else ns.s + messages[-1].role }}")
    assert render([("a", "x")]) == 'tok_s(\\"tok_s(*/ua'


def test_chat_eq_acc_acc(chat):
    # == / != of two growing strings (or a conditional of them): byte by
    # byte across their parts (the parts' boundaries differ), a top-level
    # append, a loop's, a reversed loop's.
    render = chat("{% set ns = namespace(a='', b='x', c='') %}"
                  "{% for m in messages %}{% set ns.a = ns.a + m.role + m.content %}{% endfor %}"
                  "{% for m in messages[::-1] %}{% set ns.c = ns.c + m.role %}{% endfor %}"
                  "{% set ns.b = ns.b + 'y' %}"
                  "{{ ns.a == ns.b }}{{ ns.a != ns.b }}{{ ns.c == ns.a }}"
                  "{{ (ns.a if add_generation_prompt else ns.c) == ns.b }}|"
                  "{% for m in messages %}{{ ns.a == ns.c }}{% set ns.c = ns.c + '' %}"
                  "{% endfor %}")
    for messages, agp, want in [
            ([("x", "y")], False, "TrueFalseFalseFalse|False"),
            ([("x", "y")], True, "TrueFalseFalseTrue|False"),
            ([("xy", "")], True, "TrueFalseTrueTrue|True"),
            ([("", "x"), ("y", "")], False, "TrueFalseFalseFalse|FalseFalse"),
            ([("x", ""), ("x", "")], False, "FalseTrueTrueFalse|TrueTrue"),
            ([], False, "FalseTrueTrueFalse|"),
            ([("x", "yz")], True, "FalseTrueFalseFalse|False"),
            ([("ab", "")], False, "FalseTrueTrueFalse|True")]:
        assert render(messages, agp=agp) == want, (messages, agp)
    # In the loop appending: before and after this message's append.
    render = chat("{% set ns = namespace(a='', c='') %}"
                  "{% for m in messages %}{% set ns.a = ns.a + m.role %}{% endfor %}"
                  "{% for m in messages %}{{ ns.a == ns.c }}{% set ns.c = ns.c + m.role %}"
                  "{{ ns.a == ns.c }}{{ ns.c == ns.a + '' }}|{% endfor %}")
    assert render([("x", ""), ("y", "")]) == "FalseFalseFalse|FalseTrueTrue|"
    assert render([("ab", ""), ("", "")]) == "FalseTrueTrue|TrueTrueTrue|"


def test_chat_strftime(chat):
    # strftime_now(fmt) of the caller's date as Python's strftime (glibc's:
    # %Y unpadded); defined; no date (NULL) or an invalid one: the render
    # fails.
    fmt = "%Y|%y|%m|%d|%e|%j|%b|%B|%a|%A|%%|é"
    render = chat("{% if strftime_now is defined %}{{ strftime_now('" + fmt + "') }}"
                  "{% endif %};{{ strftime_now('%d %b %Y') + '!' }}")
    for date in [(2024, 2, 29), (2026, 1, 2), (2100, 12, 31), (1, 1, 1), (999, 3, 7),
                 (9999, 12, 31), (2000, 3, 1)]:
        d = datetime.date(*date)
        assert render([], date=date) == d.strftime(fmt) + ";" + d.strftime("%d %b %Y") + "!"
    for date in [None, (2023, 2, 29), (1900, 2, 29), (0, 1, 1), (10000, 1, 1), (2024, 13, 1),
                 (2024, 4, 31), (2024, 1, 0)]:
        assert render([], date=date) == -2, date
    assert chat("{{ 'x' }}")([], date=None) == "x"  # (no call: no date needed)
    for template in ["{{ strftime_now('%H') }}", "{{ strftime_now('%') }}",
                     "{{ strftime_now('a\\x00%Y') }}",
                     "{{ strftime_now(fmt) }}", "{{ strftime_now }}"]:
        with pytest.raises(UnsupportedError):
            chat(template)


def test_chat_trim(chat):
    # Python's str.strip: its whitespace (Unicode's, in UTF-8) from both
    # ends; undefined: "", none: "None".
    render = chat("{{ messages[0].content | trim }}|{{ messages[0].role | trim }}|"
                  "{{ none | trim }}{{ messages[5] is defined }}")
    spaces = [chr(c) for c in range(0x110000) if chr(c).isspace()]
    near = ["\u200b", "\u180e", "\x84", "\xa1", "\u2027", "\u202a", "\u3001", "\u1681",
            "\u205e", "\u202e", "\U00012000", "\x1b", "\x08", "\x0e", "!"]
    for s in spaces + near:
        for content in [s, s + "a" + s, "a" + s + s, s * 3 + "b"]:
            assert render([("u", content)]) == content.strip() + "|u|NoneFalse", repr(content)
    assert render([("u", None)]) == "|u|NoneFalse"
    render = chat("{{ (none if add_generation_prompt else messages[0].content) | trim }}")
    assert render([("u", " a ")], agp=True) == "None"  # (at run time)
    assert render([("u", " a ")]) == "a"
    # Of a + b: part by part, the strip of the whole (a part all
    # whitespace, an empty one); of a variable maybe undefined.
    render = chat("{% for m in messages %}[{{ ('\\n' + m.role + ' ' + m.content + '\\t') | trim }}|"
                  "{% if m.role != 'x' %}{% set v = m.content + ' ' %}{% endif %}{{ v | trim }}]"
                  "{% endfor %}")
    for role in ["x", " ", "\u3000a "]:
        for content in ["", " ", " a b ", "\u2028"]:
            whole = ("\n" + role + " " + content + "\t").strip()
            v = "" if role == "x" else content.strip()
            assert render([(role, content)]) == "[" + whole + "|" + v + "]", (role, content)


def test_chat_rope_by_kind(chat):
    # A variable set to a value translated as parts with no + at its top (a
    # macro's output of several, a filter of a + b): a rope too (in one
    # branch, a string in the other).
    render = chat("{% macro g(a, b) %}{{ a }}{{ b }}{% endmacro %}{% for m in messages %}"
                  "{% set t = g(m.role, 'x') %}{{ t }}{{ t == m.role + 'x' }}|"
                  "{% if m.role == 'a' %}{% set y = m.content %}"
                  "{% else %}{% set y = (' ' + m.role + '!') | trim %}{% endif %}{{ y }}|"
                  "{% set w = (messages[0].role + m.content) | string %}{{ w }}]{% endfor %}")
    assert render([("a", "x"), ("b", " y")]) == "axTrue|x|ax]bxTrue|b!|a y]"
    assert render([("a", None)]) == -2


def test_chat_rope_or_none(chat):
    # A variable set to a + b of strings or to none: none, not the string
    # "None", where it is read as one string (a method, a filter, a test).
    from test_chat_differential import _reference

    template = ("{% set c = none %}{% if messages %}{% set c = '<' + messages[0].role + ' ' %}"
                "{% endif %}[{{ c is none }}|{{ c }}|{{ c.strip() }}|{{ c | first }}|"
                "{{ c | length }}|{{ c.startswith('<') }}|{{ c | trim }}]")
    render = chat(template)
    for msgs in ([("user", "a")], [("\u00e9b", "x"), ("a", "y")]):
        assert render(msgs) == _reference(template, msgs, False)
    assert render([]) == -2  # none.strip(): Jinja's error
    for tail in ["{{ c | first }}", "{{ c | length }}", "{{ c.startswith('N') }}"]:
        template = ("{% set c = none %}{% if messages %}{% set c = '<' + messages[0].role %}"
                    "{% endif %}" + tail)
        assert chat(template)([]) == -2
        assert chat(template)([("user", "a")]) == _reference(template, [("user", "a")], False)
    # Or undefined (not set): undefined, not "".
    template = ("{% if messages %}{% set c = '<' + messages[0].role %}{% endif %}"
                "[{{ c | length }}|{{ c | first }}|{{ c.strip() }}]")
    assert chat(template)([]) == -2  # undefined.strip(): Jinja's error
    assert chat(template)([("user", "a")]) == _reference(template, [("user", "a")], False)
    template = "{% if messages %}{% set c = '<' + messages[0].role %}{% endif %}[{{ c | length }}]"
    assert chat(template)([]) == _reference(template, [], False) == "[0]"
    # Every use that joins it, of none and of undefined (also where Jinja
    # renders: an output, trim, a test, of undefined a filter); a slice of
    # undefined (of none refused, see test_chat_str_slice).
    tails = ["{{ c }}|{{ c | trim }}|{{ c is none }}|{{ c is defined }}", "{{ c | last }}",
             "{{ c | list }}", "{{ c | join('-') }}", "{{ c | tojson }}",
             "{{ c.replace('<', '>') }}", "{{ c | replace('<', '>') }}"]
    for head, tail in [*(("{% set c = none %}", x) for x in tails),
                       *(("", x) for x in [*tails, "{{ c[1:] }}"])]:
        template = (head + "{% if messages %}{% set c = '<' + messages[0].role %}{% endif %}["
                    + tail + "]")
        render = chat(template)
        for msgs in ([], [("user", "a")]):
            assert render(msgs) == _reference(template, msgs, False), (template, msgs)


def test_chat_int_checked(chat):
    # Int arithmetic the analysis cannot bound to 32 bits (a counter growing
    # per message by 2^16: 2^16 messages; in a nested for; set through a
    # variable) is checked at run time: within 32 bits Python's result.
    render = chat("{% set ns = namespace(a=0, b=0, c=0) %}{% for m in messages %}"
                  "{% set ns.a = 65536 + ns.a %}{% for k in messages %}{% set ns.b = ns.b + 1 %}"
                  "{% endfor %}{% set x = ns.c - 1 %}{% set ns.c = x %}{% endfor %}"
                  "{{ ns.a == 131072 }}{{ ns.b == 4 }}{{ ns.c == -2 }}"
                  "{% for m in messages %}{{ (loop.index - 2147483000 - loop.length) < 0 }}"
                  "{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "TrueTrueTrueTrueTrue"
    # Beyond [-2^31 + 1, 2^31 - 1]: the error flag (Python's ints are
    # unbounded), of + and of -; a comparison its intervals decide: folded.
    render = chat("{{ messages | length + 2147483646 }}")
    assert render([("a", "x")]) == "2147483647"
    assert render([("a", "x")] * 2) == -2
    render = chat("{{ -2147483646 - (messages | length) - 1 }}")
    assert render([]) == "-2147483647"
    assert render([("a", "x")]) == -2
    assert chat("{% if messages | length + 2147483646 > 0 %}x{% endif %}")([("a", "x")] * 2) \
        == "x"


def test_chat_acc_concat(chat):
    # a + b with a growing namespace string as a value (its segments as of
    # that point): compared, a truth value, tested; a part not a string
    # (content none): Jinja's error.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{% if ns.s %}[{{ ns.s }}]{% endif %}"
                  "{% if (ns.s + m.role) == 'ab' %}=ab{% endif %}"
                  "{% if ('x' + ns.s + m.content) != 'xay' %}!{% endif %}"
                  "{% if (ns.s + m.content) %}T{% else %}F{% endif %}"
                  "{{ (ns.s + m.role) is string }}{{ (ns.s + m.role) is mapping }}"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{% if (ns.s + '') == 'ab' %}end{% endif %}")
    assert render([("a", "y"), ("b", "")]) == "!TTrueFalse[a]=ab!TTrueFalseend"
    assert render([("a", "")]) == "!FTrueFalse"
    assert render([]) == ""
    assert render([("a", None)]) == -2
    # Appends at the top level (local segments), before and after the for.
    render = chat("{% set ns = namespace(s='') %}{% if ns.s %}E{% endif %}"
                  "{% set ns.s = ns.s + '' %}{% if ns.s %}E{% endif %}"
                  "{% for m in messages %}{% set ns.s = ns.s + m.content %}{% endfor %}"
                  "{% if ns.s %}T{% endif %}{% set ns.s = ns.s + 'z' %}"
                  "{% if ns.s %}Z{% endif %}{% if (ns.s + 'q') == 'xzq' %}Q{% endif %}")
    assert render([("a", "x")]) == "TZQ"
    assert render([("a", "")]) == "Z"


def test_chat_acc_in_tools_for(chat):
    # A growing string appended in a for over the tools (Granite 4.1: the
    # tools' JSON per tool): per tool its parts (in scratch, as many as the
    # tools), read after the loop, in it (later tools' parts empty yet),
    # compared, a truth value; also a for over items(), an append in an if,
    # break; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set ns = namespace(s='<', t='') %}"
                "{%- for tool in tools %}{% set ns.s = ns.s + '\\n' + (tool | tojson) %}"
                "{% if tool.n %}{% set ns.t = ns.t + (tool.n | string) + ',' %}{% endif %}"
                "[{{ ns.t }}]{% if ns.t == 'a,' %}=a{% endif %}"
                "{% if tool.stop %}{% break %}{% endif %}{% endfor %}"
                "{%- set ns.s = ns.s + '>' %}{{ ns.s }}|{{ ns.t }}"
                "{% if ns.t %}T{% endif %}"
                "{%- for k, v in (tools or [{}])[0].items() %}{% set ns.t = ns.t + k %}"
                "{% endfor %}{{ ns.t }}"
                "{%- for m in messages %}{{ m.role }}{% endfor %}")
    render = chat(template)
    for tools in (None, [], [{"n": "a"}], [{"n": "a", "x": [1, "<&>"]}, {}, {"n": "b"}],
                  [{"n": "a", "stop": True}, {"n": "b"}], [{"n": 1}]):
        assert render([("u", "x")], tools=None if tools is None else json.dumps(tools)) \
            == _reference(template, [("u", "x")], False, tools), tools
    # An inner for over a value of the tools (no appends) before an append.
    template = ("{% set ns = namespace(s='') %}{% for tool in tools %}{% for k in tool %}"
                "{{ k }}{% endfor %}{% set ns.s = ns.s + (tool.n | string) %}{% endfor %}"
                "{{ ns.s }}")
    render = chat(template)
    for tools in ([], [{"n": "a", "x": 1}, {"n": "b"}]):
        assert render([("u", "x")], tools=json.dumps(tools)) \
            == _reference(template, [("u", "x")], False, tools)
    # Scratch too small for the parts: the render returns -1.
    render = chat("{%- set ns = namespace(s='<') %}{%- for tool in tools %}"
                  "{% set ns.s = ns.s + '\\n' + (tool | tojson) %}{% endfor %}{{ ns.s }}")
    tools = json.dumps([{"n": "a" * 50}] * 40)
    assert render([("u", "x")], tools=tools, cap=100000, text_cap=200) == -1


def test_chat_acc_reset(chat):
    # A growing string set again (Granite 4.1: ns.tools_system_message = ''
    # in the else of the if appending in a for over the tools): its value
    # from there on (at the top level, also in an if's branch: of the
    # branch run); outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set ns = namespace(s='<', t='x') %}"
                "{%- if tools %}{% for tool in tools %}{% set ns.s = ns.s + (tool.n | string) %}"
                "{% endfor %}{% set ns.s = ns.s + '>' %}{% else %}{% set ns.s = '' %}{% endif %}"
                "{{ ns.s }}|{% if ns.s %}T{% endif %}{% if ns.s == '' %}E{% endif %}|"
                "{%- for m in messages %}{% set ns.t = ns.t + m.role %}{% endfor %}"
                "{%- if messages | length > 1 %}{% set ns.t = 'r' ~ messages[0].role %}{% endif %}"
                "{%- set ns.t = ns.t + '.' %}{{ ns.t }}{% set ns.t = '' %}{{ ns.t }}|"
                "{%- for m in messages %}{% set ns.t = ns.t + m.role %}{% endfor %}{{ ns.t }}|"
                "{%- if messages[-1].content is string %}{% set ns.t = messages[-1].content %}"
                "{% endif %}{{ ns.t }}|"
                # (a value reading the string itself: before its set)
                "{%- set ns.t = 'y' if ns.t else 'n' %}{{ ns.t }}"
                # (in of it after a set in a branch: its cleared parts empty strings)
                "{%- set ns.s = ns.s + 'q' %}{% if messages %}{% set ns.s = 'xb' %}{% endif %}"
                "{{ 'b' in ns.s }}{{ ns.s in 'zxbz' }}")
    render = chat(template)
    for msgs in ([("u", "x")], [("u", "x"), ("a", "y")], [("u", "x"), ("a", None)]):
        for tools in (None, [], [{"n": "a"}, {"n": "b"}]):
            assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
                == _reference(template, msgs, False, tools), (msgs, tools)


def test_chat_acc_reset_in_for(chat):
    # A growing string set again in a for over the messages (Qwen3.6:
    # leading.content = content in the else of the if appending): its value
    # from there on (the parts of the iterations before and of this one so
    # far cleared, also of the appends before the loop and of other loops);
    # outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set ns = namespace(s='<', t='', u='') %}"
                "{%- set ns.s = ns.s + 'pre' %}"
                "{%- for m in messages %}{% set ns.u = ns.u + m.role %}{% endfor %}"
                "{%- for m in messages %}{% set ns.t = ns.t + 'a' %}"
                "{% if m.content %}{% if ns.s %}{% set ns.s = ns.s + '+' + m.content %}"
                "{% else %}{% set ns.s = m.content ~ '' %}{% endif %}{% endif %}"
                "{% if loop.index0 == 1 %}{% set ns.s = '' %}{% set ns.u = '[' ~ m.role ~ ']' %}"
                "{% endif %}{% set ns.t = ns.t + ns.s + ';' %}{{ ns.s }}|{% endfor %}"
                "{{ ns.s }}#{{ ns.t }}#{{ ns.u }}#{{ ns.s == '' }}{{ 'x' in ns.s }}"
                # (a reversed loop, over a slice: the rows visited so far cleared)
                "{%- set ns.u = ns.u + '!' %}"
                "{%- for m in messages[1:][::-1] %}{% set ns.u = ns.u + m.role %}"
                "{% if m.role == 'a' %}{% set ns.u = 'r' ~ loop.index %}{% endif %}"
                "{% set ns.u = ns.u + '.' %}{% endfor %}{{ ns.u }}"
                # (set again several times, in two places: since the last set)
                "{%- for m in messages %}{% set ns.t = ns.t + m.role %}"
                "{% if loop.index0 == 0 or loop.index0 == 2 or loop.index0 == 4 %}"
                "{% set ns.t = '(' ~ loop.index %}"
                "{% elif m.role == 'u' %}{% set ns.t = '<' ~ loop.index %}{% endif %}"
                "{% set ns.t = ns.t + ',' %}{% endfor %}{{ ns.t }}"
                "{%- for m in messages[::-1] %}{% set ns.s = ns.s + m.role %}"
                "{% if loop.index == 2 or loop.index == 4 %}{% set ns.s = '' ~ loop.index %}"
                "{% endif %}{% endfor %}{{ ns.s }}")
    render = chat(template)
    for msgs in ([("u", "x")], [("u", "")], [("u", "x"), ("a", "y")],
                 [("s", "p"), ("u", ""), ("a", "x"), ("u", "z"), ("a", "w")]):
        for agp in (False, True):
            assert render(msgs, agp) == _reference(template, msgs, agp), (msgs, agp)


def test_chat_acc_part(chat):
    # A growing string a part of another one's append or set (Granite 4.1:
    # ns.system_message + '\\n\\n' + ns.tools_system_message): its string as
    # of there (a copy in scratch: it may be set again or grow later);
    # outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set ns = namespace(a='<', b='', c='') %}"
                "{%- for tool in tools %}{% set ns.a = ns.a + (tool.n | string) %}{% endfor %}"
                "{%- for m in messages %}{% set ns.b = ns.b + m.role %}"
                "{% set ns.c = ns.c + ns.b + ';' %}{% endfor %}"
                "{%- if tools %}{% set ns.b = ns.b + '|' + ns.a %}{% else %}"
                "{% set ns.b = ns.a %}{% endif %}"
                "{%- set ns.c = ns.c + ns.b %}{% set ns.a = 'x' %}{% set ns.a = ns.a + ns.c %}"
                "{{ ns.a }}#{{ ns.b }}#{{ ns.c }}"
                "{%- set ns.b = ns.c + '!' + ns.a %}{{ ns.b }}")
    render = chat(template)
    for msgs in ([("u", "x")], [("u", "x"), ("a", "y")]):
        for tools in (None, [], [{"n": "p"}, {"n": "q"}]):
            assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
                == _reference(template, msgs, False, tools), (msgs, tools)
    # Scratch too small for the copy: the render returns -1.
    assert render([("u", "x")] * 30, tools=json.dumps([{"n": "p" * 40}] * 30),
                  text_cap=600) == -1


def test_chat_acc_copy(chat):
    # A growing string set to a variable or a namespace attribute not
    # growing (also a part of its + and of a macro's argument): its string
    # as of there, as for test_chat_acc_part; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{%- set ns = namespace(a='<', x='') %}"
                "{%- for m in messages %}{% set ns.a = ns.a + m.role %}{% endfor %}"
                "{%- set x = '[' + ns.a + ']' %}{% set y = ns.a %}{% set ns.x = '(' + ns.a %}"
                "{%- set ns.a = ns.a + '>' %}{{ x }}{{ y }}{{ ns.x }}{{ ns.a }}"
                "{%- for m in messages %}{% set z = ns.a + m.role %}{{ z }}{% endfor %}")
    render = chat(template)
    for msgs in ([("u", "x")], [("u", "x"), ("a", "y")]):
        assert render(msgs) == _reference(template, msgs, False, None), msgs


def test_chat_acc_cond(chat):
    # a if c else b with a growing namespace string: its segments where its
    # branch is taken; written, compared, a truth value, a part of a + b.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{{ ns.s if loop.first else '<' + ns.s }}|"
                  "{% if (m.role if m.content else ns.s) == 'a' %}=a{% endif %}"
                  "{% if (ns.s if m.content else '') %}T{% endif %}"
                  "{{ 'x' + (ns.s + '!' if m.content else m.role) }};"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{{ ns.s if ns.s else 'empty' }}")
    assert render([("a", "y"), ("b", ""), ("c", None)]) == "|=ax!;<a|=axb;<ab|xc;abc"
    assert render([("a", None)]) == "|xa;a"
    assert render([]) == "empty"
    # A branch maybe not a string (content: undefined): its use per branch;
    # an operand of + (its error).
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{{ ns.s if loop.index0 else m.content }}|"
                  "{% if (m.content if loop.first else ns.s) %}T{% endif %}"
                  "{% if (ns.s if m.role == 'b' else m.content) == 'a' %}=a{% endif %}"
                  "{% if (ns.s if m.role == 'b' else m.content) is none %}N{% endif %}"
                  "{{ (m.content if m.role == 'c' else ns.s) is string }};"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{{ 'x' + (ns.s if messages else messages[0].content) }}")
    assert render([("a", "y"), ("b", None), ("c", None), ("d", "a")]) \
        == "y|TTrue;a|T=aTrue;ab|TFalse;abc|T=aTrue;xabcd"
    assert render([("a", None)]) == "|True;xa"
    assert render([("c", "")]) == "|True;xc"
    assert render([]) == -2


def test_chat_acc_in(chat):
    # in with a growing namespace string (either side): a substring across
    # its segments (the loop's columns of every message); none: the error.
    render = chat("{% set ns = namespace(s='<') %}{% for m in messages %}"
                  "{% if m.role in ns.s %}D{% endif %}"
                  "{% if (ns.s + m.role) in 'x<abc' %}P{% endif %}"
                  "{% if 'b<' in (m.content + ns.s) %}Q{% endif %}"
                  "{% if ns.s in ns.s + 'z' %}S{% endif %}"
                  "{% if m.content not in ns.s %}N{% endif %};"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{% if 'ac' in ns.s %}E{% endif %}")
    assert render([("a", "b"), ("b", "<"), ("a", ""), ("c", "x")]) == "PQSN;PS;DS;SN;E"
    assert render([("a", None)]) == -2
    assert render([]) == ""
    # Of a reversed for: its columns from the last message down.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages[::-1] %}"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{% if 'ba' in ns.s %}R{% endif %}{% if 'ab' in ns.s %}F{% endif %}")
    assert render([("a", "x"), ("b", "y")]) == "R"
    assert render([("b", "x"), ("a", "y")]) == "F"


def test_chat_reasoning_content(chat):
    # The message field reasoning_content (NULL: left out, undefined).
    render = chat("{% for m in messages %}{% if m.reasoning_content is defined %}"
                  "<think>{{ m.reasoning_content }}</think>{% endif %}"
                  "{% if 'reasoning_content' in m %}R{% endif %}{{ m.content }};"
                  "{% endfor %}")
    assert render([("a", "x", "r"), ("b", "y"), ("c", None, ""), ("d", "z", None)]) \
        == "<think>r</think>Rx;y;<think></think>R;z;"
    assert render([("a", "x", "é")], text_cap=3) == "full 0;"
    assert render([("a", "x", "é")], text_cap=4) == "<think>é</think>Rx;"


def test_chat_iterable(chat):
    # is iterable: a string, undefined (Jinja's iterates as empty), the
    # messages, a message, loop; not none, an int; the operand evaluated.
    render = chat("{% for m in messages %}{{ m.content is iterable }}{{ loop is iterable }}"
                  "{% endfor %}{{ messages is iterable }}{{ messages[3] is iterable }}"
                  "{{ none is iterable }}{{ (messages | length) is iterable }}"
                  "{% if messages[0].content is not string and messages[0].content is iterable %}"
                  "{% for x in messages[0].content %}{{ x.text }}{% endfor %}(parts){% endif %}")
    assert render([("u", "a")]) == "TrueTrueTrueTrueFalseFalse"
    assert render([("u", None)]) == "TrueTrueTrueTrueFalseFalse(parts)"
    assert chat("{{ (1 % (messages | length)) is iterable }}")([]) == -2  # % 0
    # A bool, a namespace: not; a + b of strings: is.
    render = chat("{% set ns = namespace(a=1) %}{{ add_generation_prompt is iterable }}"
                  "{{ ns is iterable }}{% for m in messages %}{{ (m.role + 'x') is iterable }}"
                  "{% endfor %}")
    assert render([("u", "a")], agp=True) == "FalseFalseTrue"


def test_chat_json_kind_tests(chat):
    """is boolean / integer / float of a value of the tools: Jinja's (a
    JSON true / false; a number without fraction, not a bool; one with)."""
    from test_chat_differential import _reference

    tools = [{"t": True, "f": False, "i": 2, "m": -0, "d": 1.5, "z": 1.0, "s": "1",
              "n": None, "a": [1], "o": {"k": True}}]
    template = ("{% for k in ['t', 'f', 'i', 'm', 'd', 'z', 's', 'n', 'a', 'o', 'u'] %}"
                "{{ tools[0][k] is boolean }}{{ tools[0][k] is integer }}"
                "{{ tools[0][k] is float }}{{ tools[0][k] is not boolean }},{% endfor %}"
                "{% for x in tools[0].a + [true] %}{{ x is boolean }}{{ x is integer }}{% endfor %}"
                "{% macro f(x) %}{% if x is boolean %}b{% elif x is integer %}i"
                "{% else %}?{% endif %}{% endmacro %}{{ f(tools[0].t) }}{{ f(tools[0].i) }}"
                "{{ f(tools[0].d) }}")
    msgs = [("user", "u")]
    for t in (tools, None):
        assert chat(template)([*msgs], tools=t) == _reference(template, msgs, False, tools=t), t
    # is float of the template's values: none is one (an int, a bool, a string, undefined)
    template = ("{% set x = 1 %}{{ x is float }}{{ 'a' is float }}{{ true is float }}"
                "{{ u is float }}{{ messages[0].content is float }}"
                "{{ (messages | length) is float }}{{ (tools[0].d if tools else 1) is float }}"
                "{{ (tools[0].i if tools else 1) is float }}"
                "{% if x is not float %}n{% endif %}")
    for t in (tools, None):
        assert chat(template)([*msgs], tools=t) == _reference(template, msgs, False, tools=t), t


def test_chat_sequence(chat):
    """is sequence (Jinja's: len() and __getitem__): a string, undefined,
    the messages, a message, a list, a dict, a range, a value of the tools
    (an array, an object, a string, undefined); not none, a bool, an int,
    loop, a namespace; the operand evaluated."""
    from test_chat_differential import _reference

    tools = [{"a": [1], "o": {"k": 1}, "s": "x", "n": None, "i": 2, "b": True}]
    for template in ("{% for m in messages %}{{ m.content is sequence }}{{ loop is sequence }}"
                     "{{ m is sequence }}{{ m.get('content') is sequence }}{% endfor %}"
                     "{{ messages is sequence }}{{ messages[3] is sequence }}"
                     "{{ none is sequence }}{{ (messages | length) is sequence }}"
                     "{{ true is sequence }}{{ [1] is sequence }}{{ {'a': 1} is sequence }}"
                     "{{ range(2) is sequence }}{{ range(2) is iterable }}"
                     "{% set ns = namespace(a=1) %}{{ ns is sequence }}"
                     "{{ (messages[0].content ~ 'x') is sequence }}",
                     "{% for k in ['a', 'o', 's', 'n', 'i', 'b', 'u'] %}"
                     "{{ tools[0][k] is sequence }}{{ tools[0][k] is sequence"
                     " and tools[0][k] is not string }},{% endfor %}",
                     "{% macro f(x) %}{{ x is sequence }}{% endmacro %}{{ f(tools[0].a) }}"
                     "{{ f(tools[0].i) }}",
                     "{{ (tools[0].i if tools else 3) is sequence }}",
                     "{% set x = messages | selectattr('role') | list %}{% if x is sequence %}"
                     "{{ x | length }}{% else %}no{% endif %}{% set y = messages | list %}"
                     "{{ y is sequence }}{{ (messages | selectattr('role')) is sequence }}"):
        for msgs in ([("u", "a")], [("u", None)]):
            for t in (tools, None):
                assert chat(template)([*msgs], tools=t) == _reference(
                    template, msgs, False, tools=t), (template, msgs, t)
    assert chat("{{ (1 % (messages | length)) is sequence }}")([]) == -2  # % 0


def test_chat_set_block(chat):
    """{% set x %}...{% endset %}: x the body's output (a string), the body
    in a scope of its own (its sets end with it) seeing the enclosing one
    (a loop's item, loop)."""
    from test_chat_differential import _reference

    for template in ("{% set x = 1 %}{% set b %}{% set x = 2 %}{{ x }}{% endset %}{{ b }}{{ x }}",
                     "{% for m in messages %}{% set b %}<{{ m.role }}{{ loop.index }}>"
                     "{% if m.content %}{{ m.content | trim }}{% endif %}{% endset %}"
                     "{{ b }}{{ b | length }}{% if b | trim | length > 3 %}!{% endif %}"
                     "{% endfor %}",
                     "{% set b -%}  x  {%- endset %}[{{ b }}]{{ b is string }}{{ b == 'x' }}",
                     "{% macro f(s) %}({{ s }}){% endmacro %}{% set b %}{{ f('a') }}b"
                     "{% endset %}{{ b ~ b }}",
                     # unread, a break of its own loop (no effect beyond it): dropped
                     "{% set b %}{% for m in messages %}{% if m.role == 'x' %}{% break %}"
                     "{% endif %}{{ m.role }}{% endfor %}{% endset %}A"):
        for msgs in ([("user", " a ")], [("user", None), ("assistant", "bcd")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # A block never read with an effect in it not translated (a break, a
    # construct not translated): kept, so refused (not dropped)
    for template in ("{% for m in messages %}{% set b %}{% if m.role == 's' %}{% break %}"
                     "{% endif %}{% endset %}{{ m.role }}{% endfor %}",
                     "{% set b %}{% with c, d = (1, 2) %}x{% endwith %}{% endset %}y"):
        with pytest.raises(UnsupportedError):
            generate(_BYTES, chat_template=template)
    # A break (continue) of the enclosing loop in it: not translated (the
    # block is a value; Jinja leaves the loop from it)
    with pytest.raises(UnsupportedError, match="set block leaving its loop"):
        generate(_BYTES, chat_template="{% for m in messages %}{% set b %}{% break %}"
                                       "{% endset %}x{% endfor %}A")
    # A refusal names the set block (not a macro)
    with pytest.raises(UnsupportedError, match="set block b set of msgs"):
        generate(_BYTES, chat_template="{% set b %}{% set x = messages %}{{ x | length }}"
                                       "{% endset %}{{ b }}")


def test_chat_namespace_set_in_macro_in_for(chat):
    """A namespace attribute a macro called in a for body sets (in its body,
    in a macro it calls, in a set block): changed by the loop (not a basic
    induction variable of the for's own sets), after it as Jinja's."""
    from test_chat_differential import _reference

    g = "{% set ns = namespace(c=0) %}{% macro g(n) %}{% set n.c = n.c + 10 %}x{% endmacro %}"
    for template in (g + "{% for m in messages %}{{ g(ns) }}{% endfor %}{{ ns.c }}",
                     g + "{% for m in messages %}{% set y = g(ns) %}{% endfor %}{{ ns.c }}",
                     g + "{% for m in messages %}{% if g(ns) | length %}{% endif %}{% endfor %}"
                         "{{ ns.c }}",
                     g + "{% macro h(n) %}{{ g(n) }}{% endmacro %}{% for m in messages %}"
                         "{{ h(ns) }}{% set ns.c = ns.c + 1 %}{% endfor %}{{ ns.c }}",
                     g + "{% for m in messages %}{% set b %}{{ g(ns) }}{% endset %}{% endfor %}"
                         "{{ ns.c }}{{ ns.c > 15 }}",
                     # (of another namespace: ns.c still counts the loop)
                     "{% set ns = namespace(c=0) %}{% set o = namespace(c=0) %}"
                     "{% macro g(n) %}{% set n.c = n.c + 10 %}x{% endmacro %}"
                     "{% for m in messages %}{{ g(o) }}{% set ns.c = ns.c + 1 %}{% endfor %}"
                     "{{ ns.c }}{{ o.c }}"):
        for msgs in ([("user", "a")], [("user", "a"), ("assistant", "b")], []):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), \
                (template, msgs)
    # (the other namespace's: ns.c bounded as a count, its add not checked; o.c's is)
    assert generate(_BYTES, chat_template=template).count("tok_add(&o") == 1


def test_chat_macro_of_statements_in_test(chat):
    """An if's (elif's) test evaluating first a call of a macro whose body
    is not one expression: captured before the test (an elif's: in the
    else of the tests before it, evaluated only where it is); its effects
    (a namespace attribute set) before the rest of the test and the
    branches, also where the test's outcome is known."""
    from test_chat_differential import _reference

    f = "{% macro f(ms) %}{% for m in ms %} {{ m.role }} {% endfor %}{% endmacro %}"
    g = ("{% set ns = namespace(c=0) %}{% macro g(n) %}{% for m in messages %}"
         "{% set n.c = n.c + 1 %}{% endfor %}x{% endmacro %}")
    for template in (g + "{% if g(ns) is string %}a{% endif %}{{ ns.c }}",
                     g + "{% if g(ns) %}a{% else %}b{% endif %}{{ ns.c }}",
                     g + "{% if (g(ns) ~ ns.c) == 'x1' %}a{% elif g(ns) ~ ns.c == 'x2' %}b"
                         "{% else %}c{% endif %}{{ ns.c }}",
                     g + "{% if messages | length > 1 %}m{% elif g(ns) | length %}a"
                         "{% endif %}{{ ns.c }}",
                     f + "{% if f(messages) | trim %}[{{ f(messages) | trim }}]{% endif %}",
                     f + "{% for m in messages %}{% if (f([m]) | trim) == 'user' %}u"
                         "{% elif f([m]) | length > 9 %}l{% endif %}{% endfor %}",
                     # (in a macro's body: so is the macro, see _as_parts)
                     f + "{% macro h() %}{% if f(messages) | trim %}y{% endif %}{% endmacro %}"
                         "<{{ h() }}>"):
        for msgs in ([("user", "a")], [("system", "s"), ("assistant", None)], []):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), \
                (template, msgs)


def test_chat_macro_of_statements_in_expression(chat):
    """A call of a macro whose body is not one expression (a for, a
    namespace attribute set) where Jinja evaluates it first in an output's
    or a set's expression, always (the operand of a filter, a test, an
    attribute, a method; the left operand): captured before it (as a set
    block, see _capture), the expression of its string."""
    from test_chat_differential import _reference

    f = "{% macro f(ms) %}{% for m in ms %} {{ m.role }} {% endfor %}{% endmacro %}"
    g = ("{% set ns = namespace(c=0) %}{% macro g(n) %}{% for m in messages %}"
         "{% set n.c = n.c + 1 %}{% endfor %}x{% endmacro %}")
    d = ("{% macro d(t) %}{% for k, v in t['function'] | dictsort %}{{ k }}={{ v }} "
         "{% endfor %}{% endmacro %}")
    w = "{% macro w(t, u='') %}<{{ t | trim }}{{ u }}>{% endmacro %}"
    tools = [{"type": "function", "function": {"name": "w", "description": "d"}}]
    for template in (f + "[{{ f(messages) | trim }}]",
                     f + "[{{ f(messages) | upper ~ '!' }}]{{ f(messages) | length > 3 }}",
                     f + "{% set x = f(messages) | trim %}<{{ x }}|{{ x }}>",
                     f + "{% set n = namespace(s='') %}{% set n.s = f(messages) | trim %}"
                         "{{ n.s }}",
                     f + "{{ f(messages).strip() }}{{ (f(messages) | trim) is string }}",
                     f + "{% for m in messages %}{{ f([m]) | trim }};{% endfor %}",
                     g + "{{ g(ns) | length }}{{ ns.c }}{{ (g(ns) ~ ns.c) }}{{ ns.c }}",
                     # (a test, a filter of it decided: the call kept, its effects)
                     g + "{{ g(ns) is string }}{{ ns.c }}{{ g(ns) is defined }}{{ ns.c }}",
                     g + "{% set x = g(ns) is string %}{{ x }}{{ ns.c }}",
                     g + "{{ ['a', 'b'][g(ns)] }}{{ ns.c }}",
                     d + "{% for t in tools %}<{{ d(t) | trim }}>{% endfor %}",
                     f + "{{ f(messages) ~ '.' }}",
                     # (the right operand after a constant left one: Jinja's
                     # evaluation of it nothing to come before; TwIL-8B's
                     # '\n' ~ tool_to_json(tool))
                     f + "{{ 'a' ~ f(messages) }}{{ 'a' ~ f(messages) ~ '.' }}"
                         "{% set x = '<' ~ f(messages) %}{{ x }}{{ 'ab' + f(messages) }}",
                     g + "{{ 'a' ~ g(ns) ~ ns.c }}{{ ns.c }}",
                     d + "{% for t in tools %}{{ '\\n' ~ d(t) }}{% endfor %}",
                     "{% macro k(a) %}{% if a == 'user' %}{% set c = 1 %}{% endif %}{{ c }}"
                     "{% endmacro %}{% for m in messages %}{{ k(m.role) ~ '.' }}{% endfor %}",
                     # (in a macro's body: so is the macro)
                     f + "{% macro h() %}<{{ f(messages) | trim }}>{% endmacro %}{{ h() }}"
                         "{{ h() | length }}",
                     # (the first argument of a call: evaluated before its
                     # body, so first of the call; GLM-5.3's
                     # tool_response(visible_text(...)))
                     f + w + "{{ w(f(messages)) }}{{ w(w(f(messages))) | length }}"
                         "{% set x = w(f(messages)) %}{{ x }}",
                     f + w + "{% for m in messages %}{{ w(f([m]), 'y') }}{% endfor %}",
                     f + "{% macro e(t) %}{% for c in t | trim %}{{ c }}.{% endfor %}{% endmacro %}"
                         "{{ e(f(messages)) }}{{ e(f(messages)) | trim }}"
                         "{% set x = e(f(messages)) %}({{ x }})",
                     # (after constants: evaluated first all the same)
                     f + w + "{{ w(u='-', t=f(messages)) }}{{ w('a', f(messages)) }}",
                     g + w + "{{ w(g(ns)) }}{{ ns.c }}{{ w(g(ns) ~ ns.c) }}{{ ns.c }}",
                     # (a call acting in the body of the first, hoisted or in
                     # place: in order, where Jinja evaluates it)
                     g + w + "{% macro g2(n) %}{% for m in messages %}{{ g(n) }}"
                             "{% endfor %}y{% endmacro %}{{ w(g2(ns)) }}{{ ns.c }}",
                     g + w + "{% macro k(n) %}<{{ g(n) }}>{% endmacro %}"
                             "{{ w(k(ns)) }}{{ ns.c }}",
                     "{%- macro vt(content) -%}{%- if content is string -%}{{- content }}"
                     "{%- elif content is iterable and content is not mapping -%}"
                     "{%- for item in content -%}{%- if item is mapping and item.type == 'text' -%}"
                     "{{- item.text }}{%- elif item is string -%}{{- item }}{%- endif -%}"
                     "{%- endfor -%}{%- elif content is not none -%}{{- content }}{%- endif -%}"
                     "{%- endmacro -%}{%- macro tr(text) -%}{{- '<r>' + text + '</r>' -}}"
                     "{%- endmacro -%}{% for m in messages %}{{ tr(vt(m.content)) }}{% endfor %}"):
        for msgs in ([("user", "a")], [("system", "s"), ("assistant", None)], []):
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Not first (another operand before it), not always (a branch, and /
    # or): not translated
    for template in (f + "{{ (messages | length) ~ f(messages) }}",
                     f + "{{ (f(messages) | trim) if messages else 'x' }}x",
                     f + "{{ messages and f(messages) | trim }}",
                     # (decided: the call not first all the same, its effects
                     # after what is before it)
                     g + "{{ true and (g(ns) ~ ns.c) }}",
                     g + "{{ (g(ns) ~ ns.c) if true else 'y' }}",
                     g + "{% set t = true %}{{ (g(ns) ~ ns.c) if t else 'y' }}",
                     # (an argument after one not a constant, also one
                     # folded to a constant)
                     f + w + "{{ w(messages | length, f(messages)) }}",
                     # (a left operand folded to a constant: not one in the
                     # template, the call not first)
                     g + "{% set p = 'a' %}{{ p ~ g(ns) ~ ns.c }}{{ ns.c }}",
                     g + "{% set p = 1 %}{{ p < (g(ns) | length) }}{{ ns.c }}",
                     # (g acting in an argument not first: see below)
                     g + w + "{% set x = w(ns.c, g(ns)) %}{{ x }}{{ ns.c }}"):
        with pytest.raises(UnsupportedError, match="left after folding|argument acting"):
            generate(_BYTES, chat_template=template)
    # A call acting (a namespace attribute set) in an argument not captured
    # first: Jinja's effects at the call, not where (if) the body reads it.
    h = ("{% set ns = namespace(c=0) %}{% macro h(n) %}{% set n.c = n.c + 1 %}a{% endmacro %}"
         "{% macro wn(u, t) %}<{{ u }}{{ t }}>{% endmacro %}"
         "{% macro kh(n) %}<{{ h(n) }}>{% endmacro %}")
    for expr in ("wn(h(ns), 'a' | default(h(ns)))", "wn(h(ns), h(ns) is string)",
                 "wn(1, 'a' | default(h(ns)))", "wn('a' | default(h(ns)), 1)",
                 # (acting in the body of a call not first)
                 "wn(kh(ns), kh(ns))", "wn(h(ns), kh(ns))"):
        with pytest.raises(UnsupportedError, match="argument acting"):
            generate(_BYTES, chat_template=h + "{{ " + expr + " }}{{ ns.c }}")


def test_chat_macro_call_after_read(chat):
    """A call of a macro whose body is not one expression as the right
    operand after a left one reading a variable (an attribute of one), or
    in a list literal (its items evaluated in order): captured first where
    the call sets no namespace attribute but of a namespace it makes itself
    (the read the same before and after it; LFM3's tools_ns.lines +
    [tool_to_json(fn)])."""
    from test_chat_differential import _reference

    f = "{% macro f(t) %}{% for k in t %}{{ k }};{% endfor %}{% endmacro %}"
    j = ("{% macro j(t) %}{% set n = namespace(s='') %}{% for k in t %}"
         "{% set n.s = n.s ~ k ~ '/' %}{% endfor %}{{ n.s }}{% endmacro %}")
    tools = [{"type": "function", "function": {"name": "w", "description": "d"}},
             {"type": "function", "function": {"name": "v"}}]
    for template in (f + "{% set L = namespace(lines=[]) %}{% for t in tools or [] %}"
                         "{% set L.lines = L.lines + [f(t.function)] %}{% endfor %}"
                         "{{ L.lines | join(',') }}",
                     j + "{% set L = namespace(lines=[]) %}{% for t in tools or [] %}"
                         "{% set L.lines = L.lines + [j(t.function)] %}{% endfor %}"
                         "{{ L.lines | join(',') }}|{{ L.lines | length }}",
                     f + "{% set p = 'a' %}{{ p ~ f(messages[0].role if messages else '') }}"
                         "{% for m in messages %}{{ m.role ~ f(m.content) }}{% endfor %}",
                     f + "{{ [f(tools[0] if tools else {}), 'x'] | join('-') }}",
                     # (a call setting a namespace attribute as a list's first
                     # item: evaluated before the rest, also as an argument)
                     "{% set ns = namespace(c=0) %}{% macro h(n) %}{% set n.c = n.c + 1 %}"
                     "h{% endmacro %}{% macro g(a, b) %}{{ a | join }}|{{ b }}{% endmacro %}"
                     "{{ g([h(ns)], ns.c) }}{{ [h(ns), 'q'] | join(ns.c | string) }}{{ ns.c }}"):
        for msgs in ([("user", "a")], [("system", "s"), ("assistant", "b")], []):
            for t in (None, tools):
                ref = _reference(template, msgs, False, tools=t)
                assert ref != -2, (template, msgs)
                assert chat(template)([*msgs], tools=t) == ref, (template, msgs, t)
    # The call setting an attribute of a namespace not its own (the read
    # before it may see another value): not translated
    g = ("{% set ns = namespace(c=0) %}{% macro g(n) %}{% for m in messages %}"
         "{% set n.c = n.c + 1 %}{% endfor %}x{% endmacro %}")
    for template in (g + "{{ ns.c ~ g(ns) }}{{ ns.c }}",
                     g + "{% set p = 'a' %}{{ p ~ g(ns) ~ ns.c }}{{ ns.c }}",
                     g + "{% macro k(n) %}<{{ g(n) }}>{% endmacro %}{{ ns.c ~ k(ns) }}",
                     # (a parameter set to a namespace after its attribute set)
                     "{% set ns = namespace(c=0) %}{% macro h(n) %}{% set n.c = n.c + 1 %}"
                     "{% set n = namespace(c=5) %}h{% endmacro %}{{ ns.c ~ h(ns) }}{{ ns.c }}"):
        with pytest.raises(UnsupportedError, match="left after folding"):
            generate(_BYTES, chat_template=template)
    # The effects seen through a macro function's body (a macro calling
    # itself) and a namespace variable set to another value
    from emx_tokenizer_cgen.chat import ir

    ns, n = ir.Sym("ns"), ir.Sym("n", initial=ir.Undefined())  # (as lowered: a local)
    read = ir.Getattr(ir.Name(ns), "c")
    r = ir.Macro("r", body=[ir.SetAttr(ns, "ns", "c", ir.Const(1))])
    q = ir.Macro("q", body=[ir.Out(ir.MacroCall("i", [], [], [ir.SetAttr(ns, "ns", "c",
                                                                      ir.Const(1))]))])
    calls = (ir.MacroCall("f", [], [], [ir.Out(ir.FnCall(r, []))]),
             ir.MacroCall("f", [], [], [ir.Out(ir.FnCall(q, []))]),
             ir.MacroCall("f", [], [], [ir.Set(n, ir.Namespace([])), ir.Set(n, ir.Name(ns)),
                                        ir.SetAttr(n, "n", "c", ir.Const(1))]))
    assert [ir.BinOp("add", read, c).read_left for c in calls] == [False, False, False]
    own = ir.MacroCall("f", [], [], [ir.Set(n, ir.Namespace([])),
                                     ir.SetAttr(n, "n", "c", ir.Const(1))])
    assert ir.BinOp("add", read, own).read_left


def test_chat_set_block_statements(chat):
    """A set block (or a set of a macro's call) whose body is not one
    expression (a for, a namespace attribute set): its body run in place,
    its output captured (in the rest of the output buffer, then copied to
    scratch); its effects as Jinja's (once, at the set)."""
    from test_chat_differential import _reference

    for template in ("{% set b %}{% set n = namespace(a=1) %}{% set n.a = 2 %}{{ n.a }}"
                     "{% endset %}{{ b }}",
                     "{% set ns = namespace(c=0) %}{% for m in messages %}{% set b %}"
                     "{% set ns.c = ns.c + 1 %}<{{ m.role }}>{% endset %}{{ b }}{% endfor %}"
                     "{{ ns.c }}",
                     "{% set b %}{% for m in messages %}{{ m.role }},{% endfor %}{% endset %}"
                     "[{{ b }}]{{ b | length }}{{ b ~ b }}",
                     "{% set ns = namespace(a=1) %}{% set b %}{% set ns.a = 2 %}{% endset %}"
                     "{{ ns.a }}",
                     "{% set ns = namespace(a=1) %}{% set b %}{% set c %}{% set ns.a = 2 %}"
                     "{% endset %}{% endset %}{{ ns.a }}",
                     "{% macro f(ms) %}{% for m in ms %}({{ m.role }}){% endfor %}{% endmacro %}"
                     "{% set b = f(messages) %}{{ b | trim }}|{{ b }}",
                     "{% set ns = namespace(s='') %}{% set b %}{% for m in messages %}"
                     "{% if m.content %}{% set ns.s = m.content | trim %}{% endif %}{% endfor %}"
                     "{% endset %}{{ ns.s }}",
                     "{% macro f(n) %}{% set n.a = 2 %}{% endmacro %}"
                     "{% set ns = namespace(a=1) %}{% set b %}{{ f(ns) }}{% endset %}{{ ns.a }}",
                     "{% macro f(n) %}{% set n.a = 2 %}{% endmacro %}"
                     "{% set ns = namespace(a=1) %}{% set b = f(ns) %}{{ ns.a }}",
                     "{% macro f(n, r) %}{% set n.a = n.a + 1 %}[{{ r }}]{% endmacro %}"
                     "{% set ns = namespace(a=0) %}{% for m in messages %}{{ f(ns, m.role) }}"
                     "{% endfor %}{{ ns.a }}"):
        for msgs in ([("user", " a ")], [("user", None), ("assistant", "bcd")], []):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # A growing string attribute (see _append) set in it: not translated
    with pytest.raises(UnsupportedError, match="growing namespace attribute s set in a macro"):
        generate(_BYTES, chat_template="{% set ns = namespace(s='') %}{% for m in messages %}"
                                       "{% set ns.s = ns.s + m.role %}{% endfor %}{% set b %}"
                                       "{% set ns.s = ns.s + 'x' %}{% endset %}{{ ns.s }}")
    # In a macro translated as a C function (recursive): not translated (its
    # output measured first, see P_fstr: no output buffer to capture in)
    with pytest.raises(UnsupportedError, match="set block b of statements in a recursive macro"):
        generate(_BYTES, chat_template="{% macro f(n) %}{% set b %}{% for m in messages %}"
                                       "{{ m.role }}{% endfor %}{% endset %}{{ b }}{% if n > 0 %}"
                                       "{{ f(n - 1) }}{% endif %}{% endmacro %}{{ f(1) ~ '.' }}")
    # Its output not fitting the rest of the output buffer: too small (-1)
    render = chat("{% set b %}{% for m in messages %}{{ m.content }}{% endfor %}{% endset %}"
                  "{{ b | length }}")
    assert render([("u", "abcdef")], cap=8) == "6"
    # Nested: the inner's output in the rest after the outer's, too small of
    # either: too small (-1)
    render = chat("{% set a %}{% set b %}{% for m in messages %}{{ m.content }}{% endfor %}"
                  "{% endset %}{{ b }}{{ b }}{% endset %}<{{ a | length }}>{{ a }}")
    assert render([("u", "abc")], cap=64) == "<6>abcabc"
    assert render([("u", "abc")], cap=9) == "<6>abcabc"  # (just fits)
    assert render([("u", "abc")], cap=8) == -1
    assert render([("u", "abcdef")], cap=8) == -1  # (the outer: 12)
    assert render([("u", "abcdefghi")], cap=8) == -1  # (the inner: 9)
    assert render([("u", "abcdefghij")], cap=8) == -1


def test_chat_namespace_places(chat):
    """namespace() of one name in more than one scope (a macro expanded at
    each call, a for body, the template): one namespace each (C variables
    of its own)."""
    from test_chat_differential import _reference

    for template in ("{% set ns = namespace(a=1) %}{% for m in messages %}{{ ns.a }}"
                     "{% set ns = namespace(a=2) %}{{ ns.a }}{% endfor %}{{ ns.a }}",
                     "{% macro f(x) %}{% set ns = namespace(s='') %}{% if x %}"
                     "{% set ns.s = x | trim %}{% endif %}[{{ ns.s }}]{% endmacro %}"
                     "{% for m in messages %}{{ f(m.content) }}{% endfor %}{{ f('z') }}",
                     "{% macro f() %}{% set ns = namespace(found=false) %}"
                     "{% for m in messages %}{% if m.role == 'user' %}{% set ns.found = true %}"
                     "{% endif %}{% endfor %}{{ ns.found }}{% endmacro %}"
                     "{% set ns = namespace(r='') %}{{ f() }}{% set ns.r = 'x' %}{{ ns.r }}",
                     # (the macro's namespace folded away: a dead store)
                     "{% macro f() %}{% set ns = namespace(s='a') %}[{{ ns.s }}]{% endmacro %}"
                     "{{ f() }}{% set ns = namespace(s='') %}{% for m in messages %}"
                     "{% set ns.s = ns.s + m.content %}{% endfor %}{{ ns.s }}"):
        for msgs in ([("user", " a ")], [("assistant", None), ("user", "bcd")], []):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # A growing string attribute (see _append) of a name another namespace()
    # sets too: not translated (the other one translated first)
    for template in ("{% macro f(x) %}{% set ns = namespace(s=x) %}[{{ ns.s }}]{% endmacro %}"
                     "{% set ns = namespace(s='') %}{% for m in messages %}"
                     "{% set ns.s = ns.s + m.content %}{% endfor %}{{ ns.s }}"
                     "{{ f('a' ~ messages | length) }}",):
        with pytest.raises(UnsupportedError, match="growing namespace attribute s of a "
                                                   "namespace name set more than once"):
            generate(_BYTES, chat_template=template)
    # One symbol set in two places (an if's branches): not translated
    with pytest.raises(UnsupportedError, match="namespace ns set in more than one place"):
        generate(_BYTES, chat_template="{% if messages %}{% set ns = namespace(a=1) %}"
                                       "{% else %}{% set ns = namespace(a=2) %}{% endif %}"
                                       "{{ ns.a }}")


def test_chat_namespace_set_again(chat):
    """One symbol set to a namespace() again at the top level (outside any
    for or if): a new namespace from there on (its attributes of the new
    call; one set after the first only: undefined), as Jinja's."""
    from test_chat_differential import _reference

    for template in (
            "{% set ns = namespace(n=1) %}{% set ns = namespace(n=1) %}{% for m in messages %}"
            "{% set ns.n = loop.index %}{% endfor %}{{ ns.n == 1 }}",
            # (Nemotron 3: the last user's index of the messages, then of
            # those but the system message)
            "{%- set ns = namespace(last_user_idx = -1) %}{%- set loop_messages = messages %}"
            "{%- for m in loop_messages %}{%- if m['role'] == 'user' %}"
            "{%- set ns.last_user_idx = loop.index0 %}{%- endif %}{%- endfor %}"
            "{{ ns.last_user_idx }}"
            "{%- if messages[0]['role'] == 'system' %}{%- set loop_messages = messages[1:] %}"
            "{%- else %}{%- set loop_messages = messages %}{%- endif %}"
            "{%- set ns = namespace(last_user_idx = -1) %}{%- for m in loop_messages %}"
            "{%- if m['role'] == 'user' %}{%- set ns.last_user_idx = loop.index0 %}{%- endif %}"
            "{%- endfor %}|{{ ns.last_user_idx }}",
            # (another kind; an attribute of the first only, one set after it)
            "{% set ns = namespace(a='x', b=true) %}{% set ns.c = 3 %}{{ ns.a }}{{ ns.b }}"
            "{{ ns.c }}"
            "{% set ns = namespace(a=1) %}{{ ns.a + 1 }}{{ ns.b is defined }}{{ ns.c is defined }}"
            "{% for m in messages %}{% set ns.a = ns.a + 1 %}{% endfor %}{{ ns.a }}"
            "{% set ns = namespace(a=messages | length) %}{{ ns.a }}"
            "{% set ns = namespace(a=ns.a + 1, b=ns.a) %}{{ ns.a }}{{ ns.b }}",
            # (in a for: a symbol of the for body's, a namespace of its own)
            "{% set ns = namespace(a=1) %}{% for m in messages %}{{ ns.a }}"
            "{% set ns = namespace(a=2) %}{{ ns.a }}{% endfor %}{{ ns.a }}",
            # (the old one held by another variable: still the old one)
            "{% set ns = namespace(a=1) %}{% set old = ns %}{% set ns = namespace(a=2) %}"
            "{{ old.a }}{% if old.a == 1 %}one{% else %}two{% endif %}{{ ns.a }}"
            "{% set ns = namespace(b=2) %}{{ old.a }}{{ ns.a is defined }}"):
        for msgs in ([("system", "s"), ("user", "a"), ("assistant", "b"), ("user", "c")],
                     [("user", "a")], [("assistant", "b")], []):
            if not msgs and "messages[0]" in template:
                continue
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # Again in an if's branch (the C variables of either read after): not
    # translated.
    with pytest.raises(UnsupportedError, match="namespace ns set in more than one place"):
        generate(_BYTES, chat_template="{% set ns = namespace(a=1) %}{% if messages %}"
                                       "{% set ns = namespace(a=2) %}{% endif %}{{ ns.a }}")


def test_chat_for_split(chat):
    """for over a string's split of a constant separator: its pieces (as
    Python's str.split; of none, undefined Jinja's error)."""
    from test_chat_differential import _reference

    for template in ("{% for m in messages %}{% for p in m.content.split(',') %}"
                     "[{{ p }}{{ loop.index }}{{ loop.length }}{{ loop.first }}{{ loop.last }}]"
                     "{% endfor %}|{% endfor %}",
                     "{% for p in messages[0].content.split('<|') %}{{ p | length }}"
                     "{% if not loop.last %},{% endif %}{% endfor %}",
                     "{% set ns = namespace(n=0) %}{% for p in messages[0].role.split('x') %}"
                     "{% set ns.n = ns.n + p | length %}{% endfor %}{{ ns.n }}",
                     "{% for p in messages[0].content.split(',') if p %}{{ p }}{{ loop.index }}"
                     "{{ loop.revindex }}{{ loop.length }}{% endfor %}",
                     "{% for p in messages[0].content.split(',') %}{% for q in p.split('<|') %}"
                     "({{ q }}{{ loop.index }})"
                     "{% endfor %}{{ loop.revindex0 }}{% endfor %}",
                     "{% for p in messages[0].content.split('\u00e9') %}<{{ p }}>{% endfor %}",
                     "{% for p in messages[5].content.split(',') %}{{ p }}{% endfor %}x"):
        for msgs in ([("user", "a,b,,c")], [("xux", "")], [("user", None)],
                     [("u", "a<|<|b<|"), ("v", "<|")], [("u", "a<|b,\u00e9c\u00e9")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)


def test_chat_attr_grown_in_macro(chat):
    """A namespace attribute (a string, not growing: see translate) set to
    a + b of strings, in a macro too (itself + strings, in a for over a
    split there: Gemma 4's strip_thinking): each set a new string."""
    from test_chat_differential import _reference

    for template in ("{%- macro st(text) -%}{%- set ns = namespace(r='') -%}"
                     "{%- for part in text.split('|') -%}{%- if '#' in part -%}"
                     "{%- set ns.r = ns.r + part.split('#')[0] -%}{%- else -%}"
                     "{%- set ns.r = ns.r + part -%}{%- endif -%}{%- endfor -%}"
                     "{{- ns.r | trim -}}{%- endmacro -%}"
                     "{%- for m in messages -%}[{{ st(m.content) }}]{%- endfor -%}",
                     "{%- macro st(text) -%}{%- set ns = namespace(r='<') -%}"
                     "{%- set ns.r = ns.r + text + ns.r -%}{{ ns.r }}{{ ns.r | length }}"
                     "{%- endmacro -%}{{ st(messages[0].role) }}{{ st('x') }}",
                     "{%- set ns = namespace(r='') -%}{%- if messages -%}"
                     "{%- set ns.r = messages[0].role + '!' -%}{%- endif -%}{{ ns.r }}",
                     "{% set ns = namespace(s='') %}{% macro f(ns) %}{% for m in messages %}"
                     "{% set ns.s = ns.s ~ m.role %}{% endfor %}{% endmacro %}"
                     "{{ f(ns) }}{{ ns.s }}"):
        for msgs in ([("user", "a|b#c|  d#|")], [("xux", "")], [("u", "|#|"), ("v", "e")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # Grown by itself + strings: in place where it is the last in scratch
    # (linear: 50 sets of 40 bytes in 4096 bytes of scratch).
    template = ("{% set ns = namespace(s='') %}{% macro f(ns) %}{% for m in messages %}"
                "{% set ns.s = ns.s ~ m.content %}{% endfor %}{% endmacro %}"
                "{{ f(ns) }}{{ ns.s | length }}")
    msgs = [("u", "x" * 40)] * 50
    assert chat(template)([*msgs]) == _reference(template, msgs, False) == "2000"
    # Started with a + b (namespace(), a set after it): one string.
    for template in ("{% set ns = namespace(r=messages[0].role ~ '!') %}{{ ns.r }}",
                     "{% set ns = namespace() %}{% set ns.r = messages[0].role ~ '!' %}"
                     "{{ ns.r }}"):
        for msgs in ([("user", "a")], [("xux", "")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)


def test_chat_narrow_conditional(chat):
    """A test of a if c else b (a get) narrows as of either branch where
    its c holds: content not a string is none (its elif of a sequence not
    taken, a for over it with get of its items not translated)."""
    from test_chat_differential import _reference

    for template in ("{% for m in messages %}{% if m.get('content') is string %}"
                     "S{{ m.content }}{% elif m.get('content') is sequence %}"
                     "{% for i in m.content %}{{ i.get('type') }}{% endfor %}"
                     "{% else %}N{{ m.content is none }}{% endif %}{% endfor %}",
                     "{% for m in messages %}{% if m.get('content', 1) is not string %}"
                     "{{ m.get('content', 1) + 1 }}{% else %}{{ m.content }}{% endif %}"
                     "{% endfor %}",
                     "{% for m in messages %}{% if m.content | default(1) is string %}"
                     "S{{ m.content }}{% else %}{{ m.content is defined }}{% endif %}{% endfor %}",
                     "{% for m in messages %}{% if m.reasoning_content | d('') is not string %}"
                     "{{ m.reasoning_content is none }}{{ m.reasoning_content is defined }}"
                     "{% else %}R{% endif %}{% endfor %}",
                     "{% for m in messages %}{% set y = m.content %}"
                     "{% if (y if m.role == 'user' else 2) is string %}S{{ y }}"
                     "{% elif (y if m.role == 'user' else 2) is number %}N{{ y is none }}"
                     "{% else %}O{{ y }}{% endif %}{% endfor %}"):
        for msgs in ([("user", "a")], [("user", None)], [("u", ""), ("v", None)],
                     [("user", "c", "r"), ("v", "c", None)]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs clang")
def test_chat_clang(tmp_path):
    """The chat render compiles with clang (its warnings errors): no
    parentheses around all of a condition (-Wparentheses-equality), also
    one with a C string literal in it, also of a bool written (also
    by tojson); no count of a for's items passed its body does not read
    (-Wunused-but-set-variable)."""
    from emx_tokenizer_cgen.chat.emit import _cond

    for template in ("{% for t in tools %}{{ t is string }}{{ (t is string) | tojson }}"
                     "{% endfor %}",
                     "{% for t in tools %}{% if t is string %}x{% elif t == 'a(' %}y{% endif %}"
                     "{{ t is string and t == 'a(' }}{% endfor %}",
                     "{% for m in messages if m.role %}x{% endfor %}"
                     "{% for m in messages | selectattr('role') %}y{% endfor %}"):
        c = tmp_path / "c.c"
        c.write_text(generate(_BYTES, chat_template=template), encoding="utf-8")
        subprocess.run(["clang", *CFLAGS, "-fsyntax-only", str(c)], check=True)
    # (a literal's parentheses, quotes, escapes not counted)
    assert _cond('(f("(\\")") == x.k)') == 'f("(\\")") == x.k'
    assert _cond("((c == '(') && (x.k == 2))") == "(c == '(') && (x.k == 2)"
    assert _cond('(f(")") == 1) && (x.k == 2)') == '(f(")") == 1) && (x.k == 2)'


def test_chat_upper(chat):
    """upper: Python's str.upper (its full Unicode case mapping, e.g. \u00df
    to SS) of Python's str of the operand (none "NONE", undefined "", a
    value of the tools: its str, a dict's repr)."""
    from test_chat_differential import _reference

    text = ("abc xyz \u00e0\u00ff\u00df \u0149 \u01c5\u01c6 \u03c3\u03c2\u0390 "
            "\u0587 \u1e9e \ufb03 \u1f80 \u2c65 \uab70 \U00010428 \U0001e922 \u4e2d \U0001f600")
    for template in ("{% for m in messages %}[{{ m.content | upper }}]{% endfor %}",
                     "{{ (messages[0].role ~ '\u00df') | upper }}{{ messages[9].role | upper }}"
                     "{{ none | upper }}{{ 1 | upper }}{{ messages[0].content | upper | length }}",
                     "{% for t in tools %}{{ t['type'] | upper }}"
                     "{{ t['function']['name'] | upper }}{{ t['function']['parameters'] | upper }}"
                     "{{ t['x'] | upper }}{% endfor %}"):
        for msgs in ([("user", text)], [("\u00e9", ""), ("v", None)]):
            tools = [{"type": "function", "function": {"name": "get_\u00dfe", "parameters": {
                "a": [1, None, True, "\u0149"]}}}]
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Every code point upper changes: the C as the data's upper (case.upper,
    # whatever the Unicode of this Python), that one as Python's of its
    # Unicode (where it is the data's).
    from emx_tokenizer_cgen.chat.case import upper
    from emx_tokenizer_cgen.chat.case_data import UNICODE_VERSION, UPPER_RUNS, UPPER_SPECIAL

    changed = [c for f, la, st, _ in UPPER_RUNS for c in range(f, la + 1, st)]
    changed += [c for c, _ in UPPER_SPECIAL]
    if unicodedata.unidata_version == UNICODE_VERSION:
        assert sorted(changed) == [c for c in range(0x110000) if not 0xD800 <= c < 0xE000
                                   and chr(c).upper() != chr(c)]
        assert all(upper(chr(c)) == chr(c).upper() for c in changed)
    assert upper("aß中") == "ASS中"
    render = chat("{{ messages[0].content | upper }}")
    changed.sort()
    for i in range(0, len(changed), 300):  # (the test's main: 4096 bytes a message, an output)
        text = "".join(map(chr, changed[i:i + 300]))
        assert render([("u", text)]) == upper(text), i


def test_chat_upper_invalid_utf8(chat):
    """upper of invalid UTF-8: no read past the string (a lead byte whose
    code point its end cuts off, a continuation byte, stays as it is)."""
    render = chat("{% for m in messages %}{{ (m.content | upper) == m.content }}{% endfor %}")
    for content in (b"\xf0", b"1\xe2\x82", b"\xc3", b"\xf0\x9f\x98"):
        assert render([("u", content)]) == "True", content
        assert render([("u", content), ("v", b"12")]) == "TrueTrue", content


def test_chat_lower(chat):
    """lower: Python's str.lower (its full Unicode case mapping, e.g. U+0130
    to i and a combining dot; a capital sigma final (a cased letter before
    it, none after it, case-ignorable ones between skipped): a final sigma)
    of Python's str of the operand (none "none", undefined "", a value of
    the tools: its str, a dict's repr)."""
    from test_chat_differential import _reference

    text = ("ABC xyz \u00c0\u00dd\u0130 \u01c5\u01c4 \u03a3 A\u03a3 \u03a3A A\u03a3. A\u03a3A "
            "A'\u03a3'' A\u03a3\u0345 A\u03a3'B \u03a3\u03a3 A\u03a3\u03a3 \u1e9e \u2c62 "
            "\U00010400 \U0001e900 \u4e2d \U0001f600 OD\u03a3S\u0388\u03a3")
    for template in ("{% for m in messages %}[{{ m.content | lower }}]{% endfor %}",
                     "{{ (messages[0].role ~ '\u0130\u03a3') | lower }}"
                     "{{ messages[9].role | lower }}{{ none | lower }}{{ True | lower }}"
                     "{{ messages[0].content | lower | length }}",
                     "{% for t in tools %}{{ t['type'] | lower }}"
                     "{{ t['function']['name'] | lower }}{{ t['function']['parameters'] | lower }}"
                     "{{ t['x'] | lower }}"
                     "{{ t['function']['parameters']['a'] | map('lower') | list }}"
                     "{% endfor %}"):
        for msgs in ([("USER", text)], [("\u00c9\u03a3", ""), ("V", None)]):
            tools = [{"type": "FUNCTION", "function": {"name": "GET_\u0130\u03a3", "parameters": {
                "a": [1, None, True, "A\u03a3", "\u03a3"]}}}]
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Every code point lower changes, every one the sigma's context reads:
    # the C as the data's lower (case.lower, whatever the Unicode of this
    # Python), that one as Python's of its Unicode (where it is the data's).
    from emx_tokenizer_cgen.chat.case import lower
    from emx_tokenizer_cgen.chat.case_data import (
        CASE_IGNORABLE,
        CASED,
        LOWER_RUNS,
        LOWER_SPECIAL,
        UNICODE_VERSION,
    )

    changed = [c for f, la, st, _ in LOWER_RUNS for c in range(f, la + 1, st)]
    changed += [c for c, _ in LOWER_SPECIAL]
    ignorable = [c for f, la in CASE_IGNORABLE for c in range(f, la + 1)]
    cased = [c for f, la in CASED for c in range(f, la + 1)]
    if unicodedata.unidata_version == UNICODE_VERSION:
        every = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]
        assert sorted(changed) == [c for c in every if c != 0x3A3 and chr(c).lower() != chr(c)]
        assert all(lower(chr(c)) == chr(c).lower() for c in changed)
        for c in every:  # (before, after the sigma: skipped, cased, neither)
            s = "A" + chr(c) + "\u03a3 " + "A\u03a3" + chr(c)
            assert lower(s) == s.lower(), hex(c)
    assert lower("A\u03a3 \u03a3") == "a\u03c2 \u03c3"
    render = chat("{{ messages[0].content | lower }}")
    for cps in (sorted(changed), ignorable, cased):
        for i in range(0, len(cps), 150):  # (the test's main: 4096 bytes a message, an output)
            part = cps[i:i + 150]
            for text in ("".join(map(chr, part)),
                         "".join("A" + chr(c) + "\u03a3" for c in part[:60]),
                         "".join("A\u03a3" + chr(c) + " " for c in part[:60])):
                assert render([("u", text)]) == lower(text), i


def test_chat_lower_invalid_utf8(chat):
    """lower of invalid UTF-8: no read past the string (a lead byte whose
    code point its end cuts off, a continuation byte, stays as it is; next
    to a capital sigma neither cased nor case-ignorable)."""
    render = chat("{% for m in messages %}{{ (m.content | lower) == m.content }}{% endfor %}")
    for content in (b"\xf0", b"1\xe2\x82", b"\xc3", b"\xf0\x9f\x98", b"\x80", b"a\x80b"):
        assert render([("u", content)]) == "True", content
        assert render([("u", content), ("v", b"12")]) == "TrueTrue", content
    render = chat("{% for m in messages %}{{ '\u03c2' in (m.content | lower) }}"
                  "{{ '\u03c3' in (m.content | lower) }}{% endfor %}")
    sigma = "\u03a3".encode()
    for content, want in ((b"A" + sigma + b"\x80", "TrueFalse"), (b"A\x80" + sigma, "FalseTrue"),
                          (b"\xe2\x82" + sigma, "FalseTrue"),
                          (b"A" + sigma + b"\xe2\x82", "TrueFalse"),
                          (b"A" + sigma + b"\xc3", "TrueFalse")):
        assert render([("u", content)]) == want, content


def test_chat_capitalize(chat):
    """capitalize: Python's str.capitalize (its first code point's title
    case, e.g. \u01c6 to \u01c5, \u00df to Ss; the rest as lower, its final
    sigma of the whole string) of Python's str of the operand (as lower's)."""
    from test_chat_differential import _reference

    text = ("\u01c6Ab \u00c0\u0130 \u03a3 A\u03a3 \u03a3A A\u03a3. \u1f80X \U00010428 \u4e2d")
    for template in ("{% for m in messages %}[{{ m.content | capitalize }}]{% endfor %}",
                     "{{ (messages[0].role ~ 'X\u03a3') | capitalize }}"
                     "{{ messages[9].role | capitalize }}{{ none | capitalize }}"
                     "{{ False | capitalize }}{{ messages[0].content | capitalize | length }}",
                     "{% for t in tools %}{{ t['type'] | capitalize }}"
                     "{{ t['function']['parameters'] | capitalize }}"
                     "{{ t['function']['parameters']['a'] | map('capitalize') | list }}"
                     "{% endfor %}"):
        for msgs in ([("uSER", text)], [("\u00dfa", ""), ("v", None)],
                     [("\u03a3\u03a3", "\u03a3")]):
            tools = [{"type": "fUNCTION", "function": {"name": "g", "parameters": {
                "a": [1, None, True, "a\u03a3", "\u03a3", "\u0149X"]}}}]
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Every code point first, after another: the C as the data's capitalize
    # (case.capitalize, whatever the Unicode of this Python), that one as
    # Python's of its Unicode (where it is the data's).
    from emx_tokenizer_cgen.chat.case import capitalize
    from emx_tokenizer_cgen.chat.case_data import TITLE_SPECIAL, UNICODE_VERSION

    if unicodedata.unidata_version == UNICODE_VERSION:
        every = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]
        assert [c for c, _ in TITLE_SPECIAL] == [c for c in every
                                                 if chr(c).capitalize() != chr(c).upper()]
        for c in every:
            s = chr(c) + "A" + chr(c) + "\u03a3"
            assert capitalize(s) == s.capitalize(), hex(c)
    assert capitalize("\u00dfA\u03a3") == "Ssa\u03c2"
    render = chat("{{ messages[0].content | capitalize }}")
    titled = [c for c, _ in TITLE_SPECIAL] + [0x61, 0x3A3, 0x130, 0x1C4, 0x1F80, 0x10400]
    for c in titled:
        text = chr(c) + "A\u00c0" + chr(c) + "\u03a3"
        assert render([("u", text)]) == capitalize(text), hex(c)


def test_chat_title(chat):
    """title: Jinja's do_title (its words, split at runs of whitespace (str.
    isspace), "-", "(", "{", "[", "<": a word's first code point's upper, the
    rest's lower (its final sigma of the rest alone)) of Python's str of the
    operand (as lower's)."""
    from test_chat_differential import _reference

    text = ("hELLO wORLD-foo(bar{baz[qux<x \u00dfa \u01c6x a\u03a3 \u03a3\u03a3 xa\u03a3 "
            "a\u3000b\u2028c\x85d\x1ce  --  'quote' a.b o'neil \u0130X \U00010428\U00010428")
    for template in ("{% for m in messages %}[{{ m.content | title }}]{% endfor %}",
                     "{{ (messages[0].role ~ ' x\u03a3') | title }}{{ messages[9].role | title }}"
                     "{{ none | title }}{{ True | title }}"
                     "{{ messages[0].content | title | length }}",
                     "{% for t in tools %}{{ t['type'] | title }}"
                     "{{ t['function']['parameters'] | title }}"
                     "{{ t['function']['parameters']['a'] | map('title') | list }}"
                     "{% endfor %}"):
        for msgs in ([("uSER x", text)], [("\u00dfa-b", ""), ("v", None)],
                     [("", "  "), ("-", "\u03a3")]):
            tools = [{"type": "fUNCTION oNE", "function": {"name": "g", "parameters": {
                "a": [1, None, True, "a\u03a3 b", "\u03a3", "x-\u0149X"]}}}]
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    from emx_tokenizer_cgen.chat.case import title

    assert title("x\u03a3a \u00df-\u01c6") == "X\u03c3a SS-\u01c4"
    render = chat("{{ messages[0].content | title }}")
    for text in ("", " ", "a", "\u03a3", " \u03a3\u03a3 ", "ab\u03a3 c", "\xa0x\u205fy",
                 "\U0001e922\U0001e922(\u1f80\u1f80"):
        assert render([("u", text)]) == title(text), text


def test_chat_replace(chat):
    """replace: Python's str.replace of Python's str of the operand, old,
    new (as | string: a value of the tools its str), count (an int; none,
    left out: all; < 0: all; of an empty old each place between code points
    and at both ends)."""
    from test_chat_differential import _reference

    for template in (
            "{% for m in messages %}[{{ m.content | replace('ab', 'X') }}"
            "{{ m.content | replace('', '.') }}{{ m.content | replace('', '.', 2) }}"
            "{{ m.content | replace('a', m.role, count=1) }}{{ m.content | replace('b', '', 0) }}"
            "{{ m.content | replace(m.role, '\u00df') }}{{ m.content | replace('a', 'aa', -1) }}"
            "{{ m.content | replace('\u4e2d', 'Z', loop.index0) }}]{% endfor %}",
            "{{ messages[9].role | replace('', 'u') }}{{ none | replace('o', '0') }}"
            "{{ True | replace('ue', 1) }}{{ 'aaa' | replace('aa', 'b') }}"
            "{{ messages[0].content | replace(none, 'N') | length }}",
            "{% for t in tools %}{{ t['type'] | replace('f', 'F') }}"
            "{{ t['function']['parameters'] | replace(\"'\", '\"') }}"
            "{{ 'x1y' | replace(t['function']['parameters']['n'], t['type']) }}{% endfor %}"):
        for msgs in ([("a", "abab \u4e2da\u4e2d\U0001f600ab"), ("b", "")],
                     [("ab", "ab"), ("v", None), ("\u4e2d", "None\u4e2d\u4e2d")]):
            tools = [{"type": "func", "function": {"name": "g", "parameters": {
                "n": 1, "s": "it's"}}}]
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # (a count of mixed kinds: none (all), a bool, an int, at run time)
    template = ("{% for m in messages %}{{ m.content | replace('a', '.', "
                "(loop.index0 if m.role == 'n' else none) if m.role != 'b' else m.role == 'b') }}"
                "|{% endfor %}")
    msgs = [("n", "aaa"), ("u", "aaa"), ("n", "aaa"), ("b", "aaa")]
    assert chat(template)(msgs) == _reference(template, msgs, False)
    # (of plain operands the result cannot fail: no failure path)
    from emx_tokenizer_cgen.chat import _ENV
    from emx_tokenizer_cgen.chat.analyze import analyze
    from emx_tokenizer_cgen.chat.lower import Lowering
    stmts = Lowering(None).lower(_ENV.parse(
        "{% for m in messages %}{{ m.role | replace('s', 'S', loop.index) }}{% endfor %}"))
    values, _ = analyze(stmts, ("role",))
    assert [v.err for e, v in values.items() if getattr(e, "name", None) == "replace"] == [False]
    # (the scratch: too small, the render fails (size_t)-1)
    render = chat("{{ messages[0].content | replace('a', 'xxxxxxxx') }}")
    assert render([("u", "a" * 600)], text_cap=1200) == -1
    assert render([("u", "a" * 100)], text_cap=1200) == "xxxxxxxx" * 100


def test_chat_replace_method(chat):
    """A string's replace(old, new[, count]): Python's str.replace (old,
    new strings, else Python's TypeError; count an int, a bool as one;
    of none, undefined Jinja's error: the render fails)."""
    from test_chat_differential import _reference

    for template in (
            "{% for m in messages %}[{{ m.content.replace('ab', 'X') }}"
            "{{ m.content.replace('', '.') }}{{ m.content.replace('', '.', 2) }}"
            "{{ m.content.replace('a', m.role, 1) }}{{ m.content.replace('b', '', 0) }}"
            "{{ m.content.replace(m.role, '\u00df') }}{{ m.content.replace('a', 'aa', -1) }}"
            "{{ (m.role ~ m.content).replace('\u4e2d', 'Z', loop.index0) }}"
            "{{ m.content.replace('a', 'b', m.role == 'a') }}]{% endfor %}",
            "{{ messages[0].role.replace('a', 'b') }}{{ 'aaa'.replace('aa', 'b') }}"
            "{{ messages[1].content.replace('N', 'n') | length }}",
            "{{ messages[0].role.replace('a', none) }}",
            "{{ messages[0].role.replace(1, 'b') }}",
            "{{ messages[0].role.replace('a', 'b', none) }}"):
        for msgs in ([("a", "abab \u4e2da\u4e2d\U0001f600ab"), ("b", "")],
                     [("ab", "ab"), ("v", None), ("\u4e2d", "None\u4e2d\u4e2d")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # (arguments values of the tools: a string, an int, a bool, as Python's)
    for template in (
            "{% for t in tools %}{{ 'xfuncx'.replace(t['type'], t['function']['name']) }}"
            "{{ 'aaa'.replace('a', 'b', t['function']['parameters']['n']) }}"
            "{{ 'aaa'.replace('a', 'b', t['function']['parameters']['b']) }}{% endfor %}",
            "{% for t in tools %}{{ 'a'.replace(t['function']['parameters']['n'], 'b') }}"
            "{% endfor %}",
            "{% for t in tools %}{{ 'a'.replace('a', 'b', t['type']) }}{% endfor %}",
            "{% for t in tools %}{{ 'a'.replace('a', 'b', t['function']['parameters']['f']) }}"
            "{% endfor %}"):
        tools = [{"type": "func", "function": {"name": "g", "parameters": {
            "n": 2, "b": True, "f": 1.5}}}]
        msgs = [("u", "x")]
        assert chat(template)([*msgs], tools=tools) \
            == _reference(template, msgs, False, tools=tools), template


def test_chat_split_length(chat):
    """``s.split(sep) | length``: the count of its pieces (Python's: the
    separators, not overlapping, plus one); of none, undefined Jinja's
    error."""
    from test_chat_differential import _reference

    for template in (
            "{% for m in messages %}[{{ m.content.split(',') | length }}"
            "{{ m.content.split('aa') | length }}{{ m.content.split('\u4e2d') | length }}"
            "{% if m.content.split(', ') | length > 1 %}+{% endif %}]{% endfor %}",
            "{{ messages[1].content.split(',') | length }}"):
        for msgs in ([("a", "a,b,,c"), ("b", "aaaaa"), ("\u4e2d", ",\u4e2d,")],
                     [("ab", ""), ("v", None)], [("a,", "a,"), ("x", "a")]):
            assert chat(template)([*msgs]) == _reference(template, msgs, False), (template, msgs)
    # (a separator at the end, one longer than the string)
    template = ("{{ messages[0].content.split(',') | length }}"
                "{{ messages[0].content.split('abc') | length }}")
    for msgs in ([("u", "a,")], [("u", "ab")], [("u", "abc")]):
        assert chat(template)([*msgs]) == _reference(template, msgs, False), msgs


def test_chat_method_of_concat(chat):
    """A str method of ``a ~ b`` (of ``a + b`` of strings): of the string
    joined (in scratch) as of any string."""
    from test_chat_differential import _reference

    template = (
        "{% for m in messages %}[{{ (m.role ~ ',' ~ m.content).split(',')[1] }}"
        "{{ (m.role ~ ',' ~ m.content).split(',') | length }}"
        "{% for x in (m.content ~ ';' ~ m.role).split(';') %}<{{ x }}>{% endfor %}"
        "{{ (' ' ~ m.content ~ ' ').strip() }}|{{ ('x' ~ m.role).startswith('xa') }}"
        "{{ (m.role + m.content).endswith('b') }}{{ (m.role ~ m.content).replace('a', '.') }}]"
        "{% endfor %}")
    for msgs in ([("a", "b,c"), ("ab", "")], [("x", " a\u4e2d b ")]):
        assert chat(template)([*msgs]) == _reference(template, msgs, False), msgs


def test_chat_map_attribute(chat):
    """``x | map(attribute='a.b', default=d) | list``: per item Jinja's
    getitem of each part (digits: an int index) of the item, undefined
    (with a default: the default, per part) where missing; of undefined
    Jinja's error; of x false no items."""
    from test_chat_differential import _reference

    fs = [{"type": "function", "function": {"name": "f", "parameters": {"p": [1, 2]}}},
          {"type": "function", "function": {"name": "g", "description": "dg"}}]
    for tools, template in (
            (fs, "{{ tools | map(attribute='type') | list | join(',') }}"),
            (fs, "{{ tools | map(attribute='function.name') | list | tojson }}"),
            (fs, "{{ tools | map(attribute='function.description', default='-') | list"
                 " | join(',') }}"),
            (fs, "{{ tools | map(attribute='function.name.x') | list | join(',') }}"),
            (fs, "{{ tools[0]['function']['parameters']['p'] | map(attribute='x') | list"
                 " | length }}"),
            (fs, "{{ [{'a': 1}, {'b': 2}] | map(attribute='a', default=0) | list | tojson }}"),
            (fs, "{{ none | map(attribute='a') | list | length }}"),
            (fs, "{{ tools | map(attribute='function.parameters.p.1', default=7) | list"
                 " | tojson }}"),
            (fs, "{{ tools | map(attribute='function.parameters.p.1') | list | tojson }}"),
            (fs + [{"type": "x"}], "{{ tools | map(attribute='type') | list | join(',') }}"
                                   "{{ tools | map(attribute='function.name') | list | length }}"),
            (fs + [{"type": "x"}],
             "{{ tools | map(attribute='function.name', default='d') | list | join(',') }}"),
            # (a key starting with _: the member, else undefined (the
            # sandbox's attribute); an index with leading zeros)
            ([{"_m": "x"}, {"_n": 1}, "s"], "{{ tools | map(attribute='_m') | list | length }}"
                                            "{{ tools | map(attribute='_m', default='-') | list"
                                            " | join(',') }}"),
            (fs, "{{ tools | map(attribute='function.parameters.p.0000000001', default=0) | list"
                 " | tojson }}")):
        msgs = [("u", "x")]
        assert chat(template)([*msgs], tools=tools) \
            == _reference(template, msgs, False, tools=tools), template
    # (an index beyond 32 bits)
    # (of more digits than Python's int reads, also zeros: Jinja's ValueError)
    for digits in ("2147483648", "1" * 5000, "0" * 5000):
        with pytest.raises(UnsupportedError):
            generate(_BYTES, chat_template="{{ tools | map(attribute='a." + digits
                     + "') | list }}")


def test_chat_for_selectattr(chat):
    """A for over ``x | selectattr(attr, test, args)`` (rejectattr: not):
    as ``for m in x if <test of m[attr]>`` (Jinja's select runs first; loop
    counts the items it passes)."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"},
             {"type": "function", "function": {"name": "g", "description": "d"}}]
    for template in (
            "{% for m in messages | selectattr('role', 'equalto', 'user') %}"
            "{{ loop.index }}/{{ loop.length }}:{{ m.content }};{% endfor %}",
            "{% for m in messages | rejectattr('role', 'eq', 'user') if m.content %}"
            "{{ loop.index0 }}{{ m.role }}{{ loop.last }};{% endfor %}",
            "{% for m in messages[1:] | selectattr('content') %}{{ m.role }},{% endfor %}",
            "{% for m in messages | selectattr('reasoning_content', 'defined') %}"
            "{{ m.reasoning_content }}{% endfor %}",
            "{% for t in tools | selectattr('type', 'equalto', 'function') %}"
            "{{ t.function.name }}{% endfor %}",
            "{% for t in tools | selectattr('function.description', 'defined') %}"
            "{{ t.function.name }}{% endfor %}",
            # (Jinja's comparison tests: as the comparison)
            "{% for m in messages %}{{ m.role is eq 'user' }}{{ m.role is not ne 'tool' }}"
            "{{ loop.index is gt 1 }}{{ loop.index is le 2 }}{{ m.role is in ['user', 'tool'] }}"
            "{{ 'u' is in m.role }}{% endfor %}"):
        for msgs in ([("user", "a"), ("assistant", "b"), ("user", "c", "r")],
                     [("system", ""), ("user", None), ("tool", "t")], []):
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Of a false value (none, false, 0, "", undefined) no items, as Jinja's
    # select (not iterable: no matter); of a true one not iterable Jinja's error.
    template = ("{% for t in tools %}[{% for x in t.v | selectattr('a') %}{{ x.a }}"
                "{% endfor %}]{% endfor %}")
    render = chat(template)
    for vs in ([None, False, 0, "", [], [{"a": 1}, {}, {"a": 0}, {"a": "b"}], "ab", {"a": 1}],
               [3], [True], [None, 1.5]):
        tools = [{"type": "function", "v": v} for v in vs] + [{"type": "function"}]
        assert render([("u", "a")], tools=tools) \
            == _reference(template, [("u", "a")], False, tools=tools), vs


def test_chat_map_filter(chat):
    """map of a filter name (upper, lower, capitalize, title, trim) as a list: the filter of each
    item (Python's str of it first) of Python's iteration of the operand (a
    list's, an array's items, an object's keys, a string's characters; of
    it false (none, undefined, 0, "") no items; another number: Jinja's
    error)."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "type": ["string", "null", None, 1, True, " a\u00df "], "o": {" k ": 1, "b": [2]},
        "s": " xy\u00df ", "n": 3, "z": None, "e": 0, "f": ""}}}]
    for template in (
            "{% for t in tools %}{% set p = t['function']['parameters'] %}"
            "{{ p['type'] | map('upper') | list }}{{ p['type'] | map('trim') | list }}"
            "{{ p['o'] | map('upper') | list }}{{ p['s'] | map('upper') | list | join('.') }}"
            "{{ p['x'] | map('upper') | list }}{{ (p['type'] | map('upper') | list)[0] }}"
            "{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['n'] | map('upper') | list }}"
            "{% endfor %}",
            "{% for t in tools %}{% set p = t['function']['parameters'] %}"
            "{{ p['z'] | map('upper') | list }}{{ p['e'] | map('upper') | list }}"
            "{{ p['f'] | map('trim') | list }}{% endfor %}",
            "{{ messages[0].content | map('upper') | list }}{{ messages[0].role | map('trim')"
            " | list | length }}{{ ['a', ' b '] | map('trim') | list }}"):
        for msgs in ([("user", " \u00dfa ")], [("u", None)]):
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # Of another filter, with arguments, not as a list (a generator): not
    # translated
    for template in ("{{ tools | map('center') | list }}", "{{ tools | map('upper', 1) | list }}",
                     "{{ tools | map(attribute='x') }}", "{{ tools | map('upper') }}"):
        with pytest.raises(UnsupportedError):
            generate(_BYTES, chat_template=template)
    # An item a method (its str: the render fails, see P_jsv), also where
    # the list is never read (the set kept: it may fail)
    for template in ("{% set d = {'a': 1} %}{{ [d.items, 'a'] | map('upper') | list }}",
                     "{% set d = {'a': 1} %}{% set y = [d.items] | map('trim') | list %}ok"):
        assert chat(template)([("u", "a")]) == -2, template


def test_chat_unique(chat):
    """unique as a list: the items of Python's iteration of the operand
    whose key no item before had (Python's == of a set: 1, 1.0, True one);
    without case_sensitive a string's key its str.lower; an unhashable item
    (a list, a dict): Jinja's error."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "a": ["b", "B", "b", 1, 1.0, True, None, None, 0, False, "\u03a3", "\u03c3", "\u00df",
              "SS", "ss", "", ""],
        "o": {"K": 1, "k": 2}, "s": "aAbBa", "l": [[1], 1], "d": [{"x": 1}], "e": []}}}]
    for template in (
            "{% for t in tools %}{% set p = t['function']['parameters'] %}"
            "{{ p['a'] | unique | list }}{{ p['a'] | unique(case_sensitive=true) | list }}"
            "{{ p['a'] | unique(true) | list | length }}{{ p['o'] | unique | list }}"
            "{{ p['s'] | unique | list }}{{ p['s'] | unique(case_sensitive=1) | list }}"
            "{{ p['x'] | unique | list }}{{ p['e'] | unique | list }}"
            "{{ (p['a'] | unique | list)[3] }}{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['l'] | unique | list }}"
            "{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['d'] | unique | list }}"
            "{% endfor %}",
            "{% set ns = namespace(r=[]) %}{% for m in messages %}"
            "{% set ns.r = ns.r + [m.role] %}{% endfor %}"
            "{{ ns.r | unique(case_sensitive=true) | list | length != ns.r | length }}"
            "{{ ns.r | unique | list }}{{ messages[0].content | unique | list }}"):
        for msgs in ([("user", "Aa\u00df"), ("User", "x"), ("user", None)], [("u", None)]):
            assert chat(template)([*msgs], tools=tools, text_cap=20000) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # With case_sensitive the kept items are the keys (no array of keys:
    # a scratch of 5000 bytes holds 100 items of the list and the result)
    template = "{% for t in tools %}{{ t['a'] | unique(true) | list | length }}{% endfor %}"
    assert chat(template)([("u", "x")], tools=json.dumps([{"a": list(range(100))}]),
                          text_cap=5000) == "100"
    # Two methods: not translated (a method holds no identity, as in ==)
    template = "{% for t in tools %}{{ [t.keys, t.keys] | unique | list | length }}{% endfor %}"
    assert chat(template)([("u", "x")], tools=tools) == -2
    # With an attribute, not as a list (a generator): not translated
    for template in ("{{ tools | unique(attribute='x') | list }}", "{{ tools | unique }}",
                     "{{ tools | unique(false, 'x') | list }}"):
        with pytest.raises(UnsupportedError):
            generate(_BYTES, chat_template=template)


def test_chat_sort(chat):
    """sort (reverse, case_sensitive, attribute): Python's sorted of the
    operand's items by the key (Jinja's getitem of the attribute path;
    without case_sensitive a string's lower), stable, also reversed; keys
    Python cannot order (a string and a number, none and a number, two
    unequal dicts): Jinja's error."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f", "parameters": {
        "a": ["b", "B", "a", "\u00e9", "A", "", "\u03a3", "\u03c3"],
        "n": [3, -1, 2.5, True, 0, -0.5, 10, 1, False, 1.0, -12, 100000000000000000000],
        "d": [{"id": "b", "i": 2}, {"id": "A", "i": 0}, {"id": "a", "i": 1},
              {"id": "B", "i": 3, "x": {"y": [5, 4]}}],
        "o": {"K": 1, "k": 2, "a": 0}, "s": "cBa", "m": [1, "a"], "z": [None, None],
        "u": [None, 1], "e": [], "q": [{"x": {"y": 1}, "i": 0}, {"x": {"y": 1}, "i": 1}],
        "r": [{"x": {"y": 1}}, {"x": {"y": 2}}]}}}]
    for template in (
            "{% for t in tools %}{% set p = t['function']['parameters'] %}"
            "{{ p['q'] | sort(attribute='x', reverse=true) | map(attribute='i') | list }}"
            "{{ p['a'] | sort }}{{ p['a'] | sort(case_sensitive=true) }}"
            "{{ p['a'] | sort(true) }}{{ p['a'] | sort(reverse=true, case_sensitive=true) }}"
            "{{ p['n'] | sort }}{{ p['n'] | sort(true) }}{{ p['o'] | sort }}{{ p['s'] | sort }}"
            "{{ p['z'] | sort }}{{ p['x'] | sort }}{{ p['e'] | sort }}"
            "{{ p['d'] | sort(attribute='id') }}{{ p['d'] | sort(attribute='id', reverse=true) }}"
            "{{ p['d'] | sort(attribute='id', case_sensitive=true) | map(attribute='i') | list }}"
            "{{ p['d'] | sort(false, false, 'i') | map(attribute='id') | list }}"
            "{% for x in p['d'] | sort(attribute='i', reverse=true) %}{{ x.id }}{% endfor %}"
            "{{ (p['n'] | sort)[0] }}{{ p['n'] | sort | length }}{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['m'] | sort }}{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['u'] | sort }}{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['d'] | sort(attribute='x') }}"
            "{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['d'] | sort(attribute='x.y.0') }}"
            "{% endfor %}",
            "{% for t in tools %}{{ t['function']['parameters']['r'] | sort(attribute='x') }}"
            "{% endfor %}",
            "{% set ns = namespace(r=[]) %}{% for m in messages %}"
            "{% set ns.r = ns.r + [{'id': m.role, 'p': loop.index0}] %}{% endfor %}"
            "{% set ns.r = ns.r | sort(attribute='id', case_sensitive=true) %}"
            "{% for x in ns.r %}{{ x.p }}{{ x.id }}{% endfor %}"
            "{{ ['b', messages[0].role, 'a'] | sort }}"):
        for msgs in ([("user", "x"), ("User", "y"), ("assistant", None), ("user", "z")],
                     [("u", None)]):
            assert chat(template)([*msgs], tools=tools, text_cap=20000) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    # An attribute of several (a comma), not a constant: not translated
    for template in ("{{ tools | sort(attribute='a,b') }}", "{{ tools | sort(attribute=x) }}",
                     "{{ tools | sort(reverse=x) }}", "{{ tools | sort(1, 2, 3, 4) }}"):
        with pytest.raises(UnsupportedError):
            generate(_BYTES, chat_template=template)


def test_chat_messages_index_value(chat):
    """messages[k], s[k] of a string of a value (of the tools, an item of a list): Jinja's
    getitem: an int, a bool its index (out of range undefined); a
    decimal, none, undefined, a list, a dict undefined (Python's
    TypeError); a string Jinja's getattr: a name the list (the string)
    lacks undefined, else not translated (a method, a name starting with
    _: the render fails)."""
    from test_chat_differential import _reference

    tools = [{"i": 1}, {"i": -1}, {"i": True}, {"i": 7}, {"i": 1.0}, {"i": None}, {},
             {"i": [0]}, {"i": {"a": 0}}, {"i": -2147483648}, {"i": 10**20}, {"i": False},
             {"i": "x"}, {"i": ""}, {"i": "role"}, {"i": "countx"}, {"i": "coun"}]
    for template in (
            "{% for t in tools %}{% if messages[t.i] is defined %}{{ messages[t.i].role }}"
            "{% endif %}{{ messages[t.i] is defined }};"
            "{{ messages[0].role[t.i] }}{{ messages[0].role[t.i] is defined }};{% endfor %}",
            "{% set ns = namespace(mk=[]) %}{% for m in messages %}"
            "{% set ns.mk = ns.mk + [loop.index0] %}{% endfor %}"
            "{% for k in ns.mk | sort(true) %}{{ messages[ns.mk[k]].content }}{% endfor %}"
            "{{ messages[[2, 0][0]].role }}"):
        for msgs in ([("user", "x"), ("assistant", "y"), ("user", "z")], [("u", None)]):
            assert chat(template)([*msgs], tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
    for template in ("{% for t in tools %}{{ messages[t.i] is defined }}{% endfor %}",
                     "{% for t in tools %}{{ messages[0].role[t.i] is defined }}{% endfor %}"):
        for i in ("count", "_x", "__len__"):
            assert chat(template)([("u", "x")], tools=[{"i": i}]) == -2, (template, i)
    template = "{% for t in tools %}{{ messages[0].role[t.i] is defined }}{% endfor %}"
    assert chat(template)([("u", "x")], tools=[{"i": "upper"}]) == -2
    for template, i in (("{% for t in tools %}{{ messages[t.i] is defined }}{% endfor %}", "upper"),
                        ("{% for t in tools %}{{ messages[0].role[t.i] }}"
                         "{{ messages[0].role[t.i] is defined }}{% endfor %}", "append")):
        assert chat(template)([("u", "x")], tools=[{"i": i}]) \
            == _reference(template, [("u", "x")], False, tools=[{"i": i}]), (template, i)


def test_chat_messages_value_index_field(chat):
    """A field the C API sets only where the template reads it, read of
    messages[k] by a value (P_jmidx): set (was left out: empty); outputs:
    jinja2's."""
    from test_chat_differential import _reference

    msgs = [("user", "a", {"x": "X0"}), ("assistant", "b", {"x": "X1"})]
    tools = [{"i": 0}, {"i": -1}, {"i": True}]  # (an int, < 0, a bool)
    for template in (
            "{% set ns = namespace(k=[1]) %}{{ messages[ns.k[0]].x }}",
            "{% for t in tools %}{{ messages[t.i].x }};{% endfor %}",
            "{% for t in tools %}{{ messages[t.i].x is defined }}"
            "{{ messages[t.i].y is defined }};{% endfor %}",
            # a key of a value or an int, a bool known at the render
            "{% for t in tools %}{{ messages[t.i or 1].x }};{% endfor %}",
            "{% for t in tools %}{{ messages[t.i is number].x }};{% endfor %}"):
        ref = _reference(template, msgs, False, tools=tools)
        assert ref != -2
        assert chat(template)(msgs, tools=json.dumps(tools)) == ref, template
    # Out of range, a name the list lacks, none: undefined; a list method's
    # name, one starting with _: the render fails (a field of either too,
    # also where only read, not written).
    keys = (5, "nope", None, "append", "_x")
    template = "{% for t in tools %}{{ messages[t.i] is defined }};{% endfor %}"
    ref = _reference(template, msgs, False, tools=[{"i": i} for i in keys[:3]])
    assert ref == "False;False;False;"
    assert chat(template)(msgs, tools=json.dumps([{"i": i} for i in keys[:3]])) == ref
    for template in (
            "{% for t in tools %}{{ messages[t.i].x }}{% endfor %}",
            "{% for t in tools %}{% set z = messages[t.i].x %}{% endfor %}",
            "{% for t in tools %}{% if messages[t.i].x %}{% endif %}{% endfor %}",
            "{% for t in tools %}{{ messages[t.i or 'nope'].x }}{% endfor %}"):
        for i in keys:
            tools = [{"i": i}]
            assert _reference(template, msgs, False, tools=tools) == -2, (template, i)
            assert chat(template)(msgs, tools=json.dumps(tools)) == -2, (template, i)


def test_chat_index_names_cover_python():
    """The fixed attribute names of P_jmidx: every public name of the
    running Python's list, str (a name missing: a method read as
    undefined)."""
    from emx_tokenizer_cgen.chat.jsonrt import _LIST_NAMES, _STR_NAMES

    for typ, names in ((list, _LIST_NAMES), (str, _STR_NAMES)):
        assert {n for n in dir(typ) if not n.startswith("_")} <= set(names), typ


def test_chat_macro_message_argument_maybe_failing(chat):
    """A macro of a message argument that may fail (GLM-5.3:
    render_tool_response(messages[ns.mk[k]])): evaluated at the call (its
    index; the error flag its only effect), its output alone or a part of
    an expression; outputs: jinja2's."""
    from test_chat_differential import _reference

    tools = [{"i": 0}, {"i": -1}, {"i": 5}, {"i": "x"}, {"i": None}]
    for template in (
            "{% macro r(m) %}{% if m is defined %}{{ m.role }}{% else %}-{% endif %}"
            "{% endmacro %}{% for t in tools %}{{ r(messages[t.i]) }};{% endfor %}",
            "{% macro r(m) %}{{ m.content if m is defined else '-' }}{% endmacro %}"
            "{% for t in tools %}{{ r(messages[t.i]) ~ '!' }}{% endfor %}",
            # (a body of statements: the call's output in place)
            "{% macro r(m) %}{% for c in ['a', 'b'] %}{{ c }}{% endfor %}"
            "{% if m is defined %}{{ m.role }}{% endif %}{% endmacro %}"
            "{% for t in tools %}{{ r(messages[t.i]) }};{% endfor %}"):
        for msgs in ([("user", "x"), ("assistant", "y")], [("u", "z")]):
            assert chat(template)(msgs, tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)
        # (a list method's name: not translated, the render fails)
        assert chat(template)([("u", "z")], tools=[{"i": "count"}]) == -2


def test_chat_output_of_list_sum(chat):
    """An output of a + b of lists (a list literal; a variable a list or a
    string: P_jadd): Python's str of the list, not the strings' + (each
    operand a string, else the render fails); outputs: jinja2's."""
    from test_chat_differential import _reference

    v = ("{% set m = messages[0] %}"
         "{% set v = [m.content] if m.role == 'tool' else m.content %}")
    for template in ("{% set a = 'p' %}{% set b = 'q' %}{{ [a] + [b] }}",
                     "{{ ['p'] + [messages[0].role] }}",
                     v + "{{ v + v }}", v + "{{ v + ['b'] }}", v + "{{ v + v + v }}"):
        for msgs in ([("tool", "\u00e9")], [("user", "ab")]):
            ref = _reference(template, msgs, False)
            # (a string + a list: Python's TypeError)
            assert ref != -2 or msgs[0][0] == "user" and "['b']" in template
            assert chat(template)(msgs) == ref, (template, msgs)


def test_chat_add_maybe_list(chat):
    """a + b of an operand of any kind (GLM-5.3: '<tool_response>' + text
    in a macro, text a message's content as a value): Python's + by the
    kinds at the render (with a string: strings joined, else the error;
    lists joined); outputs: jinja2's."""
    from test_chat_differential import _reference

    tools = [{"i": 0}, {"i": 1}, {"i": 5}]
    m = "{% set ns = namespace(k=[0]) %}{% set m = messages[ns.k[0]] %}"
    v = m + "{% set v = [m.content] if m.role == 'tool' else m.content %}"
    for template in (
            "{% macro tr(t) %}{{ '<' + t + '>' }}{% endmacro %}{% for t in tools %}"
            "{% set m = messages[t.i] %}{% if m.content is string %}{{ tr(m.content) }}"
            "{% endif %};{% endfor %}",
            m + "{{ '<' + m.content + '>' }}",
            m + "{{ m.content + m.content }}",
            v + "{{ v + v }};{{ (v + v) | length }}",
            v + "{{ '<' + v }}",
            v + "{{ v + ['b'] }}",
            # Neither surely a list nor surely a string, no value of the
            # tools (P_jadd): a length, a for.
            "{% set w = ['a'] if messages[0].role == 'tool' else 'q' %}"
            "{{ (w + w) | length }};{% for x in w + w %}{{ x }},{% endfor %}",
            "{% macro tr(t) %}{{ '<' + t + '>' }}{% endmacro %}" + m
            + "{% if m.content is string %}{{ tr(m.content) }}{% endif %}"):
        for msgs in ([("user", "x"), ("tool", "y")], [("tool", "é")], [("user", "")]):
            assert chat(template)(msgs, tools=tools) \
                == _reference(template, msgs, False, tools=tools), (template, msgs)


def test_chat_unset_names(chat):
    # A name the template does not set (nor transformers passes) is
    # undefined, as in transformers' render (Llama 3's custom_tools,
    # date_string): defined in a branch, undefined in the other.
    render = chat("{% if custom_tools is defined %}{% set tools = custom_tools %}{% endif %}"
                  "{{ tools is none }}{{ custom_tools }}{{ custom_tools is defined }}"
                  "{% if messages | length > 1 %}{% set d = 'x' %}{% endif %}"
                  "{% if d is not defined %}{% set d = 'y' %}{% endif %}{{ d }}")
    assert render([("u", "a")]) == "TrueFalsey"
    assert render([("u", "a"), ("v", "b")]) == "TrueFalsex"
    assert chat("{{ custom_tools + 'a' }}")([]) == -2  # Jinja's error


def test_chat_in(chat):
    # in of a message: a key of it (the fields the C API sets; out of
    # range: undefined, no items), narrowing the field; of strings: a
    # substring; of undefined: false.
    render = chat("{% for m in messages %}{{ 'tool_calls' in m }}{{ 'content' in m }}"
                  "{% if 'content' not in m %}-{% else %}{{ m.content | trim }}{% endif %}"
                  "{% endfor %}|{{ 'role' in messages[1] }}{{ 1 in messages[0] }}"
                  "{{ none in messages[0] }}{{ 'a' in messages[0].role }}{{ '' in 'x' }}"
                  "{{ 'x' not in messages[0].tool_calls }}")
    assert render([("ab", " c "), ("u", None)]) == \
        "FalseTruecFalseFalse-|TrueFalseFalseTrueTrueTrue"
    assert render([("u", "a")]) == "FalseTruea|FalseFalseFalseFalseTrueTrue"
    # Jinja's errors: none in a string, undefined in one; a message index
    # failing.  A string in undefined: false.
    assert chat("{{ none in messages[0].role }}")([("u", "a")]) == -2
    assert chat("{{ messages[0].content in 'abc' }}")([("u", None)]) == -2
    assert chat("{{ 'a' in messages[0].content }}")([("u", None)]) == "False"
    assert chat("{{ 'x' in messages[1 % (messages | length)] }}")([]) == -2
    assert chat("{{ 'x' in messages[1 % (messages | length)] }}")([("u", "a")]) == "False"
    # Of strings of parts (a + b): across the parts, either side.
    render = chat("{% for m in messages %}{{ (m.role + 'c') in ('x' + m.content + 'cd') }}"
                  "{{ ('a' + '') in (m.role + m.content) }}{{ ('' + '') in ('' + m.role) }}"
                  "{{ m.content in ('' + m.role + '') }}{% endfor %}")
    assert render([("b", "ab"), ("ab", "")]) == "TrueTrueTrueFalseFalseTrueTrueTrue"
    assert render([("", "")]) == "TrueFalseTrueTrue"
    # In undefined: false, the operands still evaluated (a + b of an
    # undefined field fails).
    render = chat("{% for m in messages %}{{ ('a' + m.content) in m.x }}{% endfor %}")
    assert render([("u", "b")]) == "False"
    assert render([("u", None)]) == -2


def test_chat_str_index(chat):
    # Jinja's getitem of a string: its code point (UTF-8), from the end if
    # negative; out of range, of none: undefined; of undefined an error. An
    # attribute a string lacks (an item of a str key): undefined.
    render = chat("{% for m in messages %}[{{ m.content[0] }}|{{ m.content[-1] }}|"
                  "{{ m.content[loop.index0 + 1] }}|{{ m.content[-4] is defined }}|"
                  "{{ m.content.text is defined }}{{ m.content['text'] is defined }}]"
                  "{% endfor %}{{ none[0] is defined }}{{ 'a\u00e9'[1] }}")
    assert render([("u", "a\u00e9\U0001f642")]) == \
        "[a|\U0001f642|\u00e9|False|FalseFalse]False\u00e9"
    assert render([("u", "")]) == "[|||False|FalseFalse]False\u00e9"
    assert render([("u", "abcd")]) == "[a|d|b|True|FalseFalse]False\u00e9"
    assert render([("u", None)]) == -2  # undefined[0]
    # Of a code point its attribute: undefined; of undefined an error.
    render = chat("{% for m in messages %}{{ m.content[0]['text'] is defined }}{% endfor %}"
                  "{{ none.text is defined }}{{ none['text'] is defined }}")
    assert render([("u", "ab")]) == "FalseFalseFalse"
    assert render([("u", "")]) == -2
    # A string's method is not an attribute the translation knows.
    with pytest.raises(UnsupportedError, match=r"\[strip\] of str"):
        chat("{% for m in messages %}{{ m.content['strip'] }}{% endfor %}")


def test_chat_str_slice(chat):
    # Jinja's slice of a string (Python's: code points, UTF-8; a bound
    # negative from the end, clamped; none: absent); of undefined an error.
    # Of none refused: Python's error, but Jinja folds a constant expression
    # by its getitem (undefined).
    render = chat("{% for m in messages %}[{{ m.role[:2] }}|{{ m.role[1:] }}|{{ m.role[-2:] }}|"
                  "{{ m.role[1:-1] }}|{{ m.role[loop.index0:loop.index0 + 2] }}|{{ m.role[5:1] }}|"
                  "{{ m.role[-9:none] }}|{{ m.content[1:3] }}]{% endfor %}{{ 'abc'[1:] }}")
    assert render([("a\u00e9\U0001f642xyz", "x\u00e9yz"), ("b", ""), ("", "")]) == \
        "[a\u00e9|\u00e9\U0001f642xyz|yz|\u00e9\U0001f642xy|a\u00e9||" \
        "a\u00e9\U0001f642xyz|\u00e9y]" \
        "[b||b||||b|][|||||||]bc"
    assert render([("b", None)]) == -2  # undefined[1:3]
    # A step none: none; a constant bound (folded): of the messages too.
    render = chat("{% set k = 1 %}{% for m in messages[k:] %}{{ m.role[1:3:none] }}{% endfor %}")
    assert render([("a", "x"), ("user", "y")]) == "se"
    from test_chat_differential import _reference

    # Of a + b of strings (LFM3: content = "<think></think>" + content, then
    # content[:(content | length) - (tag | length)]), also of a variable set to one.
    template = ("{% for m in messages %}{% set c = '<t>' + m.content %}"
                "[{{ c[:(c | length) - 2] }}|{{ (m.role + m.content)[1:4] }}|{{ c[-3:] }}|"
                "{{ ('\u00e9' ~ m.role ~ loop.index)[1:] }}]{% endfor %}")
    render = chat(template)
    msgs = [("user", "\u00e9xyz"), ("a", "")]
    assert render(msgs) == _reference(template, msgs, False) == \
        "[<t>\u00e9x|ser|xyz|user1][<||<t>|a2]"
    assert render([("u", None)]) == -2  # '<t>' + none: Jinja's error
    for template, reason in [("{{ messages[0].role[messages[0].role:] }}",
                              "slice of a string by str"),
                             ("{% for m in messages %}{{ m.role[(1 if m.content else none):] }}"
                              "{% endfor %}", "slice of a string by str"),  # (a value)
                             ("{% for m in messages %}{{ (m.content if m.role else none)[1:] }}"
                              "{% endfor %}", "slice of none"),
                             ("{% set c = none %}{% if messages %}"
                              "{% set c = '<' + messages[0].role %}{% endif %}{{ c[1:] }}",
                              "slice of none"),  # (of a + b or none)
                             ("{% for m in messages %}{% set c = none if m.role == 'x' else '<' + "
                              "m.role %}{{ c[1:] }}{% endfor %}", "slice of none")]:
        with pytest.raises(UnsupportedError, match=reason):
            chat(template)


def test_chat_str_slice_step(chat):
    # Jinja's slice of a string with a step (Python's: code points, UTF-8;
    # a negative step backwards from the end); a step 0, of undefined Jinja's
    # error; a step not an int refused.
    from test_chat_differential import _reference

    template = ("{% for m in messages %}[{{ m.role[::2] }}|{{ m.role[::-1] }}|"
                "{{ m.content[1::2] }}|{{ m.content[-2::-2] }}|{{ m.role[5:0:-1] }}|"
                "{{ m.role[::loop.index] }}|{{ m.role[::-(loop.index + 1)] }}|"
                "{{ (m.role ~ m.content)[1:-1:3] }}|{{ m.role[:none:none] }}]{% endfor %}"
                "{{ 'abc'[::-1] }}{% set k = 2 %}{{ 'abcde'[::k] }}")
    render = chat(template)
    for msgs in ([("a\u00e9\U0001f642xyz", "x\u00e9yz\u3000q"), ("b", ""), ("", "")],
                 [("user", "\U0001f642\U0001f642\u00e9"), ("assistant", "abcdefgh")]):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert render(msgs) == ref
    render = chat("{% for m in messages %}{{ m.role[::loop.index0] }}{% endfor %}")
    assert render([("user", "x")]) == -2  # a step 0: Python's error
    render = chat("{% for m in messages %}{{ m.content[::-1] }}{% endfor %}")
    assert render([("user", None)]) == -2  # undefined[::-1]
    # A for over a string reversed (also of a ~ b).
    template = ("{% for m in messages %}{% for c in m.role[::-1] %}{{ c }},{% endfor %}"
                "{% for c in (m.role ~ '\u00e9')[::-1] %}{{ loop.index }}{{ c }}{% endfor %}"
                "{% endfor %}")
    render = chat(template)
    msgs = [("a\U0001f642b", "x"), ("", "")]
    ref = _reference(template, msgs, False)
    assert ref != -2
    assert render(msgs) == ref
    render = chat("{% for m in messages %}{% for c in m.content[::-1] %}{{ c }}{% endfor %}"
                  "{% endfor %}")
    assert render([("user", "ab")]) == "ba"
    assert render([("user", None)]) == -2  # undefined[::-1]
    # A constant step 0 (folded): Python's error.
    render = chat("{% set k = 0 %}{{ 'abc'[::k] }}{{ messages | length }}")
    assert render([("user", "x")]) == -2
    for template, reason in [("{{ messages[0].role[::messages[0].role] }}",
                              "slice of a string by str"),
                             ("{{ messages[0].role[::true] }}", "slice of a string by bool")]:
        with pytest.raises(UnsupportedError, match=reason):
            chat(template)


def test_chat_str_methods(chat):
    # A string's methods: startswith / endswith of a constant, strip /
    # lstrip / rstrip of whitespace (Python's) or of constant ASCII characters.
    # Of none or undefined an error.
    render = chat("{% for m in messages %}[{{ m.role.startswith('u') }}"
                  "{{ m.content.endswith('\u00e9') }}|{{ m.content.strip() }}|"
                  "{{ m.content.lstrip() }}|{{ m.content.rstrip(none) }}|"
                  "{{ m.content.strip(' <>') }}|{{ m.role.rstrip('u') }}]{% endfor %}"
                  "{{ ' x '.strip() }}{{ 'ab'.startswith('') }}")
    assert render([("u", " <t>\n x \u00e9\u3000")]) == \
        "[TrueFalse|<t>\n x \u00e9|<t>\n x \u00e9\u3000| <t>\n x \u00e9|t>\n x \u00e9\u3000|]xTrue"
    assert render([("au", "\u00e9"), ("v", "")]) == \
        "[FalseTrue|\u00e9|\u00e9|\u00e9|\u00e9|a][FalseFalse|||||v]xTrue"
    assert render([("u", None)]) == -2
    assert chat("{{ messages[1].role.endswith('a') }}")([("u", "a")]) == -2
    # A method of undefined (any): Jinja's error.
    assert chat("{{ custom_tools.strip() }}{{ custom_tools.x.split('a') }}")([]) == -2
    # Not translated: non-ASCII characters to strip, other methods.
    with pytest.raises(UnsupportedError, match="method strip of str"):
        chat("{% for m in messages %}{{ m.content.strip('\u00e9') }}{% endfor %}")
    with pytest.raises(UnsupportedError, match="method translate of str"):
        chat("{% for m in messages %}{{ m.content.translate({}) }}{% endfor %}")


def test_chat_set_split(chat):
    # A split's pieces set to a variable (MiniCPM: content_parts =
    # content.split('<tool_sep>')): read as the split itself (indexed,
    # length, a for); set again to a split of the same separator
    # (in a for, an if); of none Jinja's error.
    from test_chat_differential import _reference
    template = ("{% set top = 'a|b' .split('|') %}{{ top[1] }}"
                "{% for m in messages %}{% set parts = m.content.split('<s>') %}"
                "{% if m.role == 'x' %}{% set parts = m.role.split('<s>') %}{% endif %}"
                "{{ parts[0] }};{{ parts | length }};{{ parts[-1] }};{{ parts | length - 1 }};"
                "{% for p in parts %}<{{ p }}>{% endfor %}"
                "{% for i in range(1, parts | length) %}[{{ parts[i] }}]{% endfor %}|"
                "{% endfor %}")
    render = chat(template)
    for msgs in ([("u", "a<s>b<s>")], [("u", ""), ("x", "q<s>r")], [("a", "\u00e9<s><s>z")]):
        assert render(msgs) == _reference(template, msgs, False)
    assert render([("u", None)]) == _reference(template, [("u", None)], False) == -2
    # Of none: the set fails, read or not.
    t = "{% for m in messages %}{% set q = m.content.split('x') %}{{ m.role }}{% endfor %}"
    assert chat(t)([("u", None)]) == _reference(t, [("u", None)], False) == -2
    assert chat(t)([("u", "a")]) == _reference(t, [("u", "a")], False) == "u"
    # An outer split (or selection) of another separator (test) than the
    # inner one set in an if: the inner variable never starts as the outer
    # one (read under its own separator: wrong); refused, or as Jinja.
    for t in ("{% set p = 'a,b;c'.split(',') %}{% for m in messages %}{% if m.role == 'x' %}"
              "{% set p = m.content.split(';') %}{% endif %}{{ p[0] }}|{{ p | length }}"
              "{% endfor %}",
              "{% set s = messages | selectattr('role', 'eq', 'u') | list %}"
              "{% for m in messages %}{% if m.role == 'x' %}"
              "{% set s = messages | selectattr('content') | list %}{% endif %}"
              "{{ s | length }}{% endfor %}",
              "{% set p = 'a,b;c'.split(',') %}{% for m in messages %}{% if m.role == 'x' %}"
              "{% set p = 'z' %}{% endif %}{{ p | length }}{{ p[0] }}{% endfor %}",
              "{% set p = 'a' %}{% for m in messages %}{% if m.role == 'v' %}"
              "{% set p = m.content.split(';') %}{% endif %}{{ p | length }}{% endfor %}",
              "{% set p = 'ab' %}{% for t in tools or [] %}{% if t.n %}{% set p = t.n %}"
              "{% endif %}{{ p }}{% endfor %}"):
        msgs = [("u", "q;r"), ("v", ""), ("u", "")]
        tools = [{"n": "x"}, {"n": ""}, {}]
        try:
            render = chat(t)
        except UnsupportedError:
            continue
        assert render(msgs, tools=tools) == _reference(t, msgs, False, tools=tools)
    # Set to splits of different separators: not translated.
    with pytest.raises(UnsupportedError, match="variable p set to"):
        chat("{% for m in messages %}{% set p = m.content.split('a') %}"
             "{% if m.role %}{% set p = m.content.split('b') %}{% endif %}{{ p[0] }}{% endfor %}")


def test_chat_str_split(chat):
    # A string's split of a constant separator, indexed: piece k (from the
    # end if negative; separators not overlapping), a view into the string;
    # out of range undefined; of none, undefined an error.
    render = chat("{% for m in messages %}[{{ m.content.split('</t>')[0] }}|"
                  "{{ m.content.split('</t>')[-1].lstrip() }}|{{ m.content.split('aa')[1] }}|"
                  "{{ m.content.split('aa')[-2] }}|{{ m.content.split('<')[2] is defined }}|"
                  "{{ m.content.split('</t>')[0].split('<t>')[-1] }}]{% endfor %}"
                  "{{ 'a,b'.split(',')[1] }}")
    assert render([("u", "<t>x</t> y")]) == "[<t>x|y|||True|x]b"
    assert render([("u", "aaa"), ("v", "")]) == "[aaa|aaa|a||False|aaa][||||False|]b"
    assert render([("u", "\u00e9aa\u00e9aaaa")]) == \
        "[\u00e9aa\u00e9aaaa|\u00e9aa\u00e9aaaa|\u00e9||False|\u00e9aa\u00e9aaaa]b"
    assert render([("u", None)]) == -2
    # A test of the pieces evaluates the string (of none, undefined: fails).
    render = chat("{% for m in messages %}{% if m.content.split('a') is defined %}D{% endif %}"
                  "{{ m.content.split('a') is none }}{{ m.content.split('a') is iterable }}"
                  "{{ m.content.split('a') is mapping }}{% endfor %}")
    assert render([("u", "xay")]) == "DFalseTrueFalse"
    assert render([("u", None)]) == -2
    # Not translated: an empty or a variable separator, the pieces unindexed.
    with pytest.raises(UnsupportedError, match="method split of str"):
        chat("{% for m in messages %}{{ m.content.split('')[0] }}{% endfor %}")
    with pytest.raises(UnsupportedError, match="method split of str"):
        chat("{% for m in messages %}{{ m.content.split(m.role)[0] }}{% endfor %}")
    with pytest.raises(UnsupportedError, match="strs"):
        chat("{% for m in messages %}{{ m.content.split('a') }}{% endfor %}")


def test_chat_str_split_maxsplit(chat):
    """split(sep, maxsplit) of a constant maxsplit (positional or keyword;
    negative: every separator, 0: the string whole): at most maxsplit
    pieces split off left to right, the last the rest.  Indexed, first /
    last, length, in a for.  DeepSeek-V3.1's content.split('</think>', 1)[1]."""
    from test_chat_differential import _reference

    for template in ("{% for m in messages %}{% set c = m.content %}"
                     "{% if '</t>' in c %}{% set c = c.split('</t>', 1)[1] %}{% endif %}"
                     "[{{ c }}]{% endfor %}",
                     *("{% for m in messages %}"
                       f"{{{{ m.content.split('a', 1)[{k}] }}}}|"
                       f"{{{{ m.content.split('a', maxsplit=2)[{k}] }}}}|"
                       f"{{{{ m.content.split('a', 0)[{k}] }}}}|"
                       f"{{{{ m.content.split('a', -1)[{k}] }}}}|"
                       f"{{{{ m.content.split('aa', true)[{k}] }}}};{{% endfor %}}"
                       for k in (0, 1, 2, -1, -2)),
                     "{% for m in messages %}{{ m.content.split('a', 1) | length }}"
                     "{{ m.content.split('a', 2) | first }}/{{ m.content.split('a', 2) | last }}"
                     "{{ m.content.split('a', 0) | length }}{{ m.content.split('a', -2) | length }}"
                     "{{ m.content.split('a', -1) | first }}/{{ m.content.split('a', -3) | last }}"
                     "{{ 'xay'.split('a', -1) | last }}{% endfor %}",
                     "{% for m in messages %}{% for p in m.content.split('a', 2) %}"
                     "<{{ p }}>{{ loop.length }}{% endfor %}{% for p in m.content.split('a', 0) %}"
                     "({{ p }}){% endfor %}{% endfor %}",
                     "{% if messages %}{% set s = messages[0].content.split('</t>', 1) %}"
                     "{{ s[-1] }}{{ s | length }}{% endif %}"):
        for msgs in ([("user", "<t>x</t> y</t>z")], [("u", "aaa"), ("v", "")],
                     [("u", "éaéaaxa"), ("a", "bab")], [("u", "no")]):
            ref = _reference(template, msgs, False)
            assert ref != -2, (template, msgs)
            assert chat(template)(msgs) == ref, (template, msgs)
    # Not translated: a maxsplit not a constant int
    with pytest.raises(UnsupportedError, match="method split of str"):
        chat("{% for m in messages %}{{ m.content.split('a', loop.index)[0] }}{% endfor %}")
    with pytest.raises(UnsupportedError, match="method split of str"):
        chat("{% for m in messages %}{{ m.content.split('a', '1')[0] }}{% endfor %}")
    # (one out of a C long's range of every target, 32 bits: not translated;
    # Python's OverflowError beyond its own)
    for m in ("2147483648", "10 ** 30", "-2147483649", "-9223372036854775809"):
        with pytest.raises(UnsupportedError, match="method split of str"):
            chat("{% for m in messages %}{{ m.content.split('a', " + m + ")[-1] }}"
                 "{{ 'a,b'.split(',', " + m + ")[-1] }}{% endfor %}")
    assert chat("{% for m in messages %}{{ m.content.split('a', 2147483647)[-1] }}"
                "{{ m.content.split('a', -2147483648)[-1] }}{% endfor %}")([("u", "bab")]) == "bb"


def test_chat_namespace_attr_set_later(chat):
    # An attribute set after namespace() (at the top level): undefined
    # before, the value set after (an int, a string growing, a flag).
    render = chat("{% set ns = namespace() %}{{ ns.n is defined }}{% for m in messages %}"
                  "{{ ns.n is defined }}{% endfor %}{% set ns.n = 0 %}{% set ns.s = '' %}"
                  "{% set ns.f = false %}{% for m in messages %}{% set ns.n = loop.index %}"
                  "{% set ns.s = ns.s + m.role %}{% if m.role == 'b' %}{% set ns.f = true %}"
                  "{% endif %}{% endfor %}|{{ ns.n == 2 }}{{ ns.f }}{{ ns.s }}")
    assert render([("a", "x"), ("b", "y")]) == "FalseFalseFalse|TrueTrueab"
    assert render([]) == "False|FalseFalse"
    assert render([("a", "x")]) == "FalseFalse|FalseFalsea"
    # Grown before it is set: Jinja's error (undefined + a string).
    assert chat("{% set ns = namespace() %}{% set ns.s = ns.s + 'b' %}{{ ns.s }}")([]) == -2
    # Set in an if (not on every path): undefined where not set, as in
    # Jinja (a string's, a value of the tools' C variable starts as
    # undefined, an int's as kind iu; read before or in another branch:
    # undefined).  NVIDIA-Nemotron-Nano-9B-v2's non_tool_system_content.
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "w"}}]
    for body in ("{% if messages and messages[0].role == 'system' %}"
                 "{% set ns.a = messages[0].content.replace('/x', '').strip() %}"
                 "{% else %}{% set ns.a = '' %}{% endif %}"
                 "{% if ns.a is defined and ns.a != '' %}[{{ ns.a }}]{% endif %}",
                 "{% if messages %}{% set ns.a = messages[-1].role %}{% endif %}"
                 "{{ ns.a is defined }}<{{ ns.a }}>",
                 "{% if messages | length > 1 %}{% set ns.a = 'x' %}{% else %}"
                 "{{ ns.a is defined }}{% endif %}{{ ns.a is defined }}{{ ns.a }}",
                 "{% if messages %}{% set ns.n = messages | length %}{% endif %}"
                 "{{ ns.n is defined }}{{ ns.n }}",
                 "{% if tools %}{% set ns.t = tools[0].function %}{% endif %}"
                 "{{ ns.t is defined }}{{ ns.t.name }}"):
        template = "{% set ns = namespace() %}{{ ns.a is defined }}" + body
        for msgs in ([("system", " s/x "), ("user", "u")], [("user", "u")], []):
            for tl in (tools, None):
                assert chat(template)([*msgs], tools=tl and json.dumps(tl)) \
                    == _reference(template, msgs, False, tools=tl), (template, msgs, tl)
    # Not translated: a growing string starting in an if (its start a
    # constant part), a bool (no undefined of its C variable).
    with pytest.raises(UnsupportedError, match="growing namespace attribute s started in an if"):
        chat("{% set ns = namespace() %}{% if messages %}{% set ns.s = 'a' %}{% endif %}"
             "{% for m in messages %}{% set ns.s = ns.s + m.role %}{% endfor %}{{ ns.s }}")
    with pytest.raises(UnsupportedError, match="attribute f of bool not in its namespace"):
        chat("{% set ns = namespace() %}{% if messages %}{% set ns.f = true %}{% endif %}"
             "{{ ns.f is defined }}")
    # Set in a for: not on every path (not translated).
    with pytest.raises(UnsupportedError, match="not in its namespace\\(\\), set in a for"):
        chat("{% set ns = namespace() %}{% for m in messages %}{% set ns.a = 1 %}{% endfor %}"
             "{{ ns.a is defined }}")


def test_chat_selectattr(chat):
    # selectattr / rejectattr of the messages (and | list): never fails (a
    # message lacking the attribute: undefined, the test false), so a set
    # never read is removed; its tests known.
    render = chat("{% set u = messages | selectattr('role', 'equalto', 'user') | list %}"
                  "{% set v = messages[1:] | rejectattr('x') %}"
                  "{{ (messages | selectattr('content', 'none')) is iterable }}"
                  "{{ (messages | selectattr('role') | list) is mapping }}"
                  "{% for m in messages %}{{ m.role }}{% endfor %}")
    assert render([("user", "a"), ("v", None)]) == "TrueFalseuserv"
    assert render([]) == "TrueFalse"
    # A test that may fail keeps the set (its items: see
    # test_chat_selection_items).
    with pytest.raises(UnsupportedError, match="filter selectattr"):
        chat("{% set u = messages | selectattr('role', 'in', 'user') %}x")
    # A test of the wrong arity: Jinja's TypeError, the set kept.
    with pytest.raises(UnsupportedError, match="filter selectattr"):
        chat("{% set u = messages | selectattr('role', 'equalto') | list %}x")
    with pytest.raises(UnsupportedError, match="filter rejectattr"):
        chat("{% set u = messages | rejectattr('role', 'none', 1) | list %}x")


def test_chat_selection_of_a_selection(chat):
    # selectattr / rejectattr of a selection of the messages (its dicts as
    # values): the field the second test reads is a field of the messages
    # (outputs: jinja2's).
    from test_chat_differential import _reference
    templates = [
        "{{ messages | selectattr('role', 'equalto', 'user')"
        " | selectattr('name', 'equalto', 'N') | list | length }}"
        "{{ messages | selectattr('role', 'equalto', 'user') | selectattr('name') | list"
        " | length }}",
        "{{ messages | rejectattr('role', 'equalto', 'system') | rejectattr('name', 'in', ['N'])"
        " | map(attribute='role') | join(',') }}",
        "{{ messages[1:] | selectattr('role', 'in', ['user', 'assistant'])"
        " | selectattr('name', 'in', [none, 'N']) | map(attribute='content') | join(',') }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi")],
                     [("system", "s"), ("user", "u", {"name": "N"}), ("assistant", "a")],
                     [("user", "u", {"name": "M"}), ("user", "v", {"name": "N"})]):
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert render(msgs) == ref, (template, msgs)
    # (the fields of the messages: an attribute path's first part only; of
    # an empty selection (of a string) none)
    from emx_tokenizer_cgen.chat import _ENV
    from emx_tokenizer_cgen.chat.analyze import _analysis
    from emx_tokenizer_cgen.chat.lower import Lowering

    def analysis(template):
        return _analysis(Lowering(None).lower(_ENV.parse(template)), ("role",))
    a = analysis("{{ messages | selectattr('role', 'equalto', 'user')"
                 " | selectattr('extra.k', 'equalto', 1) | list | length }}")
    assert a.value_keys == {"extra"}
    a = analysis("{{ ('abc' | selectattr('x')) | selectattr('yy') | list | length }}")
    assert (a.msg_values, a.value_keys) == (False, set())


def test_chat_message_equal(chat):
    # A message == a message (dicts): the same one equal, undefined only to
    # undefined; two of them differing in a field the template reads not
    # equal; two others (maybe differing in a field it does not read, which
    # the C API drops): not translated, the render fails.
    from test_chat_differential import _reference
    template = ("{% set u = messages | selectattr('role', 'equalto', 'user') | list %}"
                "{% for m in messages %}{{ m == u[-1] }}{{ m != messages[0] }}"
                "{{ m == messages[9] }}{{ messages[8] == messages[9] }}"
                "{{ m.content }};{% endfor %}")
    render = chat(template)
    for msgs in ([("user", "a")], [("user", "a"), ("assistant", "b"), ("user", "c")],
                 [("system", "s"), ("user", None), ("user", "")],
                 [("user", "a"), ("assistant", "a", {"tool_calls": []})]):
        assert render(msgs) == _reference(template, msgs, False), msgs
    assert render([("user", "a"), ("user", "a")]) == -2
    assert render([("user", "a", {"tool_calls": []}), ("user", "a", {"tool_calls": [1]})]) == -2


def test_chat_selection_items(chat):
    # A selection of the messages (selectattr / rejectattr, | list): its
    # length and its items by index (from the end: negative).
    from test_chat_differential import _reference
    template = ("{% set u = messages | selectattr('role', 'equalto', 'user') | list %}"
                "{% set r = messages[1:] | rejectattr('content') | list %}"
                "{{ u | length }},{{ r | length }},"
                "{{ (messages | selectattr('reasoning_content', 'none') | list) | length }},"
                "{{ (messages | rejectattr('x', 'undefined') | list) | length }},"
                "{{ (messages | selectattr('content', 'string') | list) | length }},"
                "{{ (messages | selectattr('role', 'ne', 'a') | list) | length }},"
                "{{ (messages | selectattr('content', 'equalto', none) | list) | length }}|"
                "{% if u | length > 0 %}{{ u[-1].content }},{{ u[0].role }}{% endif %}|"
                "{% if r | length > 1 %}{{ r[1].role }},{{ r[-2].role }}{% endif %}|"
                "{% for m in messages %}{% if u | length > loop.index0 %}"
                "{{ u[loop.index0].content }}{% endif %};{% endfor %}")
    render = chat(template)
    for msgs in ([], [("user", "a")], [("user", None), ("a", ""), ("user", "b", "r")],
                 [("a", "b"), ("user", None, "q"), ("c", ""), ("user", "d"), ("e", None)]):
        assert render(msgs) == _reference(template, msgs, False)
    # An attribute named as a dict's method (Jinja: the bound method, true).
    with pytest.raises(UnsupportedError, match="filter selectattr of attribute items"):
        chat("{{ (messages | selectattr('items') | list) | length }}")
    # A selection not a list, a generator: its first use consumes it.
    with pytest.raises(UnsupportedError, match="set of a selection not a list"):
        chat("{% set s = messages | selectattr('role') %}{{ s | list | length }}"
             "{{ s | length }}")
    with pytest.raises(UnsupportedError, match="parameter s of a selection not a list"):
        chat("{% macro f(s) %}{{ s | list | length }}{{ s | length }}{% endmacro %}"
             "{{ f(messages | selectattr('role')) }}")


def test_chat_selectattr_of_string(chat):
    # Of a string (none, undefined: no items) its characters, whose
    # attribute (not one of str's) is undefined: a test false of it selects
    # none, a for over them never runs.
    render = chat("{% for m in messages %}[{% for c in m.content | selectattr('type', "
                  "'equalto', 'text') %}{{ c['text'] }}{% endfor %}"
                  "{% for c in m.content | rejectattr('type', 'ne', 'a') %}x{% endfor %}"
                  "{% for c in none | selectattr('type') %}y{% endfor %}"
                  "{% for c in m.content | selectattr('type', 'equalto', 'text') | list %}"
                  "z{% endfor %}]{% endfor %}")
    assert render([("u", "text"), ("v", None)]) == "[][]"
    # Of all its characters (a test true of undefined), a digit (a path
    # through one: Jinja's item of the character, defined): a for over a
    # string's characters, as Jinja's (none: no items).
    from test_chat_differential import _reference
    for template in [
        "{% for c in messages[0].content | selectattr('type', 'undefined') %}x{% endfor %}",
        "{% for c in messages[0].content | rejectattr('type') %}x{% endfor %}",
        *(f"{{% for c in messages[0].content | selectattr('{attr}') %}}x{{% endfor %}}"
          for attr in ("0", "00", "0.x", "type.0"))]:
        render = chat(template)
        for msgs in ([("u", "abc")], [("u", "")], [("u", None)], [("u", "\u65e5a")]):
            assert render(msgs) == _reference(template, msgs, False)
    # Of str's attribute (a method): refused.
    with pytest.raises(UnsupportedError, match="upper"):
        chat("{% for c in messages[0].content | selectattr('upper') %}x{% endfor %}")


def test_chat_namespace_counter(chat):
    # A namespace int counted per message (an induction variable: + / - a
    # constant on any path): bounded by the steps times the most messages.
    render = chat("{% set ns = namespace(n=0, k=5) %}{% for m in messages %}"
                  "{% if m.role == 'user' %}{% set ns.n = ns.n + 1 %}{% endif %}"
                  "{% set ns.k = 2 + ns.k %}{% set ns.k = ns.k - 3 %}"
                  "{{ ns.n % 2 == 0 }}{% endfor %}"
                  "{% for m in messages %}{% set ns.n = ns.n + 3 %}{% endfor %}"
                  "|{{ ns.n == 8 }}{{ ns.k == 3 }}{{ ns.k - ns.n < 0 }}")
    assert render([("user", "a"), ("x", "b"), ("user", "c")]) == \
        "FalseFalseTrue|FalseFalseTrue"
    assert render([("user", "a"), ("user", "b")]) == "FalseTrue|TrueTrueTrue"
    assert render([]) == "|FalseFalseFalse"
    # Variables (not attributes) in the for's head beside the counter.
    render = chat("{% set n = messages | length %}{% set x = 1 %}{% set ns = namespace(n=0) %}"
                  "{% for m in messages %}{% set ns.n = ns.n + 1 %}{% endfor %}"
                  "{{ ns.n == n }}{{ x }}")
    assert render([("a", "x"), ("b", "y")]) == "True1"
    assert render([]) == "True1"


def test_chat_filter_string(chat):
    # Jinja's string: a string itself (a + b, a growing one), none "None",
    # undefined "", a bool "True" / "False"; of an int a constant only.
    render = chat("{% set ns = namespace(s='a') %}{% for m in messages %}"
                  "[{{ m.content | string }}|{{ (m.role == 'u') | string }}|"
                  "{{ 'x' + m.content | string }}|{{ (m.role + '!') | string }}]"
                  "{% set ns.s = ns.s + m.role %}{% endfor %}{{ none | string }}"
                  "{{ u | string }}{{ 3 | string }}{{ ns.s | string }}")
    assert render([("u", "a"), ("v", None)]) == "[a|True|xa|u!][|False|x|v!]None3auv"
    assert render([]) == "None3a"
    # Of a variable set to a + b or to a field (its first part maybe undefined).
    render = chat("{% for m in messages %}{% set x = 'a' + m.role %}{% if m.role == 'b' %}"
                  "{% set x = m.content %}{% endif %}{{ (x | string) + '!' }}"
                  "{{ (x | string) == '' }}{% endfor %}")
    assert render([("a", "x"), ("b", None), ("b", "y")]) == "aa!False!Truey!False"


def test_chat_tilde(chat):
    # Jinja's ~: the str of each operand joined; none "None", undefined "",
    # a bool "True" / "False" (no error, unlike +).
    render = chat("{% for m in messages %}[{{ m.role ~ ':' ~ m.content }}|"
                  "{{ m.content ~ none ~ u }}|{{ (m.role == 'u') ~ '!' }}|"
                  "{{ 'x' ~ (m.role + '!') }}]{% endfor %}")
    assert render([("u", "a"), ("v", None)]) == "[u:a|aNone|True!|xu!][v:|None|False!|xv!]"
    # Into a variable, compared; into a namespace attribute, accumulated.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{% set p = m.role ~ m.content %}{{ p == 'ua' }}"
                  "{% set ns.s = ns.s ~ m.role ~ '\\n' %}{% endfor %}{{ ns.s }}")
    assert render([("u", "a"), ("v", None)]) == "TrueFalseu\nv\n"
    assert render([]) == ""
    # A constant step of a growing attribute stays an append (not folded).
    assert chat("{% set ns = namespace(s='a') %}{% set ns.s = ns.s ~ 'b' %}"
                "{% for m in messages %}{% set ns.s = ns.s ~ m.role %}{% endfor %}"
                "{{ ns.s }}")([("u", "")]) == "abu"
    assert chat("{{ 'a' ~ 'b' == 'ab' }}{{ none ~ true }}")([]) == "TrueNoneTrue"


def test_chat_int_string(chat):
    # Jinja's string of an int at run time: its decimal (a sign, no zeros
    # before), compared, its truth (a string: "0" true), into ~.
    render = chat("{% for m in messages %}{{ loop.index | string }},"
                  "{{ (loop.index0 - 1) ~ ';' }}{% endfor %}|"
                  "{{ (messages | length) | string == '12' }}"
                  "{{ ((messages | length) - 100) | string }}"
                  "{% if ((messages | length) - 12) | string %}T{% endif %}")
    assert render([("u", "")] * 12) == \
        "1,-1;2,0;3,1;4,2;5,3;6,4;7,5;8,6;9,7;10,8;11,9;12,10;|True-88T"
    assert render([]) == "|False-100T"
    # Kept: accumulated; in a variable, the int's value then (not changed by
    # the int's later).
    render = chat("{% set ns = namespace(s='', n=7) %}{% for m in messages %}"
                  "{% set ns.s = ns.s ~ loop.index ~ ' ' %}{% endfor %}"
                  "{% set k = ns.n | string %}{% set ns.n = ns.n + 1 %}"
                  "{{ ns.s }}|{{ k }}|{{ ns.n }}")
    assert render([("u", "")] * 3) == "1 2 3 |7|8"
    # An output of an int (Jinja's str of it).
    assert chat("{% for m in messages %}{{ loop.index }}.{{ loop.index0 + 10 }} {% endfor %}"
                "{{ messages | length }}{{ 0 - (messages | length) }}")([("u", "")] * 2) == \
        "1.10 2.11 2-2"
    # A macro's output of an int, as a value.
    assert chat("{% macro n(k) %}{{ k }}{% endmacro %}{% set s = n(messages | length) %}"
                "{{ s + '!' }}")([("u", "")] * 2) == "2!"


def test_chat_int_filter(chat):
    # Jinja's int (do_int) of an int: itself; of a bool: 0, 1; of none: the
    # default; of a constant: folded (Python's int of a string, else of its
    # float, else the default); of undefined: fails.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ loop.index | int }}{{ loop.first | int }},"
                "{% endfor %}{{ ((messages | length) | int) + 1 }}|{{ none | int }}"
                "{{ none | int(4) }}{{ ' 1_0 ' | int }}{{ '1.9' | int }}{{ 'a' | int(5) }}"
                "{{ 'ff' | int(base=16) }}{{ true | int }}{{ 1 | int(base=16) }}"
                "{{ (messages | length > 1) | int(7) }}")
    render = chat(template)
    for msgs in ([], [("u", "")] * 2):
        assert render(msgs) == _reference(template, msgs, False)
    assert chat("{{ x | int }}")([("u", "")]) == -2
    # Of a constant beyond a float: Jinja's (the default); beyond 32 bits:
    # not translated (as such a literal), but where folded (compared).
    template = "{{ 'inf' | int }}{{ '1e999' | int(3) }}{{ '" + "9" * 30 + "' | int > 7 }}"
    assert chat(template)([]) == _reference(template, [], False)
    with pytest.raises(UnsupportedError, match="outside of 32 bits"):
        chat("{{ ('" + "9" * 30 + "' | int) + (messages | length) }}")
    # Arguments Jinja's int fails on: failing.
    for template in ("{% for m in messages %}{{ loop.index | int(1, 2, 3) }}{% endfor %}",
                     "{% for m in messages %}{{ loop.index | int(foo=1) }}{% endfor %}"):
        assert chat(template)([("u", "")]) == -2
    # An undefined default: not translated (none's int: undefined).
    with pytest.raises(UnsupportedError, match="filter int"):
        chat("{{ (none | int(missing)) is defined }}")


_INT_OF = ["5", " +5 ", "\x0b5\x0c", "-0", "1_000", "010", "00", "1.5", "-1.9", "1e3", "1.5e2",
           "1_0.5", ".5", "5.", "1.e2", "1.5e+2", "1.5e-1", "+.5e1", "1E2", "1.5E-0", "1.5_0",
           "700000e-5", "0" * 40 + "7", "-.0", "2147483647", "-2147483647", "2147483647.5",
           "1e-400", "1e309", "-1e999", "0.123456789012345678", "1" + "0" * 600 + "e-600",
           "0." + "0" * 400 + "5e401", "5e-1000", "5e1000", "0" * 400 + "1e-1000",
           # Not a number: the default.
           "", "+", "  ", " 1 2", "1__0", "_1", "1_", "0x10", "0b1", "1.0e", "e3", ".e1",
           "1_.5", "1._5", "1e_1", "1_e1", "inf", "-Infinity", "nan", "\x1c5", "5\x1f",
           "5\x00", "a",
           # Unicode: its spaces and decimal digits as Python's int sees them.
           "\xa05", "\x855\u3000", "\u0661\u0662", "\u0661_\u0662.\uff15e\u0661", "\U0001d7ce7",
           "\u00e9", "1\u00a02", "\u2155", "\u00b2", "5\u200b", "\x80", "\ud7ff1"]


def test_chat_num_data():
    # int's spaces and digits: a fixed table of the oracle's Unicode (its
    # Python's), not of the host's unicodedata (the C the same on any).
    import unicodedata

    from emx_tokenizer_cgen.chat import num_data
    assert num_data.UNICODE_VERSION == "15.1.0"
    if unicodedata.unidata_version != num_data.UNICODE_VERSION:
        pytest.skip("another Unicode")
    assert num_data.SPACES == [c for c in range(0x80, 0x110000) if chr(c).isspace()]
    assert num_data.ZEROS == [c for c in range(0x80, 0x110000)
                              if unicodedata.decimal(chr(c), None) == 0]


def test_chat_int_of_string(chat):
    # Jinja's int of a string at run time: Python's int of it, else of its
    # float, else the default 0 (of none: 0).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.content | int }},{{ (m.content | int) > 3 }};"
                "{% endfor %}")
    render = chat(template)
    for text in _INT_OF:
        msgs = [("u", text)]
        assert render(msgs) == _reference(template, msgs, False), repr(text)
    # The render's error: beyond the ints of 32 bits (Python's are
    # unbounded), a float's value not certain without its rounding (more
    # than 15 digits, an integer within 10^-6; around 1e308, the largest
    # float).
    for text in ("9" * 30, "2147483648", "-2147483648", "1e1_0", "1e308", "1.8e308",
                 "0.99999999999999999", "1.9999999999999999", "\u0662" * 11,
                 # Python's int (no float): exact, also of 310 digits and more.
                 "9" * 400,
                 # An exponent beyond 999 (saturated) against more than 500
                 # digits: not certain without them all.
                 "1" + "0" * 1200 + "e-1200"):
        assert render([("u", text)]) == -2, repr(text)
    assert chat("{{ (none if messages else '7') | int }}")([("u", "")]) == "0"  # of none


def test_chat_macro(chat):
    # A macro expanded at each call (folded there: the branches the call
    # rules out left out), its output a string; an if left: a conditional.
    render = chat("{% macro vis(c) %}{% if c is string %}{{ c }}{% elif c is iterable and c "
                  "is not mapping %}{% for i in c %}{{ i }}{% endfor %}{% else %}{{ c }}"
                  "{% endif %}{% endmacro %}{% for m in messages %}<{{ vis(m.content) }}>"
                  "{% set t = vis(m.content) %}{{ t.endswith('y') }}{{ vis(m.role) + '!' }}"
                  "{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "<x>Falsea!<y>Trueb!"
    assert render([]) == ""
    assert render([("b", None)]) == "<>Falseb!"
    assert render([("a", None), ("c", "zy")]) == "<>Falsea!<zy>Truec!"
    # Defaults, keyword arguments, a parameter not given (undefined).
    render = chat("{% macro g(a, b='-', c=none) %}{{ a }}{{ b }}{{ c }}{% endmacro %}"
                  "{{ g('x') }}|{{ g('y', c='z') }}|{% for m in messages %}{{ g(m.role, 'q') }}"
                  "{% endfor %}|{{ g() }}")
    assert render([("a", "x"), ("b", "y")]) == "x-None|y-z|aqNonebqNone|-None"
    assert render([]) == "x-None|y-z||-None"
    # A macro calling a macro; texts in the body.
    render = chat("{% macro inner(x) %}[{{ x }}]{% endmacro %}{% macro outer(x, f) %}"
                  "{% if f %}{{ inner(x) }}{% else %}{{ x }}{% endif %}={% endmacro %}"
                  "{% for m in messages %}{{ outer(m.role, loop.first) }}"
                  "{{ outer(m.content, m.role == 'b') }}{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "[a]=x=b=[y]="
    assert render([("b", None)]) == "[b]=[]="
    assert render([("a", None), ("c", "zy")]) == "[a]==c=zy="
    # An argument maybe failing: evaluated at the call (also where unused).
    render = chat("{% macro f(a, b) %}<{{ b }}>{% endmacro %}{{ f(messages[0].role, 'x') }}|"
                  "{{ f('y', messages[1].content) }}|{% if messages %}"
                  "{{ f(messages[0].role.x, 'z') }}{% endif %}")
    assert render([("a", "x"), ("b", "y")]) == "<x>|<y>|<z>"
    assert render([]) == -2
    assert render([("b", None)]) == -2
    assert render([("a", None), ("c", "zy")]) == "<x>|<zy>|<z>"
    # A default maybe failing, a test maybe failing in an if with no output:
    # evaluated at the call.
    render = chat("{% macro f(a=messages[0].role) %}x{% endmacro %}{{ f() }}")
    assert render([("a", "x")]) == "x"
    assert render([]) == -2
    render = chat("{% macro f(c) %}{% if messages[0].role %}{% endif %}{% if c %}a"
                  "{% elif messages[0].role %}{% endif %}z{% endmacro %}{{ f(false) }}"
                  "{{ f(true) }}")
    assert render([("a", "x")]) == "zaz"
    assert render([]) == -2
    # A variable read only by an argument (folded) is kept; a name set in
    # another macro is no template variable.
    render = chat("{% set x = 'hi' %}{% macro f(a) %}{{ a }}{% endmacro %}{% macro g() %}"
                  "{% set x = 1 %}{% endmacro %}{% for m in messages %}{{ f(x + m.role) }}"
                  "{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "hiahib"
    # A set in the body (not in a branch after folding): the value bound.
    render = chat("{% macro f(a) %}{% if b is not defined %}{% set b = 'B' %}{% endif %}"
                  "{% set c = a + '!' %}{{ b }}{{ c }}{% set c = 'x' %}{{ c }}{% endmacro %}"
                  "{% for m in messages %}{{ f(m.role) }}{% endfor %}")
    assert render([("a", "x"), ("bb", "yy")]) == "Ba!xBbb!x"
    render = chat("{% macro f() %}{% set c = messages[1].role %}z{% endmacro %}{{ f() }}")
    assert render([("a", "x"), ("bb", "yy")]) == "z"
    assert render([("a", None)]) == -2
    # A call translated per read of a parameter: each sees its own sets.
    render = chat("{% macro g(y) %}{% set y = y + '!' %}{{ y }}{% endmacro %}"
                  "{% macro f(a) %}{{ a }}{{ a }}{% endmacro %}"
                  "{% for m in messages %}{{ f(g(m.role)) }}{% endfor %}")
    assert render([("a", "x")]) == "a!a!"
    render = chat("{% macro g(y) %}{{ y }}{% set y = 'k' %}{{ y }}{% endmacro %}"
                  "{% macro f(a) %}{{ a }}|{{ a }}{% endmacro %}"
                  "{% for m in messages %}{{ f(g(m.role)) }}{% endfor %}")
    assert render([("a", "x")]) == "ak|ak"
    # (A set of it never read is kept: it may fail.)
    render = chat("{% macro f(a) %}x{% endmacro %}{% set v = f(messages[1].role) %}y")
    assert render([("a", "x"), ("b", "y")]) == "y"
    assert render([("a", "x")]) == -2


def test_chat_mapping(chat):
    # is mapping: a message (a dict) in range; not the messages, a string,
    # undefined, none, an int, loop, a namespace.  The operand evaluated.
    render = chat("{% set ns = namespace(a=1) %}{% for m in messages %}{{ m is mapping }}"
                  "{{ m.content is mapping }}{{ loop is mapping }}{% endfor %}|"
                  "{{ messages[1] is mapping }}{{ messages is mapping }}{{ ns is mapping }}"
                  "{{ (messages | length) is mapping }}{{ none is mapping }}"
                  "{% if messages[0].content is mapping or messages[0].content is iterable %}"
                  "it{% endif %}")
    assert render([("u", "a")]) == "TrueFalseFalse|FalseFalseFalseFalseFalseit"
    assert render([("u", None), ("v", "b")]) == \
        "TrueFalseFalseTrueFalseFalse|TrueFalseFalseFalseFalseit"
    assert chat("{{ messages[1].content is mapping }}")([("u", "a")]) == -2
    assert chat("{{ (1 % (messages | length)) is mapping }}")([]) == -2


def test_chat_tojson(chat):
    # transformers' tojson (json.dumps, ensure_ascii false) in an output: a
    # string escaped (", \\, the control characters), none null, a bool;
    # undefined fails; the options change nothing of a scalar.
    render = chat("{% for m in messages %}{{ m.content | tojson }}"
                  "{{ m.role | tojson(indent=4) }}{{ (m.role == 'u') | tojson }}"
                  "{{ none | tojson(sort_keys=true) }}{% endfor %}{{ 'a\\u00e9' | tojson }}")
    assert render([("u", 'q"\\\x01\n\r\t\b\f\x1f\x7f \u2028\u00e9')]) == \
        '"q\\"\\\\\\u0001\\n\\r\\t\\b\\f\\u001f\x7f \u2028\u00e9""u"truenull"a\u00e9"'
    assert render([("u", None)]) == -2
    # Of a + b: one string.
    render = chat("{% for m in messages %}{{ ('\\n' + m.role + m.content) | tojson }}{% endfor %}")
    assert render([("a", '"')]) == '"\\na\\""'
    assert render([("a", None)]) == -2
    # ensure_ascii true: of a constant, none, a bool (unchanged by it).
    render = chat("{% for m in messages %}{{ (m.role == 'u') | tojson(ensure_ascii=true) }}"
                  "{% endfor %}{{ none | tojson(ensure_ascii=true) }}"
                  "{{ '\u00e9' | tojson(ensure_ascii=true) }}")
    assert render([("u", "")]) == 'truenull"\\u00e9"'
    # An operand of the output's a + b: a string, written escaped (the
    # others' checks first; of undefined it fails).
    render = chat("{% for m in messages %}{{ 'a' + m.content | tojson + (m.role == 'u') | tojson"
                  " + m.role }}{% endfor %}")
    assert render([("u", '"'), ("b", "")]) == 'a"\\""trueua""falseb'
    assert render([("b", None)]) == -2
    render = chat("{% for m in messages %}{{ m.content + m.role | tojson }}"
                  "{{ '|' + (m.role == 'u') | tojson(ensure_ascii=true) }}{% endfor %}")
    assert render([("u", "x")]) == 'x"u"|true'
    assert render([("u", "x"), ("b", None)]) == -2
    # Elsewhere than an output (a set), ensure_ascii true of a string alone:
    # as a value (see test_chat_tojson_of_string_value).
    from test_chat_differential import _reference
    for template in ("{% for m in messages %}{% set v = 'a' + m.role | tojson %}{{ v }}"
                     "{% endfor %}",
                     "{% for m in messages %}{{ m.role | tojson(ensure_ascii=true) }}"
                     "{% endfor %}",
                     "{% for m in messages %}{{ 'a' + m.role | tojson(ensure_ascii=true) }}"
                     "{% set v = m.role | tojson(sort_keys=true) %}{{ v }}"
                     "{{ m.role | tojson(sort_keys=true, indent=2) }}{% endfor %}"):
        render = chat(template)
        for msgs in ([("u\u00e9\U0001f600\"", "x"), ("b", "")], []):
            ref = _reference(template, msgs, False)
            assert ref != -2
            assert render(msgs) == ref
    # Of an int as an operand of the output's a + b: refused.
    with pytest.raises(UnsupportedError, match="filter tojson of int"):
        chat("{{ 'a' + (messages | length) | tojson }}")


def test_chat_int_intervals(chat):
    # Int arithmetic is translated where the bounds of its values fit 32
    # bits: of the loop attributes, the message count, int attributes.
    assert chat("{% for m in messages %}{{ loop.index0 - (loop.index + 1) == -2 }}"
                "{{ loop.revindex - loop.length < 0 }}{% endfor %}"
                "{{ messages | length + 2147418111 == 2147418113 }}")(
        [("u", ""), ("v", "")]) == "TrueFalseTrueTrueTrue"
    assert chat("{% set ns = namespace(n=1) %}{% for m in messages %}"
                "{% set ns.n = loop.index0 - 1 %}{% endfor %}{{ messages[ns.n].role }}")(
        [("u", ""), ("v", ""), ("w", "")]) == "v"


def test_chat_int_bound_by_max_messages():
    # chat_add refuses the 2^16 + 1st message: a counter growing per message
    # by 32767 stays within 2^31 - 1 (no check), by 32768 it is checked.
    def checked(step):
        template = ("{% set ns = namespace(a=0) %}{% for m in messages %}"
                    "{% set ns.a = STEP + ns.a %}{% endfor %}{{ ns.a > 0 }}")
        src = generate(_tokenizer(["a b"]), prefix="tok",
                       chat_template=template.replace("STEP", str(step)))
        return "tok_add(&o" in src
    assert not checked(32767)
    assert checked(32768)


def test_chat_message_field_out_of_range_prefix_i():
    # A prefix starting with "i" is not a for's message index.
    src = generate(_tokenizer(["a b"]), prefix="id",
                   chat_template="{{ messages[5]['a\\x00b'] is defined }}")
    assert "id_nofield(st, &o, id_at(" in src


def test_chat_messages_index_runtime(chat):
    # messages[i] with i known only when rendering; - of ints.
    assert chat("{% for m in messages %}{% if loop.index0 == 0 or "
                "messages[loop.index0 - 1].role != m.role %}[{% endif %}{{ m.role }}"
                "{% endfor %}")([("u", ""), ("u", ""), ("v", "")]) == "[uu[v"
    assert chat("{% for m in messages %}{{ messages[loop.index0 - 1].role }}{% endfor %}")(
        [("a", ""), ("b", "")]) == "ba"


def test_chat_namespace(chat):
    # Attributes set in a for body keep their value after it (bool, int, str).
    assert chat("{% set ns = namespace(seen=false, last=0, name='x') %}"
                "{% for m in messages %}{% if m.role == 'u' %}{% set ns.seen = true %}"
                "{% set ns.last = loop.index0 %}{% set ns.name = m.content %}{% endif %}"
                "{% endfor %}{{ ns.seen }}|{{ messages[ns.last].role }}|{{ ns.name }}|"
                "{{ ns.missing is defined }}")(
        [("u", "1"), ("v", "2"), ("u", "3")]) == "True|u|3|False"


def test_chat_length_of_string(chat):
    # Jinja's length of a string at run time: its code points (UTF-8, as a
    # for over it counts); of undefined 0; of none it fails; compared, in
    # int arithmetic.
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.content | length }},"
                "{{ (m.reasoning_content | length) + 1 }},"
                "{{ m.content | length != 3 }};{% endfor %}{{ 'a\u00e9' | length }}")
    render = chat(template)
    for msgs in ([], [("u", "a\u00e9\U0001f642"), ("v", None, "")], [("u", "")]):
        assert render(msgs) == _reference(template, msgs, False)
    assert render([("u", b"\x80a\x80")]) == "2,1,True;2"  # (as the for: lead bytes)
    render = chat("{{ (none if messages else 'ab') | length }}")  # of none: fails
    assert (render([("u", "")]), render([])) == (-2, "2")
    # A known string whose computing can fail: folded, the failure stays.
    render = chat("{{ ('ab' if messages[0].content else 'ab') | length }}")
    assert (render([]), render([("u", "")])) == (-2, "2")


def test_chat_for_string(chat):
    # A for over a string: its characters (code points), with loop; of
    # undefined no items, of none Jinja's error.
    render = chat("{% for m in messages %}[{% for c in m.content %}{{ loop.index }}{{ c }}"
                  "{% if c == '\u00e9' %}!{% endif %}{% if loop.last %}.{{ loop.length }}"
                  "{% endif %}|{% endfor %}]{% endfor %}")
    assert render([("u", "a\u00e9\U0001f642"), ("v", None), ("w", "")]) == \
        "[1a|2\u00e9!|3\U0001f642.3|][][]"
    # An item's attribute: undefined (+ of it Jinja's error).
    render = chat("{% for m in messages %}{% for c in m.content %}{{ 'n: ' + c['name'] }}"
                  "{% endfor %}{% endfor %}")
    assert render([("u", "")]) == ""
    assert render([("u", "a")]) == -2
    render = chat("{% set ns = namespace(x=none) %}{% for m in messages %}"
                  "{% set ns.x = m.content %}{% endfor %}{% for c in ns.x %}{{ c }}.{% endfor %}")
    assert render([("u", "ab")]) == "a.b."
    assert render([]) == -2
    # Its count is not the messages': loop's int arithmetic checked.
    src = generate(_tokenizer(["a b"]), prefix="tok", chat_template=(
        "{% for c in messages[0].content %}{{ loop.index + 2147418111 }}{% endfor %}"))
    assert "tok_add(&o" in src
    with pytest.raises(UnsupportedError, match="growing string in a for over a string"):
        chat("{% set ns = namespace(s='') %}{% for c in messages[0].content %}"
             "{% set ns.s = ns.s + c %}{% endfor %}{{ ns.s }}")
    # Not UTF-8 (the caller's fault): its count of items as many as it steps
    # through (a continuation byte first: one item).
    assert chat("{% for m in messages %}{% for c in m.content %}{{ loop.length }}{% endfor %}"
                "{% endfor %}")([("u", b"\x80a\x80")]) == "22"


def test_chat_for_reversed(chat):
    # for over messages[::-1] (of messages[k:]): from the last message
    # down; loop counts in its order; break; as Qwen3: the last user
    # message's index.
    render = chat("{% for m in messages[::-1] %}[{{ m.role }}{{ loop.index0 == 1 }}"
                  "{{ loop.index == 1 }}{{ loop.revindex0 == 0 }}{{ loop.revindex == 2 }}"
                  "{{ loop.length == 3 }}{{ loop.first }}{{ loop.last }}]"
                  "{% if m.role == 'b' %}{% break %}{% endif %}{% endfor %}"
                  "{% for m in messages[1:][::-1] %}{{ m.role }}{% endfor %}|"
                  "{% set ns = namespace(i=-1) %}{% for m in messages[::-1] %}"
                  "{% if m.role == 'u' and ns.i < 0 %}"
                  "{% set ns.i = (messages | length - 1) - loop.index0 %}{% endif %}"
                  "{% endfor %}{{ ns.i == 2 }}")
    assert render([("u", "1"), ("b", "2"), ("u", "3"), ("c", "")]) == \
        "[cFalseTrueFalseFalseFalseTrueFalse][uTrueFalseFalseFalseFalseFalseFalse]" \
        "[bFalseFalseFalseTrueFalseFalseFalse]cub|True"
    assert render([]) == "|False"
    assert render([("u", "x")]) == "[uFalseTrueTrueFalseFalseTrueTrue]|False"
    assert chat("{% for m in messages[none:None:-1] %}{{ m.role }}{% endfor %}")(
        [("a", ""), ("b", "")]) == "ba"
    # A growing string appended in it: its columns read from the last
    # message down (in the loop, after it, compared), mixed with a forward
    # loop's; a continue leaves a message's empty.
    render = chat("{% set ns = namespace(s='<') %}{% for m in messages[::-1] %}"
                  "{% set ns.s = ns.s + m.role + '.' %}{{ ns.s }}|{% endfor %}"
                  "{% for m in messages[1:] %}{% set ns.s = ns.s + m.content %}{% endfor %}"
                  "{% for m in messages[1:][::-1] %}{% if loop.first %}{% continue %}{% endif %}"
                  "{% set ns.s = ns.s + '!' + m.role %}{% endfor %}"
                  "{{ ns.s }}{{ ns.s == '<c.b.a.yz!b' }}")
    assert render([("a", "x"), ("b", "y"), ("c", "z")]) == \
        "<c.|<c.b.|<c.b.a.|<c.b.a.yz!bTrue"
    assert render([]) == "<False"
    assert render([("a", "x")]) == "<a.|<a.False"
    # Compared in the loop (the messages not done yet: empty).
    render = chat("{% set ns = namespace(s='') %}{% for m in messages[::-1] %}"
                  "{% set ns.s = ns.s + m.role %}{{ ns.s == 'cb' }}{% endfor %}")
    assert render([("a", "x"), ("b", "y"), ("c", "z")]) == "FalseTrueFalse"


def test_chat_namespace_in_for_if(chat):
    # A namespace set in a for (a new one per iteration) or an if (read in
    # its branch); its attributes a for in it sets (outputs: jinja2's).
    render = chat("{% for m in messages %}{% set ns = namespace(a=1, l=[], n=0) %}"
                  "{% set ns.a = loop.index %}{% for c in m.content %}"
                  "{% set ns.l = ns.l + [c] %}{% set ns.n = ns.n + 1 %}{% endfor %}"
                  "{{ ns.a }}:{{ ns.l | join('-') }}:{{ ns.n }};{% endfor %}")
    assert render([]) == ""
    assert render([("a", "xy"), ("b", ""), ("c", "z")]) == "1:x-y:2;2::0;3:z:1;"
    render = chat("{% if messages %}{% set ns = namespace(r=none) %}"
                  "{% for m in messages %}{% if m.role == 'b' %}{% set ns.r = m.content %}"
                  "{% endif %}{% endfor %}{{ ns.r }}{% else %}E{% endif %}")
    assert render([]) == "E"
    assert render([("a", "x")]) == "None"
    assert render([("a", "x"), ("b", "y")]) == "y"


def test_chat_namespace_append(chat):
    # A string that grows: at the top level, per message in a for (read in
    # the loop as well), in two loops, after a break.
    assert chat("{% set ns = namespace(s='[') %}{% set ns.s = ns.s + '<' %}"
                "{% for m in messages %}{% if m.role == 'u' %}{% set ns.s = ns.s + m.content %}"
                "{% else %}{% set ns.s = ns.s + ',' + m.content %}{% endif %}{{ ns.s }};"
                "{% endfor %}{% set ns.s = ns.s + ']' %}{{ ns.s }}")(
        [("u", "a"), ("v", "b"), ("u", "c")]) == "[<a;[<a,b;[<a,bc;[<a,bc]"
    assert chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                "{% if loop.index0 == 1 %}{% break %}{% endif %}{% set ns.s = ns.s + m.content %}"
                "{% endfor %}{% for m in messages[1:] %}{% set ns.s = ns.s + m.role %}{% endfor %}"
                "{{ ns.s }}")([("u", "a"), ("v", "b"), ("w", "c")]) == "avw"
    # Read before the append in the same loop; a loop that appends not run;
    # a growing string is a string.
    assert chat("{% set ns = namespace(s='') %}{% for m in messages %}{{ ns.s }}|"
                "{% set ns.s = ns.s + m.content %}{% endfor %}{{ ns.s is string }}")(
        [("u", "a"), ("v", "b")]) == "|a|True"
    assert chat("{% set ns = namespace(s='x') %}{% if messages | length > 5 %}"
                "{% for m in messages %}{% set ns.s = ns.s + m.content %}{% endfor %}{% endif %}"
                "{{ ns.s }}")([("u", "a"), ("v", "b")]) == "x"
    # + of an undefined field: Jinja's error.
    assert chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                "{% set ns.s = ns.s + m.content %}{% endfor %}{{ ns.s }}")([("u", None)]) == -2


def test_chat_namespace_append_read(chat):
    # A growing string compared (==, != of a string, a + b; read in its loop
    # before the append: the later messages' parts empty yet) and a part of
    # a + b in an output.
    render = chat("{% set ns = namespace(s='x') %}{% set ns.s = ns.s + 'y' %}"
                  "{{ ns.s == 'xy' }}{% for m in messages %}{{ ns.s != 'xy' + m.role }}"
                  "{{ ns.s == 'xya' }}{% set ns.s = ns.s + m.role %}{% endfor %}"
                  "{{ ns.s + '|' + ns.s }}{{ ('xy' + 'ab') == ns.s }}{{ ns.s == none }}")
    assert render([("a", ""), ("b", "x")]) == "TrueTrueFalseTrueTruexyab|xyabTrueFalse"
    assert render([]) == "Truexy|xyFalseFalse"
    # As MiniMax: the system messages gathered, then tested for empty.
    render = chat("{% set ns = namespace(s='') %}{% for m in messages %}"
                  "{% if m.role == 'system' %}{% set ns.s = ns.s + m.content %}{% endif %}"
                  "{% endfor %}{% if ns.s != '' %}{{ '<' + ns.s + '>' }}{% endif %}")
    assert render([("system", "a"), ("u", "q"), ("system", "b")]) == "<ab>"
    assert render([("system", ""), ("u", "q")]) == ""
    # Without a loop that appends (no columns).
    assert chat("{% set ns = namespace(s='a') %}{% set ns.s = ns.s + 'b' %}"
                "{{ ns.s == 'ab' }}")([]) == "True"


def test_chat_namespace_append_self(chat):
    """An append reading the growing string itself after its first part
    (ns.s + x + ns.s): Jinja's value of ns.s before the set, at the top
    level, in a for over the messages, over the tools."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}]
    for t in ("{% set ns = namespace(r='') %}{% for x in messages %}"
              "{% set ns.r = ns.r + 'a' + ns.r %}{% endfor %}{{ ns.r }}",
              "{% set ns = namespace(r='b') %}{% for x in messages %}"
              "{% set ns.r = ns.r + x.role + ns.r + '.' %}{{ ns.r }}|{% endfor %}{{ ns.r }}",
              "{% set ns = namespace(r='b') %}{% set ns.r = ns.r + 'a' + ns.r %}"
              "{% set ns.r = ns.r + ns.r %}{{ ns.r }}",
              "{% set ns = namespace(r='') %}{% for t in tools %}"
              "{% set ns.r = ns.r + t.type + ns.r %}{% endfor %}{{ ns.r }}"):
        for msgs in ([("u", "a")], [("u", "a"), ("v", "b"), ("w", "c")]):
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)


def test_chat_namespace_grown_filters(chat):
    """A filter, a str method, an index or a slice of a growing string:
    of its string as of there (also read in its own append, in a for over
    the messages and over the tools)."""
    from test_chat_differential import _reference

    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "x"}]
    pre = ("{% set ns = namespace(r='') %}{% for m in messages %}"
           "{% set ns.r = ns.r + m.content %}{% endfor %}")
    for t in (pre + "{{ ns.r | upper }}|{{ ns.r | length }}|{{ ns.r[1:] }}|{{ ns.r[-1] }}",
              pre + "{{ ns.r | trim }}|{{ ns.r | replace('a', 'x') }}|{{ ns.r | tojson }}",
              pre + "{{ ns.r.split(' ') | join('-') }}|{{ ns.r.startswith('a') }}"
                    "{{ ns.r.strip() }}",
              pre + "{{ ns.r | lower }}|{{ ns.r | first }}|{{ ns.r | reverse | join }}",
              pre + "{{ ns.r | capitalize }}|{{ ns.r | title }}|{{ ns.r | list | length }}",
              pre + "{{ (ns.r + '!') | upper }}{{ ns.r.endswith('d') }}",
              pre + "{% for c in ns.r %}{{ c }}.{% endfor %}"
                    "{% for c in ns.r + '!' %}{{ c }}{% endfor %}",
              "{% set ns = namespace(r='') %}{% for m in messages %}"
              "{% set ns.r = ns.r + m.role + (ns.r | upper) %}{{ ns.r | length }}"
              "{% endfor %}{{ ns.r }}",
              "{% set ns = namespace(r='') %}{% for t in tools %}"
              "{% set ns.r = ns.r + t.type %}{{ ns.r[-2:] }}{% endfor %}{{ ns.r | upper }}"):
        for msgs in ([("u", "a b")], [("user", "a b"), ("assistant", " B "), ("user", "cd")]):
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)


def test_chat_set_in_branch(chat):
    # A variable set in an if's branch is surely set after it in that
    # branch (also in an if or for nested in it), not after the if.
    from test_chat_differential import _reference
    template = ("{% if messages | length > 1 %}{% set x = messages | length > 2 %}{{ x }}"
                "{% if x %}{% set n = 1 %}{{ n + 1 }}"
                "{% for m in messages %}{{ n + loop.index }}{% endfor %}{% endif %}"
                "{{ not x }}{% else %}{% set x = false %}{{ x }}{% endif %}")
    render = chat(template)
    for msgs in ([], [("u", "a")] * 2, [("u", "a")] * 3):
        assert render(msgs) == _reference(template, msgs, False)
    # Not after the if (no else): an int undefined there (see
    # test_chat_int_set_in_branch), another kind not translated; in a later
    # branch not set (undefined).
    template = "{% if messages %}{% set n = 1 %}{% endif %}{{ n == 1 }}"
    render = chat(template)
    for msgs in ([], [("u", "a")]):
        assert render(msgs) == _reference(template, msgs, False)
    with pytest.raises(UnsupportedError, match="variable b maybe not set"):
        chat("{% if messages %}{% set b = messages | length > 1 %}{% endif %}{{ b }}")
    template = ("{% if messages | length > 1 %}{% set n = 1 %}{% elif messages %}"
                "{{ n == 1 }}{{ n is defined }}{% endif %}")
    render = chat(template)
    for msgs in ([], [("u", "a")], [("u", "a")] * 2):
        assert render(msgs) == _reference(template, msgs, False)


def test_chat_or_string_and_value(chat):
    # a or b of a string (a field, a special token) and a value of the
    # tools (a list, a dict): a value, Jinja's operand (str of a list, a
    # dict not translated); outputs: jinja2's.
    from test_chat_differential import _reference
    tools = [{"a": 1}, "s", 3, True]
    for template in (
            "{% for m in messages %}{{ m.content or tools[1] }};{% endfor %}",
            "{% for m in messages %}{{ (m.content or tools) | tojson }};{% endfor %}",
            "{% for m in messages %}{% set x = m.content or tools %}{{ x | tojson }};"
            "{% endfor %}",
            "{% for m in messages %}{{ (m.content or tools) | length }};{% endfor %}",
            "{% for m in messages %}{% for t in (m.content or tools) %}[{{ t | tojson }}]"
            "{% endfor %}{% endfor %}",
            "{% for m in messages %}{{ (m.content or tools[0]) | tojson }};"
            "{{ tools[1] and m.content }}"
            "{% endfor %}",
            "{{ (bos_token or tools) | length }}",
            # a message: a dict of its fields; a number, a bool: Jinja's str
            "{% for m in messages %}{{ (m or tools) | tojson }}{% endfor %}",
            "{% for m in messages %}{{ m.content or tools[2] }};{{ m.content or tools[3] }};"
            "{% endfor %}"):
        render = chat(template)
        for msgs in ([("user", "")], [("user", "x"), ("user", "")]):
            assert render(msgs, tools=tools) == _reference(template, msgs, False, tools=tools), \
                (template, msgs)


def test_chat_and_or_value(chat):
    # `and` / `or` of operands of one kind: the operand (Python's), a value
    # to set, print and compare.
    from test_chat_differential import _reference
    template = ("{% set n = messages | length %}"
                "{% set leap = n % 4 == 0 and (n % 100 != 0 or n % 400 == 0) %}{{ leap }}|"
                "{{ n > 1 and n < 3 }}|{{ n and 7 }}|{{ n or 7 }}|{{ (n - 1 and n) + 1 }}|"
                "{% for m in messages %}{{ m.content or 'x' }},{{ m.content and m.role }},"
                "{{ (m.content or 'x') == 'x' }},{% set s = m.role or m.content %}{{ s }};"
                "{% endfor %}")
    render = chat(template)
    for msgs in ([], [("u", "a")], [("u", None), ("", "")], [("a", "b"), ("", None), ("c", "")],
                 [("u", "a")] * 4):
        assert render(msgs) == _reference(template, msgs, False)


def test_chat_set_cond(chat):
    # A variable set to `a and b` / `a or b` of operands of no common kind
    # (Apodex: has_system = (messages and messages[0].role == 'system')):
    # only its truth value, as of the expression (set again to a bool too, or
    # set after a bool: as a bool before; a for's, a macro's own).
    from test_chat_differential import _reference
    template = ("{% set has_system = (messages and messages[0].role == 'system') %}"
                "{% set inject = not has_system %}{{ inject }}|"
                "{% if has_system %}S{% endif %}{{ 'y' if has_system else 'n' }}|"
                "{% for m in messages %}{% set c = m.content and messages %}"
                "{% if c %}{{ loop.index }}{% endif %}{% set c = loop.last %}{% if c %}L{% endif %}"
                "{% endfor %}|{% set k = messages or 1 %}{% if messages | length > 1 %}"
                "{% set k = messages | length > 2 %}{% endif %}{{ not k }}|"
                "{% set b = false %}{{ b }}{% if messages | length > 1 %}{% set b = true %}{{ b }}"
                "{% else %}{% set b = messages and true %}{% endif %}{{ 'b' if b }}|"
                "{% macro g() %}{% set h = messages and messages[-1].role == 'system' %}"
                "{% if h %}S{% endif %}{% endmacro %}{{ g() }}")
    render = chat(template)
    for msgs in ([], [("system", "a")], [("user", None), ("system", "")],
                 [("a", ""), ("b", "x"), ("c", None)]):
        assert render(msgs) == _reference(template, msgs, False)
    # Not translated: its output, a comparison, set again to another kind.
    for template, reason in [
            ("{% set h = messages and true %}{{ h }}", "output of cond"),
            ("{% set h = messages and true %}{{ h == true }}", "comparison eq of cond"),
            ("{% set h = messages and true %}{% if h %}x{% endif %}{% set h = 'a' %}{{ h }}",
             "set to cond and str")]:
        with pytest.raises(UnsupportedError, match=reason):
            chat(template)


def test_chat_set_str_and_bool(chat):
    """A variable set to a string and to a bool or an int (also of a value
    of the tools): a value from the set on (the bool, the int as one:
    Python's), a string before.  vllm/tiny-random-LlamaForCausalLM's
    system_message (a content or false)."""
    from test_chat_differential import _reference

    sm = ("{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}"
          "{% set system_message = messages[0]['content'] %}{% else %}"
          "{% set loop_messages = messages %}{% set system_message = false %}{% endif %}")
    for template in (sm + "{% for message in loop_messages %}"
                          "{% if loop.index0 == 0 and system_message != false %}"
                          "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n'"
                          " + message['content'] %}{% else %}{% set content = message['content'] %}"
                          "{% endif %}[{{ content.strip() }}]{% endfor %}",
                     sm + "{{ system_message }}|{{ system_message is string }}|"
                          "{{ system_message == false }}|{{ system_message | tojson }}|"
                          "{% if system_message %}T{% endif %}{{ system_message is boolean }}",
                     "{% set x = 'a' %}{{ x | length }}{% if messages | length > 1 %}"
                     "{% set x = messages | length %}{% endif %}{{ x }}|{{ x == 2 }}|"
                     "{{ x is string }}{{ x is number }}|{{ x | tojson }}",
                     "{% set x = messages[0].role if messages else '' %}{{ x | upper }}"
                     "{% for m in messages %}{% if m.role == 'b' %}{% set x = true %}{% endif %}"
                     "{{ x }}{% endfor %}"):
        for msgs in ([("system", "s"), ("user", "a")], [("user", "a"), ("b", "c")],
                     [("user", "a b ")], [("system", "s"), ("user", "a"), ("b", "c")]):
            ref = _reference(template, msgs, False)
            assert ref != -2, (template, msgs)
            assert chat(template)(msgs) == ref, (template, msgs)
    # `*` of such a variable: maybe a string (Python repeats it), not
    # translated.
    with pytest.raises(UnsupportedError, match=r"\* of a value maybe a string"):
        chat("{% set x = messages[0].content %}{% if messages | length > 1 %}"
             "{% set x = false %}{% endif %}{{ x * 2 }}")
    # `+` of it: Python's of strings or of ints, not translated; with a
    # string, of strings (else Jinja's error).
    template = ("{% set x = messages[0].content %}{% if messages | length > 1 %}"
                "{% set x = 3 %}{% endif %}{{ x + 'a' }}")
    for msgs in ([("user", "b")], [("user", "b"), ("user", "c")]):
        assert chat(template)(msgs) == _reference(template, msgs, False), msgs
    assert _reference(template, [("user", "b")], False) != -2
    for add in ("x + x", "1 + x"):
        with pytest.raises(UnsupportedError, match=r"\+ of a value maybe a string"):
            chat("{% set x = messages[0].content %}{% if messages | length > 1 %}"
                 "{% set x = 3 %}{% endif %}{{ " + add + " }}")


def test_chat_set_str_and_jv(chat):
    # A variable set to a string and then to a JSON value (llm-jp: tool_name =
    # message.name, else tool_group.names[i]): a value from there (read as a
    # string before, in the order of the template).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{% if m.content %}{% set n = m.content %}"
                "{% elif tools %}{% set n = tools[0].name %}{% else %}{% set n = none %}"
                "{% endif %}{% if n is none %}-{% else %}{{ n }}{% endif %};{% endfor %}|"
                "{% set r = messages[0].role if messages else 'x' %}{{ r | length }}"
                "{{ r.startswith('u') }}{% if tools %}{% set r = tools[-1].name %}{% endif %}"
                "{{ r }}{{ r | tojson }}")
    render = chat(template)
    for msgs in ([], [("user", "a")], [("user", None), ("system", "")]):
        for tools in (None, [{"name": "f"}], [{"name": 3}, {"name": None}], [{"name": [1]}]):
            kw = {} if tools is None else {"tools": tools}
            ref = _reference(template, msgs, False, **kw)
            assert ref != -2
            assert render(msgs, **kw) == ref
    # Of a message's JSON field.
    template = ("{% for m in messages %}{% set n = m.role %}{{ n | length }}"
                "{% if m.tool_calls %}{% set n = m.tool_calls[0].name %}{% endif %}"
                "{{ n }}{{ n | tojson }};{% endfor %}")
    render = chat(template)
    for msgs in ([("user", "a")], [("assistant", "", {"tool_calls": [{"name": "f"}]}),
                                   ("user", "b", {"tool_calls": [{"name": 3}]})]):
        ref = _reference(template, msgs, False)
        assert ref != -2
        assert render(msgs) == ref

def test_chat_in_constant_list(chat):
    # `x in [c, ...]` (a list or tuple of constants; `not in`): x equal to
    # one of them (Python's ==: undefined equal to none of them).
    from test_chat_differential import _reference
    template = ("{% for m in messages %}{{ m.role in ['user', 'system'] }},"
                "{{ m.role not in ('user', 'a') }},{{ m.content in ['', none] }},"
                "{{ m.x in ['user'] }},{{ loop.index in [1, 3] }},{{ loop.first in [true] }},"
                "{{ 1 in [true] }};{% endfor %}")
    render = chat(template)
    for msgs in ([], [("user", "a")], [("system", None), ("a", ""), ("user", "b")]):
        assert render(msgs) == _reference(template, msgs, False)


def test_chat_in_constant_list_json(chat):
    # `in` of a list of constants with a JSON value (the tools): == of each
    # (a string's, none's), also through a JSON string's absence.
    from test_chat_differential import _reference
    template = ("{% if tools %}{{ tools[0].type in ['function', none] }},"
                "{{ tools[0].type not in ('x',) }},{{ tools[0].y in [none] }}{% endif %}")
    render = chat(template)
    for tools in (None, [{"type": "function"}], [{"type": None, "y": None}],
                  [{"type": "x", "y": "s"}], [{"type": [1]}]):
        kw = {} if tools is None else {"tools": tools}
        assert render([("u", "a")], **kw) == _reference(template, [("u", "a")], False, **kw)

@pytest.mark.parametrize("template", [
    # Over the messages (also reversed, nested): loop counts the items the
    # test passes; the test sees the target and the outer loop.
    "{% for m in messages if m.role != 'system' %}{{ loop.index }}{{ loop.index0 }}"
    "{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.revindex }}"
    "{{ loop.revindex0 }}{{ m.role }};{% endfor %}",
    "{% for m in messages[::-1] if m.content %}{{ loop.index }}{{ loop.last }}{{ m.content }};"
    "{% endfor %}",
    "{% for m in messages[1:] if m.role == 'user' %}{{ loop.length }}{{ m.content }};"
    "{% endfor %}",
    "{% for m in messages %}{% for n in messages if loop.index > 1 and n.role != m.role %}"
    "{{ loop.index }}{{ n.role }}{% endfor %};{% endfor %}",
    "{% set z = 'user' %}{% for m in messages if m.role != z %}{% set z = 'x' %}{{ m.role }}"
    "{{ loop.last }}{% endfor %}",
    "{% for m in messages if m.role != 'user' %}{% if loop.first %}{% continue %}{% endif %}"
    "{{ loop.index }}{% endfor %}",
    "{% for m in messages if m.content is string %}{{ m.content | length }}{% endfor %}",
    # A test failing (an attribute of undefined; loop at the top: undefined):
    # Jinja's error.
    "{% for m in messages if m.x.y %}{{ m.role }}{% endfor %}",
    "{% for m in messages if loop.index > 1 %}{{ m.role }}{% endfor %}",
    # Over a string, the tools (an array, an object's members).
    "{% for m in messages %}{% for c in m.content if c != 'a' %}{{ loop.index }}{{ c }}"
    "{{ loop.last }}{% endfor %};{% endfor %}",
    "{% if tools %}{% for t in tools if t.type == 'function' %}{{ loop.index }}/"
    "{{ loop.length }}{{ t.function.name }};{% endfor %}"
    "{% for k, v in tools[0].function.items() if k != 'name' %}{{ k }}{{ loop.last }};"
    "{% endfor %}{% endif %}",
])
def test_chat_for_if(chat, template):
    # for ... if test: the items the test passes (loop.* counting them).
    from test_chat_differential import _reference
    render = chat(template)
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "x": 1}},
             {"type": "other"}, {"type": "function", "function": {"name": "g"}}]
    for msgs in ([], [("system", "s")], [("user", "a")],
                 [("system", "s"), ("user", "abca"), ("assistant", ""), ("user", "b")],
                 [("user", None), ("assistant", "aa"), ("tool", "c")]):
        for kw in ({}, {"tools": tools}):
            assert render(msgs, **kw) == _reference(template, msgs, False, **kw), (msgs, kw)

@pytest.mark.parametrize("template, reason", [
    # The test reads what the body sets: Jinja tests ahead lazily, with the
    # state at loop.last (a count before the loop would differ).
    ("{% set ns = namespace(f=true) %}{% for m in messages if ns.f %}{% set ns.f = false %}"
     "{{ loop.last }}{{ loop.length }};{% endfor %}", "for with a test of what its body sets"),
    # A test that may fail, a break: Jinja tests no item past the break.
    ("{% for m in messages if m.content | length %}{{ loop.last }}{% break %}{% endfor %}",
     "for with a test that may fail and a break"),
])
def test_chat_for_if_refused(template, reason):
    # Counting the items a test passes ahead (loop.last, length, revindex):
    # only where that equals Jinja's lazy look-ahead.
    with pytest.raises(UnsupportedError, match=reason):
        generate(_BYTES, chat_template=template)


@pytest.mark.parametrize("template", [
    "{{ ['a', 'b', 'c'][messages | length] }};{{ ['a', 'b', 'c'][(messages | length) - 3] }}",
    "{{ [10, 20][messages | length > 1] + 1 }}",
    "{% for m in messages %}{{ ['x', 'y'][m.role] }}{{ ['p', 'q'][loop.index0] is defined }}"
    "{% endfor %}",
    "{% set ns = namespace(d=0) %}{% set ns.d = [31, 28, 31][(messages | length) % 3] %}"
    "{{ ns.d }}",
    "{{ ('a', none, 'c')[-(messages | length)] }}{{ ['t'][messages | length > 0] }}",
    # In a macro per call (an int, then a bool); an int maybe undefined.
    "{% macro f(i) %}{{ ['a', 'b', 'c'][i + 0] }}{{ ['a', 'b', 'c'][i] }}{% endmacro %}"
    "{{ f(messages | length) }}{{ f(1) }}",
    "{% macro f(i) %}{{ ['a', 'b', 'c'][i] }}{% endmacro %}{{ f(messages | length) }}"
    "{{ f(messages | length > 1) }}",
    "{% if messages | length > 1 %}{% set x = messages | length %}{% endif %}"
    "{{ ['a', 'b', 'c'][x - 0 if x is defined else 9] }}",
    # An index that may fail (the length of none): its test evaluated.
    "{% for m in messages %}{{ ['a', 'b', 'c'][m.content | length] }}{% endfor %}",
    # An index of a string that may fail: no index (undefined), evaluated.
    "{% for m in messages %}{{ ['a', 'b'][m.content + 'x'] }}{{ (m.content + 'x') is integer }}"
    "{{ (m.content + 'x') is boolean }}{% endfor %}",
])
def test_chat_const_list_index(chat, template):
    # [c, ...][i] of constants: Python's index (negative from the end, a
    # bool as 0 / 1), else undefined (out of range, not an int).
    from test_chat_differential import _reference
    render = chat(template)
    for msgs in ([], [("system", "s")], [("user", "a"), ("assistant", "b")],
                 [("system", "s"), ("user", "a"), ("assistant", "b"), ("user", "c")]):
        assert render(msgs) == _reference(template, msgs, False), msgs


def test_chat_const_list_index_once(chat):
    # The index evaluated once (a temporary), not per comparison.
    from test_chat_differential import _reference
    template = ("{{ ['a', 'b', 'c'][messages | selectattr('role', 'equalto', 'user')"
                " | list | length] }}")
    src = generate(_BYTES, chat_template=template)
    assert src.count("_sel_len(st,") == 1
    render = chat(template)
    for msgs in ([], [("user", "a")], [("user", "a")] * 3):
        assert render(msgs) == _reference(template, msgs, False), msgs


def test_chat_const_list_index_temporary_unread(chat):
    # An index whose kind decides the result (a string: undefined): no
    # temporary, the index still evaluated (it may fail); outputs: jinja2's.
    from test_chat_differential import _reference
    for template in ("{{ ['a', 'b'][messages[0].role] }}",
                     "{{ ['a', 'b'][messages[0].role] is defined }}"):
        src = generate(_BYTES, chat_template=template)
        body = src[src.index("_chat_render("):]
        assert not re.search(r"\(v\d+ = ", body), template
        for msgs in ([], [("user", "a")]):
            assert chat(template)(msgs) == _reference(template, msgs, False), (template, msgs)


def test_chat_int_string_once(chat):
    # An int with a call in it in a string evaluated once (its decimal in
    # scratch), not per digit; others per digit (views of constants).
    from test_chat_differential import _reference
    count = "(messages | selectattr('role', 'equalto', 'user') | list | length)"
    for template in ("{{ 'n=' ~ " + count + " }}",
                     "{% set s = 'n=' ~ " + count + " %}{{ s }}",
                     "{{ (" + count + " - 1) | string }}",
                     "{% set s = 'n=' ~ " + count + " %}{{ s == 'n=1' }}",
                     # maybe undefined (out of range): ""
                     "{{ 'n=' ~ [1, 2][" + count + "] }}"):
        src = generate(_BYTES, chat_template=template)
        assert src.count("_sel_len(st,") == 1 and "_ldec(&o" in src, template
        render = chat(template)
        for msgs in ([], [("user", "a")], [("user", "a")] * 12):
            assert render(msgs) == _reference(template, msgs, False), (template, msgs)
    src = generate(_BYTES, chat_template="{{ 'n=' ~ (messages | length + 1) }}")
    assert "_ldec(" not in src


def test_chat_int_maybe_undefined_per_symbol(chat):
    # An int maybe undefined (iu) per variable (symbol), not per name: a
    # for's own x set before read is an int (no check of undefined) when
    # the template's x is one maybe undefined; read before its set (the
    # outer one's value) both are; outputs: jinja2's.
    from test_chat_differential import _reference
    pre = "{% if messages | length > 1 %}{% set x = messages | length %}{% endif %}"
    template = (pre + "{{ x is defined }}{% for m in messages %}{% set x = loop.index %}{{ x }}"
                "{% endfor %}")
    assert "_idigit(" not in generate(_BYTES, chat_template=template)
    for template in (template, pre + "{% for m in messages %}{{ x }}{% set x = loop.index %}"
                     "{{ x }}{% endfor %}"):
        for messages in ([("user", "a")], [("user", "a")] * 3):
            assert chat(template)(messages) == _reference(template, messages, False), template
    # a macro's own x set in a branch (its read not analysed: maybe undefined)
    macro = ("{% macro f() %}{% if messages | length > 1 %}"
             "{% set x = messages | length %}{% endif %}[{{ x }}]{% endmacro %}")
    for template in (pre + "{{ x is defined }}" + macro + "{{ f() }}", pre + macro + "{{ f() }}"):
        for messages in ([("user", "a")], [("user", "a")] * 3):
            assert chat(template)(messages) == _reference(template, messages, False), template


def test_chat_const_list_index_of_value(chat):
    # An index of the tools: Python's of an int, a bool (1.0, a string, ...: undefined).
    from test_chat_differential import _reference

    template = ("{% if tools %}{{ ['a', 'b'][tools[0].x] }}{% endif %}"
                "|{{ ['a', 'b'][tools[0].x] is defined }}")
    for x in (1, 1.0, 0, -1, -2, 2, True, "1", None, 1.5, [1]):
        t = [{"x": x}]
        assert chat(template)([("u", "a")], tools=t) == _reference(
            template, [("u", "a")], False, tools=t), x


def test_chat_for_if_scratch(chat):
    # Counting ahead over the tools: the scratch of its decoded strings
    # (escapes) freed after the count, a render fitting as without it.
    head = "{% if tools %}{% for k, v in tools[0].items() if k != 'x' %}{{ k }}"
    # (plain: the same text without counting ahead)
    plain, ahead = (chat(head + "{{ loop.index == 3 }}{% endfor %}{% endif %}"),
                    chat(head + "{{ loop.last }}{% endfor %}{% endif %}"))
    tools = '[{"\\u00e9a": 1, "\\u00e9b": 2, "\\u00e9c": 3}]'
    msgs = [("u", "a")]

    def fits(c: int) -> bool:
        try:
            out = plain(msgs, tools=tools, text_cap=c)
        except TypeError:  # (the conversation itself not fitting: "full" and an int)
            return False
        return isinstance(out, str) and not out.startswith("full")

    cap = next(c for c in range(1, 400) if fits(c))
    assert plain(msgs, tools=tools) == "\u00e9aFalse\u00e9bFalse\u00e9cTrue"
    assert ahead(msgs, tools=tools, text_cap=cap) == ahead(msgs, tools=tools)


def test_chat_for_if_scratch_messages(chat):
    # As test_chat_for_if_scratch, over the messages: the test decodes a
    # JSON field's string (escapes) per message.
    name = "m.tool_calls[0].function.name"
    head = "{% for m in messages if " + name + " != 'q' %}{{ " + name + " }}"
    plain, ahead = (chat(head + "{{ loop.index == 3 }}{% endfor %}"),
                    chat(head + "{{ loop.last }}{% endfor %}"))
    msgs = [("a", None, {"tool_calls": b'[{"function": {"name": "\\u00e9%s"}}]' % c})
            for c in (b"a", b"b", b"c")]

    def fits(c: int) -> bool:
        try:
            out = plain(msgs, text_cap=c)
        except TypeError:  # (the conversation itself not fitting: "full" and an int)
            return False
        return isinstance(out, str) and not out.startswith("full")

    cap = next(c for c in range(1, 400) if fits(c))
    assert plain(msgs) == "\u00e9aFalse\u00e9bFalse\u00e9cTrue"
    assert ahead(msgs, text_cap=cap) == ahead(msgs)


def test_chat_and_or_chain(chat):
    # A chain `a or b or c ...` (`and` alike): each operand translated once
    # per link in C, not the left operand again per link (exponential).
    from test_chat_differential import _reference

    def chain(op, n):
        names = ["m.content", "m.role", "m.reasoning_content"]
        return f" {op} ".join(names[i % 3] for i in range(n))

    def size(n):
        return len(generate(_BYTES, chat_template="{% for m in messages %}{{ "
                            + chain("or", n) + " }}{% endfor %}"))

    base = size(1)
    assert size(12) - base <= 2.5 * (size(6) - base)  # linear, not exponential
    template = ("{% for m in messages %}{{ " + chain("or", 7) + " or 'x' }}|{{ " + chain("and", 7)
                + " }}|{{ (loop.index - 1) or (loop.index - 2) or 9 }}|"
                "{{ loop.index and loop.index - 1 and 5 }};{% endfor %}")
    render = chat(template)
    for msgs in ([], [("u", "a")], [("u", None), ("", "")], [("a", "b", "r"), ("", None, "q"),
                                                              ("c", "", "")]):
        assert render(msgs) == _reference(template, msgs, False)


@pytest.mark.parametrize("template, reason", [
    ("{{ strftime_now }}", "function strftime_now as a value"),
    ("{% if range is defined %}{{ range }}{% endif %}", "function range as a value"),
    ("{% if self is defined %}A{% endif %}", "variable self"),
    ("{% set x, y = 1, 2 %}", "set of Tuple"),
    ("{% for m in messages %}{% set ns = namespace(s='') %}{% for c in m.content %}"
     "{% set ns.s = ns.s + c %}{% endfor %}{{ ns.s }}{% endfor %}",
     "growing namespace attribute s of a namespace in a for or if"),
    ("{% if messages %}{% set ns = namespace(a=1) %}{% endif %}{{ ns.a }}",
     "variable ns maybe not set"),
    ("{% if messages %}{% set ns = namespace(a=1) %}{% else %}{% set ns = namespace(a=2) %}"
     "{% endif %}{{ ns.a }}", "namespace ns set in more than one place"),
    ("{% set ns = namespace({'a': 1}) %}{{ ns.a }}", "namespace ns with arguments"),
    ("{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + 'a' %}"
     "{% for n in messages %}{% set ns.s = 'b' %}{% endfor %}{% endfor %}",
     "growing namespace attribute s set in a for"),
    ("{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + 'a' %}"
     "{% set ns.s = ns.s ~ '' if m.content else 'b' %}{% endfor %}",
     "growing namespace attribute s set to a growing string in a for"),
    ("{% set ns = namespace(s='') %}{% set ns.s = ns.s + 'a' %}{% set ns.s = 1 %}",
     "growing namespace attribute s set to int"),
    ("{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = m.role %}{% endfor %}"
     "{{ ns.n == 'a' }}",
     "namespace attribute n set to int and str"),
    ("{% set ns = namespace() %}{% for m in messages %}{% set ns.n = loop.index %}"
     "{% endfor %}{{ ns.n == 1 }}",
     "namespace attribute n not in its namespace"),
    ("{% set ns = namespace(s='') %}{% for m in messages %}{% for n in messages %}"
     "{% set ns.s = ns.s + 'a' %}{% endfor %}{% endfor %}",
     "growing namespace attribute s in a nested for"),
    ("{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + 'a' %}"
     "{% set w = ns.s if m.role else m.content %}{{ w }}{% endfor %}",
     "conditional of acc and str"),
    ("{% for m in messages %}{{ messages[m.role].role }}{% endfor %}",
     "index of the messages of str"),
    ("{% for m in messages %}{{ m | tojson }}{% endfor %}", "filter tojson of msg"),
    ("{% set x = 1 %}{% if messages %}{% set x = 'a' %}{% endif %}{{ x == 1 }}",
     "variable x set to int and str"),
    ("{% if messages %}{% set x = messages | length > 1 %}{% endif %}"
     "{% if x %}{% endif %}",
     "variable x maybe not set"),
    ("{% if messages %}{% if messages | length > 1 %}{% set x = true %}{% else %}"
     "{% set x = false %}{% endif %}"
     "{% endif %}{% if x %}{% endif %}", "variable x maybe not set"),
    ("{% if messages %}{% if messages | length > 1 %}{% set x = true %}{% endif %}{% else %}"
     "{% set x = false %}"
     "{% endif %}{% if x %}{% endif %}", "variable x maybe not set"),
    ("{{ messages[:1] }}", "output of msgs"),
    # A macro calling itself (one function for all calls) reading a
    # template variable (Jinja's: the top level's at each call).
    ("{% set x = 'a' %}{% macro f(n) %}{{ x }}{% if n %}{{ f(n - 1) }}{% endif %}{% endmacro %}"
     "{{ f(2) }}", "macro f reading variable x"),
    ("{% macro f() %}{{ caller() }}{% endmacro %}{{ f() }}", "macro f reading caller"),
    # A macro's name as a value after its definition (Jinja's Macro object:
    # defined, true, its repr as text; before it: undefined, translated).
    ("{% macro j() %}x{% endmacro %}{{ j is defined }}", "macro j as a value"),
    ("{% macro j() %}x{% endmacro %}{% if j %}T{% endif %}", "macro j as a value"),
    ("{% macro j() %}x{% endmacro %}{{ j }}", "macro j as a value"),
    # (in the block of its definition; in a macro calling itself, lowered
    # once for all calls: a macro of the template anywhere)
    ("{% for m in messages %}{% macro j() %}x{% endmacro %}{{ j is defined }}{% endfor %}",
     "macro j as a value"),
    ("{% macro r(n) %}{{ j is defined }}{% if n %}{{ r(n - 1) }}{% endif %}{% endmacro %}"
     "{{ r(1) }}{% macro j() %}x{% endmacro %}{{ r(0) }}", "macro j as a value"),
    ("{% macro j() %}x{% endmacro %}{% macro k(n) %}{% if n > 1 %}{% set j = n %}{% endif %}"
     "{{ j is defined }}{{ k(n - 1) if n > 0 }}{% endmacro %}{{ k(2) }}", "macro j as a value"),
    ("{% if messages %}{% macro f() %}a{% endmacro %}{% endif %}{{ f() | upper }}",
     "macro f maybe not defined"),
    ("{% macro raise_exception(m) %}[{{ m }}]{% endmacro %}{{ raise_exception('a') }}",
     "macro raise_exception of a name also set or global"),
    # a macro and a variable of one name: the macro maybe bound (a set in an
    # if), read as a value; one defined in an if
    ("{% macro g() %}a{% endmacro %}{% if messages %}{% set g = 'v' %}{% endif %}{{ g() }}",
     "macro g maybe set to a variable"),
    ("{% macro g() %}a{% endmacro %}{% if messages %}{% set g = 'v' %}{% endif %}"
     "{{ g is defined }}", "macro g as a value"),
    ("{% macro g() %}a{% endmacro %}{{ g is defined }}{% set g = 'v' %}", "macro g as a value"),
    ("{% set g = 'v' %}{% if messages %}{% macro g() %}a{% endmacro %}{% endif %}{{ g() }}",
     "macro g of a name also set or global"),
    # a variable of a scope of its own starting as the macro (not translated:
    # Jinja's Macro object), maybe set (in an if) where read
    *((G + t, "macro g as a value") for G in ("{% macro g(a=0) %}<{{ a }}>{% endmacro %}",)
      for t in (
          "{% for m in messages %}{% if loop.first %}{% set g = m.role %}{% endif %}"
          "{{ g is defined }}{% endfor %}{% set g = 1 %}",
          "{% for m in messages %}{% if loop.first %}{% set g = m.role %}{% endif %}"
          "[{{ g }}]{% endfor %}{% set g = 1 %}",
          "{% set x %}{% if messages | length > 5 %}{% set g = 1 %}{% endif %}"
          "{{ g is defined }}{% endset %}{{ x }}{% set g = 1 %}",
          "{% macro h() %}{% if messages | length > 5 %}{% set g = 1 %}{% endif %}"
          "{{ g is defined }}{% endmacro %}{{ h() }}{% set g = 1 %}",
          "{% for m in messages %}{% if loop.first %}{% set g = m.role %}{% endif %}"
          "{{ g is defined }}{% endfor %}")),
    # (as of a global not translated as a value: range's function)
    ("{% for m in messages %}{% if not loop.first %}{% set range = m.role %}{% endif %}"
     "{{ range is defined }}{% endfor %}", "function range as a value"),
    ("{% for m in messages %}{% if loop.last %}{% set dict = m.role %}{% endif %}"
     "[{{ dict }}]{% endfor %}", "variable dict"),
    ("{% macro f() %}a{% endmacro %}{% macro f() %}b{% endmacro %}{{ f() }}",
     "macro f defined twice"),
    ("{% macro f(a) %}{{ a }}{% endmacro %}{{ f(1, 2) }}",
     "macro f called with other arguments than its parameters"),
    ("{% macro f(a) %}{{ a }}{% endmacro %}{{ f(b=2) }}",
     "macro f called with other arguments than its parameters"),
    ("{% macro f() %}{% for m in messages %}{{ m.role }}{% endfor %}{% endmacro %}"
     "{{ (messages | length) ~ f() }}", "macro f with a for left after folding"),
    ("{{ messages | first }}", "output of msg"),
    ("{% set s = none %}{% if messages %}{% set s = messages[0] %}{% endif %}{{ s }}",
     "output of msgn"),
    ("{{ (messages[0] if messages else none).role }}",
     "attribute role of a message or none not a variable"),
    # A dict's attribute (its method in Jinja), not a field.
    ("{% for m in messages %}{{ m.values }}{% endfor %}", "attribute values of a message"),
    ("{{ messages[0]['get'] is defined }}", "attribute get of a message"),
    ("{% if %}", "syntax error"),
    ("{% for m in messages %}{{ loop.index + 4294967296 }}{% endfor %}",
     "integer 4294967296"),
    # loop.nextitem of a for with a test: the next item that passes it, not
    # translated (alone too, not only with loop.previtem).
    ("{% for m in messages if m.role != 'z' %}{{ loop.nextitem is defined }}{% endfor %}",
     "loop.nextitem of a for with a test"),
    # A slice of the messages with an end: no selection of it, no value of
    # it, a conditional of two of one end only (its test evaluated once).
    ("{{ messages[:2] | selectattr('role') | list | length }}",
     "filter selectattr of a slice of the messages with an end"),
    ("{{ messages[:2] | tojson }}", "filter tojson of msgs"),
    ("{{ (messages[:1] if messages else messages[:2]) | length }}",
     "conditional of slices of the messages with an end"),
    ("{{ messages[::2] | length }}", "slice of the messages with a step"),
    ("{{ messages[1:][:1] | length }}",
     "slice with an end of a slice of the messages not in a variable"),
])
def test_chat_unsupported(template, reason):
    with pytest.raises(UnsupportedError, match=f"chat template: {reason}"):
        generate(_BYTES, chat_template=template)


# --- WordPiece (BERT) --------------------------------------------------------


def _wordpiece(cleanup=True, max_chars=4, **changes):
    """WordPiece with BertPreTokenizer and the WordPiece decoder; [CLS] an
    added special token."""
    vocab = {"[UNK]": 0, "a": 1, "##b": 2, "ab": 3, "##c": 4, "b": 5, ".": 6, "n't": 7,
             "##\u00e9": 8, "\u00e9": 9, "do": 10, "[CLS]": 11, "##": 12, "?": 13, "x": 14}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": 11, "content": "[CLS]", "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True}],
        "normalizer": None, "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": None,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": cleanup},
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                  "max_input_chars_per_word": max_chars, "vocab": vocab},
    }
    tokenizer.update(changes)
    return tokenizer


# Recorded from tokenizers 0.23.3 (encode without special tokens).
_WORDPIECE_ENCODE = {
    "abc": [3, 4], "abbc": [3, 2, 4], "ac": [1, 4], "x": [14], "b": [5],
    "abcbc": [0],  # more than max_input_chars_per_word
    "ab,,c": [3, 0, 0, 0],
    "a\u3000b\u00a0ab\u2028x\u0085b": [1, 5, 3, 14, 5],
    "a.b?": [1, 6, 5, 13], "a\u00e9": [1, 8], "\u00e9\u00e9": [9, 8], "ab$x": [3, 0, 14],
    "[CLS]ab c": [11, 3, 0], "a\tb\nx": [1, 5, 14], "": [], "  ": [],
    "a##b": [1, 0, 0, 5], "q": [0],
    "a\u00e9\u00e9\u00e9\u00e9": [0],  # 5 characters (9 bytes)
    "\u00e9\u00e9\u00e9\u00e9": [9, 8, 8, 8],
}


def test_wordpiece_encode(encoder):
    encode = encoder(_wordpiece())
    for text, ids in _WORDPIECE_ENCODE.items():
        assert encode(text) == ids, text


def test_wordpiece_untyped(encoder):
    # As bert-base-uncased: a model without "type" is WordPiece by its fields.
    tokenizer = _wordpiece()
    del tokenizer["model"]["type"]
    assert encoder(tokenizer)("abc x") == [3, 4, 14]


def test_wordpiece_encode_cap(encoder):
    encode = encoder(_wordpiece())
    assert encode("abbc", cap=2) == -1
    assert encode("abbc", cap=3) == [3, 2, 4]
    assert encode("abcbc", cap=1) == [0]


def test_wordpiece_no_prefix_tokens(encoder):
    # Without a token after the prefix every continuation is unknown.
    tokenizer = _wordpiece()
    tokenizer["model"]["vocab"] = {"[UNK]": 0, "a": 1, "b": 2, "[CLS]": 11}
    assert encoder(tokenizer)("ab a") == [0, 1]


# Recorded from tokenizers 0.23.3: ids, skip_special -> text (cleanup True,
# False).
_WORDPIECE_DECODE = [
    ([2, 1, 4, 6, 7, 13, 10, 11, 2], True, "##b ac.n't? dob", "##b ac . n't ? dob"),
    ([2, 1, 4, 6, 7, 13, 10, 11, 2], False, "##b ac.n't? do [CLS]b",
     "##b ac . n't ? do [CLS]b"),
    ([1, 2, 0, 6], True, "ab [UNK].", "ab [UNK] ."),
    ([12, 4], True, "##c", "##c"),
    ([11, 2, 4], True, "##bc", "##bc"),
    ([11, 2, 4], False, "[CLS]bc", "[CLS]bc"),
    ([8, 9, 8], True, "##\u00e9 \u00e9\u00e9", "##\u00e9 \u00e9\u00e9"),
]


@pytest.mark.parametrize("cleanup", [True, False])
def test_wordpiece_decode(decoder, cleanup):
    decode = decoder(_wordpiece(cleanup))
    for ids, skip, cleaned, raw in _WORDPIECE_DECODE:
        assert decode(ids, skip=skip) == (cleaned if cleanup else raw), ids


def test_wordpiece_empty_prefix(decoder):
    # Recorded from tokenizers 0.23.3: every token "starts with" the empty
    # prefix, so no spaces.
    tokenizer = _wordpiece()
    tokenizer["decoder"]["prefix"] = ""
    assert decoder(tokenizer)([2, 1, 4]) == "##ba##c"


def test_wordpiece_invalid_utf8(encoder):
    """Any bytes are safe; an invalid byte matches no token (its word is
    unknown)."""
    encode = encoder(_wordpiece(max_chars=100), ["-g", "-fsanitize=address,undefined",
                                                 "-fno-sanitize-recover=all"])
    assert encode(b"ab\xc3 \xc3\xa9\xa9 a") == [0, 0, 1]
    rnd = random.Random(1)
    pieces = [b"a", b"##", b"b", b"\xc3\xa9", b"\xc3", b"\xa9", b" ", b".", b"\xff"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


def test_wordpiece_decode_cap(decoder):
    decode = decoder(_wordpiece())
    assert decode([2, 1], cap=4) == -1  # "##b a"
    assert decode([2, 1], cap=5) == "##b a"


def test_wordpiece_stream(streamer):
    # Recorded from tokenizers 0.23.3 (DecodeStream).
    stream = streamer(_wordpiece())
    assert stream([2, 1, 4, 6, 7, 13, 10, 11, 2]) == [
        "##b", " a", "c", ".", "n't", "?", " do", None, "b"]
    assert stream([2, 1, 4, 6, 7, 13, 10, 11, 2], skip=False) == [
        "##b", " a", "c", ".", "n't", "?", " do", " [CLS]", "b"]
    assert stream([8, 9, 8]) == ["##\u00e9", " \u00e9", "\u00e9"]


@pytest.mark.parametrize("change, reason", [
    (lambda t: t.update(normalizer={"type": "NFC"}), "WordPiece with normalizer"),
    (lambda t: t.update(normalizer={"type": "StripAccents"}),
     "WordPiece with normalizer StripAccents$"),
    (lambda t: t["model"].update(unk_token="[X]"), "WordPiece unk_token"),
    (lambda t: t.update(pre_tokenizer=_byte_level()), "WordPiece with a ByteLevel"),
])
def test_wordpiece_unsupported(change, reason):
    tokenizer = _wordpiece()
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)


# --- BertNormalizer -----------------------------------------------------------

_BERT_CHARS = ("abcdei\u0307\u03c3\u03c2\u4e2d\u8c48\U0001d165\U0001d16d\u08d4\u0300\u0301"
               "ABC\u00c0\u0130\u03a3\u00e0")


def _bert_normalized(norm):
    """WordPiece with BertPreTokenizer over a token per character of
    _BERT_CHARS (and its "##" form): the ids show the normalized text."""
    vocab = {"[UNK]": 0}
    for c in _BERT_CHARS:
        vocab.setdefault(c, len(vocab))
        vocab.setdefault("##" + c, len(vocab))
    tokenizer = _wordpiece(max_chars=100, normalizer={"type": "BertNormalizer", **norm})
    tokenizer["model"]["vocab"] = vocab
    tokenizer["added_tokens"] = []
    return tokenizer


_BERT_CONFIGS = {
    "uncased": {"clean_text": True, "handle_chinese_chars": True, "strip_accents": None,
                "lowercase": True},
    "cased": {"clean_text": True, "handle_chinese_chars": True, "strip_accents": None,
              "lowercase": False},
    "strip": {"clean_text": False, "handle_chinese_chars": False, "strip_accents": True,
              "lowercase": False},
    "lower": {"clean_text": False, "handle_chinese_chars": False, "strip_accents": False,
              "lowercase": True},
}

_BERT_TEXTS = ["\u00c0bC", "\u0130", "a\x00b\ufffd\u200dc\x0bd\x85e", "\u4e2da", "a\u3000b\u00a0c",
               "\U0001d16d\u0301\U0001d165", "\u03a3\u03a3", "a\u0300\u0301", "\uf900",
               "\u08d4\u0300\U0001d165", "\u00e0\u4e2d\u00e0", "a\U000e0001b", "\ue000a"]

# Recorded from tokenizers 0.23.3: per configuration the tokens of _BERT_TEXTS.
_BERT_TOKENS = {
    "uncased": [["a", "##b", "##c"], ["i"], ["a", "##b", "##c", "##d", "##e"], ["\u4e2d", "a"],
                ["a", "b", "c"], ["\U0001d165", "##\U0001d16d"], ["\u03c3", "##\u03c3"], ["a"],
                ["\u8c48"], ["\U0001d165", "##\u08d4"], ["a", "\u4e2d", "a"], ["a", "##b"],
                ["a"]],
    "cased": [["\u00c0", "##b", "##C"], ["\u0130"], ["a", "##b", "##c", "##d", "##e"],
              ["\u4e2d", "a"], ["a", "b", "c"], ["\U0001d16d", "##\u0301", "##\U0001d165"],
              ["\u03a3", "##\u03a3"], ["a", "##\u0300", "##\u0301"], ["[UNK]"],
              ["\u08d4", "##\u0300", "##\U0001d165"], ["\u00e0", "\u4e2d", "\u00e0"],
              ["a", "##b"], ["a"]],
    "strip": [["A", "##b", "##C"], ["[UNK]"], ["[UNK]", "d", "e"], ["\u4e2d", "##a"],
              ["a", "b", "c"], ["\U0001d165", "##\U0001d16d"], ["\u03a3", "##\u03a3"], ["a"],
              ["\u8c48"], ["\U0001d165", "##\u08d4"], ["a", "##\u4e2d", "##a"], ["[UNK]"],
              ["[UNK]"]],
    "lower": [["\u00e0", "##b", "##c"], ["i", "##\u0307"], ["[UNK]", "d", "e"], ["\u4e2d", "##a"],
              ["a", "b", "c"], ["\U0001d16d", "##\u0301", "##\U0001d165"],
              ["\u03c3", "##\u03c3"], ["a", "##\u0300", "##\u0301"], ["[UNK]"],
              ["\u08d4", "##\u0300", "##\U0001d165"], ["\u00e0", "##\u4e2d", "##\u00e0"],
              ["[UNK]"], ["[UNK]"]],
}


@pytest.mark.parametrize("config", list(_BERT_CONFIGS))
def test_bert_normalizer(encoder, config):
    tokenizer = _bert_normalized(_BERT_CONFIGS[config])
    tokens = {i: t for t, i in tokenizer["model"]["vocab"].items()}
    encode = encoder(tokenizer)
    for text, want in zip(_BERT_TEXTS, _BERT_TOKENS[config], strict=True):
        assert [tokens[i] for i in encode(text)] == want, (config, text)


def test_bert_normalizer_added_normalized(encoder):
    # Recorded from tokenizers 0.23.3: a normalized added token matches by
    # its normalized content ("ab").
    tokenizer = _bert_normalized(_BERT_CONFIGS["uncased"])
    tokenizer["added_tokens"] = [{"id": 47, "content": "\u00c0B", "single_word": False,
                                  "lstrip": False, "rstrip": False, "normalized": True,
                                  "special": False}]
    encode = encoder(tokenizer)
    assert encode("cabc") == [5, 47, 5]
    assert encode("c\u00e0Bc") == [5, 47, 5]
    assert encode("AB") == [47]


def test_bert_normalizer_cap(encoder):
    encode = encoder(_bert_normalized(_BERT_CONFIGS["uncased"]))
    assert encode("\u4e2d\u4e2d", cap=2) == -1  # " \u4e2d  \u4e2d " needs more room
    assert encode("\u4e2d\u4e2d", cap=24) == [19, 19]  # 4 ids per byte suffice


def test_bert_normalizer_bound(encoder):
    # U+1D164 (4 bytes) decomposes to three kept marks (12 bytes): the most
    # text per byte; the bound of the generated code still suffices.
    tokenizer = _bert_normalized(_BERT_CONFIGS["uncased"])
    src = generate(tokenizer)
    found = re.search(r"cap >= (\d+) \* len always suffices", src)
    assert found
    per_byte = int(found.group(1))
    text = "\U0001d164" * 3
    assert encoder(tokenizer)(text, cap=per_byte * len(text.encode())) == [0]


def test_bert_normalizer_invalid_utf8(encoder):
    """Any bytes are safe; an invalid byte passes as it is (a word without a
    token)."""
    encode = encoder(_bert_normalized(_BERT_CONFIGS["uncased"]),
                     ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
    assert encode(b"\xc3\x80b \xff \xe4\xb8\xad") == [1, 4, 0, 19]
    rnd = random.Random(1)
    pieces = [b"a", b"\xc3\x80", b"\xc3", b"\x80", b"\xe4\xb8\xad", b" ", b"\xcc\x81", b"\x00",
              b"\xf0\x9d\x85\xad", b"\xef\xbf\xbd", b"\xff", b"\xc4\xb0"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


@pytest.mark.parametrize("normalizer", [{"type": "NFC"}, {"type": "BertNormalizer"}])
def test_normalizer_with_chat_template(tmp_path, normalizer):
    # The helpers of a normalizer stage and of the chat runtime share one
    # file: their names must not clash (tok_put).
    c = tmp_path / "s.c"
    c.write_text(generate({**_BYTES, "normalizer": normalizer}, chat_template=_CHAT),
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-c", "-o", str(tmp_path / "s.o"), str(c)], check=True)


# --- Unigram -----------------------------------------------------------------


def _unigram(byte_fallback=False, **model):
    """Unigram over the parts of a Split at " " (Removed); <s> an added
    special token; <0x41>, <0xC3>, <0xA9> byte fallback tokens."""
    vocab = [["<unk>", 0.0], ["a", -1.0], ["b", -1.5], ["ab", -2.0], ["abc", -3.75], ["c", -2.0],
             ["bc", -1.75], ["\u00e9", -2.5], ["\u00e9a", -3.0], ["\u4e2d", -1.0], ["x", -0.5],
             ["xx", -1.0], ["<0x41>", -9.0], ["<0xC3>", -9.0], ["<0xA9>", -9.0], ["<s>", 0.0],
             ["aa", -2.0], ["ba", -2.5]]
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [{"id": 15, "content": "<s>", "single_word": False, "lstrip": False,
                              "rstrip": False, "normalized": False, "special": True}],
            "normalizer": None,
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "Removed",
                              "invert": False},
            "post_processor": None, "decoder": None,
            "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab,
                      "byte_fallback": byte_fallback, **model}}


# Recorded from tokenizers 0.23.3 (encode without special tokens): ties keep
# the first path to a position (aa), unknown characters fuse, a literal
# "<unk>" is the unknown token, byte fallback only when every byte has a
# token.
_UNIGRAM_ENCODE = {
    'A': [0], 'AA': [0], 'aAb': [1, 0, 2], 'A<unk>': [0], '<unk>': [0], 'A\xe8A': [0],
    '\xe9A': [7, 0], 'abc': [1, 6], 'ab': [3], 'abab': [3, 3], 'aab': [1, 3], 'baa': [2, 16],
    'xxx': [10, 11], 'xxxx': [11, 11], 'q': [0], 'qq a': [0, 1], 'qzq': [0], 'Aq': [0],
    '\xe9a': [8], '\xe9\xe9': [7, 7], '\xe8': [0], 'A\xe8': [0], '\u4e2d\u4e2d': [9, 9],
    'a<unk>b': [1, 0, 2], '<unk><unk>': [0], '<s>ab': [15, 3], 'a b  c': [1, 2, 5], '': [],
    ' ': [], 'bca': [6, 1], 'cab': [5, 3], 'abcabc': [1, 6, 1, 6], 'x\xe8x': [10, 0, 10],
    '\xe9\xe8a': [7, 0, 1],
}
_UNIGRAM_FALLBACK = {
    'A': [12], 'AA': [12, 12], 'aAb': [1, 12, 2], 'A<unk>': [0], '<unk>': [0], 'A\xe8A': [0],
    '\xe9A': [7, 12], 'abc': [1, 6], 'ab': [3], 'abab': [3, 3], 'aab': [1, 3], 'baa': [2, 16],
    'xxx': [10, 11], 'xxxx': [11, 11], 'q': [0], 'qq a': [0, 1], 'qzq': [0], 'Aq': [0],
    '\xe9a': [8], '\xe9\xe9': [7, 7], '\xe8': [0], 'A\xe8': [0], '\u4e2d\u4e2d': [9, 9],
    'a<unk>b': [1, 0, 2], '<unk><unk>': [0], '<s>ab': [15, 3], 'a b  c': [1, 2, 5], '': [],
    ' ': [], 'bca': [6, 1], 'cab': [5, 3], 'abcabc': [1, 6, 1, 6], 'x\xe8x': [10, 0, 10],
    '\xe9\xe8a': [7, 0, 1],
}


@pytest.mark.parametrize("fallback", [False, True])
def test_unigram_encode(encoder, fallback):
    encode = encoder(_unigram(fallback))
    for text, ids in (_UNIGRAM_FALLBACK if fallback else _UNIGRAM_ENCODE).items():
        assert encode(text) == ids, text


def test_unigram_untyped(encoder):
    # As t5-base: a model without "type" is Unigram by its fields.
    tokenizer = _unigram()
    del tokenizer["model"]["type"], tokenizer["model"]["byte_fallback"]
    assert encoder(tokenizer)("abc q") == [1, 6, 0]


def test_unigram_double_guard():
    # The scores need IEEE binary64 evaluated as such (ties as in Rust).
    src = generate(_unigram())
    assert "#include <float.h>" in src
    assert "DBL_MANT_DIG != 53" in src and "FLT_EVAL_METHOD" in src
    assert "#include <float.h>" not in generate(_wordpiece())


def test_unigram_encode_cap(encoder):
    tokenizer = _unigram()
    src = generate(tokenizer)
    found = re.search(r"cap >= (\d+) \* len always suffices", src)
    assert found
    per_byte = int(found.group(1))
    encode = encoder(tokenizer)
    assert encode("abab", cap=per_byte * 4) == [3, 3]
    assert encode("abab", cap=1) == -1
    assert encode("q\u00e8", cap=per_byte * 3) == [0]


def test_unigram_invalid_utf8(encoder):
    """Any bytes are safe; an invalid byte is one unknown character (byte
    fallback: its token if it has one)."""
    flags = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    assert encoder(_unigram(), flags)(b"a\xffb\xc3") == [1, 0, 2, 0]
    encode = encoder(_unigram(True), flags)
    assert encode(b"a\xc3b\xff\xc3\xa9a") == [1, 13, 2, 0, 8]
    rnd = random.Random(1)
    pieces = [b"a", b"b", b"c", b"x", b"\xc3\xa9", b"\xc3", b"\xa9", b" ", b"A", b"\xff",
              b"\xe4\xb8\xad", b"<unk>"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


# Recorded from tokenizers 0.23.3 (no decoder: the tokens joined by " ").
_UNIGRAM_DECODE = [
    ([1, 6, 12, 0, 15, 7], True, "a bc <0x41> <unk> \u00e9"),
    ([1, 6, 12, 0, 15, 7], False, "a bc <0x41> <unk> <s> \u00e9"),
    ([15, 13, 14], False, "<s> <0xC3> <0xA9>"),
]


def test_unigram_decode(decoder):
    decode = decoder(_unigram(True))
    for ids, skip, text in _UNIGRAM_DECODE:
        assert decode(ids, skip=skip) == text, ids


@pytest.mark.parametrize(("change", "reason"), [
    (lambda t: t["model"].update(unk_id=None), "Unigram without unk_id"),
    (lambda t: t["model"].update(unk_id=18), "Unigram unk_id not in the vocabulary"),
    (lambda t: t["model"].update(unk_id=-1), "Unigram unk_id not in the vocabulary"),
    (lambda t: t["model"].update(vocab=[], unk_id=0), "Unigram unk_id not in the vocabulary"),
    (lambda t: t["model"]["vocab"].append(["zz", float("-inf")]), "Unigram score not finite"),
    (lambda t: t["model"]["vocab"].append(["zz", float("nan")]), "Unigram score not finite"),
    (lambda t: t["model"]["vocab"].append(["a", -1.0]), "Unigram with a token twice"),
    (lambda t: t.update(pre_tokenizer={"type": "ByteLevel", "add_prefix_space": False}),
     "Unigram with a ByteLevel pre-tokenizer"),
    (lambda t: t.update(normalizer={"type": "BertNormalizer"}),
     "Unigram with normalizer .*BertNormalizer"),
    (lambda t: t.update(normalizer={"type": "Prepend", "prepend": "_"}),
     "pre-tokenizer splits with normalizer Replace / Prepend"),
])
def test_unigram_unsupported(change, reason):
    tokenizer = _unigram()
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)


def _unigram_replace(normalizer, added=False):
    """_unigram (byte fallback) without a pre-tokenizer, with U+2581 tokens,
    *normalizer*; *added*: " c" a normalized added token (id 22)."""
    tokenizer = _unigram(True)
    tokenizer["pre_tokenizer"] = None
    tokenizer["model"]["vocab"] += [["\u2581", -1.0], ["\u2581a", -1.5], ["\u2581ab", -2.0],
                                    ["b\u2581", -2.2]]
    if added:
        tokenizer["added_tokens"].append({
            "id": 22, "content": " c", "single_word": False, "lstrip": False,
            "rstrip": False, "normalized": True, "special": False})
    tokenizer["normalizer"] = normalizer
    return tokenizer


_PREPEND_REPLACE = {"type": "Sequence", "normalizers": [
    {"type": "Prepend", "prepend": "\u2581"},
    {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}]}

# A replacement of 6 bytes for 1, a prefix of 2 bytes.
_GROW = {"type": "Sequence", "normalizers": [
    {"type": "Replace", "pattern": {"String": "a"}, "content": "\u4e2d\u4e2d"},
    {"type": "Prepend", "prepend": "xx"}]}

# Recorded from tokenizers 0.23.3 (encode without special tokens): the
# normalizer runs on each part between the added tokens, Prepend only on a
# non-empty one; a normalized added token matches the normalized text by
# its normalized content (" c": "\u2581\u2581c").
_UNIGRAM_REPLACE = [
    (_PREPEND_REPLACE, False, {
        '': [], ' ': [18, 18], 'ab': [20], 'a b': [19, 18, 2], 'ab c': [20, 18, 5],
        ' ab': [18, 20], 'ab ': [20, 18], '<s>ab': [15, 20], 'a<s>b': [19, 15, 18, 2],
        '<s>': [15], '<s> a': [15, 18, 19], 'a<s>': [19, 15], 'x\u00e9a b': [18, 10, 8, 18, 2],
        'q a': [18, 0, 19], '\u2581a': [18, 19], 'a\u2581\u2581b': [19, 18, 18, 2],
        '  ': [18, 18, 18], '<s><s>a': [15, 15, 19]}),
    ({"type": "Replace", "pattern": {"String": " "}, "content": "xx"}, False, {
        '': [], ' ': [11], 'ab': [3], 'a b': [1, 11, 2], 'ab c': [3, 11, 5], ' ab': [11, 3],
        'ab ': [3, 11], '<s>ab': [15, 3], 'a<s>b': [1, 15, 2], '<s> a': [15, 11, 1],
        'x\u00e9a b': [10, 8, 11, 2], 'q a': [0, 11, 1], '\u2581a': [19],
        'a\u2581\u2581b': [1, 18, 18, 2], '  ': [11, 11], '<s><s>a': [15, 15, 1]}),
    (_PREPEND_REPLACE, True, {
        '': [], ' c': [22], 'a c': [19, 18, 5], 'a cb': [19, 18, 5, 2], ' c c': [22, 18, 5],
        'ac': [19, 5], 'c': [18, 5], '<s> c': [15, 22], 'a  c': [19, 22],
        ' c<s> c': [22, 15, 22]}),
    ({"type": "Prepend", "prepend": "\u2581"}, False, {
        '': [], ' ': [18, 0], 'ab': [20], 'a b': [19, 0, 2], '<s>ab': [15, 20],
        'a<s>b': [19, 15, 18, 2], '<s>': [15], '\u2581a': [18, 19], 'q': [18, 0]}),
    (_GROW, False, {
        'a': [11, 9, 9], 'aaa': [11, 9, 9, 9, 9, 9, 9], 'b<s>a': [11, 2, 15, 11, 9, 9],
        'x': [10, 11]}),
]


@pytest.mark.parametrize("case", range(len(_UNIGRAM_REPLACE)))
def test_unigram_replace_prepend(encoder, case):
    normalizer, added, expected = _UNIGRAM_REPLACE[case]
    encode = encoder(_unigram_replace(normalizer, added))
    for text, ids in expected.items():
        assert encode(text) == ids, text


def test_char_bpe_replace_normalized_added(encoder):
    """BPE over characters with Replace / Prepend and normalized added
    tokens (HuggingFaceH4/tiny-random-LlamaForCausalLM): as ``tokenizers``,
    the normalizer runs on each part between the non-normalized added
    tokens, a normalized one matches the normalized text by its normalized
    content ("<s>": "\u2581<s>"); cap >= the documented bound suffices."""
    tokenizers = pytest.importorskip("tokenizers")
    texts = ["<s>hi", "a <s> b", f"{_SP}<s>x", "hi</s>", "<unk>", " <s>", "<s><s>", "x<s>",
             "a  b", "", " ", "</s> <s>", "<s> c", " c c", "a c", "ab c<s>", "\u00e9 <s>\u4e2d",
             "  <s>  ", "<s>"]
    merges = ("a b", f"{_SP} a", f"{_SP} <", "< s")
    for normalizer in (_PHI3_NORM, _replace(" ", _SP), {"type": "Prepend", "prepend": _SP},
                       {"type": "Sequence", "normalizers": [
                           _replace("a", "\u4e2d\u4e2d"), {"type": "Prepend", "prepend": "xx"}]}):
        for fallback in (False, True):
            tokenizer = _char_tokenizer(
                ["a", "b", "c", "h", "i", "x", "<", ">", "s", "/", _SP], merges,
                normalizer=normalizer, unk=True, fallback=fallback,
                added=[("<s>", {"normalized": True, "special": True}),
                       ("</s>", {"normalized": False, "special": True}),
                       (" c", {"normalized": True})])
            ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
            found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
            assert found
            per_byte = int(found.group(1))
            encode = encoder(tokenizer)
            for text in texts:
                want = ref.encode(text, add_special_tokens=False).ids
                assert encode(text) == want, (normalizer, fallback, text)
                n = len(text.encode("utf-8"))
                assert encode(text, cap=per_byte * n) == want, (normalizer, text)


def test_unigram_replace_decode_added(decoder):
    # Recorded from tokenizers 0.23.3: a normalized added token decodes to
    # its normalized content (" c": "\u2581\u2581c").
    decode = decoder(_unigram_replace(_PREPEND_REPLACE, True))
    assert decode([22, 1, 22], skip=False) == "\u2581\u2581c a \u2581\u2581c"
    assert decode([15, 22]) == "\u2581\u2581c"
    # Special too: not dropped (tokenizers asks by its content, " c").
    tokenizer = _unigram_replace(_PREPEND_REPLACE, True)
    tokenizer["added_tokens"][-1]["special"] = True
    assert decoder(tokenizer)([22, 1, 22]) == "\u2581\u2581c a \u2581\u2581c"


def test_unigram_replace_cap(encoder):
    # The bound holds for the most growing text: one byte between added
    # tokens (its prefix too), each byte replaced by the longest string.
    tokenizer = _unigram_replace(_GROW)
    found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
    assert found
    per_byte = int(found.group(1))
    flags = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    encode = encoder(tokenizer, flags)
    for text in ("a", "aaa", "a<s>a<s>a", "b<s>a"):
        assert isinstance(encode(text, cap=per_byte * len(text.encode())), list), text
    assert encode("aaa", cap=3) == -1
    rnd = random.Random(2)
    pieces = [b"a", b"b", b"x", b"<s>", b" ", b"\xc3\xa9", b"\xc3", b"\xff", b"\xe2\x96\x81"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) for _ in range(rnd.randrange(12)))
        assert isinstance(encode(text, cap=per_byte * len(text)), list), text


def _rx(regex, content):
    return {"type": "Replace", "pattern": {"Regex": regex}, "content": content}


def _nseq(*normalizers):
    return {"type": "Sequence", "normalizers": list(normalizers)}


# llm-jp-4: "\u2581" at the start of a part (Oniguruma's ^ is also after a
# "\n"), then for each space.
_LLMJP = _nseq(_rx(r"(?<!\n)^", "\u2581"), _rx(" ", "\u2581"))

# Recorded from tokenizers 0.23.3 (encode without special tokens): Replace
# of a regex replaces each match of Oniguruma's find_iter (an empty match
# right at the end of the last match skipped), an empty part stays empty;
# the replacement can be empty, a later Replace / Prepend sees the result.
_UNIGRAM_REGEX = [
    (_LLMJP, {
        '': [], ' ': [18, 18], 'ab': [20], 'a b': [19, 18, 2], '\n': [18, 0],
        'a\nb': [19, 0, 2], '\nab': [18, 0, 3], 'ab\n': [20, 0], '<s>ab': [15, 20],
        'a<s>b': [19, 15, 18, 2], '<s>': [15], 'a<s>\nb': [19, 15, 18, 0, 2],
        '\u2581a': [18, 19], 'x\u00e9 a': [18, 10, 7, 19]}),
    (_rx("b*", "\u2581"), {
        '': [], 'abba': [19, 19, 18], 'a': [19, 18], 'b': [18],
        'xb\u00e9': [18, 10, 18, 7, 18], '<s>b': [15, 18]}),
    (_nseq(_rx("[ab]+", ""), {"type": "Prepend", "prepend": "\u2581"}), {
        '': [], 'ab': [], 'abc': [18, 5], 'cab': [18, 5], 'a<s>c': [15, 18, 5],
        'ba ba': [18, 0]}),
    (_nseq(_rx("a|ab", "x"), {"type": "Replace", "pattern": {"String": "x"},
                             "content": "\u2581"}), {
        'abab': [18, 21, 2], 'aab': [18, 18, 2], 'b': [2]}),
    (_rx("\u00e9+", "\u2581a"), {
        '\u00e9': [19], 'b\u00e9\u00e9c': [2, 19, 5], '\u00e9a\u00e9': [19, 1, 19]}),
]


@pytest.mark.parametrize("case", range(len(_UNIGRAM_REGEX)))
def test_unigram_replace_regex(encoder, case):
    normalizer, expected = _UNIGRAM_REGEX[case]
    encode = encoder(_unigram_replace(normalizer))
    for text, ids in expected.items():
        assert encode(text) == ids, text


# Recorded from tokenizers 0.23.3: the normalizer runs before the
# pre-tokenizer (Split, Metaspace with split, WhitespaceSplit).
_REGEX_PRE = [
    ({"type": "Split", "pattern": {"String": "b"}, "behavior": "Isolated", "invert": False}, {
        'a b': [19, 18, 2], 'ab ba': [19, 2, 18, 2, 1], ' a\nb': [18, 19, 0, 2],
        '\nab': [18, 0, 1, 2], 'a<s>b b': [19, 15, 18, 2, 18, 2],
        'x\u00e9 ab': [18, 10, 7, 19, 2]}),
    ({"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always",
      "split": True}, {
        'a b': [19, 18, 2], 'ab ba': [20, 18, 17], ' a\nb': [18, 19, 0, 2], '\nab': [18, 0, 3],
        'a<s>b b': [19, 15, 18, 2, 18, 2], 'x\u00e9 ab': [18, 10, 7, 20]}),
    ({"type": "WhitespaceSplit"}, {
        'a b': [19, 18, 2], 'ab ba': [20, 18, 17], ' a\nb': [18, 19, 2], '\nab': [18, 3],
        'a<s>b b': [19, 15, 18, 21, 2], 'x\u00e9 ab': [18, 10, 7, 20]}),
]


@pytest.mark.parametrize("case", range(len(_REGEX_PRE)))
def test_unigram_replace_regex_pre_tokenizer(encoder, case):
    pre, expected = _REGEX_PRE[case]
    tokenizer = _unigram_replace(_LLMJP)
    tokenizer["pre_tokenizer"] = pre
    encode = encoder(tokenizer)
    for text, ids in expected.items():
        assert encode(text) == ids, text


def _rs(src, dst):
    return {"type": "Replace", "pattern": {"String": src}, "content": dst}


def test_unigram_replace_string(encoder):
    """A Replace of a string other than one character, or by nothing
    (xlnet: "``" and "''" by '"'): the leftmost matches, not overlapping, as
    a Replace of the string as a regex; also of regex metacharacters."""
    tokenizers = pytest.importorskip("tokenizers")
    texts = ["", "ab", "aaa", "aaaa", "``ab''", "a``b`'c''", "a.*b", ".*.*", "a+b\\c",
             "(?x)[y]{2}|z^$", "a b ab", "<s>ab<s>", "a<s>a", "\u00e9a\u00e9\u00e9", "\n\n",
             "x\u00e9 ab ba"]
    for normalizer in (_nseq(_rs("``", '"'), _rs("''", '"')), _rs("aa", "b"),
                       _rs("ab", ""), _rs("a", ""), _rs(".*", "\u2581"),
                       _nseq(_rs("a+b\\", "x"), _rs("(?x)[y]{2}|z^$", "ab")),
                       _rs("\u00e9\u00e9", "\u2581a"), _rs("\n", ""),
                       _nseq(_rs("ab", "ba"), _rx("b+", "\u2581"), _rs("a\u2581", "x"))):
        tokenizer = _unigram_replace(normalizer)
        ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
        encode = encoder(tokenizer)
        for text in texts:
            assert encode(text) == ref.encode(text, add_special_tokens=False).ids, (
                normalizer, text)


def test_unigram_nfc(encoder):
    """Unigram with NFC / NFKC, alone or in a Sequence with Replace /
    Prepend / Replace of a regex: the normalizers run in their order (a
    stage each), also on a normalized added token's content (" c"); cap >=
    the documented bound suffices."""
    tokenizers = pytest.importorskip("tokenizers")
    texts = ["", "ab", "e\u0301a", "\u00e9 b", "\ufb01 \u00bd", "\uac00\u1100\u1161",
             "a\u0301\u0323", " c", "a c<s> c", "\uff41\uff42 \uff43", "x\ufdfa",
             "\u212b\u0301", "<s>e\u0301<s>", "\u2581a  b"]
    nf = [{"type": "NFC"}, {"type": "NFKC"}]
    for normalizer in (*nf, _nseq(*nf), _nseq(nf[1], *_PREPEND_REPLACE["normalizers"]),
                       _nseq({"type": "Prepend", "prepend": "\u2581"}, _rs("a", "e\u0301"),
                             nf[0]),
                       _nseq(_rs("ab", "e\u0301"), nf[1], _rs(" ", "\u2581")),
                       _nseq(_rx("b+", "\u2581"), nf[1]), _nseq(nf[0], _rx("\u00e9", "a"))):
        for added in (False, True):
            tokenizer = _unigram_replace(normalizer, added)
            ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
            try:
                code = generate(tokenizer)
            except UnsupportedError as e:  # (Replace of a regex: no normalized added tokens)
                assert added and "regex" in str(e), (normalizer, e)
                continue
            found = re.search(r"cap >= (\d+) \* len always suffices", code)
            assert found
            per_byte = int(found.group(1))
            encode = encoder(tokenizer)
            for text in texts:
                want = ref.encode(text, add_special_tokens=False).ids
                assert encode(text) == want, (normalizer, added, text)
                cap = min(per_byte * len(text.encode("utf-8")), 4096)
                assert encode(text, cap=cap) == want, (normalizer, added, text)


def test_unigram_nfc_after_map_split(encoder):
    """A Split at a string the map replaces never matches, unless NFC /
    NFKC after the map makes its first character again (U+00A0: ' ')."""
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = _unigram(True)
    tokenizer["model"]["vocab"] += [["\u2581", -1.0], ["a\u2581b", -1.5], ["a b", -1.5]]
    tokenizer["normalizer"] = _nseq({"type": "NFKC"}, _rs(" ", "\u2581"))
    ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
    encode = encoder(tokenizer)
    for text in ["a\u00a0b", "a b", "a\u2002b c"]:
        assert encode(text) == ref.encode(text, add_special_tokens=False).ids, text
    for form in ("NFKC", "NFC"):
        tokenizer["normalizer"] = _nseq(_rs(" ", "\u2581"), {"type": form})
        with pytest.raises(UnsupportedError,
                           match="pre-tokenizer splits with normalizer Replace / Prepend"):
            generate(tokenizer)


@pytest.mark.parametrize(("normalizer", "added", "reason"), [
    # A regex scans the text: not after a Replace of a string or a Prepend.
    (_nseq({"type": "Prepend", "prepend": "x"}, _rx("a", "b")), False,
     "normalizer Replace of a regex after Replace / Prepend"),
    (_nseq({"type": "Replace", "pattern": {"String": "a"}, "content": "b"}, _rx("a", "b")),
     False, "normalizer Replace of a regex after Replace / Prepend"),
    # The content of a normalized added token: the regex not run here.
    (_LLMJP, True, "normalized added tokens with normalizer Replace of a regex"),
    # A string as a regex: the same, named as what it is.
    (_nseq(_rs(" ", "\u2581"), _rs("''", '"')), False,
     "normalizer Replace of a string or by nothing after Replace / Prepend"),
    (_nseq({"type": "Prepend", "prepend": "x"}, _rs("a", "")), False,
     "normalizer Replace of a string or by nothing after Replace / Prepend"),
    (_rs("", "x"), False, "normalizer Replace of an empty string"),
    # One map stage, one NFC stage (their tables).
    (_nseq(_rs("a", "b"), {"type": "NFC"}, _rs("c", "d")), False,
     "normalizer Replace / Prepend apart"),
    (_nseq({"type": "NFC"}, _rs("ab", "b"), {"type": "NFKC"}), False,
     "normalizer NFC / NFKC / NFD / NFKD twice, apart"),
    ({"type": "Replace", "pattern": {}, "content": "x"}, False,
     "normalizer Replace of no string or regex"),
    # One StripAccents stage (its table).
    (_nseq({"type": "StripAccents"}, {"type": "NFD"}, {"type": "StripAccents"}), False,
     "normalizer StripAccents twice, apart"),
])
def test_unigram_replace_regex_unsupported(normalizer, added, reason):
    with pytest.raises(UnsupportedError, match=reason):
        generate(_unigram_replace(normalizer, added))


def test_replace_regex_not_unigram():
    # BPE over characters: its word function has Replace of a string only.
    tokenizer = _unigram_replace(_LLMJP)
    tokenizer["model"] = {"type": "BPE", "vocab": {"a": 0, "b": 1, "<s>": 15},
                          "merges": [], "byte_fallback": False}
    with pytest.raises(UnsupportedError, match="normalizer Replace of a regex"):
        generate(tokenizer)


@pytest.mark.parametrize("normalizer", [_LLMJP, _rx("b*", "\u4e2d\u4e2d"), _rx("a", ""),
                                        _rx("[ab]|\\n", "\u4e2d\u4e2d")])
def test_unigram_replace_regex_cap(encoder, normalizer):
    # The bound holds for the most growing texts: an empty match at each
    # character and at the end, or each byte replaced (a regex that cannot
    # match the empty string).
    tokenizer = _unigram_replace(normalizer)
    found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
    assert found
    per_byte = int(found.group(1))
    flags = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    encode = encoder(tokenizer, flags)
    for text in ("a", "aaa", "a<s>a<s>a", "b<s>a", " ", "\n\n"):
        assert isinstance(encode(text, cap=per_byte * len(text.encode())), list), text
    assert encode("xyz", cap=1) == -1
    rnd = random.Random(3)
    pieces = [b"a", b"b", b"x", b"<s>", b" ", b"\n", b"\xc3\xa9", b"\xc3", b"\xff",
              b"\xe2\x96\x81"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) for _ in range(rnd.randrange(12)))
        assert isinstance(encode(text, cap=per_byte * len(text)), list), text



# llm-jp-4's decoder.
_LLMJP_DEC = {"type": "Sequence", "decoders": [
    {"type": "ByteFallback"}, _rx("\u2581", " "), {"type": "Fuse"}, _rx(r"(?<!\n)^ ", "")]}

# Recorded from tokenizers 0.23.3 (ids of _unigram_replace and <0xE2>
# <0x96> <0x81> "\n" "\u2581\n" "\u2581\u2581", 22-27): the Replace after
# ByteFallback also rewrites a run's text (its bytes "\u2581"); the one
# after Fuse removes a " " at the start of the text only.
_LLMJP_DECODE = [
    ([18, 1], 'a', 'a'), ([19, 2], 'ab', 'ab'), ([1, 18, 2], 'a b', 'a b'),
    ([22, 23, 24, 1], 'a', 'a'), ([12, 22, 23, 24], 'A ', 'A '),
    ([22, 23], '\ufffd\ufffd', '\ufffd\ufffd'), ([22, 23, 24], '', ''),
    ([25, 19], '\n a', '\n a'), ([26, 1], '\na', '\na'), ([27, 1], ' a', ' a'),
    ([15, 19], 'a', '<s> a'), ([15, 18, 18], ' ', '<s>  '), ([13, 14, 19], '\u00e9 a', '\u00e9 a'),
    ([13, 19], '\ufffd a', '\ufffd a'), ([18], '', ''), ([], '', ''),
    ([25, 18, 1], '\n a', '\n a'), ([1, 25, 18, 2], 'a\n b', 'a\n b'),
]


def test_decoder_replace_regex(decoder):
    tokenizer = _unigram_replace(_LLMJP)
    tokenizer["model"]["vocab"] += [["<0xE2>", -9.0], ["<0x96>", -9.0], ["<0x81>", -9.0],
                                    ["\n", -1.0], ["\u2581\n", -1.0], ["\u2581\u2581", -1.0]]
    tokenizer["decoder"] = _LLMJP_DEC
    decode = decoder(tokenizer)
    for ids, skipped, kept in _LLMJP_DECODE:
        assert decode(ids) == skipped, ids
        assert decode(ids, skip=False) == kept, ids


def test_decoder_replace_after_byte_fallback_empty(decoder):
    # Recorded from tokenizers 0.23.3: Replaces after ByteFallback in turn
    # ("\u00e9" by "?", then "?" by nothing), also of a run's text.
    tokenizer = _unigram_replace(_LLMJP)
    tokenizer["model"]["vocab"] += [["<0xE2>", -9.0], ["<0x96>", -9.0], ["<0x81>", -9.0],
                                    ["\n", -1.0], ["\u2581\n", -1.0], ["\u2581\u2581", -1.0],
                                    ["?\u00e9", -1.0]]
    tokenizer["decoder"] = {"type": "Sequence", "decoders": [
        {"type": "ByteFallback"}, _replace("\u00e9", "?"), _replace("\u2581", ""),
        _replace("?", ""), {"type": "Fuse"}]}
    decode = decoder(tokenizer)
    for ids, text in [([18, 1], "a"), ([22, 23, 24, 1], "a"), ([22, 23], "\ufffd\ufffd"),
                      ([13, 19], "\ufffda"), ([28, 1], "a"), ([12, 22, 23, 24, 2], "Ab"),
                      ([15, 26], "<s>\n"), ([13, 14, 1], "a"), ([7, 2], "b")]:
        assert decode(ids, skip=False) == text, ids


def test_decoder_replace_start_a(decoder):
    # Recorded from tokenizers 0.23.3: \A, as (?<!\n)^, matches only at the
    # start of the text.
    tokenizer = _unigram_replace(_LLMJP)
    tokenizer["model"]["vocab"] += [["\n", -1.0], ["\u2581\n", -1.0]]
    tokenizer["decoder"] = {"type": "Sequence", "decoders": [
        _rx("\u2581", " "), {"type": "Fuse"}, _rx(r"\A ", "")]}
    decode = decoder(tokenizer)
    for ids, skipped, kept in [([18, 1], "a", "a"), ([18, 18, 1], " a", " a"),
                               ([22, 18, 1], "\n a", "\n a"), ([23, 1], "\na", "\na"),
                               ([15, 18, 1], "a", "<s> a")]:
        assert decode(ids) == skipped, ids
        assert decode(ids, skip=False) == kept, ids


@pytest.mark.parametrize("regex", [r"\X", r"\K"])
def test_decoder_replace_regex_unparsed(regex):
    # tokenizers (Oniguruma) reads them, emx-regex-cgen's parser does not.
    tokenizer = _unigram_replace(_LLMJP)
    for decoder in (_rx(regex, ""), {"type": "Sequence", "decoders": [
            {"type": "Fuse"}, _rx(regex, "")]}):
        tokenizer["decoder"] = decoder
        with pytest.raises(UnsupportedError, match="decoder Replace"):
            generate(tokenizer)

# --- WhitespaceSplit --------------------------------------------------------

# Recorded from tokenizers 0.23.3: white space (Rust's char::is_whitespace)
# removed; after ByteLevel nothing is white space (a no-op).
_WS_UNIGRAM = {
    'a b': [1, 2], 'ab\tc\nx': [3, 5, 10], 'a\u3000b\xa0c\u2028x\x85b': [1, 2, 5, 10, 2],
    '  ab  ': [3], 'a\u200bb': [1, 0, 2], '': [], ' \t ': [], 'abc\u1680x': [1, 6, 10],
}
_WS_BPE = {
    'a b': [97, 98], 'ab\tc\nx': [256, 99, 120],
    'a\u3000b\xa0c\u2028x\x85b': [97, 98, 99, 120, 98], '  ab  ': [256],
    'a\u200bb': [97, 226, 128, 139, 98], '': [], ' \t ': [], 'abc\u1680x': [256, 99, 120],
}
_WS_AFTER = {
    'a b': [97, 32, 98], 'ab\tc\nx': [256, 9, 99, 10, 120],
    'a\u3000b\xa0c\u2028x\x85b': [97, 227, 128, 128, 98, 194, 160, 99, 226, 128, 168,
                                  120, 194, 133, 98],
    '  ab  ': [32, 32, 256, 32, 32], 'a\u200bb': [97, 226, 128, 139, 98], '': [],
    ' \t ': [32, 9, 32], 'abc\u1680x': [256, 99, 225, 154, 128, 120],
}


@pytest.mark.parametrize("case", ["unigram", "bpe", "after"])
def test_whitespace_split(encoder, case):
    ws = {"type": "WhitespaceSplit"}
    if case == "unigram":
        tokenizer, expected = {**_unigram(), "pre_tokenizer": ws}, _WS_UNIGRAM
    else:
        tokenizer = _tokenizer(["a b"])
        tokenizer["pre_tokenizer"] = (_seq(ws, _byte_level()) if case == "bpe"
                                      else _seq(_byte_level(True), ws))
        expected = _WS_BPE if case == "bpe" else _WS_AFTER
    encode = encoder(tokenizer)
    for text, ids in expected.items():
        assert encode(text) == ids, text


# --- Metaspace with split (Unigram) ----------------------------------------


def _ms(**kw):
    return {"type": "Metaspace", "replacement": _SP, **kw}


_MS_PRE = {
    "t5": {"type": "Sequence", "pretokenizers": [
        {"type": "WhitespaceSplit"}, _ms(str_rep=_SP, add_prefix_space=True)]},
    "always": _ms(prepend_scheme="always", split=True),
    "never": _ms(prepend_scheme="never", split=True),
    "under": {"type": "Metaspace", "replacement": "_", "prepend_scheme": "always", "split": True},
}


def _ms_unigram(pre):
    """Unigram with byte fallback, the pieces of the replacement, and *pre*."""
    tokenizer = _unigram(True)
    tokenizer["model"]["vocab"] += [[_SP, -1.0], [_SP + "a", -1.5], [_SP + "ab", -2.0],
                                    ["_", -1.0], ["_b", -1.25]]
    tokenizer["pre_tokenizer"] = _MS_PRE[pre]
    return tokenizer


# Recorded from tokenizers 0.23.3: spaces become the replacement, cut in
# front of every replacement (merged with the next part), the replacement in
# front of a segment not starting with it (always; t5: add_prefix_space).
_MS_ENCODE = {
    "t5": {
        'ab': [20], 'a b': [19, 18, 2], ' ab': [20], 'a  b': [19, 18, 2], 'ab ': [20],
        '\u2581ab': [20], 'a\u2581b': [19, 18, 2], 'a\u2581\u2581b': [19, 18, 18, 2],
        'a\tb c': [19, 18, 2, 18, 5], '': [], ' ': [], 'q a': [18, 0, 19],
        '<s>ab b': [15, 20, 18, 2], 'ab<s> b': [20, 15, 18, 2], '_b a_b': [18, 22, 19, 22],
        '\xe9 x': [18, 7, 18, 10], 'a\u3000b': [19, 18, 2],
    },
    "always": {
        'ab': [20], 'a b': [19, 18, 2], ' ab': [20], 'a  b': [19, 18, 18, 2], 'ab ': [20, 18],
        '\u2581ab': [20], 'a\u2581b': [19, 18, 2], 'a\u2581\u2581b': [19, 18, 18, 2],
        'a\tb c': [19, 0, 2, 18, 5], '': [], ' ': [18], 'q a': [18, 0, 19],
        '<s>ab b': [15, 20, 18, 2], 'ab<s> b': [20, 15, 18, 2], '_b a_b': [18, 22, 19, 22],
        '\xe9 x': [18, 7, 18, 10], 'a\u3000b': [19, 0, 2],
    },
    "never": {
        'ab': [3], 'a b': [1, 18, 2], ' ab': [20], 'a  b': [1, 18, 18, 2], 'ab ': [3, 18],
        '\u2581ab': [20], 'a\u2581b': [1, 18, 2], 'a\u2581\u2581b': [1, 18, 18, 2],
        'a\tb c': [1, 0, 2, 18, 5], '': [], ' ': [18], 'q a': [0, 19],
        '<s>ab b': [15, 3, 18, 2], 'ab<s> b': [3, 15, 18, 2], '_b a_b': [22, 19, 22],
        '\xe9 x': [7, 18, 10], 'a\u3000b': [1, 0, 2],
    },
    "under": {
        'ab': [21, 3], 'a b': [21, 1, 22], ' ab': [21, 3], 'a  b': [21, 1, 21, 22],
        'ab ': [21, 3, 21], '\u2581ab': [21, 20], 'a\u2581b': [21, 1, 18, 2],
        'a\u2581\u2581b': [21, 1, 18, 18, 2], 'a\tb c': [21, 1, 0, 2, 21, 5], '': [],
        ' ': [21], 'q a': [21, 0, 21, 1], '<s>ab b': [15, 21, 3, 22],
        'ab<s> b': [21, 3, 15, 22], '_b a_b': [22, 21, 1, 22], '\xe9 x': [21, 7, 21, 10],
        'a\u3000b': [21, 1, 0, 2],
    },
}


@pytest.mark.parametrize("pre", list(_MS_PRE))
def test_metaspace_split(encoder, pre):
    encode = encoder(_ms_unigram(pre))
    for text, ids in _MS_ENCODE[pre].items():
        assert encode(text) == ids, text


@pytest.mark.parametrize("pre", ["t5", "under"])
def test_metaspace_split_cap(encoder, pre):
    tokenizer = _ms_unigram(pre)
    found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
    assert found
    per_byte = int(found.group(1))
    encode = encoder(tokenizer)
    for text in ["a", "a b a b", "q q q", "A A", "\u00e8 A"]:
        assert encode(text, cap=per_byte * len(text.encode())) != -1, text
    assert encode("a b", cap=2) == -1


def test_metaspace_split_invalid_utf8(encoder):
    """Any bytes are safe; a broken replacement is no delimiter."""
    encode = encoder(_ms_unigram("always"), ["-g", "-fsanitize=address,undefined",
                                             "-fno-sanitize-recover=all"])
    assert encode(b"a\xe2\x96b \xe2\x96\x81\xe2") == [19, 0, 2, 18, 18, 0]
    assert encode(b"a\xe2\x96") == [19, 0]  # a cut replacement at the end
    # Recorded from tokenizers 0.23.3: the replacement after a space, alone,
    # at the end.
    for text, ids in [("a \u2581b", [19, 18, 18, 2]), ("\u2581", [18]), ("a\u2581", [19, 18]),
                      (" \u2581 ", [18, 18, 18])]:
        assert encode(text) == ids, text
    rnd = random.Random(1)
    pieces = [b"a", b"b", b" ", b"\xe2\x96\x81", b"\xe2", b"\x96", b"\x81", b"_", b"A",
              b"\xc3\xa9", b"\xff", b"<s>"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


@pytest.mark.parametrize(("change", "reason"), [
    (lambda t: t.update(pre_tokenizer=_ms(prepend_scheme="first", split=True)),
     "Metaspace prepend_scheme first with split"),
    (lambda t: t.update(pre_tokenizer={"type": "Sequence", "pretokenizers": [
        _ms(split=True), {"type": "WhitespaceSplit"}]}), "Metaspace before other"),
    (lambda t: t.update(pre_tokenizer=_ms(split=False)), "Unigram with Metaspace without split"),
])
def test_metaspace_split_unsupported(change, reason):
    tokenizer = _ms_unigram("t5")
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)


# --- Metaspace decoder -------------------------------------------------------

_MD_DEC = {
    "t5": {"type": "Metaspace", "replacement": _SP, "str_rep": _SP, "add_prefix_space": True},
    "never": {"type": "Metaspace", "replacement": _SP, "prepend_scheme": "never", "split": True},
    "first": {"type": "Metaspace", "replacement": _SP, "prepend_scheme": "first",
               "split": False},
}


def _md_unigram(dec):
    """t5's form with the decoder Metaspace; tokens x\u2581y (23),
    \u2581\u2581 (24) and the added "do not" (25)."""
    tokenizer = _ms_unigram("t5")
    vocab = tokenizer["model"]["vocab"]
    vocab += [["x" + _SP + "y", -5.0], [_SP + _SP, -5.0], ["do not", -5.0]]
    tokenizer["added_tokens"].append({"id": 25, "content": "do not", "single_word": False,
                                      "lstrip": False, "rstrip": False, "normalized": False,
                                      "special": False})
    tokenizer["decoder"] = _MD_DEC[dec]
    return tokenizer


# Recorded from tokenizers 0.23.3: ids, text without and with the special
# tokens.  The replacement becomes " "; in the first token (unless
# prepend_scheme never) every replacement is dropped.
_MD_DECODE = {
    "t5": [
        ([20, 18, 2], 'ab b', 'ab b'),
        ([15, 20, 19], 'ab a', '<s> ab a'),
        ([23, 20], 'xy ab', 'xy ab'),
        ([24, 1, 18], 'a ', 'a '),
        ([1, 23, 18, 1], 'ax y a', 'ax y a'),
        ([18], '', ''),
        ([15, 18, 2], 'b', '<s> b'),
        ([12, 13, 14, 18], '<0x41><0xC3><0xA9> ', '<0x41><0xC3><0xA9> '),
        ([25, 18, 20], 'do not  ab', 'do not  ab'),
        ([20, 25], 'abdo not', 'abdo not'),
    ],
    "never": [
        ([20, 18, 2], ' ab b', ' ab b'),
        ([15, 20, 19], ' ab a', '<s> ab a'),
        ([23, 20], 'x y ab', 'x y ab'),
        ([24, 1, 18], '  a ', '  a '),
        ([1, 23, 18, 1], 'ax y a', 'ax y a'),
        ([18], ' ', ' '),
        ([15, 18, 2], ' b', '<s> b'),
        ([12, 13, 14, 18], '<0x41><0xC3><0xA9> ', '<0x41><0xC3><0xA9> '),
        ([25, 18, 20], 'do not  ab', 'do not  ab'),
        ([20, 25], ' abdo not', ' abdo not'),
    ],
    "first": [
        ([20, 18, 2], 'ab b', 'ab b'),
        ([15, 20, 19], 'ab a', '<s> ab a'),
        ([23, 20], 'xy ab', 'xy ab'),
        ([24, 1, 18], 'a ', 'a '),
        ([1, 23, 18, 1], 'ax y a', 'ax y a'),
        ([18], '', ''),
        ([15, 18, 2], 'b', '<s> b'),
        ([12, 13, 14, 18], '<0x41><0xC3><0xA9> ', '<0x41><0xC3><0xA9> '),
        ([25, 18, 20], 'do not  ab', 'do not  ab'),
        ([20, 25], 'abdo not', 'abdo not'),
    ],
}


@pytest.mark.parametrize("dec", list(_MD_DEC))
def test_metaspace_decoder(decoder, dec):
    decode = decoder(_md_unigram(dec))
    for ids, skipped, kept in _MD_DECODE[dec]:
        assert decode(ids, skip=True) == skipped, ids
        assert decode(ids, skip=False) == kept, ids


@pytest.mark.parametrize("dec", ["t5", "never"])
def test_metaspace_decoder_space_and_replacement(decoder, dec):
    # A token with a space and the replacement: the first token drops only
    # the replacement.  Recorded from tokenizers 0.23.3.
    tokenizer = _md_unigram(dec)
    tokenizer["model"]["vocab"].append(["a " + _SP + "b", -5.0])
    decode = decoder(tokenizer)
    expected = {"t5": ["a b ", "a  b", "a b"], "never": ["a  b ", " a  b", "a  b"]}[dec]
    for ids, text in zip([[26, 18], [18, 26], [26]], expected):
        assert decode(ids) == text, ids


# --- Precompiled -------------------------------------------------------------


def _pc(tokenizer, added_id=None):
    """*tokenizer* with the normalizer Precompiled of the charsmap of
    tests/test_precompiled.py and (with *added_id*) the normalized added
    token "\uff58\uff58" (normalized "xx")."""
    tokenizer = {**tokenizer, "normalizer": {"type": "Precompiled",
                                             "precompiled_charsmap": charsmap(PC_MAP)}}
    if added_id is not None:
        tokenizer["added_tokens"] = [*tokenizer["added_tokens"], {
            "id": added_id, "content": "\uff58\uff58", "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": True, "special": False}]
    return tokenizer
_PC_ENCODE = {
    'unigram': {
        '\uff21': [0], '\uff21b': [0, 2], 'a\xa0b': [1, 2], 'a\xadb': [3], '\xad': [],
        'e\u0301': [7], 'e\u0301a': [8], 'e\u0301\u0301\u0301': [0], 'a\u0307': [2],
        'a\u0307\u0304': [2], 'a\u0307\u0304\u0304': [1, 0], '\ua733': [16], '\ua733b': [1, 3],
        '\u2460\u0301': [5], '\u2460\u0301\u0301': [5, 0], 'xa': [10, 1], 'x\r\nx': [10, 10],
        'x\rx': [10, 10], '\r': [], 'xx': [18], '\uff58\uff58': [18], '\uff58x': [18],
        '<s>\uff58\uff58': [15, 18], '\uff21\u0301b': [0, 2], '': [], '\xa0': [],
        'a b\xa0\xa0ab': [1, 2, 3],
    },
    't5': {
        '\uff21': [18, 12], '\uff21b': [18, 12, 2], 'a\xa0b': [19, 18, 2], 'a\xadb': [20],
        '\xad': [], 'e\u0301': [18, 7], 'e\u0301a': [18, 8], 'e\u0301\u0301\u0301': [18, 0],
        'a\u0307': [18, 2], 'a\u0307\u0304': [18, 2], 'a\u0307\u0304\u0304': [19, 0],
        '\ua733': [19, 1], '\ua733b': [19, 3], '\u2460\u0301': [18, 5],
        '\u2460\u0301\u0301': [18, 5, 0], 'xa': [18, 10, 1], 'x\r\nx': [18, 10, 18, 10],
        'x\rx': [18, 10, 18, 10], '\r': [], 'xx': [23], '\uff58\uff58': [23], '\uff58x': [23],
        '<s>\uff58\uff58': [15, 23], '\uff21\u0301b': [18, 12, 2], '': [], '\xa0': [],
        'a b\xa0\xa0ab': [19, 18, 2, 20],
    },
    'bpe': {
        '\uff21': [65], '\uff21b': [65, 98], 'a\xa0b': [97, 32, 98], 'a\xadb': [256],
        '\xad': [], 'e\u0301': [195, 169], 'e\u0301a': [195, 169, 97],
        'e\u0301\u0301\u0301': [101, 204, 129, 204, 129, 204, 129], 'a\u0307': [98],
        'a\u0307\u0304': [98], 'a\u0307\u0304\u0304': [97, 204, 135, 204, 132, 204, 132],
        '\ua733': [97, 97], '\ua733b': [97, 256], '\u2460\u0301': [99],
        '\u2460\u0301\u0301': [99, 204, 129, 204, 129], 'xa': [120, 97],
        'x\r\nx': [120, 32, 120], 'x\rx': [120, 32, 120], '\r': [32], 'xx': [258],
        '\uff58\uff58': [258], '\uff58x': [258], '<s>\uff58\uff58': [60, 115, 62, 258],
        '\uff21\u0301b': [65, 98], '': [], '\xa0': [32],
        'a b\xa0\xa0ab': [97, 32, 98, 32, 32, 256],
    },
    'wordpiece': {
        '\uff21': [0], '\uff21b': [0], 'a\xa0b': [1, 5], 'a\xadb': [3], '\xad': [],
        'e\u0301': [9], 'e\u0301a': [0], 'e\u0301\u0301\u0301': [0], 'a\u0307': [5],
        'a\u0307\u0304': [5], 'a\u0307\u0304\u0304': [0], '\ua733': [0], '\ua733b': [0],
        '\u2460\u0301': [0], '\u2460\u0301\u0301': [0], 'xa': [0], 'x\r\nx': [14, 14],
        'x\rx': [14, 14], '\r': [], 'xx': [15], '\uff58\uff58': [15], '\uff58x': [15],
        '<s>\uff58\uff58': [0, 0, 0, 15], '\uff21\u0301b': [0], '': [], '\xa0': [],
        'a b\xa0\xa0ab': [1, 5, 3],
    },
}

_PC_TOKENIZERS = {
    "unigram": lambda: _pc(_unigram(), 18),
    "t5": lambda: _pc(_ms_unigram("t5"), 23),
    "bpe": lambda: _pc(_tokenizer(["a b", "x x"]), 258),
    "wordpiece": lambda: _pc(_wordpiece(), 15),
}


@pytest.mark.parametrize("case", list(_PC_TOKENIZERS))
def test_precompiled(encoder, case):
    encode = encoder(_PC_TOKENIZERS[case]())
    for text, ids in _PC_ENCODE[case].items():
        assert encode(text) == ids, text


@pytest.mark.parametrize("case", list(_PC_TOKENIZERS))
def test_precompiled_cap(encoder, case):
    tokenizer = _PC_TOKENIZERS[case]()
    found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
    assert found
    per_byte = int(found.group(1))
    encode = encoder(tokenizer)
    for text in ["\ua733", "\ua733 \ua733", "a\u00a0b", "\uff21\u0301b", "x\r\nx", "q q"]:
        assert encode(text, cap=per_byte * len(text.encode())) != -1, text
    assert encode("\ua733 \ua733", cap=1) == -1


def test_precompiled_invalid_utf8(encoder):
    """Any bytes are safe."""
    encode = encoder(_PC_TOKENIZERS["t5"](), ["-g", "-fsanitize=address,undefined",
                                              "-fno-sanitize-recover=all"])
    rnd = random.Random(3)
    pieces = [b"a", b"b", b" ", b"\xe2\x96\x81", b"\xef\xbc\xa1", b"\xef\xbc", b"\xcc\x81",
              b"\xcc", b"\r", b"\r\n", b"\xc2\xa0", b"\xea\x9c\xb3", b"\xff", b"<s>",
              b"\xef\xbd\x98\xef\xbd\x98"]
    for _ in range(60):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.8 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


@pytest.mark.parametrize(("change", "reason"), [
    (lambda t: t.update(normalizer={"type": "Sequence", "normalizers": [
        t["normalizer"], {"type": "NFC"}, t["normalizer"]]}), "normalizer Precompiled twice"),
    (lambda t: t["normalizer"].update(precompiled_charsmap="AAAA"), "Precompiled charsmap"),
    (lambda t: t["normalizer"].pop("precompiled_charsmap"), "Precompiled charsmap"),
    # (tokenizers then splits the text at every position)
    (lambda t: t["added_tokens"].append({
        "id": 18, "content": "\u00ad", "single_word": False, "lstrip": False,
        "rstrip": False, "normalized": True, "special": False}),
     "normalized added token normalized to nothing"),
])
def test_precompiled_unsupported(change, reason):
    tokenizer = _pc(_unigram())
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)


def test_precompiled_sequence(encoder):
    """Normalizer Precompiled in a Sequence (xlnet: Replace, NFKD,
    StripAccents, Precompiled; also first, before NFC / StripAccents /
    Prepend, after a Replace of a regex), byte-level BPE and Unigram: as
    ``tokenizers``, also of a normalized added token's content; cap >= the
    documented bound suffices."""
    tokenizers = pytest.importorskip("tokenizers")
    pc = {"type": "Precompiled", "precompiled_charsmap": charsmap(PC_MAP)}
    texts = ["\uff21\u0301b", "a\u00a0b \u00e9", "``x''\u00adx", "e\u0301\u0301\u0301",
             "\ua733b\u2460\u0301", "x\r\nx", "\uff58\uff58 c", "plain ascii", "",
             "\u00c5\ufb01<s>", "a\u0307\u0304\u0304"]
    seqs = [
        [{"type": "Replace", "pattern": {"String": "``"}, "content": '"'},
         {"type": "Replace", "pattern": {"String": "''"}, "content": '"'},
         {"type": "NFKD"}, {"type": "StripAccents"}, pc],
        [pc, {"type": "NFC"}], [{"type": "NFD"}, pc], [pc, {"type": "StripAccents"}],
        [pc, {"type": "Prepend", "prepend": "\u2581"}],
        [{"type": "Replace", "pattern": {"Regex": "x+"}, "content": "\u00a0"}, pc],
    ]
    byte_level = _tokenizer(["a b", f"{_B2U[0xEF]} {_B2U[0xBD]}"],
                            added=[("<s>", {}), ("\uff58\uff58", {"normalized": True})])
    tokenizers_ = []
    for seq in seqs:
        replace = any(n["type"] == "Replace" for n in seq)
        if not replace and "Prepend" not in str(seq):  # (Unigram only)
            tokenizers_.append(dict(byte_level, normalizer=_nseq(*seq)))
        # (a Replace of a regex: no normalized added tokens)
        tokenizers_.append(_unigram_replace(_nseq(*seq), not replace))
    for tokenizer in tokenizers_:
        ref = tokenizers.Tokenizer.from_str(json.dumps(tokenizer))
        found = re.search(r"cap >= (\d+) \* len always suffices", generate(tokenizer))
        assert found
        per_byte = int(found.group(1))
        encode = encoder(tokenizer)
        for text in texts:
            want = ref.encode(text, add_special_tokens=False).ids
            assert encode(text) == want, (tokenizer["normalizer"], text)
            cap = min(per_byte * len(text.encode("utf-8")), 4096)
            assert encode(text, cap=cap) == want, (tokenizer["normalizer"], text)


def test_precompiled_sequence_invalid_utf8(encoder):
    """Any bytes are safe in a Sequence with Precompiled: the stages before
    it pass it invalid bytes, it passes them to the stages after it."""
    pc = {"type": "Precompiled", "precompiled_charsmap": charsmap(PC_MAP)}
    seqs = [[{"type": "Replace", "pattern": {"String": "``"}, "content": '"'},
             {"type": "NFKD"}, {"type": "StripAccents"}, pc],
            [pc, {"type": "NFC"}], [{"type": "NFD"}, pc], [pc, {"type": "StripAccents"}]]
    rnd = random.Random(4)
    pieces = [b"a", b" ", b"``", b"\xef\xbc\xa1", b"\xef\xbc", b"\xcc\x81", b"\xcc",
              b"\r\n", b"\xc2\xa0", b"\xea\x9c\xb3", b"\xff", b"\xc3\xa9", b"\xe2\x91\xa0"]
    for seq in seqs:
        encode = encoder(_unigram_replace(_nseq(*seq)),
                         ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"])
        for _ in range(40):
            text = b"".join(rnd.choice(pieces) if rnd.random() < 0.8
                            else bytes([rnd.randrange(256)])
                            for _ in range(rnd.randrange(30)))
            assert isinstance(encode(text), list), (seq, text)
            assert isinstance(encode(text, cap=len(text) + 1), (list, int)), (seq, text)


def test_precompiled_char_bpe_unsupported():
    tokenizer = _pc(_char_tokenizer("ab", ["a b"]))
    with pytest.raises(UnsupportedError, match="BPE over characters with .*Precompiled"):
        generate(tokenizer)


def test_strip_accents_char_bpe_unsupported():
    tokenizer = _char_tokenizer("ab", ["a b"], normalizer={"type": "StripAccents"})
    with pytest.raises(UnsupportedError, match="BPE over characters with StripAccents$"):
        generate(tokenizer)


def test_regex_compiled_once(monkeypatch):
    # The pre-tokenizer's regex (emx_regex_cgen: most of generate's time)
    # compiled once per pattern and options in a process: a second generate
    # of the same tokenizer reuses its C code; the output is the same.
    import emx_regex_cgen
    calls = []
    real = emx_regex_cgen.generate

    def counting(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(emx_regex_cgen, "generate", counting)
    generator._regex_code.cache_clear()
    tok = json.loads(json.dumps(_BYTES))
    tok["pre_tokenizer"] = {"type": "Split", "pattern": {"Regex": "[a-c]+|x"},
                            "behavior": "Isolated", "invert": False}
    first = generate(tok)
    assert generate(tok) == first
    assert len(calls) == 1
    generate(tok, prefix="other")
    assert len(calls) == 2


@pytest.mark.parametrize("config, jinja, extra, want", [
    ({"chat_template": "c"}, None, None, "c"),
    ({"chat_template": [{"name": "default", "template": "d"},
                        {"name": "tool_use", "template": "t"}]}, None, None,
     "{% if tools is not none %}\nt{%+ else %}\nd{%+ endif %}"),
    ({"chat_template": "c"}, "j", None, "j"),
    # additional_chat_templates/<name>.jinja: named templates beside
    # chat_template.jinja (its "default" replacing it); files present, the
    # config's template is not read.
    ({"chat_template": "c"}, "j", {"tool_use": "t"},
     "{% if tools is not none %}\nt{%+ else %}\nj{%+ endif %}"),
    ({"chat_template": "c"}, "j", {"default": "e"}, "e"),
    ({"chat_template": "c"}, None, {"default": "e", "tool_use": "t"},
     "{% if tools is not none %}\nt{%+ else %}\ne{%+ endif %}"),
    # tool_use only: rendered where the tools are passed, else failing
    # (transformers: no default chat template).
    ({"chat_template": "c"}, None, {"tool_use": "t"},
     "{% if tools is not none %}\nt{%+ else %}\n"
     "{{ raise_exception('no default chat template') }}{%+ endif %}"),
])
def test_select_template(config, jinja, extra, want):
    from emx_tokenizer_cgen.chat import select_template
    assert select_template(config, jinja, extra) == want


def test_chat_tool_use_template(chat):
    # Named templates default and tool_use (Hermes 3): transformers renders
    # tool_use where tools is not None, else default; one template of both
    # (see select_template): each its own whitespace (a body's first new
    # line, its last line's blanks, one trailing new line dropped), macros
    # and sets of the same names; outputs: jinja2's of the one chosen.
    from test_chat_differential import _reference

    from emx_tokenizer_cgen.chat import select_template
    tool_use = ("\n\t{% macro f(x) %}T{{ x }}{% endmacro %}{% set a = 1 %}"
                "{% for m in messages %}{{ f(m.role) }}{{ a }}{% endfor %}"
                "{% for t in tools %}<{{ t.n }}>{% endfor %}  \n  \n")
    default = ("  {% macro f(x) %}D{{ x }}{% endmacro %}{% set a = 'z' %}"
               "{% for m in messages %}{{ f(m.content) }}{{ a }}\n{% endfor %}\r\n")
    template = select_template({"chat_template": [{"name": "default", "template": default},
                                                  {"name": "tool_use", "template": tool_use}]},
                               None)
    render = chat(template)
    msgs = [("u", "x"), ("a", "y")]
    for tools in (None, [], [{"n": "p"}]):
        assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
            == _reference(default if tools is None else tool_use, msgs, False, tools), tools
    # Blanks before a tag on a first line (lstrip_blocks), also of tool_use alone.
    tool_use = " \t{% if 1 %}T{% endif %}"
    render = chat(select_template({"chat_template": [
        {"name": "tool_use", "template": tool_use},
        {"name": "default", "template": default}]}, None))
    assert render(msgs, tools="[]") == _reference(tool_use, msgs, False, [])
    assert render(msgs) == _reference(default, msgs, False, None)
    render = chat(select_template({"chat_template": [{"name": "tool_use", "template": tool_use}]},
                                  None))
    assert (render(msgs, tools="[]"), render(msgs)) == ("T", -2)


def test_chat_int_or_undefined(chat):
    # A value maybe an int, maybe undefined (an item of a list of constants
    # out of range): kept, set, printed (undefined: ""), a truth value,
    # tested, == an int (undefined: unequal); in arithmetic or an ordering
    # undefined is Jinja's error.
    pick = "[10, 2, 30][messages | length]"
    render = chat(f"{{% set x = {pick} %}}[{{{{ x }}}}]{{{{ x | string }}}}"
                  "{% if x %}T{% else %}F{% endif %}{{ x is defined }}{{ x is integer }}"
                  "{{ x == 2 }}{{ x != 30 }}")
    assert render([]) == "[10]10TTrueTrueFalseTrue"
    assert render([("a", "x")]) == "[2]2TTrueTrueTrueTrue"
    assert render([("a", "x")] * 3) == "[]FFalseFalseFalseTrue"
    render = chat(f"{{% set ns = namespace(d=5) %}}{{% set ns.d = {pick} %}}"
                  "{{ ns.d + 1 }}{{ ns.d < 5 }}")
    assert render([("a", "x")]) == "3True"
    assert render([("a", "x")] * 4) == -2
    render = chat(f"{{% set ns = namespace(d=5) %}}{{% set ns.d = {pick} %}}"
                  "{{ ns.d is undefined }}{{ ns.d - 1 }}")
    assert render([("a", "x")] * 2) == "False29"
    assert render([("a", "x")] * 3) == -2


def test_chat_int_or_undefined_set(chat):
    # A variable set to an int, then (in a for, an if) to an int or
    # undefined: an int or undefined from its first set; in a for body it
    # starts with the outer value.
    render = chat("{% set x = 1 %}{% for m in messages %}{% if m.role == 'b' %}"
                  "{% set x = [5][loop.index] %}{% endif %}({{ x }}){% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "(1)()"
    render = chat("{% set x = 0 %}{% if messages %}{% set x = [3, 4][messages | length] %}"
                  "{% endif %}[{{ x }}]")
    assert render([]) == "[0]"
    assert render([("a", "x")]) == "[4]"
    assert render([("a", "x")] * 2) == "[]"


def test_chat_int_output_once(chat):
    # An int output: its expression evaluated once (a temporary), its
    # digits then of it; outputs: jinja2's.
    from test_chat_differential import _reference
    template = ("{% for t in tools %}{{ t.l | length }},{{ [1, 2][t.l | length] }},"
                "{{ -(t.l | length) }};{% endfor %}")
    src = generate(_BYTES, chat_template="{% for t in tools %}{{ t.l | length }}"
                                         "{{ -(t.l | length) }}{% endfor %}")
    assert src.count("_jlen(") == 3  # (the helper's definition and two outputs)
    tools = [{"l": list(range(12))}, {"l": []}, {"l": [0]}, {"l": "abc"}]
    for t in ([tools[1], tools[2]], tools[:1], tools[3:]):
        assert chat(template)([], tools=t) == _reference(template, [], False, tools=t)
    # In a macro function (its own temporary).
    template = ("{% macro f(l, d) %}{{ l | length }}{% if d %}[{{ f(l, false) }}]{% endif %}"
                "{% endmacro %}{% for t in tools %}{{ f(t.l, true) }}{% endfor %}")
    assert chat(template)([], tools=tools[:3]) == _reference(template, [], False, tools=tools[:3])


def test_chat_int_or_undefined_in_range():
    # Undefined in arithmetic: Jinja's error, the value the C goes on with
    # one in the int's interval (the bounds the overflow checks rest on).
    # (No red test by behaviour: a long has 64 bits here.)
    src = generate(_BYTES, chat_template="{{ [10, 20][messages | length] - 1 }}")
    assert "_iu(&o, " in src and ", 10L) - 1L)" in src


def test_chat_str_list(chat):
    # Lists of strings built at render time (the arena: the rest of the
    # text buffer): a literal, +, a conditional, a namespace attribute or
    # variable; join (of an undefined separator: ""), length, truth, tests.
    render = chat("{% set ns = namespace(parts=[]) %}{% for m in messages %}"
                  "{% if m.content is string %}"
                  "{% set ns.parts = ns.parts + ([m.content] if m.content else []) %}"
                  "{% endif %}{% endfor %}[{{ ns.parts | join('\\n\\n') }}]{{ ns.parts | length }}"
                  "{% if ns.parts %}T{% else %}F{% endif %}{{ ns.parts is defined }}"
                  "{{ ns.parts is string }}{{ ns.parts is iterable }}")
    assert render([]) == "[]0FTrueFalseTrue"
    assert render([("a", "x")]) == "[x]1TTrueFalseTrue"
    assert render([("a", "x"), ("b", ""), ("c", "yz")]) == "[x\n\nyz]2TTrueFalseTrue"
    assert render([("a", None), ("b", "q")]) == "[q]1TTrueFalseTrue"
    render = chat("{% for m in messages %}{% set l = ['<', m.role] + [] + ['>'] %}"
                  "{{ l | join }}{{ l | join(m.content) }}{% endfor %}"
                  "{{ [] | join('x') }}|{{ ([] if messages else ['e']) | length }}")
    assert render([]) == "|1"
    assert render([("a", "x")]) == "<a><xax>|0"
    assert render([("a", None), ("b", "q")]) == "<a><a><b><qbq>|0"


def test_chat_str_list_arena_full(chat):
    # A list or a join beyond the arena: the render's "buffer too small".
    render = chat("{% set ns = namespace(parts=[]) %}{% for m in messages %}"
                  "{% set ns.parts = ns.parts + [m.content] %}{% endfor %}"
                  "{{ ns.parts | join(',') }}")
    msgs = [("a", "xy")] * 20
    assert render(msgs) == ",".join(["xy"] * 20)
    assert render(msgs, text_cap=70) == -1  # (the messages: 60 bytes)


def test_chat_str_list_items(chat):
    # Items undefined (a field left out: "" in join) and a + b (one string
    # in scratch; a part undefined: Jinja's error).
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + [m.content] %}{% endfor %}{{ ns.l | join(',') }}")
    assert render([("a", "xy"), ("b", None)]) == "xy,"
    assert render([("a", None), ("b", None), ("c", "z")]) == ",,z"
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + ['<' + m.role + '>'] %}{% endfor %}{{ ns.l | join }}")
    assert render([("a", "x"), ("b", "y")]) == "<a><b>"
    render = chat("{% set l = ['(' + messages[0].content + ')'] %}{{ l | join }}")
    assert render([("a", "x")]) == "(x)"
    assert render([("a", None)]) == -2


def test_chat_list_of_other_refused():
    # A list of a namespace: not translated, named as a list.
    with pytest.raises(UnsupportedError, match="list of ns"):
        generate(_BYTES, chat_template="{% set ns = namespace(l=[]) %}{% for m in messages %}"
                                       "{% set ns.l = ns.l + [ns] %}{% endfor %}"
                                       "{{ ns.l | length }}")


def test_chat_dict_list(chat):
    # Lists of dicts built at render time (the arena): items, members,
    # tests, length, truth, a for over them (outputs: jinja2's).
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + [{'role': m.role, 'content': m.content}] %}{% endfor %}"
                  "{% for d in ns.l %}{{ d['role'] }}:{{ d.content }}|{{ d is mapping }}"
                  "{{ 'content' in d }}{{ d | length }};{% endfor %}{{ ns.l | length }}"
                  "{{ ns.l[-1].role if ns.l else 'E' }}")
    assert render([]) == "0E"
    assert render([("a", "x")]) == "a:x|TrueTrue2;1a"
    assert render([("a", "x"), ("b", None)]) == "a:x|TrueTrue2;b:|TrueTrue2;2b"


def test_chat_dict_literal(chat):
    # A dict literal: str, none, int and bool constants, lists and dicts as
    # members; its keys in a for, items().
    render = chat("{% set d = {'a': 'x', 'b': none, 'n': 3, 't': true, 'l': ['p', 'q'], "
                  "'d': {'z': 'w'}} %}{{ d.a }}{{ d.b }}{{ d.n }}{{ d.t }}{{ d.l | join('-') }}"
                  "{{ d.d.z }}{{ d | length }}{{ d.l[1] }}{{ 'l' in d }}{{ 'y' in d }}"
                  "{{ d.y is defined }}{{ d is mapping }}{{ d.l is mapping }}"
                  "{% for k in d %}{{ k }},{% endfor %}"
                  "{% for k, v in d.items() %}{{ k }}={{ v is string }}/{% endfor %}"
                  "{% if d %}T{% endif %}{% if {} %}F{% endif %}{{ {} | length }}")
    assert render([]) == ("xNone3Truep-qw6qTrueFalseFalseTrueFalsea,b,n,t,l,d,"
                          "a=True/b=False/n=False/t=False/l=False/d=False/T0")


def test_chat_list_any_items(chat):
    # A list of any items: ints, none, lists; join of ints and bools
    # (Python's str); of a list item Python's repr.
    render = chat("{% set l = [1, 'a', none, [2], messages[0].role] %}{{ l | length }}"
                  "{{ l[0] }}{{ l[2] }}{{ l[3] | length }}{{ l[-2][0] }}{{ l[9] is defined }}"
                  "{{ l[4] }}{{ 'a' in l }}{{ 'b' in l }}{{ [15, false] | join(',') }}")
    assert render([("a", "x")]) == "51None12FalseaTrueFalse15,False"
    render = chat("{{ [[1]] | join(',') }}")
    assert render([]) == "[1]"


def test_chat_list_string_item_index(chat):
    # A string in a list (a value): its code point k (UTF-8, from the end
    # if negative), out of range undefined (outputs: jinja2's).
    render = chat("{% set l = [messages[0].role, 'x'] %}{% for m in l %}"
                  "{{ m[0] }}{{ m[-1] }}{{ m[1] is defined }}|{% endfor %}"
                  "{{ l[0][-9] is defined }}")
    assert render([("äb€", "x")]) == "ä€True|xxFalse|False"
    # Of the tools: a JSON string with escapes (decoded, then indexed).
    render = chat("{% for t in tools %}{{ t.name[0] }}{{ t.name[-1] }}{{ t.name[2] }}|"
                  "{% endfor %}")
    assert render([], tools=b'[{"name": "\\u00e4\\nx\\u20ac"}, {"name": ""}]') == "ä€x||"


def test_chat_dict_refused():
    # A key not a string constant, a key twice, + of a list and a selection
    # (named so): not translated.
    for template, what in (("{% set d = {messages[0].role: 1} %}{{ d | length }}", "key"),
                           ("{% set d = {'a': 1, 'a': 2} %}{{ d | length }}", "twice"),
                           ("{% set l = ['a'] %}{{ (l + (messages | selectattr('role') "
                            "| list)) | length }}", "list and sel")):
        with pytest.raises(UnsupportedError, match=what):
            generate(_BYTES, chat_template=template)


def test_chat_list_maybe(chat):
    # A list maybe none or undefined: a conditional, + of variables set in
    # an if (of undefined Jinja's error), a namespace attribute starting as
    # none (outputs: jinja2's).
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + [m.role] %}{% endfor %}"
                  "{% set x = ns.l if ns.l else none %}"
                  "{% if x is not none %}{{ x | length }}{% else %}N{% endif %}")
    assert [render(m) for m in ([], [("a", "x")], [("a", "x"), ("b", "y")])] == ["N", "1", "2"]
    render = chat("{% if messages %}{% set a = [messages[0].role] %}{% set b = ['z'] %}"
                  "{% endif %}{{ (a + b) | join(',') }}")
    assert render([]) == -2
    assert render([("a", "x")]) == "a,z"
    render = chat("{% set ns = namespace(t=none) %}{% set ns.t = [messages[0].role] %}"
                  "{{ ns.t | length }}")
    assert render([("a", "x")]) == "1"


def test_chat_list_dict_tojson(chat):
    # tojson of a list or dict built at render time: transformers' (its
    # items: strings, none, numbers, bools, lists, dicts, values of the
    # tools; indent, ensure_ascii; of undefined Jinja's error; outputs:
    # transformers' json.dumps).
    render = chat("{% set d = {'a': messages[0].role, 'n': none, 'i': 3, 'b': true, "
                  "'l': [messages[0].content, []], 'e': {}} %}{{ d | tojson }}|"
                  "{{ (d | tojson(ensure_ascii=true)) ~ '' }}|{{ d | tojson(indent=2) }}")
    assert render([("a", "x\u00e9\"")]) == (
        '{"a": "a", "n": null, "i": 3, "b": true, "l": ["x\u00e9\\"", []], "e": {}}|'
        '{"a": "a", "n": null, "i": 3, "b": true, "l": ["x\\u00e9\\"", []], "e": {}}|'
        '{\n  "a": "a",\n  "n": null,\n  "i": 3,\n  "b": true,\n  "l": [\n    "x\u00e9\\"",\n'
        '    []\n  ],\n  "e": {}\n}')
    render = chat("{% set l = [tools[0], {'x': tools[0].function.name}] %}{{ l | tojson }}|"
                  "{{ l | tojson(indent=2) }}")
    tools = [{"type": "function",
              "function": {"name": "f\u00e9", "parameters": {"a": [1, {}], "b": []}}}]
    assert render([], tools=tools) == (
        '[{"type": "function", "function": {"name": "f\u00e9", "parameters": '
        '{"a": [1, {}], "b": []}}}, {"x": "f\u00e9"}]|'
        '[\n  {\n    "type": "function",\n    "function": {\n      "name": "f\u00e9",\n'
        '      "parameters": {\n        "a": [\n          1,\n          {}\n        ],\n'
        '        "b": []\n      }\n    }\n  },\n  {\n    "x": "f\u00e9"\n  }\n]')
    render = chat("{{ [messages[0].role, x] | tojson }}")  # (undefined: Jinja's error)
    assert render([("a", "x")]) == -2


def test_chat_tojson_separators(chat):
    # transformers' tojson(separators=(item, key)) (Kimi K2): json.dumps'
    # separators, a constant tuple or list of two strings (written as they
    # are), of a value of the tools, a list or dict built at render time,
    # also with indent (item separator, then the new line) and
    # ensure_ascii; of a scalar no effect; outputs: transformers'.
    from test_chat_differential import _reference
    template = ("{{ tools | tojson(separators=(',', ':')) }}|"
                "{{ tools | tojson(separators=[' ;', '=\u00e9'], indent=1) }}|"
                "{% set l = [messages[0].role, {'k': tools, 'n': none}] %}"
                "{{ l | tojson(separators=('', '')) }}|"
                "{{ (l | tojson(separators=(',', ':'), ensure_ascii=true)) ~ '' }}|"
                "{{ messages[0].role | tojson(separators=(',', ':')) }}")
    render = chat(template)
    msgs = [("u\u00e9", "x")]
    for tools in (None, [], [{"type": "function", "function": {"name": "f\u00e9",
                                                             "parameters": {"a": [1, {}]}}}]):
        assert render(msgs, tools=None if tools is None else json.dumps(tools)) \
            == _reference(template, msgs, False, tools), tools
    # Each separator a literal of its own (up to LITERAL_MAX bytes).
    template = "{{ [tools, 1] | tojson(separators=('%s', '%s')) }}" % ("," * 2500, ":" * 2500)
    assert chat(template)([], tools="[{\"a\": 1}]", cap=20000, text_cap=20000) \
        == _reference(template, [], False, [{"a": 1}])
    for bad in ("(',',)", "(',', 1)", "sep"):  # (not two string constants)
        with pytest.raises(UnsupportedError):
            chat("{{ tools | tojson(separators=%s) }}" % bad)


def test_chat_tojson_sort_keys(chat):
    # transformers' tojson(sort_keys=true) (Inkling) of a value of the
    # tools, a list or dict built at render time holding them: every
    # object's members by their keys (decoded: code point order, a key past
    # U+FFFF after U+FFxx), also with separators, indent, ensure_ascii, as
    # a string; outputs: transformers'.
    from test_chat_differential import _reference
    template = ("{{ tools | tojson(sort_keys=true) }}|"
                "{{ tools | tojson(sort_keys=true, separators=(',', ':')) }}|"
                "{{ tools | tojson(sort_keys=true, indent=2, ensure_ascii=true) }}|"
                "{% set s = tools | tojson(sort_keys=true) %}{{ s ~ '' }}|"
                "{% set ns = namespace(l=[]) %}{% for t in tools %}"
                "{% set ns.l = ns.l + [{'type': 'function', 'name': t.name, "
                "'parameters': t, 'description': 'd'}] %}{% endfor %}"
                "{{ ns.l | tojson(sort_keys=true, separators=(',', ':')) }}|"
                "{{ {'z': 1, 'a': tools, '\u00e9': none} | tojson(sort_keys=true) }}|"
                "{{ {'z': 1, 'a': 2} | tojson(sort_keys=false) }}")
    render = chat(template)
    msgs = [("u", "x")]
    params = {"b": 1, "a": [{"y": 1, "x": {"q": None, "p": True}}, []], "": {},
              "ab": "s", "A": 2.5, "a\"": 3, "\u00e9": 4, "\ufb01": 5,
              "\U0001f600": 6, "\n": 7}
    for tools in (None, [], [{"name": "f", "parameters": params}, {"name": "g"}],
                  [{"z": {}, "y": [], "name": "\u00e9"}]):
        for ascii_ in (True, False):
            text = None if tools is None else json.dumps(tools, ensure_ascii=ascii_)
            assert render(msgs, tools=text) == _reference(template, msgs, False, tools), tools
    # A dict updated by dict(): by key too.
    template = ("{% for t in tools %}{{ dict(t, a=1, zz=2) | tojson(sort_keys=true) }}"
                "{% endfor %}")
    tools = [{"name": "f", "b": [], "a": 0}]
    assert chat(template)(msgs, tools=json.dumps(tools)) \
        == _reference(template, msgs, False, tools)
    # Random nested JSON (keys of escapes, characters past U+FFFF, a key a
    # prefix of another, empty containers) with each option.
    import random
    rng = random.Random(240)
    keys = ["a", "ab", "", "B", "\u00e9", "\ufb01", "\U0001f600", "a\"", "\t", "z"]

    def value(depth):
        c = rng.random()
        if depth > 3 or c < 0.3:
            return rng.choice([0, -1.5, "s\u00e9", None, True, False])
        if c < 0.6:
            return [value(depth + 1) for _ in range(rng.randrange(4))]
        return {rng.choice(keys): value(depth + 1) for _ in range(rng.randrange(5))}

    template = ("{{ tools | tojson(sort_keys=true) }}|"
                "{{ tools | tojson(sort_keys=true, indent=1, separators=(';', '=')) }}|"
                "{{ [tools, {'k': tools}] | tojson(sort_keys=true, indent=0, "
                "ensure_ascii=true) }}")
    render = chat(template)
    for _ in range(40):
        tools = [value(0) for _ in range(rng.randrange(1, 4))]
        text = json.dumps(tools, ensure_ascii=rng.random() < 0.5, indent=rng.choice([None, 2]))
        assert render(msgs, tools=text, cap=4096) == _reference(template, msgs, False, tools)
    # An array's items in one pass (sorted or not: linear in them).
    import time
    tools_text = json.dumps([[0] * 40000])
    took = []
    for sort in ("false", "true"):
        render = chat("{{ tools | tojson(sort_keys=%s) | length }}" % sort)
        start = time.perf_counter()
        assert render([], tools=tools_text, text_cap=1 << 17) == "120002"
        took.append(time.perf_counter() - start)
    assert took[1] < 10 * took[0] + 1.0, took


def test_chat_set_str_over_value(chat):
    # A variable holding a value of the tools (a for's target) set again to
    # a string in a branch (Hy3: {% set value = value | tojson %} where not
    # a string): a string a value too, read after it as either; outputs:
    # jinja2's.
    from test_chat_differential import _reference
    template = ("{% for t in tools %}{% for k, v in t.items() %}"
                "{% if v is not string %}{% set v = v | tojson %}{% endif %}"
                "{{ k + '=' + v }};{% endfor %}{% endfor %}")
    render = chat(template)
    for tools in (None, [], [{"a": "x", "b": 1, "c": [1, "\u00e9"], "d": None}]):
        assert render([("u", "x")], tools=None if tools is None else json.dumps(tools)) \
            == _reference(template, [("u", "x")], False, tools), tools


def test_chat_message_values(chat):
    # A message as a value: a dict of its fields set (left out: no key),
    # in a list, + of the messages and a list, a conditional with a dict
    # (outputs: jinja2's).
    render = chat("{% set ns = namespace(l=[]) %}{% for m in messages %}"
                  "{% set ns.l = ns.l + [m] %}{% endfor %}{% for d in ns.l %}{{ d.role }}:"
                  "{{ d['content'] }}:{{ d.content is defined }}{{ 'content' in d }};{% endfor %}")
    assert render([]) == ""
    assert render([("a", "x"), ("b", None)]) == "a:x:TrueTrue;b::FalseFalse;"
    render = chat("{% for m in messages + [{'role': 'end'}] %}{{ m.role }},{% endfor %}"
                  "{{ (messages + []) | length }}")
    assert render([]) == "end,0"
    assert render([("a", "x"), ("b", "y")]) == "a,b,end,2"
    render = chat("{% for m in messages %}{% set x = {'role': 'S'} if m.role == 'b' else m %}"
                  "{{ x.role }}{{ x.content }};{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "ax;S;"
    # Of a part of the messages, a message out of range (undefined).
    render = chat("{% for d in messages[1:] + [] %}{{ d.role }},{% endfor %}"
                  "{% for d in [messages[2]] %}{{ d is defined }}{% endfor %}")
    assert render([("a", "x")]) == "False"
    assert render([("a", "x"), ("b", "y"), ("c", "z")]) == "b,c,True"
    # Through a namespace attribute set to a list of them.
    render = chat("{% set ns = namespace(g=[], l=[]) %}{% for m in messages %}"
                  "{% set ns.g = [m] %}{% set ns.l = ns.l + ns.g %}{% endfor %}"
                  "{% for d in ns.l %}{{ d.role }}{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "ab"
    # A field of an item of a list of them: no message (a for over it).
    render = chat("{% for m in messages + [] %}{% for d in [m] %}{% for c in d.content %}{{ c }}."
                  "{% endfor %}{% endfor %}{% endfor %}")
    assert render([("a", "xy")]) == "x.y."


def test_chat_list_filter_of_value(chat):
    # list of a value: a list's, an array's items, a dict's keys, a
    # string's characters, of undefined none; of a number Jinja's
    # error (outputs: jinja2's).
    render = chat("{% for m in messages %}{% set l = m.tool_calls | list %}{{ l | length }}"
                  "{% for c in l %}{{ c.id }}{% endfor %}:{{ (m.content | list) | join('.') }}:"
                  "{{ ({'a': 1, 'b': m.role} | list) | join(',') }}:"
                  "{{ ((['x', m.role] | list) + []) | join('') }}:"
                  "{{ ({'q': 1}.z | list) | length }};{% endfor %}")
    assert render([]) == ""
    assert render([("u", "h\u00e9", {"tool_calls": [{"id": "1"}, {"id": "2"}]}),
                   ("a", "", {"tool_calls": []})]) == "212:h.\u00e9:a,b:xu:0;0::a,b:xa:0;"
    render = chat("{% for m in messages %}{{ (m.tool_calls | list) | length }}{% endfor %}")
    assert render([("u", "x", {"tool_calls": 7})]) == -2
    render = chat("{% for m in messages %}{{ ((m.content + 'x') | list) | join('.') }}"
                  "{% endfor %}")  # (of a string of parts)
    assert render([("u", "ab"), ("a", "")]) == "a.b.xx"
    with pytest.raises(UnsupportedError, match="message as a value"):
        generate(_BYTES, chat_template="{{ ((messages + [])[0] | list) | length }}")


def test_chat_variable_messages_and_value(chat):
    # A variable set to the messages (a message) and to a list (a dict):
    # the messages as a value there (a list of dicts; outputs: jinja2's).
    render = chat("{% set l = messages %}{% if messages | length > 1 %}"
                  "{% set l = [{'role': 'z'}] %}{% endif %}"
                  "{% for m in l %}{{ m.role }}{{ m.content }};{% endfor %}{{ l | length }}")
    assert render([("a", "x")]) == "ax;1"
    assert render([("a", "x"), ("b", "y")]) == "z;1"
    render = chat("{% set l = messages %}{% set ns = namespace(g=[]) %}"
                  "{% for m in l + [{'role': 'end'}] %}{% if m.role != 'end' %}"
                  "{% set ns.g = ns.g + [{'role': m.role + '!', 'content': m.content}] %}"
                  "{% endif %}{% endfor %}{% set l = ns.g %}"
                  "{% for m in l %}{{ m['role'] }}{{ m['content'] }}{% endfor %}"
                  "{{ l[0]['role'] if l }}")
    assert render([]) == ""
    assert render([("a", "x"), ("b", "y")]) == "a!xb!ya!"
    render = chat("{% set x = messages[0] %}{% if messages | length > 1 %}"
                  "{% set x = {'role': 'q'} %}{% endif %}{{ x.role }}{{ x.content is defined }}")
    assert render([("a", "x")]) == "aTrue"
    assert render([("a", "x"), ("b", "y")]) == "qFalse"
    # Through a variable set to one of them (no longer mixed once it is a
    # value), a set no read follows (folded away).
    render = chat("{% set a = messages %}{% if messages | length > 1 %}"
                  "{% set a = [{'role': 'x'}] %}{% endif %}{% set b = a %}"
                  "{% if messages | length > 2 %}{% set b = [{'role': 'y'}] %}{% endif %}"
                  "{% for m in b %}{{ m.role }}{% endfor %}")
    assert [render(m) for m in ([("a", "1")], [("a", "1")] * 2, [("a", "1")] * 3)] \
        == ["a", "x", "y"]
    render = chat("{% set l = messages %}{% for m in l %}{{ m.role }}{% endfor %}"
                  "{% set l = [] %}")
    assert render([("a", "1"), ("b", "2")]) == "ab"
    # In a macro's body (expanded inline, a function) alike.
    from test_chat_differential import _reference
    body = ("{% set l = messages %}{% if messages | length > 1 %}{% set l = [{'role': 'z'}] %}"
            "{% endif %}{% for m in l %}{{ m.role }}{% endfor %}")
    for template in ("{% macro f(n) %}" + body + "{% endmacro %}{{ f(1) }}",
                     "{% macro f(n) %}" + body + "{% if n %}({{ f(none) }}){% endif %}"
                     "{% endmacro %}{{ f(1) }}"):
        render = chat(template)
        for messages in ([("a", "x")], [("a", "x"), ("b", "y")]):
            assert render(messages) == _reference(template, messages, False), template


def test_chat_message_values_nested_fields(chat):
    # A message held deeper (a dict's, a list's item): its fields read,
    # written, joined as Jinja's; the message itself (its repr) refused.
    from test_chat_differential import _reference
    for template in ("{% set x = {'m': messages[0]} %}{{ x['m'].role }}{{ x.m.content ~ '|' }}"
                     "{{ x['m']['role'] | string }}{{ [x.m.role, 1] | join(',') }}",
                     "{% set x = {'a': {'m': messages[0]}} %}{{ x.a.m.role }}{{ [x][0].a.m.role }}",
                     "{% set x = [{'m': messages[0]}] %}{{ x[0].m.role }}{{ x[0]['m'].content }}"):
        for msgs in ([("user", "hi")], [("assistant", "a'b", {"tool_calls": [{"a": 1}]})]):
            assert chat(template)(msgs) == _reference(template, msgs, False), template
    for template in ("{% set x = {'a': {'m': messages[0]}} %}{{ x.a }}",
                     "{% set x = {'a': {'m': messages[0]}} %}{{ x.a.m }}",
                     "{% set x = [{'m': messages[0]}] %}{{ x[0] }}"):
        with pytest.raises(UnsupportedError, match="message as a value"):
            generate(_BYTES, chat_template=template)


def test_chat_message_values_whole_refused():
    # A message as a value holds the fields the C API sets only (of the
    # template's): what depends on all of its keys is not translated.
    for template in ("{% for d in messages + [] %}{{ d | length }}{% endfor %}",
                     "{% for d in messages + [] %}{{ d | tojson }}{% endfor %}",
                     "{{ (messages + []) | tojson }}",
                     "{% for d in messages + [] %}{% for k, v in d.items() %}{{ k }}"
                     "{% endfor %}{% endfor %}",
                     "{% for d in messages + [] %}{% for k in d %}{{ k }}{% endfor %}{% endfor %}",
                     "{% for d in messages + [] %}{{ d[messages[0].role ~ ''] }}{% endfor %}",
                     "{% for d in messages + [] %}{{ messages[0].role ~ '' in d }}{% endfor %}",
                     "{% set x = {'m': messages[0]} %}{{ x['m'] | length }}",
                     # (Python's repr: all its keys)
                     "{{ [messages[0]] }}", "{{ messages + [] }}", "{{ [messages[0]] | string }}",
                     "{{ 'x' ~ (messages + []) }}", "{{ [messages[0]] | join(',') }}",
                     "{% for d in messages + [] %}{{ d }}{% endfor %}",
                     "{% set x = {'m': messages[0]} %}{{ x }}{{ [x] | join }}",
                     "{{ (messages + []) | trim }}", "{{ ['a', 'b'] | join(messages + []) }}"):
        with pytest.raises(UnsupportedError, match="message as a value"):
            generate(_BYTES, chat_template=template)


def test_chat_message_values_fields(chat):
    # Of a message as a value, the fields read of a value (a constant key)
    # are fields the C API sets (a JSON one: chat_set_json's).
    render = chat("{% set l = messages + [] %}{% for d in l %}{{ d.name }}|"
                  "{{ d['tool_calls'][0].id if d.tool_calls }}{% endfor %}")
    assert render([("a", "x", {"name": "N"}), ("b", "y", {"tool_calls": [{"id": "q"}]})]) \
        == "N||q"
    # Keys read of other values (the tools, a dict) are not fields.
    code = generate(_BYTES, chat_template="{% set l = messages + [] %}{% for t in tools %}"
                    "{{ t.function.parameters }}{{ {'n': 1}['n'] }}{% endfor %}"
                    "{% for d in l %}{{ d['name'] }}{% endfor %}")
    assert re.findall(r"#define \w+_CHAT_FIELD_(\w+) ", code) \
        == ["role", "content", "reasoning_content", "name"]


def test_chat_selectattr_of_values(chat):
    # selectattr / rejectattr (| list) of a list built at render time (of
    # messages as values too): the items whose attribute (Jinja's getitem of
    # each part) passes the test (outputs: jinja2's).
    from test_chat_differential import _reference
    items = ("[{'r': 'a', 'n': 1}, {'r': 's'}, {'x': {'y': 2}}, 'str', 3, none, true, [5],"
             " {'r': ''}]")
    templates = [
        "{% set l = " + items + " %}"
        "{% for t in [l | selectattr('r') | list, l | rejectattr('r', 'equalto', 's') | list,"
        " l | selectattr('r', '==', '') | list, l | selectattr('n', 'eq', true) | list,"
        " l | selectattr('n', '!=', 1) | list, l | selectattr('r', 'defined') | list,"
        " l | rejectattr('r', 'undefined') | list, l | selectattr('x', 'none') | list,"
        " l | selectattr('r', 'string') | list,"
        " [{'x': {'y': 2}}, {'x': {'y': 3}}, {'x': 'q'}] | selectattr('x.y', 'equalto', 2)"
        " | list,"
        " l | selectattr('0', 'defined') | list, l | selectattr('r', 'equalto', none) | list,"
        " l | selectattr('n', 'ne', '1') | list] %}{{ t | tojson }}|{% endfor %}",
        "{% set ns = namespace(m=[]) %}{% for m in messages %}{% set ns.m = ns.m + [m] %}"
        "{% endfor %}{% for m in ns.m | selectattr('role', 'ne', 'system') | list %}"
        "{{ m.role }}:{{ m.content }};{% endfor %}"
        "{{ ns.m | selectattr('name', 'defined') | list | length }}",
        "{% set l = messages %}{% if messages | length > 1 %}"
        "{% set l = [{'role': 'z', 'content': 'q'}] + l %}{% endif %}"
        "{% set l = l | rejectattr('role', 'equalto', 'system') | list %}"
        "{% for m in l %}{{ m.role }}{{ m['content'] }},{% endfor %}{{ l | length }}",
        "{{ [] | rejectattr('r') | list | length }}{{ [0, ''] | selectattr('r') | list | length }}",
        # (getitem of an undefined item: Jinja's error)
        "{% set d = {} %}{{ [d.x] | selectattr('r') | list | length }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "hi")], [("system", "s"), ("user", "u", {"name": "N"})],
                     [("system", "s"), ("system", "t"), ("assistant", "a")]):
            ref = _reference(template, msgs, False)
            assert ref != -2 or template == templates[-1], template
            assert render(msgs) == ref, template
    # Of one message as a value: its keys (all the caller's) iterated.
    with pytest.raises(UnsupportedError, match="filter rejectattr of a message as a value"):
        generate(_BYTES, chat_template="{% set d = {'m': messages[-1]} %}"
                 "{{ d.m | rejectattr('zz') | list | length }}")


def test_chat_select_of_values(chat):
    """select / reject (| list, | join, a for over it) of a list built at
    render time, of the tools: the items passing the test (equalto, ne,
    defined, undefined, none, string, its truth), as selectattr of the item
    itself; of a list false none (outputs: jinja2's)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "code_interpreter"}]
    items = "['a', '', 0, 3, none, true, [5], {'r': 1}, 'code_interpreter']"
    templates = [
        "{% set l = " + items + " %}"
        "{% for t in [l | select | list, l | reject | list, l | select('equalto', 'a') | list,"
        " l | reject('ne', 3) | list, l | select('none') | list, l | select('string') | list,"
        " l | reject('defined') | list, l | select('==', true) | list] %}"
        "{{ t | tojson }}|{% endfor %}",
        "{{ tools | map(attribute='type') | reject('equalto', 'code_interpreter') | join(', ') }}"
        "{% for x in [messages[0].role, 'u', messages[-1].role] | select('ne', 'user') %}"
        "{{ x }}{{ loop.index }}{% endfor %}{{ [] | select | list | length }}",
        "{{ messages[0].content.split('u') | select | list | length }}"
        "{{ 'a b' | reject('ne', 'a') | list }}",
    ]
    for template in templates:
        for msgs in ([("user", "hi")], [("system", "s"), ("user", "u"), ("assistant", "a")]):
            ref = _reference(template, msgs, False, tools=tools)
            assert ref != -2, template
            assert chat(template)(msgs, tools=tools) == ref, template


def test_chat_for_over_selection_arguments(chat):
    # A for over selectattr / rejectattr of the messages: the test's
    # arguments evaluated once, before the first item (Jinja's filter call),
    # also over no messages; not per item (outputs: jinja2's).
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages | selectattr('role', 'in', [messages[0].role]) %}"
        "{{ m.content }}{% endfor %}|",
        "{% set ns = namespace(r='user') %}"
        "{% for m in messages | selectattr('role', 'equalto', ns.r) %}{{ m.content }}"
        "{% set ns.r = 'assistant' %}{% endfor %}|{{ ns.r }}",
        "{% set ns = namespace(r=['user']) %}"
        "{% for m in messages | rejectattr('role', 'in', ns.r) if m.content %}{{ m.content }}"
        "{% set ns.r = ns.r + [m.role] %}{% endfor %}|",
        # (a tuple of them: as a list)
        "{% set ns = namespace(r='user') %}"
        "{% for m in messages | selectattr('role', 'in', (ns.r, 'tool')) %}{{ m.content }}"
        "{% set ns.r = 'assistant' %}{% endfor %}|",
        # (the target's name: the variable outside, Jinja's call)
        "{% set x = 'b' %}{% for x in ['az', 'bz', 'b'] | selectattr('0', 'equalto', x) %}"
        "{{ x }}{% endfor %}|{% set y = 'bz' %}"
        "{% for y in ['az', 'bz', 'by'] | selectattr('0', 'in', [y]) %}{{ y }}{% endfor %}|",
        # (in a macro, with else)
        "{% macro f(r) %}{% for m in messages | rejectattr('role', 'in', [r, 'tool']) %}"
        "{{ m.content }}{% else %}E{% endfor %}{% endmacro %}{{ f(messages[0].role) }}|"
        "{{ f('x') }}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in ([("user", "u"), ("assistant", "a"), ("user", "v"), ("tool", "t")],
                     [("assistant", "a"), ("assistant", "b"), ("user", "u")]):
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert render(msgs) == ref, (template, msgs)
    # (of no messages: messages[0] undefined, its role Jinja's error)
    assert _reference(templates[0], [], False) == -2
    assert chat(templates[0])([]) == -2


def test_chat_select_in(chat):
    """The test in of a list (a tuple) of constants in select / reject,
    selectattr / rejectattr (of the messages, of values, of the tools):
    Python's ``x in [...]`` of each item (outputs: jinja2's)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f"}}, {"type": "code_interpreter"}]
    templates = [
        "{{ messages | selectattr('role', 'in', ['user', 'system']) | list | length }}"
        "{% for m in messages | rejectattr('role', 'in', ('system',)) %}{{ m.role }}"
        "{% endfor %}{{ messages | selectattr('name', 'in', [none, 'N']) | list | length }}",
        "{{ messages | selectattr('role', 'in', []) | list | length }}"
        "{{ messages | selectattr('zz', 'in', ['a']) | list | length }}",
        "{% set l = ['a', '', 0, 1, none, true, [5], {'r': 1}] %}"
        "{{ l | select('in', ['a', 1, none]) | list | tojson }}"
        "{{ l | reject('in', ('', 0)) | list | tojson }}"
        "{{ [{'r': 'a'}, {'r': 2}, {}] | selectattr('r', 'in', ['a', 2]) | list | tojson }}",
        "{{ tools | map(attribute='type') | select('in', ['function']) | list | length }}"
        "{{ tools | rejectattr('type', 'in', ['code_interpreter']) | map(attribute='type')"
        " | join(',') }}",
        # (ints, bools: Python's ==; a field never equal to one)
        "{{ [1, true, 0, false, 2] | select('in', [true]) | list | tojson }}"
        "{{ [1, true, 0, false] | select('in', [0]) | list | tojson }}"
        "{{ messages | selectattr('role', 'in', [1, true, none]) | list | length }}",
        # (non-ASCII, a field the C API does not set, a selection's items)
        "{% set s = messages | rejectattr('zz', 'in', ['a']) | list %}{{ s | length }}"
        "{{ (messages | selectattr('content', 'in', ['h\u00e9', 'u', 'hi']) | first).role }}"
        "{% for m in messages | selectattr('role', 'in', ['user', 'assistant']) %}"
        "{{ loop.index }}{{ m.role }}{{ loop.last }}{% endfor %}"
        "{{ (messages | selectattr('role', 'in', ['user']) | list)[-1].content }}",
    ]
    for template in templates:
        for msgs in ([("user", "hi")],
                     [("system", "s"), ("user", "u", {"name": "N"}), ("assistant", "a")]):
            ref = _reference(template, msgs, False, tools=tools)
            assert ref != -2, template
            assert chat(template)(msgs, tools=tools) == ref, (template, msgs)
    # (in of a string: its substrings; of a list of a value not a constant:
    # see test_chat_select_runtime_argument)
    for template in ["{{ messages | selectattr('role', 'in', 'user') | list | length }}",
                     "{{ messages | selectattr('role', 'in', 'xuserx') | list | length }}",
                     "{{ ['a', 'b'] | select('in', ['a', messages[0].role]) | list }}"]:
        for msgs in ([("user", "hi")], [("system", "s"), ("user", "u")]):
            ref = _reference(template, msgs, False, tools=tools)
            assert ref != -2, template
            assert chat(template)(msgs, tools=tools) == ref, (template, msgs)


def test_chat_map_of_messages(chat):
    """map(attribute=..., default=d) of the messages (from a start on), of
    a list holding messages as values: per message its field (Jinja's
    getitem of the message's dict; missing: undefined, the default) — | join,
    | list, | first, a for over it, in, a map / unique of it (outputs:
    jinja2's)."""
    from test_chat_differential import _reference
    templates = [
        "{{ messages | map(attribute='role') | join(',') }}|"
        "{{ messages | map(attribute='role') | list }}|"
        "{{ messages | map(attribute='role') | first }}",
        "{% for r in messages | map(attribute='role') %}{{ r }}{{ loop.index }}{% endfor %}"
        "{{ 'system' in messages | map(attribute='role') | list }}",
        "{{ messages | map(attribute='content') | map('upper') | join(',') }}|"
        "{{ messages | map(attribute='name', default='-') | join(',') }}|"
        "{{ messages[1:] | map(attribute='role') | join }}",
        "{% set l = messages %}{% set l = l + [{'role': 'z'}] %}"
        "{{ l | map(attribute='role') | join }}"
        "{{ messages | map(attribute='role') | unique | list | length }}",
    ]
    templates.append("{{ messages | map(attribute='name') | list }}"
                     "{{ messages | map(attribute='reasoning_content') | list }}"
                     "{{ messages | map(attribute='tool_calls.0.function.name', default='-')"
                     " | join(',') }}")
    for template in templates:
        for msgs in ([("user", "a b")], [("system", "s"), ("user", "u"), ("assistant", "a")],
                     [("system", "s", "r"), ("user", "u", {"name": "n"}),
                      ("assistant", None, {"tool_calls": _TOOL_CALLS})]):
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert chat(template)(msgs) == ref, template


def test_chat_map_of_selection(chat):
    """map(attribute=..., default=d) of a selection of the messages
    (selectattr / rejectattr of them, from a start on, its | list): per
    message passing the test its field — | join, | list, | first, a for
    over it, a map of it (outputs: jinja2's)."""
    from test_chat_differential import _reference
    templates = [
        "{{ messages | selectattr('role', 'ne', 'system') | map(attribute='content') | join }}|"
        "{{ messages | rejectattr('role', 'equalto', 'user') | map(attribute='role') | list }}|"
        "{{ messages | selectattr('content') | map(attribute='role') | first }}",
        "{% for r in messages[1:] | selectattr('role', 'equalto', 'user')"
        " | map(attribute='content') %}{{ r }}{{ loop.index }}{% endfor %}"
        "{{ messages | selectattr('name', 'defined') | list | map(attribute='name') | join }}",
        "{{ messages | rejectattr('role', 'none') | map(attribute='name', default='-')"
        " | map('upper') | join(',') }}"
        "{{ messages | selectattr('reasoning_content') | map(attribute='reasoning_content')"
        " | list | length }}",
        "{% set ms = messages | list %}"
        "{{ ms | rejectattr('content') | map(attribute='role', default='x') | list }}"
        "{{ ms | selectattr('role', 'ne', 'user') | map(attribute='role') | join }}",
    ]
    for template in templates:
        for msgs in ([("user", "a b")], [("system", "s"), ("user", "u"), ("assistant", "a")],
                     [("system", "s", "r"), ("user", "", {"name": "n"}), ("user", "v"),
                      ("assistant", None, {"tool_calls": _TOOL_CALLS})]):
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert chat(template)(msgs) == ref, template


def test_chat_list_repetition(chat):
    """Python's l * n, n * l of a list (a list literal, one built at render
    time, the messages) and an int (a bool as 1 / 0): n copies of its items
    (n <= 0: none) — output, | join, | length, a for over it, a map of it
    (outputs: jinja2's)."""
    from test_chat_differential import _reference
    templates = [
        "{{ [1, 2] * 2 }}|{{ 2 * ['a'] }}|{{ [] * 3 }}|{{ ['x'] * 0 }}|{{ ['x'] * -1 }}"
        "|{{ ['a', none] * true }}|{{ ['b'] * false }}",
        "{{ ([messages[0].role] * (messages | length)) | join(',') }}"
        "{% for x in ['-'] * (messages | length - 1) %}{{ x }}{{ loop.index }}{% endfor %}",
        "{% set l = [] %}{% for m in messages %}{% set l = l + [m.role] %}{% endfor %}"
        "{{ (l * 2) | length }}{{ l * 2 }}",
        "{{ (messages * 2) | map(attribute='role') | join }}{{ (messages * 0) | length }}",
        "{{ [1] * tools[0].n }}{{ tools[0].n * ['a'] }}",
    ]
    tools = [{"type": "function", "function": {"name": "f"}, "n": 2}]
    for template in templates:
        for msgs in ([("user", "a b")], [("system", "s"), ("user", "u"), ("assistant", "a")]):
            ref = _reference(template, msgs, False, tools=tools)
            assert ref != -2, template
            assert chat(template)(msgs, tools=tools) == ref, template
    for template in ("{{ [1] * [2] }}", "{{ [1] * [[2]] }}x"):
        # (Python's error whatever the render: the render fails)
        assert _reference(template, [("user", "u")], False) == -2, template
        assert chat(template)([("user", "u")]) == -2, template
    # (an operand maybe a list, not surely one: not translated)
    for template in ("{% set l = none %}{% if messages %}{% set l = [1] %}{% endif %}{{ l * 2 }}",
                     "{% set l = [1] if messages | length > 1 else 3 %}{{ l * 2 }}",
                     "{{ messages[0].content.split('x') * 2 }}"):
        with pytest.raises(UnsupportedError, match=r"\* of"):
            chat(template)


def test_chat_neg_of_tools_value(chat):
    """Unary - of a value of the tools: Python's -x of an int, a bool (as
    1 / 0); of none, a string, a list the render fails (Jinja's error)
    (outputs: jinja2's)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f"}, "n": 2, "m": -7, "b": True,
              "z": 0, "s": "a", "x": None, "l": [1]}]
    ok = "{{ -tools[0].n }}|{{ -tools[0].m }}|{{ -tools[0].b }}|{{ -tools[0].z }}" \
         "|{{ -tools[0].n + 1 }}|{{ 3 - -tools[0].n }}" \
         "{% for t in tools %}{{ -t.n * 2 }}{% endfor %}"
    fails = ["{{ -tools[0].s }}", "{{ -tools[0].x }}", "{{ -tools[0].l }}", "{{ -tools[0].q }}"]
    for msgs in ([("user", "a b")], [("system", "s"), ("user", "u")]):
        ref = _reference(ok, msgs, False, tools=tools)
        assert ref != -2
        assert chat(ok)(msgs, tools=tools) == ref
    for template in fails:
        assert _reference(template, [("user", "u")], False, tools=tools) == -2, template
        assert chat(template)([("user", "u")], tools=tools) == -2, template


def test_chat_neg_of_a_non_number(chat):
    """Unary - of a value surely not a number (a string, none, undefined,
    a list, the messages, a message): Jinja's error where it is reached,
    not before (outputs: jinja2's)."""
    from test_chat_differential import _reference
    ok = "{% if messages | length > 5 %}{{ -messages[0].role }}{{ -none }}{{ -messages }}" \
         "{{ -[1] }}{{ -'a' }}{{ -nope }}{{ -messages[0] }}{% endif %}x" \
         "{% for m in messages %}{% if loop.index > 9 %}{{ 'a' ~ -m.role }}{% endif %}{% endfor %}"
    fails = ["{{ -messages[0].role }}", "{{ -none }}", "{{ -messages }}", "{{ -[1] }}",
             "{{ -'a' }}", "{{ -nope }}", "{{ -messages[0] }}", "a{{ 'b' ~ -messages[0].role }}",
             "{% for m in messages %}{{ m.role }}{% if loop.last %}{{ -m.role }}{% endif %}"
             "{% endfor %}"]
    for msgs in ([("user", "a b")], [("system", "s"), ("user", "u")]):
        ref = _reference(ok, msgs, False)
        assert ref != -2
        assert chat(ok)(msgs) == ref
    for template in fails:
        assert _reference(template, [("user", "u")], False) == -2, template
        assert chat(template)([("user", "u")]) == -2, template


def test_chat_conditional_of_a_failing_branch(chat):
    """``a if c else b`` of a branch that always fails (Jinja's error):
    the other branch's value where it is not taken, the render fails where
    it is (outputs: jinja2's)."""
    from test_chat_differential import _reference
    body = ["{{ (-'a') if C else 1 }}", "{{ 'x' if not C else -nope }}",
            "{{ (1 // 0) if C else true }}", "{{ range(0, 1, 0) if C else [2] }}",
            "{{ (-'a') if C else (2 if C else 1) }}", "{{ ('a' ~ (-'a' if C else 'b')) | upper }}",
            "{% set ns = namespace(a=1) %}{% set ns.a = -'a' if C else 3 %}{{ ns.a }}",
            "{{ 'x' ~ ((-'a') if C else messages[0].role ~ 'q') }}",
            "{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s ~ m.role %}"
            "{% endfor %}{{ -'a' if C else ns.s }}"]
    ok = [t.replace("C", "messages | length > 5") for t in body] \
        + ["{% for m in messages %}{{ m.role if loop.first else -m.role }}{% endfor %}"]
    fails = [t.replace("C", "messages | length > 0") for t in body] \
        + ["{% for m in messages %}{{ m.role if loop.first else -m.role }}{% endfor %}"]
    for template in ok:
        ref = _reference(template, [("user", "a b")], False)
        assert ref != -2, template
        assert chat(template)([("user", "a b")]) == ref, template
    for template in fails:
        msgs = [("system", "s"), ("user", "u")]
        assert _reference(template, msgs, False) == -2, template
        assert chat(template)(msgs) == -2, template


def test_chat_arithmetic_of_non_numbers(chat):
    """Arithmetic (+ - * % // **) and an order (< <= > >=) of values whose
    kinds surely make Python's TypeError (none, undefined, a string and an
    int, the messages, a message): Jinja's error where it is reached, not
    before (outputs: jinja2's)."""
    from test_chat_differential import _reference
    exprs = ["nope + 1", "none + 1", "1 + 'a'", "'a' - 1", "'a' * 'b'", "none * 2", "1 // 'a'",
             "none % 2", "'a' ** 2", "messages - 1", "messages[0].role - 1", "messages[0] + 1",
             "1 - nope", "[1] + 'a'", "['a'] + 'x'", "none < 1", "'a' < 1", "[1] >= 'a'",
             "nope < 1", "messages[0] < messages[0]", "(1 + 'a') ~ 'x'"]
    msgs = [("user", "u"), ("assistant", "a")]
    for x in exprs:
        ok = "{% if messages | length > 5 %}{{ " + x + " }}{% endif %}x" \
             "{{ (" + x + ") if messages | length > 5 else 'y' }}"
        ref = _reference(ok, msgs, False)
        assert ref != -2, ok
        assert chat(ok)(msgs) == ref, ok
        bad = "a{{ " + x + " }}"
        assert _reference(bad, msgs, False) == -2, bad
        assert chat(bad)(msgs) == -2, bad
    # Not surely failing: kept (lists, numbers, strings).
    for t in ["{{ messages[0].role ~ '!' }}{{ [1] + [2] }}{{ 2 * [0] }}{{ 'a' < 'b' }}",
              "{{ [1] < [2] }}{{ true + 1 }}{{ 1.5 < 2 }}{{ 'ab' * 2 }}"]:
        ref = _reference(t, msgs, False)
        assert ref != -2, t
        assert chat(t)(msgs) == ref, t
    # An int namespace attribute grown by a string: Jinja's error where reached.
    render = chat("{% set ns = namespace(n=0) %}{% for m in messages %}"
                  "{% set ns.n = ns.n + m.content %}{% endfor %}x")
    assert (render([("u", "a")]), render([])) == (-2, "x")
    assert chat("{% set ns = namespace(s=none) %}{% set ns.s = ns.s + 'a' %}x")([]) == -2


def test_chat_and_or_of_a_failing_operand(chat):
    """``a and b`` / ``a or b`` of a right operand that surely fails (Jinja's
    error, see analyze): the error where it is evaluated (a truthy for
    ``and``, a falsy for ``or``), else the left (outputs: jinja2's)."""
    from test_chat_differential import _reference
    fail = "('a' < 1)"
    lefts = ["messages | length > 2", "messages | length > 1", "messages[0].role",
             "messages | length - 2", "messages[0].role == 'x'"]
    templates = []
    for left in lefts:
        for op in ("and", "or"):
            x = "(" + left + ") " + op + " " + fail
            templates += ["{{ " + x + " }}|", "{% if " + x + " %}y{% endif %}|",
                          "{{ 'y' if " + x + " else 'n' }}|",
                          "{{ (" + x + ") " + op + " 1 }}|", "{{ 1 " + op + " (" + x + ") }}|"]
    # Of a left only a truth value (the messages, a message): that of both.
    for left in ("messages", "messages[0]", "messages | length > 1 and messages"):
        for op in ("and", "or"):
            templates.append("{% set x = " + left + " " + op + " " + fail + " %}"
                             "{% if x %}y{% endif %}|")
    for msgs in ([("user", "u"), ("assistant", "a")], [("user", "u")], []):
        for t in templates:
            assert chat(t)(msgs) == _reference(t, msgs, False), (t, msgs)


def test_chat_literal_of_a_failing_item(chat):
    """A list or dict literal of an item that always fails (Jinja's error,
    see analyze): Jinja's error where it is evaluated (its items are, all
    of them), not before (outputs: jinja2's)."""
    from test_chat_differential import _reference
    lits = ["[1, none + 1]", "[none + 1][0]", "['a', ('a' < 1)] | length",
            "{'a': 1, 'b': -'x'}", "({'a': none + 1}).a", "[[1, 'a' - 1]] | length",
            "dict({'a': 1}, k=[none + 1]) | tojson", "(dict(messages[0], k=none + 1)).role"]
    templates = []
    for lit in lits:
        templates += ["{% if messages | length > 1 %}{{ " + lit + " }}{% endif %}|",
                      "{{ (" + lit + ") if messages | length > 1 else 'n' }}|",
                      "{% for m in messages %}{% set x = " + lit + " %}{% endfor %}|"]
    # (a namespace's attributes: each evaluated)
    for attr in ("[none + 1]", "{'k': none + 1}", "none + 1"):
        templates.append("{% if messages | length > 1 %}{% set ns = namespace(a='q', b="
                         + attr + ") %}{{ ns.a }}{% endif %}|")
    for msgs in ([("user", "u"), ("assistant", "a")], [("user", "u")], []):
        for t in templates:
            assert chat(t)(msgs) == _reference(t, msgs, False), (t, msgs)


def test_chat_first_last_of_a_selection(chat):
    """``| first`` of a selection of the messages (selectattr, rejectattr;
    also listed): its first message, of an empty one undefined; ``| last``
    of a listed one its last (of a generator Python's error, see analyze)
    (outputs: jinja2's)."""
    from test_chat_differential import _reference
    sels = ["messages | selectattr('role', 'equalto', 'system')",
            "messages | rejectattr('role', 'equalto', 'user')",
            "messages[1:] | selectattr('content')",
            "messages | selectattr('role', 'equalto', 'user') | list"]
    templates = []
    for sel in sels:
        for filt in ("first", "last"):
            x = "(" + sel + " | " + filt + ")"
            templates += ["{{ " + x + ".content }}|{{ " + x + " is defined }}",
                          "{% set m = " + x + " %}{% if m %}[{{ m.role }}]{% endif %}"]
    # (of an empty selection known when translating: undefined)
    for filt in ("first", "last"):
        templates.append("{{ ('abc' | selectattr('x') | list | " + filt + ") is defined }}")
    for msgs in ([("system", "s"), ("user", "u"), ("assistant", "")],
                 [("user", "u"), ("assistant", "a"), ("user", "v")], [("user", "")], []):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert chat(t)(msgs) == ref, (t, msgs)


def test_chat_int_default(chat):
    """``x | int(d)`` (``int(default=d)``) of a string or a value of the
    tools, d a constant int: Jinja's int, d where no int is read (not a
    number, none, an array, an object, inf)."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}{{ m.content | int(7) }},{{ m.content | int(default=-3) + 1 }},"
        "{{ (m.content | int(0)) == 0 }};{% endfor %}",
        "{% for x in tools %}{{ x.v | int(9) }},{% endfor %}"]
    contents = ["12", " -4 ", "1.5", "1e3", "x", "", "0", "000", "inf", "1_0", "-0.0", "0.0",
                "  ", "-", "+", ".5", "5.", "-0.5", "nan", "1e", "1e400", "0x1", "1__0", "-00"]
    t = templates[0]
    for c in contents:
        msgs = [("user", c), ("assistant", "abc")]
        ref = _reference(t, msgs, False)
        assert ref != -2 and chat(t)(msgs) == ref, (t, c)
    tools = [{"v": v} for v in (3, "8", "z", None, [1], {"a": 1}, 2.5, True)]
    t = templates[1]
    ref = _reference(t, [], False, tools=tools)
    assert ref != -2 and chat(t)([], tools=tools) == ref
    # Fails (expected): an int beyond 32 bits (the C's error).
    msgs = [("user", "9" * 12)]
    assert _reference(templates[0], msgs, False) != -2 and chat(templates[0])(msgs) == -2
    # A default beyond 32 bits (as an int constant): not translated.
    for d in ("2147483648", "-2147483648", "1099511627776"):
        with pytest.raises(UnsupportedError):
            chat("{% for m in messages %}{{ m.content | int(" + d + ") }}{% endfor %}")


def test_chat_str_format(chat):
    """``'...{}...'.format(a, ...)`` of a constant format of ``{}``,
    ``{0}``, ``{name}``, ``{{``, ``}}``: Python's, each field its argument's
    str (as ``~``); the arguments evaluated first, in order."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}{{ '<{}>'.format(m.role) }}"
        "{{ '{}: {}{{x}}'.format(m.role, m.content) }}"
        "{{ '[{}|{}|{}]'.format(m.nope, none, loop.index) }}{% endfor %}",
        "{{ '{0}{1}{0}'.format(messages | length, true) }}{{ '{a}-{b}'.format(b=1.5, a='x') }}"
        "{{ 'k'.format() }}{{ '{}'.format(1, 2) }}{{ '{0}{x}'.format('p', x=[1]) }}"
        "{{ '{\u0661}'.format(5, 6) }}",
        "{% for m in messages %}{{ ('{}='.format(m.role)) ~ '{}'.format([m.content]) | length }}"
        "{% endfor %}",
        "{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + m.role %}"
        "{{ '({})'.format(ns.s) }}{% endfor %}",
        "{% macro f(m) %}{{ m.role }}{% endmacro %}{% for m in messages %}"
        "{{ '{}/{}'.format(f(m), m.role) }}{{ '{1}{0}{1}'.format(m.role ~ '!', f(m)) }}"
        "{% endfor %}"]
    for msgs in ([("user", "ab"), ("assistant", "<x")], [("system", "")], []):
        for t in templates:
            assert chat(t)(msgs) == _reference(t, msgs, False), (t, msgs)
    # An argument evaluated once (a macro's output: one call).
    code = generate(_BYTES, chat_template="{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}"
                    "{% endif %}{{ n }}{% endmacro %}{{ '{0}{0}{0}'.format(r(2)) }}")
    assert code.count("_m0_r, ") == 1, code
    # Of a format spec, a conversion, an attribute of a field: not
    # translated this way.
    # A keyword not ASCII (Python's source NFKC), a keyword repeated
    # (Jinja's SyntaxError at the compile): not translated.
    for t in ("{{ '{:>3}'.format(messages | length) }}", "{{ '{!r}'.format(messages[0].role) }}",
              "{{ '{0.role}'.format(messages[0]) }}", "{{ '{fi}'.format(\ufb01=1) }}",
              "{{ '{a}'.format(a=1, a=2) }}"):
        with pytest.raises(UnsupportedError):
            chat(t)
    # Of a missing argument, auto and manual numbering mixed: Python's error.
    for t in ("{{ '{} {}'.format(messages | length) }}", "{{ '{a}'.format(b=1) }}",
              "{{ '{}{0}'.format(1) }}", "{{ '{'.format() }}", "{{ '{\u00b2}'.format(1) }}",
              "{{ '{0:{'.format(1) }}", "{{ '{99999999999999999999}'.format(1) }}",
              "{{ '{ }{0x}'.format(1) }}", "{{ 'x'.format((1 // 0)) }}",
              "{{ 'x'.format(messages[0].nope.x, 1) }}", "{{ ''.format(a=(1 // 0)) }}"):
        assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2, t


def test_chat_percent_format(chat):
    """``'...%s...' % x`` (``% (a, b, ...)``) of a constant format of %s and
    %%: Python's, each argument its str (as ``~``)."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}{{ '<%s>' % m.role }}{{ '%s: %s%%' % (m.role, m.content) }}"
        "{{ '[%s|%s|%s]' % (m.nope, none, loop.index) }}{% endfor %}",
        "{{ '%s' % (messages | length) }}{{ '%s%s' % (true, 1.5) }}{{ 'a%%b' % () }}",
        "{% for m in messages %}{{ ('%s=' % m.role) ~ ('%s' % [m.content]) | length }}{% endfor %}",
        "{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + m.role %}"
        "{{ '(%s)' % ns.s }}{% endfor %}",
        "{% macro f(m) %}{{ m.role }}{% endmacro %}{% for m in messages %}"
        "{{ '%s/%s' % (f(m), m.role) }}{% endfor %}"]
    for msgs in ([("user", "ab"), ("assistant", "<x")], [("system", "")], []):
        for t in templates:
            assert chat(t)(msgs) == _reference(t, msgs, False), (t, msgs)
    # Of other conversions, of a mapping key: not translated this way.
    for t in ("{{ '%d' % (messages | length) }}", "{{ '%(a)s' % messages[0] }}"):
        with pytest.raises(UnsupportedError):
            chat(t)
    # Of a wrong count: Python's TypeError.
    # (of an argument not translated, its error or not: the same)
    for t in ("{{ '%s %s' % (messages | length) }}", "{{ '%s' % (1, 2) }}",
              "{{ '%s' % (messages[0].items(), 1) }}", "{{ '%s' % (messages[0].nope.x, 1) }}"):
        assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2


def test_chat_format_filter(chat):
    """``fmt | format(a, ...)``: Jinja's ``fmt % (a, ...)``, of a constant
    format of %s and %% (see test_chat_percent_format; outputs: jinja2's)."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}{{ '<%s>' | format(m.role) }}"
        "{{ '%s: %s%%' | format(m.role, m.content) }}{{ '[%s]' | format(m.nope) }}"
        "{% endfor %}",
        "{{ 'a%%b' | format }}{{ 'x' | format() }}{{ '%s' | format(messages | length) }}"
        "{{ '%s' | format([1, 2]) }}{{ '%s|%s' | format(none, true) }}",
    ]
    for msgs in ([("user", "ab"), ("assistant", "<x")], [("system", "")]):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert ref != -2, t
            assert chat(t)(msgs) == ref, (t, msgs)
    # Of a wrong count: Python's TypeError; of other conversions, of
    # keywords, of a format not a constant: not translated.
    # (of one argument a dict, a list: a tuple of it, not % of it; of
    # arguments and keywords both Jinja's FilterArgumentError, the arguments
    # evaluated first)
    for t in ("{{ '%s %s' | format(1) }}", "{{ '%s' | format }}", "{{ '%s' | format(1, 2) }}",
              "{{ 'x' | format({'a': 1}) }}", "{{ 'x' | format([1]) }}",
              "{{ '%s' | format(1, a=2) }}", "{{ 'x' | format(messages | length, a=2) }}"):
        assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2
    t = "{{ '%s' | format({'a': 1}) }}{{ '%s' | format([1]) }}"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) != -2
    for t in ("{{ '%d' | format(1) }}", "{{ '%(a)s' | format(a=1) }}", "{{ 'x' | format(a=2) }}",
              "{% for m in messages %}{{ '%s' | format(m) }}{% endfor %}",
              "{{ messages[0].content | format(1) }}"):
        with pytest.raises(UnsupportedError):
            chat(t)


def test_chat_map_length(chat):
    """``x | map('length')`` (``count`` alike): Jinja's length of each item
    of Python's iteration of x (a string's code points, an array's, an
    object's items), a list of ints (outputs: jinja2's); of an item
    without a length (a number, none, a bool) Python's error."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f\u00e4", "d": {"a": 1, "b": [1, 2]}}},
             {"type": "function", "function": {"name": "", "d": []}}]
    templates = [
        "{{ messages | map(attribute='content') | map('length') | list }}"
        "{{ messages | map(attribute='content') | map('count') | sum }}",
        "{{ ['a', 'bb', ''] | map('length') | join(',') }}{{ 'xyz' | map('length') | list }}"
        "{{ none | map('length') | list }}{{ [] | map('length') | list }}",
        "{{ tools | map(attribute='function.name') | map('length') | list }}"
        "{{ tools | map(attribute='function.d') | map('length') | max }}"
        "{{ tools | map('length') | list }}",
        "{% for n in messages | map(attribute='role') | map('length') %}{{ n + 1 }},{% endfor %}"
        "{{ (messages | map(attribute='content') | map('length') | list | first) is number }}",
        "{% set ns = namespace(l=[]) %}{% for m in messages %}{% set ns.l = ns.l + [m.role] %}"
        "{% endfor %}{{ ns.l | map('length') | sum }}",
    ]
    for msgs in ([], [("user", "ab\u00e9"), ("assistant", "")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, t
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # (an item without a length: Python's TypeError, the render fails)
    for t in ("{{ [1, 2] | map('length') | list }}", "{{ [none] | map('count') | list }}",
              "{{ tools | map(attribute='type') | map('length') | list }}"
              "{{ (tools | map('length') | list)[0] + [1, 'a'] | map('length') | sum }}"):
        assert chat(t)([("user", "a")], tools=tools) \
            == _reference(t, [("user", "a")], False, tools=tools)
    # (of a Markup item its length: no repr taken)
    t = "{{ ['<a>' | safe, 'b'] | map('length') | list }}"
    assert chat(t)([]) == _reference(t, [], False) == "[3, 1]"
    # Of the messages, a selection (each a message as a value: all its
    # keys, the C API's fields only) not translated, as of a string filter.
    for t in ("{{ messages | map('length') | list }}", "{{ messages | map('count') | first }}",
              "{{ messages | selectattr('role') | map('length') | list }}",
              "{{ messages | map('upper') | list }}",
              "{{ messages | rejectattr('role', 'equalto', 'x') | map('trim') | join }}"):
        with pytest.raises(UnsupportedError, match="message as a value"):
            chat(t)


def test_chat_groupby(chat):
    """``for g in x | groupby(attribute, case_sensitive=c)`` (constants; g
    used as g.grouper, g.list, g[0], g[1] only) and ``for k, l in x |
    groupby(...)``: Jinja's groups of Python's sorted of x by the
    attribute (without c a string's lower), the grouper of a group its
    first item's attribute (outputs: jinja2's; keys Python cannot order,
    two none, undefined, a list or a dict of more than one item: the render
    fails); a group as a value (Python's tuple), other arguments, the
    messages not translated."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": n, "t": t, "k": k}}
             for n, t, k in [("a", "x", 2), ("b", "Y", 1), ("c", "X", 2.0), ("d", "y", True)]]
    templates = [
        "{% for g in tools | groupby('function.t') %}{{ g.grouper }}:{{ g.list | length }}"
        "{% for t in g.list %}{{ t.function.name }}{% endfor %};{% endfor %}",
        "{% for g in tools | groupby('function.t', case_sensitive=true) %}{{ g[0] }}"
        "{{ g[1] | map(attribute='function.name') | join }};{% endfor %}",
        "{% for k, l in tools | groupby('function.k') %}{{ k }}={{ l | length }}"
        "{% if loop.last %}.{% endif %};{% else %}none{% endfor %}",
        "{% for k, l in messages | map(attribute='content') | groupby(0) %}{{ k }}{{ l }};"
        "{% endfor %}",
        "{% for g in [{'a': 'b'}, {'a': 'A'}, {'a': 'a'}] | groupby('a') %}{{ g.grouper }}"
        "{{ g.list | tojson }}{% endfor %}{% for g in [] | groupby('a') %}x{% endfor %}",
        "{% for g in ['ab', 'b', 'Ac'] | groupby(0) %}{{ g.grouper }}{{ g.list }}{% endfor %}",
        "{% for g in [{'a': [2]}, {'a': [1, 'x']}, {'a': [1, 'x']}, {'a': []}] | groupby('a') %}"
        "{{ g.grouper }}{{ g[-1] | length }}{{ g[-2] }};{% endfor %}",
        "{% for g in tools | groupby('function.t') %}{% for t in g.list %}"
        "{{ loop.previtem.function.name if loop.previtem }}{% endfor %};{% endfor %}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "c"), ("user", "Ax")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, t
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # (keys Python cannot order: the render fails; one item: not compared)
    for t in ("{% for g in [{'a': 1}, {'b': 1}] | groupby('a') %}{{ g.grouper }}{% endfor %}",
              "{% for g in [{'a': 1}, {'a': 'x'}] | groupby('a') %}{{ g.grouper }}{% endfor %}",
              "{% for g in [{'a': none}, {'a': none}] | groupby('a') %}x{% endfor %}",
              "{% for g in [{'a': {}}, {'a': {}}] | groupby('a') %}x{% endfor %}",
              "{% for g in [{'b': 1}] | groupby('a') %}[{{ g.grouper }}]{% endfor %}",
              "{% for g in (tools[0] if messages else none) | groupby('a') %}x{% endfor %}"):
        ref = _reference(t, [], False)
        assert chat(t)([]) == ref, t
    for t in ("{{ tools | groupby('function.t') }}",
              "{{ tools | groupby('function.t') | list }}",
              "{% for g in tools | groupby('function.t') %}{{ g }}{% endfor %}",
              "{% for g in tools | groupby('function.t') %}{{ g | tojson }}{% endfor %}",
              "{% for g in tools | groupby('function.t') %}{{ loop.previtem }}{% endfor %}",
              "{% for g in tools | groupby('function.t', 'd') %}{{ g[0] }}{% endfor %}",
              "{% for g in tools | groupby(messages | length) %}{{ g[0] }}{% endfor %}",
              "{% for k, l in messages | groupby('role') %}{{ k }}{% endfor %}",
              "{% for a, b, c in tools | groupby('function.t') %}{{ a }}{% endfor %}",
              "{% for g in tools | groupby('function.t') %}{{ g.grouper }}{% set g = 1 %}"
              "{% endfor %}",
              "{% for g in tools | groupby('function.t') %}{% for i in [1] %}{% set g = 1 %}"
              "{% endfor %}{{ g.grouper }}{% endfor %}",
              "{% for g in tools | groupby('function.t') %}{% if false %}{% set g = 1 %}"
              "{% endif %}{{ g }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="groupby"):
            chat(t)


def test_chat_select_runtime_argument(chat):
    """``x | selectattr(name, test, arg)`` (rejectattr, select, reject
    alike) of the test equalto / eq / == / ne / != / in and an argument known
    only at the render: Python's == of the attribute and it, Python's in
    (outputs: jinja2's; its error the render's); of the messages as their
    dicts; an argument holding a message not translated."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": n, "x": [1, 2]}} for n in "abc"]
    last = "(messages[-1].role if messages else 'user')"
    templates = [
        "{% set r = " + last + " %}{{ messages | selectattr('role', 'equalto', r) | list "
        "| length }}{{ messages | rejectattr('role', '!=', r) | map(attribute='content') "
        "| join(',') }}",
        "{{ messages | rejectattr('role', 'in', ['system', " + last + "]) "
        "| map(attribute='content') | join(',') }}",
        "{% set names = ['b', messages | length | string, 'c'] %}"
        "{{ tools | selectattr('function.name', 'in', names) | map(attribute='function.name')"
        " | list }}{{ tools | rejectattr('function.x', 'eq', [1, messages | length]) | list "
        "| length }}",
        "{{ [1, 2, 3, 'a', 'u'] | select('in', messages | map(attribute='content') | list) "
        "| list }}{{ ['a', 'ab', 'c', ''] | select('in', messages[0].content if messages "
        "else 'xa') | list }}",
        "{{ [1, 2, none] | select('ne', messages | length) | list }}"
        "{{ [none, 1, 'a'] | reject('equalto', 'a' if messages else none) | list }}"
        "{{ [1, 1.0, true, '1', 2] | select('==', messages | length - 1) | list }}"
        "{{ [1, 1.5, 2.0] | reject('ne', 1.5) | list }}",
        "{{ ['type', 'x', 1] | select('in', tools[0]) | list }}",
        "{{ tools | map(attribute='function') | selectattr('x', 'in', [[1, 2], "
        "messages | length]) | map(attribute='name') | join }}",
        "{% for m in messages %}{{ messages | selectattr('content', 'eq', m.content) "
        "| list | length }}{% endfor %}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "a"), ("user", "u")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    for t in ("{{ [1] | select('in', messages | length) | list }}",
              "{{ [[1]] | select('in', tools[0]) | list }}",
              "{{ [1] | select('in', messages[0].content) | list }}",
              "{{ tools | selectattr('function.name', 'in', messages | length) | list }}",
              "{{ ['a'] | select('in', none) | list }}"):
        msgs = [("user", "ab")]
        assert _reference(t, msgs, False, tools=tools) == -2, t
        assert chat(t)(msgs, tools=tools) == -2, t
    for t in ("{{ [1] | select('equalto', messages[0]) | list }}",
              "{{ [1] | select('in', [messages[0]]) | list }}",
              "{{ (messages | selectattr('role', '==', " + last + ") | first).content }}",
              # (a message's dict and another dict: see P_jeq)
              "{{ messages | select('==', tools[0]) | list | length }}",
              "{{ messages | reject('in', [tools[0], 1]) | list | length }}",
              "{{ tools | select('in', messages | list) | list | length }}",
              "{{ tools | rejectattr('function', 'in', messages | list) | list | length }}"):
        with pytest.raises(UnsupportedError, match="message"):
            chat(t)
    # An argument not known as a value: not translated (its own reason).
    with pytest.raises(UnsupportedError, match="key not a string constant"):
        chat("{{ [1] | select('in', {1: 'a', 'b': messages | length}) | list }}")


def test_chat_select_type_tests(chat):
    """``x | selectattr(name, test)`` (rejectattr, select, reject alike) of
    the type tests number, integer, float, boolean, true, false, mapping,
    iterable, sequence: Jinja's of each item's attribute (of undefined
    iterable, sequence; of a bool a number), of the messages too (their
    fields strings, none, undefined)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f", "x": [1, 2], "n": None, "i": 3,
                                               "f": 1.5, "e": 1e3, "b": True, "c": False,
                                               "d": {"k": 1}}}]
    vals = "[1, 1.0, true, false, '1', none, [1], {}, nope, messages | length]"
    templates = []
    for test in ("number", "integer", "float", "boolean", "true", "false", "mapping",
                 "iterable", "sequence"):
        templates.append(
            "{{ tools[0].function.values() | list | select('" + test + "') | list }}"
            "{{ [tools[0].function, {'a': 1}, 'ab'] | selectattr('d', '" + test + "') "
            "| list | length }}{{ " + vals + " | select('" + test + "') | list }}"
            "{{ messages | selectattr('content', '" + test + "') | list | length }}"
            "{{ messages | rejectattr('nope', '" + test + "') | map(attribute='role') "
            "| join(',') }}{% for c in (messages[0].content if messages else 'ab') "
            "| selectattr('x', '" + test + "') %}{{ c }}{% endfor %}"
            "{{ (messages[0].content if messages else 'ab') | selectattr('x', '" + test + "') "
            "| list }}{{ 'ab' | rejectattr('x', '" + test + "') | list | length }}"
            "{{ none | selectattr('x', '" + test + "') | list }}")
    for msgs in ([], [("user", "ab"), ("assistant", None)]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # JSON's number forms (as the C API's text): of a fraction or an
    # exponent a float, else an int (also beyond 64 bits).
    raw = '[{"e": 1e5, "E": 1E5, "z": -0, "fz": -0.0, "big": 123456789012345678901234567890}]'
    for test in ("integer", "float", "number"):
        t = "{{ tools[0].values() | list | select('" + test + "') | list | length }}"
        assert chat(t)([], tools=raw) == _reference(t, [], False, tools=json.loads(raw))


def test_chat_select_mod_tests(chat):
    """``x | select('odd')`` (even; divisibleby with a constant int; reject,
    selectattr, rejectattr alike) of a value of the tools, a list literal:
    Python's value % 2 == 1 (== 0, % n == 0) of its items (an int, a bool);
    of another item (a string, none, a list), of n 0 Jinja's error."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f", "x": [1, 2, 3, -4, 6, True, False],
                                               "s": ["a"], "n": [1, None], "k": 2}},
             {"type": "function", "function": {"name": "g", "k": 3}}]
    templates = [
        "{{ tools[0].function.x | select('odd') | list }}"
        "{{ tools[0].function.x | reject('even') | list }}"
        "{{ tools[0].function.x | select('divisibleby', 3) | list }}"
        "{{ tools[0].function.x | reject('divisibleby', -2) | list }}",
        "{{ [1, 2, 3, true] | select('odd') | list }}{{ [4, 5] | select('even') | first }}"
        "{{ tools | selectattr('function.k', 'odd') | map(attribute='function.name') | list }}",
        "{% for x in tools[0].function.x | select('divisibleby', 2) %}{{ x }},{% endfor %}"
        "{{ tools[0].function.x | select('divisibleby', true) | list | length }}",
    ]
    for t in templates:
        ref = _reference(t, [], False, tools=tools)
        assert ref != -2, t
        assert chat(t)([], tools=tools) == ref, t
    # A string: Python's % format of it (one conversion: a string, never
    # equal to an int; else its error), also of the divisor 0.
    fmts = ["%d", "a%%b%s", "%-+ #0ld", "%.d", "%5.2f", "%c", "%r", "%u", "%x"]
    t = ("{{ tools[0].function.f | select('odd') | list }}"
         "{{ tools[0].function.f[:-1] | reject('divisibleby', 0) | list | length }}"
         "{{ tools[0].function.f | select('divisibleby', 1114111) | list }}"
         "{{ tools[0].function.f | select('even') | first }}")
    ftools = [{"type": "function", "function": {"name": "f", "f": [*fmts, 3]}}]
    ref = _reference(t, [], False, tools=ftools)
    assert ref != -2
    assert chat(t)([], tools=ftools) == ref
    for f, n in (("a", 2), ("%d %d", 2), ("%(x)d", 2), ("%*d", 2), ("%", 2), ("%y", 2),
                 ("%%", 2), ("%5%", 2), ("%hhd", 2), ("%.*d", 2), ("%c", -2),
                 ("%c", 1114112), ("%1234567890d", 2)):
        t = "{{ tools[0].function.f | select('divisibleby', %d) | list }}" % n
        ftools = [{"type": "function", "function": {"name": "f", "f": [f]}}]
        if f != "%1234567890d":  # (Python's: its string; not translated, see docs)
            assert _reference(t, [], False, tools=ftools) == -2, f
        assert chat(t)([], tools=ftools) == -2, f
    # Of the messages (their dicts: Python's error), its first (no later
    # item tested: of a string after it no error).
    for t in ("{{ messages | select('odd') | list | length }}",
              "{{ messages | selectattr('role', 'even') | list | length }}",
              "{{ [3, 'a'] | select('odd') | first }}{{ tools[0].function.x | select('even') "
              "| first }}"):
        for msgs in ([], [("user", "a")]):
            assert chat(t)(msgs, tools=tools) == _reference(t, msgs, False, tools=tools), t
    # Other arguments (Jinja's TypeError of a tested item; a divisor not a
    # constant int within 32 bits): not translated.
    for t in ("{{ [1] | select('odd', 3) | list }}", "{{ [1] | select('divisibleby') | list }}",
              "{{ [1] | select('divisibleby', 1.5) | list }}",
              "{{ [1] | select('divisibleby', 'a') | list }}",
              "{{ [1] | select('divisibleby', 4294967296) | list }}"):
        with pytest.raises(UnsupportedError):
            chat(t)
    # Python's error: of a string, none; of n 0 (an item tested).
    for t in ("{{ tools[0].function.s | select('odd') | list }}",
              "{{ tools[0].function.n | reject('even') | list }}",
              "{{ tools[0].function.x | select('divisibleby', 0) | list }}",
              "{{ tools | selectattr('function.name', 'even') | list }}"):
        assert _reference(t, [], False, tools=tools) == -2, t
        assert chat(t)([], tools=tools) == -2, t


def test_chat_mod_test_of_a_string(chat):
    """``x is odd`` (even, divisibleby; ``x % n == r``, ``!=``) of a value
    of the tools a string: Python's % format of it (exactly one conversion:
    a string, never equal to an int; else its error); of an int, a bool
    its remainder."""
    from test_chat_differential import _reference
    f = {"name": "f", "s": "%d", "t": "a%%b%s", "n": 7, "b": True, "c": "%c", "x": "a"}
    tools = [{"type": "function", "function": f}]
    t = ("{% set g = tools[0].function %}{{ g.s is odd }}{{ g.s is not even }}"
         "{{ g.t is divisibleby 3 }}{{ g.n is odd }}{{ g.b is even }}{{ g.s % 2 == 0 }}"
         "{{ g.t % 3 != 1 }}{{ g.c is divisibleby 1114111 }}{{ g.s is divisibleby 0 }}"
         "{% if g.s is odd %}O{% else %}E{% endif %}{{ 0 == g.s % 2 }}{{ g.s % 2 != true }}"
         "{{ 1 != g.n % 3 }}{{ g.b % 2 == true }}")
    ref = _reference(t, [], False, tools=tools)
    assert ref != -2
    assert chat(t)([], tools=tools) == ref
    for t in ("{{ tools[0].function.x is odd }}", "{{ tools[0].function.c is divisibleby -2 }}",
              "{{ tools[0].function.n is divisibleby 0 }}"):
        assert _reference(t, [], False, tools=tools) == -2, t
        assert chat(t)([], tools=tools) == -2, t


def test_chat_select_order_tests(chat):
    """``x | selectattr(name, test, arg)`` (rejectattr, select, reject
    alike) of the tests gt / > / greaterthan, ge / >=, lt / < / lessthan,
    le / <=: Python's ordering of the attribute and the argument (a
    constant or a value known only at the render); a pair Python cannot
    order (a string and a number, none, undefined, a dict): the render
    fails, as Jinja's error."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": n, "i": i, "f": i / 2, "l": [i, "a"]}}
             for i, n in enumerate("abcd")]
    n = "(messages | length)"
    templates = [
        "{{ tools | selectattr('function.i', 'gt', 1) | map(attribute='function.name') | join }}"
        "{{ tools | rejectattr('function.f', '>=', " + n + " - 1) | list | length }}"
        "{{ tools | selectattr('function.l', '<', [2, 'b']) | list | length }}"
        "{{ tools | selectattr('function.name', 'lessthan', 'c') | list | length }}",
        "{{ [1, 2.5, true, 0, -3] | select('greaterthan', " + n + ") | list }}"
        "{{ [1, 2.5, true, 0, -3] | reject('<=', 1.5) | list }}"
        "{{ ['b', 'a', 'ab', ''] | select('>', 'a') | list }}{{ ['b', 'a'] | select('ge', 'b') "
        "| list }}{{ [[1], [1, 2], []] | select('lt', [1, 1]) | list }}",
        "{{ messages | selectattr('role', '>', 'b') | map(attribute='content') | join(',') }}"
        "{{ messages | rejectattr('content', 'le', messages[-1].content if messages else 'x') "
        "| list | length }}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "b"), ("system", "a")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    for t in ("{{ [1, 'a'] | select('>', 0) | list }}", "{{ [none] | select('lt', 1) | list }}",
              "{{ [{}] | select('<', {}) | list }}",
              "{{ tools | selectattr('nope', '>', 1) | list }}",
              "{{ messages | selectattr('content', '>', 1) | list | length }}"):
        msgs = [("user", "ab")]
        assert _reference(t, msgs, False, tools=tools) == -2, t
        assert chat(t)(msgs, tools=tools) == -2, t


def test_chat_generator_truth(chat):
    """The truth of a generator (map, select, reject, selectattr,
    rejectattr, unique, batch, slice) not iterated: true (Jinja's generator
    object), also of no items, of items whose test would fail; its operand
    and arguments evaluated (their error the render's)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f", "x": [1, "a"]}}]
    templates = [
        "{% if tools | selectattr('x', 'eq', 1) %}T{% else %}F{% endif %}"
        "{% if tools | map(attribute='nope') %}T{% endif %}"
        "{{ not (tools | rejectattr('type')) }}{{ 'T' if [] | select else 'F' }}",
        "{% if tools[0].function.x | select('>', 0) %}T{% endif %}"
        "{% if [1, 'a'] | reject('lt', 'b') | map('upper') %}T{% endif %}"
        "{% if tools | unique(attribute='type') %}U{% endif %}{% if [] | batch(2) %}B{% endif %}"
        "{% if messages | map(attribute='role') %}M{% endif %}"
        "{% if 'ab' | selectattr('x', 'none') %}S{% endif %}",
        "{% for m in messages %}{% if m.content | select('eq', 'q') %}{{ m.role }}{% endif %}"
        "{% endfor %}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", None)]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # Its operand's, an argument's error: the render's (here undefined's
    # attribute; of a selection of the messages, of a slice of them too).
    for t in ("{% if nope.x | map('upper') %}T{% endif %}",
              "{% if tools | map(attribute=messages[9].content) %}T{% endif %}",
              "{% if messages[messages[0].content | int:] | selectattr('role') %}T{% endif %}",
              "{% if messages[messages[0].content | int:] | select %}T{% endif %}"):
        assert _reference(t, [], False, tools=tools) == -2, t
        assert chat(t)([], tools=tools) == -2, t
    t = "{% if messages[messages[0].content | int:] | select %}T{% endif %}"
    msgs = [("user", "1"), ("user", "b")]
    assert _reference(t, msgs, False) == "T"
    assert chat(t)(msgs) == "T"


def test_chat_generator_tests(chat):
    """``g is <test>`` of a generator (map, select, reject, selectattr,
    rejectattr, unique, batch, slice) not iterated: Jinja's of a generator
    object (defined, iterable; no other); its operand and arguments
    evaluated (their error the render's)."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f", "x": [1, "a"]}}]
    gens = ["tools | selectattr('type')", "messages | selectattr('role')",
            "tools | map(attribute='type')", "[1, 2] | select", "'ab' | select",
            "messages | map(attribute='role') | unique", "tools | batch(2)"]
    tests = ["true", "false", "defined", "undefined", "none", "string", "number", "integer",
             "float", "boolean", "mapping", "iterable", "sequence", "callable"]
    for g in gens:
        t = "".join("{{ (" + g + ") is " + n + " }}" for n in tests)
        for msgs in ([], [("user", "1"), ("user", "b")]):
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, (t, msgs)
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # Its operand's, an argument's error: the render's.
    for t in ("{% if messages[messages[0].content | int:] | selectattr('role') is defined %}"
              "T{% endif %}",
              "{{ tools | map(attribute=messages[9].content) is string }}",
              "{{ nope.x | select is iterable }}",
              # (unique: Python's error of the call, not of its items)
              "{{ [1] | unique(x=1) is iterable }}", "{% if tools | unique(1, 2, 3) %}T{% endif %}",
              "{{ tools | unique(1, case_sensitive=2) is defined }}"):
        assert _reference(t, [], False, tools=tools) == -2, t
        assert chat(t)([], tools=tools) == -2, t


def test_chat_xmlattr(chat):
    """``d | xmlattr(autospace)`` (autospace a constant): Jinja's attribute
    string of a dict, a dict of the tools: per item (none, undefined
    skipped) the key and Python's str of the value escaped as markupsafe's,
    ``key="value"`` joined by a space, a space before (autospace, not empty);
    a key of whitespace, ``/``, ``>``, ``=`` or another operand: Jinja's
    error (the render fails); a message, a Markup in it, a float known only
    at the render not translated."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": "f<&>", "x": [1, "a'b"], "n": None,
                                               "d": {"k": 1.5}, "b": True}}]
    templates = [
        "<p{{ {'class': 'a\"b', 'id': messages | length, 'n': none, 'u': nope} | xmlattr }}>",
        "<p{{ tools[0].function | xmlattr }}>|{{ tools[0].function | xmlattr(false) }}",
        "[{{ {} | xmlattr }}]{{ {'a': none} | xmlattr }}{{ {'x-y': 1.0, 'z': [none]} | xmlattr }}",
        "{% for m in messages %}<m{{ {'role': m.role, 'c': m.content} | xmlattr }}/>{% endfor %}",
        "{{ dict(tools[0].function, extra='<') | xmlattr(autospace=0) }}",
        "{{ {'a b': none, 'c': '\\u00e9\\U0001F600'} | xmlattr }}",
    ]
    for msgs in ([], [("user", "a&b"), ("assistant", "<c>")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, t
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    for t in ("{{ {'a b': 1} | xmlattr }}", "{{ {'a/': 1} | xmlattr }}",
              "{{ {'a\\t': 1} | xmlattr }}", "{{ 'ab' | xmlattr }}", "{{ [1] | xmlattr }}",
              "{{ nope | xmlattr }}", "{{ none | xmlattr }}", "{{ {'=': 1} | xmlattr }}",
              "{{ 1.5 | xmlattr }}", "{{ tools[0] | xmlattr }}{{ tools | xmlattr }}"):
        try:
            ref = _reference(t, [], False, tools=tools)
        except AttributeError:  # (Python's: items() of a string, a list)
            ref = -2
        assert ref == -2, t
        assert chat(t)([], tools=tools) == -2, t
    for t in ("{{ messages[0] | xmlattr }}", "{{ {'a': messages[0]} | xmlattr }}",
              "{{ {'a': '<b>' | safe} | xmlattr }}", "{{ {'a': 1} | xmlattr(messages) }}",
              "{{ {'a': 1} | xmlattr(true, 1) }}", "{{ {'a': messages[9]} | xmlattr }}",
              "{{ (messages | length / 2) | xmlattr }}"):
        with pytest.raises(UnsupportedError, match="xmlattr"):
            chat(t)


def test_chat_slice(chat):
    """``x | slice(n[, fill])`` (n a constant int from 1; fill as batch's):
    Jinja's generator of n lists of Python's list of x in turn, the first
    len % n one item longer, each other one filled up with fill (outputs:
    jinja2's); as batch, a generator: as a value only its list."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": n, "x": [1, 2, 3]}} for n in "abcd"]
    templates = [
        "{{ [1, 2, 3, 4, 5] | slice(2) | list }}{{ 'abcde' | slice(3, '-') | list }}"
        "{{ [1, 2, 3, 4] | slice(2, 0) | list }}{{ [1, 2] | slice(5) | list }}",
        "{% for col in messages | map(attribute='role') | slice(2) %}{{ col | join('+') }};"
        "{% endfor %}",
        "{% for col in tools | slice(3, 'x') %}{% for t in col %}"
        "{{ t.function.name if t.function is defined else t }}{% endfor %}|{% endfor %}",
        "{{ tools[0].function.x | slice(1) | list }}{{ [] | slice(3) | list }}"
        "{{ range(messages | length + 1) | slice(2, fill_with=1.5) | list | tojson }}",
        "{{ (messages | map(attribute='content') | list | slice(4) | first) | length }}"
        "{{ [1, 2, 3] | slice(2, none) | list }}{{ {'a': 1, 'b': 2} | slice(3) | list }}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "c"), ("user", "")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, t
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    t = "{{ (tools[0].function.name if messages else none) | slice(2) | list }}"
    for msgs in ([], [("user", "a")]):
        assert chat(t)(msgs, tools=tools) \
            == _reference(t, msgs, False, tools=tools)
    for t in ("{{ [1] | slice(messages | length) | list }}", "{{ [1] | slice(0) | list }}",
              "{{ [1] | slice(2, tools[0].function.name if messages else none) | list }}",
              "{{ messages | slice(2) | list }}", "{{ [1] | slice(2) }}",
              "{{ [1] | slice(2, '<b>' | safe) | list }}", "{{ [1] | slice(65537) | list }}",
              "{% for r in 'a b c'.split() | slice(2) %}{{ r | join }}{% endfor %}",
              "{% for c in ['<b>' | safe] | slice(1) %}{{ c }}{% endfor %}",
              "{{ ['<b>' | safe] | slice(1) | first }}"):
        with pytest.raises(UnsupportedError, match="slice|generator of a generator|Markup"):
            chat(t)
    # (n lists in scratch, also of a short list: scratch full, the render -1)
    assert chat("{{ [1] | slice(65536) | list | length }}")([]) == -1


def test_chat_batch(chat):
    """``x | batch(n[, fill])`` (n a constant int from 1; fill not maybe
    none, undefined or a value of the tools; the constant none: no fill):
    Jinja's generator of lists of n items of Python's list of x, the last
    filled up with fill (outputs: jinja2's); a generator: as a value only
    its list (``| list``, a for, ``join``, ...); other arguments, a
    message as a value not translated."""
    from test_chat_differential import _reference
    tools = [{"type": "function", "function": {"name": n, "x": [1, 2, 3]}} for n in "abc"]
    templates = [
        "{{ [1, 2, 3, 4, 5] | batch(2) | list }}{{ 'abcde' | batch(3, '-') | list }}",
        "{% for row in messages | map(attribute='role') | batch(2) %}{{ row | join('+') }};"
        "{% endfor %}",
        "{% for row in tools | batch(2, 'x') %}{% for t in row %}"
        "{{ t.function.name if t.function is defined else t }}{% endfor %}|{% endfor %}",
        "{{ tools[0].function.x | batch(1) | list }}{{ [] | batch(3) | list }}"
        "{{ range(messages | length + 1) | batch(2, fill_with=0) | list }}",
        "{{ (messages | map(attribute='content') | list | batch(4) | first) | length }}"
        "{{ [1, 2, 3] | batch(5) | list | tojson }}{{ [1, 2, 3] | batch(2, none) | list }}",
        "{% for r in [1, 2, 3] | batch(2, 1.5) %}[{{ r | join(',') }}]{% endfor %}"
        "{{ [1, 2, 3] | batch(2, -0.25) | list | tojson }}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "c"), ("user", "")]):
        for t in templates:
            ref = _reference(t, msgs, False, tools=tools)
            assert ref != -2, t
            assert chat(t)(msgs, tools=tools) == ref, (t, msgs)
    # (of none, an int: Python's error, the render fails)
    t = "{{ (tools[0].function.name if messages else none) | batch(2) | list }}"
    for msgs in ([], [("user", "a")]):
        assert chat(t)(msgs, tools=tools) \
            == _reference(t, msgs, False, tools=tools)
    for t in ("{{ [1] | batch(messages | length) | list }}", "{{ [1] | batch(0) | list }}",
              "{{ [1] | batch(2, tools[0].function.name if messages else none) | list }}",
              "{{ messages | batch(2) | list }}",
              "{{ messages | map(attribute='role') | batch(2) | first }}",
              "{{ [1] | batch(2) }}", "{{ [1] | batch(2, x=1) | list }}",
              "{{ [1] | batch(2, '<b>' | safe) | list }}",
              "{{ [0] | batch(2, ['<b>' | safe]) | list }}",
              "{% for m in messages %}{{ [0] | batch(2, m) | list }}{% endfor %}",
              "{{ [0] | batch(2, messages) | list }}",
              "{{ [1] | batch(65537) | list }}", "{{ [1] | batch(2 ** 64) | list }}",
              "{% set fn = tools[0].function %}{% for r in (['x'] | map('string')) | batch(2) %}"
              "[{{ r | join(',') }}]{% endfor %}",
              "{% for r in 'a b c'.split() | batch(2, 1) %}{{ r | join }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="batch|generator of a generator"):
            chat(t)
    with pytest.raises(UnsupportedError) as x:
        chat("{{ [1, 2, 3] | map('string') | batch(2) | list }}")
    assert "messages" not in str(x.value)


def test_chat_loop_changed(chat):
    """``loop.changed(a, ...)``: true where its arguments differ from those
    of the loop's last call (Jinja's LoopContext.changed: per for, each
    run of it anew; calls anywhere in its body share it), where always
    evaluated in its statement (outputs: jinja2's); elsewhere (a branch of
    ``a if c else b``, the right of ``and`` / ``or``, an ``elif``, a
    statement with a macro call) not translated."""
    from test_chat_differential import _reference
    templates = [
        "{% for m in messages %}{% if loop.changed(m.role) %}[{{ m.role }}]{% endif %}"
        "{{ m.content }}{% endfor %}",
        "{% for m in messages %}{{ loop.changed(m.role) }}{{ loop.changed(m.role, 1) }}"
        "{% endfor %}",
        "{% for m in messages %}{% for c in m.content %}{{ loop.changed(c) | int }}"
        "{% endfor %}|{% endfor %}",
        "{% for m in messages %}{% set x = loop.changed(m.content | length > 1) %}"
        "{{ x }}{% if not loop.changed(m.role) %}={% endif %}{% endfor %}",
        "{% for m in messages %}{% if m.role == 'user' %}{{ loop.changed(m.role) }}"
        "{% endif %}{% if loop.first %}{% continue %}{% endif %}{{ loop.changed(m.role) }}"
        "{% endfor %}",
        "{% for i in range(4) %}{{ loop.changed(i // 2) }}{% endfor %}",
        # (a macro expanded twice, a caller called twice: each call anew)
        "{% macro f() %}{% for m in messages %}{{ loop.changed(m.role) }}{% endfor %}|"
        "{% endmacro %}{{ f() }}{{ f() }}",
        "{% macro f() %}{{ caller() }}{{ caller() }}{% endmacro %}{% for m in messages %}"
        "{% call f() %}{{ loop.changed(m.role) }}{% endcall %}{% endfor %}",
    ]
    msgs3 = [("user", "ab"), ("user", "ab"), ("assistant", "c"), ("assistant", "cc"),
             ("user", "d")]
    for msgs in ([], [("user", "a")], msgs3):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert ref != -2, t
            assert chat(t)(msgs) == ref, (t, msgs)
    for t in ("{% for m in messages %}{{ 1 if m.role else loop.changed(m.role) }}{% endfor %}",
              "{% for m in messages %}{{ m.role and loop.changed(m.role) }}{% endfor %}",
              "{% for m in messages %}{% if m.role == 'x' %}{% elif loop.changed(m.role) %}"
              "y{% endif %}{% endfor %}",
              "{% macro f() %}x{% endmacro %}{% for m in messages %}{{ f() }}"
              "{{ loop.changed(m.role) }}{% endfor %}",
              # (a message as a value kept from one iteration to the next)
              "{% for m in messages %}{{ loop.changed(m) }}{% endfor %}",
              "{% for m in messages %}{{ loop.changed(1, [m]) }}{% endfor %}"):
        with pytest.raises(UnsupportedError, match="loop.changed"):
            chat(t)
    # (in a for's test ``loop`` is undefined: Jinja's error)
    t = "{% for m in messages if loop.changed(m.role) %}{% endfor %}x"
    assert chat(t)([("user", "a")]) == _reference(t, [("user", "a")], False) == -2


def test_chat_range_value(chat):
    """``range(...)`` where only its items are taken (``in``, an index, the
    operand of ``list``, ``join``, ``sum``, ``length``, ...): Python's list
    of its ints (outputs: jinja2's); elsewhere (output, ``==``, ``string``,
    ``tojson``, ``set``: Jinja's range object) not translated."""
    from test_chat_differential import _reference
    templates = [
        "{{ range(3) | list }}{{ range(1, 7, 2) | join(',') }}{{ range(5) | sum }}"
        "{{ range(4, 0, -1) | list }}{{ range(0) | list }}{{ range(3, 1) | length }}",
        "{{ range(messages | length) | list }}{{ range(messages | length + 2)[-1] }}"
        "{{ (messages | length) in range(1, 3) }}{{ 2 not in range(0, 9, 2) }}",
        "{% for m in messages %}{{ loop.index0 in range(1, 5, 2) }}"
        "{{ range(loop.index) | join('-') }}{% endfor %}",
        "{{ range(5) | reverse | join }}{{ range(5) | max }}{{ range(5) | first }}"
        "{{ range(5) | last }}{{ range(5) | count }}"
        "{{ range(3) | map('string') | join('+') if false else range(2) | sort | list }}",
    ]
    for msgs in ([], [("user", "ab"), ("assistant", "c")]):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert ref != -2, t
            assert chat(t)(msgs) == ref, (t, msgs)
    # (beyond MAX_RANGE items: Jinja's error, the render fails; MAX_RANGE
    # items in scratch: of a cap too small (the driver's 4096) -1)
    t = "{{ range(messages | length * 100001) | length }}"
    for msgs in ([], [("user", "a")]):
        assert chat(t)(msgs) == _reference(t, msgs, False)
    t = "{{ range(messages | length * 100000) | length }}"
    assert chat(t)([("user", "a")]) == -1
    for t in ("{{ range(3) }}", "{{ range(3) == [0, 1, 2] }}", "{{ range(3) | string }}",
              "{% set r = range(3) %}{{ r | list }}", "{{ range(2) ~ 'x' }}",
              "{{ range(3) | tojson }}"):
        with pytest.raises(UnsupportedError, match="range"):
            chat(t)


def test_chat_tuple_variable(chat):
    """``{% set x = (a, b) %}`` read only for its items (``in``, a for, an
    index, ``join``, ``length``, ...): Jinja's tuple, the same as a list of
    its items (outputs: jinja2's); read otherwise (output, ``==``, set to
    another name, a macro's argument) not translated (its repr, ==)."""
    from test_chat_differential import _reference
    roles = "{% set roles = ('user', 'assistant') %}"
    templates = [
        roles + "{% for m in messages %}{% if m.role in roles %}{{ m.role }}{% endif %}"
        "{% if m.role not in roles %}-{% endif %}{% endfor %}",
        roles + "{% for r in roles %}{{ loop.index }}{{ r }}{% endfor %}{{ roles | join(',') }}"
        "{{ roles | length }}{{ roles[1] }}{{ roles | tojson }}{{ roles | last }}"
        "{{ roles | reverse | join }}{{ roles | first }}{{ roles | list }}",
        roles + "{% for m in messages | selectattr('role', 'in', roles) %}{{ m.content }}"
        "{% endfor %}",
        "{% set t = (1, 2, 3) %}{{ t | sum }}{{ t | max }}{{ t[-1] }}{{ 2 in t }}"
        "{{ (messages | length) in t }}",
        "{% if messages %}{% set t = ('a',) %}{% else %}{% set t = ['b', 'c'] %}{% endif %}"
        "{{ t | join('+') }}",
        "{% set t = () %}{{ t | length }}{% for x in t %}x{% else %}e{% endfor %}",
        # (another variable of the name: a macro's, a for's target, a
        # macro's parameter)
        "{% macro f() %}{% set r = (1,) %}{{ r | length }}{% endmacro %}{% set r = 'x' %}{{ r }}",
        "{% macro f() %}{% set r = (1, 2) %}{{ r | sum }}{% endmacro %}{{ f() }}"
        "{% set r = 'x' %}{{ r }}",
        "{% set r = (1, 2) %}{% for r in ['a'] %}{{ r }}{% endfor %}{{ r | join }}",
        "{% macro g(r) %}{{ r }}{% endmacro %}{% set r = (1,) %}{{ g('z') }}{{ r | length }}",
    ]
    for msgs in ([], [("user", "ab"), ("system", "s"), ("assistant", "<x")]):
        for t in templates:
            ref = _reference(t, msgs, False)
            assert ref != -2, t
            assert chat(t)(msgs) == ref, (t, msgs)
    for t in ("{% set t = (1, 2) %}{{ t }}", "{% set t = (1, 2) %}{{ t == [1, 2] }}",
              "{% set t = (1, 2) %}{% set u = t %}{{ u | length }}",
              "{% macro f(x) %}{{ x | length }}{% endmacro %}{% set t = (1,) %}{{ f(t) }}",
              "{% set t = (1, 2) %}{{ t | string }}", "{% set t = ((1, 2),) %}{{ t | length }}",
              "{% set t = (1, 2) %}{% for x in [] %}{% else %}{{ t }}{% set t = 1 %}{% endfor %}",
              "{% set t = (1, 2) %}{% for x in [1] %}{{ t }}{% set t = 1 %}{% endfor %}",
              "{% if false %}{% set t = (1,) %}{% endif %}{% set t = 'x' %}{{ t }}"):
        with pytest.raises(UnsupportedError, match="(?i)tuple"):
            chat(t)


def test_chat_affix_of_a_tuple(chat):
    """``s.startswith(('a', 'b'))`` / ``endswith``: of a tuple of string
    constants Python's (one of them an affix), its operand a string, none,
    undefined (outputs: jinja2's)."""
    from test_chat_differential import _reference
    templates = []
    for obj in ("m.content", "m.role", "m.nope", "(m.content or none)"):
        for name in ("startswith", "endswith"):
            for tup in ("('<', 'u')", "('x',)", "('', 'q')", "('ab', 'a', 'b')"):
                templates.append("{% for m in messages %}{{ " + obj + "." + name + "(" + tup
                                 + ") }},{% endfor %}")
    # An empty tuple (False; of none, undefined Jinja's error), the operand
    # a safe string, a macro's output, a growing string, the result as a
    # value; the operand evaluated once.
    templates += [
        "{% for m in messages %}{{ m.role.startswith(()) }}{{ m.nope.endswith(()) }},{% endfor %}",
        "{% for m in messages %}{{ (m.content | safe).startswith(('<', 'a')) }}{% endfor %}",
        "{% macro f(m) %}{{ m.role }}{% endmacro %}{% for m in messages %}"
        "{{ f(m).endswith(('r', 't')) | tojson }}{{ m.role.startswith(('u', 'a')) + 1 }}"
        "{{ m.role.startswith(('u',)) == true }}{% endfor %}",
        "{% set ns = namespace(s='') %}{% for m in messages %}{% set ns.s = ns.s + m.role %}"
        "{{ ns.s.startswith(('us', 'as')) }}{{ (ns.s + m.role).endswith(('r', 't')) }}"
        "{% endfor %}",
        "{% macro f(m) %}{{ m.role }}{% endmacro %}{% set ns = namespace(s='') %}"
        "{% for m in messages %}{{ (ns.s + f(m)).startswith(('a', 'u')) }}"
        "{{ (ns.s + loop.cycle('a', m.role)).endswith(('a', 't')) }}"
        "{{ (ns.s + (m.role | first)).startswith(('a', 'u')) }}{% set ns.s = ns.s + m.role %},"
        "{% endfor %}"]
    for msgs in ([("user", "ab"), ("assistant", "<x")], [("system", "")], []):
        for t in templates:
            assert chat(t)(msgs) == _reference(t, msgs, False), (t, msgs)
    tools = [{"type": "function", "function": {"name": "weather"}}]
    t = "{% for x in tools %}{{ x.function.name.startswith(('we', 'no')) }}{% endfor %}"
    assert chat(t)([], tools=tools) == _reference(t, [], False, tools=tools) == "True"
    t = ("{% set ns = namespace(s='') %}{% for m in messages %}"
         "{{ (ns.s + tools[0].function.name).startswith(('a', 'w')) }}"
         "{% set ns.s = ns.s + m.role %},{% endfor %}")
    for msgs in ([("user", "ab"), ("assistant", "<x")], []):
        assert chat(t)(msgs, tools=tools) == _reference(t, msgs, False, tools=tools), msgs
    # Of an item not a constant string: not translated (of the tools, where
    # reached: -2).
    with pytest.raises(UnsupportedError, match="tuple of other than constant strings"):
        chat("{% for m in messages %}{{ m.role.startswith(('a', m.content)) }}{% endfor %}")
    t = "{% for x in tools %}{{ x.function.name.startswith(('no', x.type)) }}{% endfor %}"
    assert chat(t)([], tools=tools) == -2
    # A macro's output once per test (not per affix).
    code = generate(_BYTES, chat_template="{% macro r(n) %}{% if n > 0 %}{{ r(n - 1) }}"
                    "{% endif %}{{ n }}{% endmacro %}{{ r(2).startswith(('9', '01', 'x')) }}")
    assert code.count("_m0_r, ") == 1, code  # (one call of the render)


def test_chat_dict_call(chat):
    # Python's dict(base, k=v, ...) (Jinja's global dict): base's members
    # (a dict, an object of the tools, a message as a value; undefined
    # none), each keyword replacing its value in place, else appended
    # (outputs: jinja2's).
    from test_chat_differential import _reference
    msgs_sets = ([("user", "hi")], [("user", "a"), ("user", "b"), ("assistant", "c")],
                 [("system", "s"), ("user", "u", {"name": "N"})])
    templates = [
        "{{ dict(a=1, b='x') | tojson }}{% set d = dict() %}{{ d | length }}{{ d | tojson }}"
        "{{ dict(a=1, b='x') }}",
        "{% set d = dict({'a': 1, 'b': 2}, b=3, c=[4]) %}{{ d | tojson }}{{ d.b }}"
        "{{ dict(d) | tojson }}",
        "{% for m in messages %}{% set d = dict(m, extra='E', role='r-' ~ m.role) %}"
        "{{ d.role }}|{{ d.content }}|{{ d.extra }}|{{ d.name }};{% endfor %}",
        # (consecutive messages of one role merged, DeepSeek-V4.1's way)
        "{% set ns = namespace(l=[], c=none) %}{% for m in messages %}"
        "{% if ns.c is not none and ns.c.role == m.role %}"
        "{% set ns.c = dict(ns.c, content=ns.c.content ~ m.content) %}{% else %}"
        "{% if ns.c is not none %}{% set ns.l = ns.l + [ns.c] %}{% endif %}"
        "{% set ns.c = dict(m, n=loop.index) %}{% endif %}{% endfor %}"
        "{% set ns.l = ns.l + [ns.c] %}"
        "{% for m in ns.l %}{{ m.role }}:{{ m.content }}:{{ m.n }};{% endfor %}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in msgs_sets:
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert render(msgs) == ref, template
    template = ("{% for t in tools %}{{ dict(t, x=1, type='y') | tojson }}"
                "{{ dict(t.function, name='z').name }};{% endfor %}")
    render = chat(template)
    msgs = [("user", "x")]
    for tools in ([], [{"type": "function", "function": {"name": "f", "d": [1]}},
                       {"a": None, "function": {}}]):
        ref = _reference(template, msgs, False, tools)
        assert ref != -2
        assert render(msgs, tools=json.dumps(tools)) == ref
    # (without keywords, no other literal: no literal's helpers)
    template = "{% for t in tools %}{{ dict(t) | tojson }};{% endfor %}"
    tools = [{"a": 1, "b": [2]}]
    assert chat(template)(msgs, tools=json.dumps(tools)) == _reference(template, msgs, False,
                                                                       tools)
    # Of a list (pairs: not translated), of other values (Python's
    # TypeError, ValueError), of undefined (Jinja's error of its keys): the
    # render fails.
    template = "{% for t in tools %}{{ dict(t) | tojson }}{{ dict(t.x, a=1) }}{% endfor %}"
    render = chat(template)
    for tools in ([1], ["ab"], [[["a", 1]]], [{"a": 1}]):
        assert render(msgs, tools=json.dumps(tools)) == -2
    assert _reference(template, msgs, False, [{"a": 1}]) == -2
    for template, why in (("{{ dict([['a', 1]]) }}", "dict of a list"),
                          ("{{ dict(a=1, **x) }}", "dict of other arguments"),
                          ("{{ dict(messages[0], messages[1]) }}", "dict of other arguments"),
                          ("{{ dict({'a': 1} | items, b=2) }}", "dict of a generator"),
                          ("{% for m in messages %}{{ dict(m) | tojson }}{% endfor %}",
                           "message as a value")):
        with pytest.raises(UnsupportedError, match=why):
            generate(_BYTES, chat_template=template)


def test_chat_slice_of_values(chat):
    # A slice of a list built at render time stays a list: of messages as
    # values too (a for over it, + of lists, its length; outputs: jinja2's).
    from test_chat_differential import _reference
    msgs_sets = ([], [("user", "hi")], [("user", "a"), ("assistant", "b"), ("user", "c")],
                 [("system", "s"), ("user", "u", {"name": "N"})])
    templates = [
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [m] %}{% endfor %}"
        "{% for m in ns.l[:-1] + [ns.l[-1]] if ns.l %}{{ m.role }}:{{ m.content }};{% endfor %}"
        "{{ ns.l[1:] | length }}|{% for m in ns.l[::-1] %}{{ m.role }}{{ m.name }};"
        "{% endfor %}|{% for m in ns.l[-2:] %}{{ loop.index }}{{ m.content }}{% endfor %}",
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [dict(m, i=loop.index)] %}{% endfor %}"
        "{% for m in ns.l[1::2] %}{{ m.i }}{{ m.role }};{% endfor %}",
        # (a slice in the for building the list: of its literal [] too,
        # DeepSeek-V4.1's merge of consecutive user messages)
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set p = ns.l[-1] if ns.l else none %}"
        "{% if p is not none and p.role == m.role %}"
        "{% set ns.l = ns.l[:-1] + [dict(p, content=p.content ~ m.content)] %}"
        "{% else %}{% set ns.l = ns.l + [m] %}{% endif %}{% endfor %}"
        "{% for m in ns.l %}{{ m.role }}:{{ m.content }};{% endfor %}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in msgs_sets:
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert render(msgs) == ref, template
    # (an array of the tools reversed: its slice)
    template = "{% for t in tools[::-1] %}{{ t.a }};{% endfor %}"
    render = chat(template)
    for tools in ([], [{"a": 1}, {"a": "x"}, {}]):
        ref = _reference(template, [("user", "x")], False, tools)
        assert ref != -2
        assert render([("user", "x")], tools=json.dumps(tools)) == ref


def test_chat_rope_over_value(chat):
    # A variable set to a + b of strings over a value it starts with (a
    # for's item, a parameter): where not set, that value (a value of the
    # tools, a number, a list, a message), not lost (outputs: jinja2's).
    from test_chat_differential import _reference
    msgs = [("user", "x"), ("assistant", "y")]
    template = ("{% for t in tools %}{% for k, v in t.items() %}{% if k == 'd' %}"
                "{% set v = 'x' ~ v %}{% endif %}{{ v }}|{{ v | tojson }}|{{ [v] | tojson }}"
                "|{{ v is string }};{% endfor %}{% endfor %}")
    render = chat(template)
    for tools in ([], [{"n": "N", "d": "D", "x": [1, None], "y": 2, "z": {"a": True}}],
                  [{"d": 1.5}]):
        ref = _reference(template, msgs, False, tools)
        assert ref != -2
        assert render(msgs, tools=json.dumps(tools)) == ref
    template = ("{% macro f(v, i) %}{% if i %}{% set v = v ~ '!' ~ i %}{% endif %}{{ v }};"
                "{% endmacro %}{% for t in tools %}{{ f(t, loop.index0) }}{% endfor %}"
                "{% for m in messages %}{% set c = m.content %}{% for x in [1, 2] %}"
                "{% if x == 2 %}{% set c = c ~ x %}{% endif %}{{ c }},{% endfor %}{% endfor %}")
    render = chat(template)
    for tools in ([], ["a", 3, [4]]):
        ref = _reference(template, msgs, False, tools)
        assert ref != -2
        assert render(msgs, tools=json.dumps(tools)) == ref
    # (set to a value first, then to a + b with it in a nested for)
    template = ("{% for t in tools %}{% set u = t %}{% for x in [1, 2] %}{% if x == 2 %}"
                "{% set u = u ~ x %}{% endif %}{{ u | tojson }},{% endfor %}{% endfor %}|"
                "{% set s = tools %}{% for x in [1, 2] %}{% if x == 2 %}{% set s = s ~ 'z' %}"
                "{% endif %}{{ s }},{% endfor %}")
    render = chat(template)
    for tools in ([], ["a", 3, [4], None, {"k": 1}]):
        ref = _reference(template, msgs, False, tools)
        assert ref != -2
        assert render(msgs, tools=json.dumps(tools)) == ref


def test_chat_tojson_of_string_value(chat):
    # tojson of a string (a ~ b, maybe a value of the tools, none,
    # undefined) as a value, not written: transformers' json.dumps in
    # scratch (outputs: jinja2's).
    from test_chat_differential import _reference
    msgs_sets = ([], [("user", "h\u00e9 \"q\"")], [("system", "s"), ("user", "u\n")])
    templates = [
        "{% set ns = namespace(l=[]) %}{% for m in messages %}"
        "{% set ns.l = ns.l + [(m.role | tojson) ~ ': ' ~ ((m.content ~ '!') | tojson)] %}"
        "{% endfor %}{{ ns.l | join(', ') }}",
        "{% for m in messages %}{% set v = m.content %}{% if loop.first %}"
        "{% set v = 'x' ~ m.role %}{% endif %}{% set j = v | tojson %}{{ j }}{{ j | length }};"
        "{% endfor %}",
    ]
    for template in templates:
        render = chat(template)
        for msgs in msgs_sets:
            ref = _reference(template, msgs, False)
            assert ref != -2, template
            assert render(msgs) == ref, template
    # (DeepSeek-V4.1's schema of a tool: a value of the tools or a + b)
    template = ("{% for t in tools %}{% set s = namespace(p=[]) %}"
                "{% for k, v in t.items() %}{% if k == 'd' and t.n %}{% set v = t.n ~ '\\n' ~ v %}"
                "{% endif %}{% set s.p = s.p + [(k | tojson) ~ ': ' ~ (v | tojson)] %}"
                "{% endfor %}{{ '{' ~ s.p | join(', ') ~ '}' }};{% endfor %}")
    render = chat(template)
    msgs = [("user", "x")]
    for tools in ([], [{"n": "N", "d": "D\u00e9", "x": [1, None]}, {"d": "e", "n": ""}]):
        ref = _reference(template, msgs, False, tools)
        assert ref != -2
        assert render(msgs, tools=json.dumps(tools)) == ref


def test_chat_namespace_list_in_macro(chat):
    # A namespace attribute set to a list (a + of lists) in a macro's body
    # (expanded inline: its statements in an expression), as outside one:
    # a list, not a string (outputs: jinja2's).
    from test_chat_differential import _reference
    msgs = [("user", "x")]
    templates = [
        "{% macro r(tl) %}{% set ts = namespace(s=[]) %}{% for t in tl %}"
        "{% set ts.s = ts.s + [t.n] %}{% endfor %}{{ ts.s | join(';') }}|{{ ts.s | length }}"
        "{% endmacro %}{{ r(tools) }}/{% if tools %}{{ r(tools[1:]) }}{% endif %}",
        "{% macro r(tl) %}{% set ts = namespace(s=[]) %}{% for t in tl %}"
        "{% set p = namespace(q=[]) %}{% for k, v in t.items() %}"
        "{% set p.q = p.q + [k ~ '=' ~ v] %}{% endfor %}"
        "{% set ts.s = ts.s + ['{' ~ p.q | join(',') ~ '}'] %}{% endfor %}"
        "{{ ts.s | join(';') }}{% endmacro %}{% if tools %}{{ r(tools) }}{% endif %}",
        "{% macro r() %}{% set ts = namespace(s=none) %}{% set ts.s = tools %}"
        "{{ ts.s | tojson }}{% endmacro %}{% set x %}{{ r() }}{% endset %}{{ x }}",
        # (of a parameter bound to the namespace, its name another)
        "{% set ns = namespace(l=none) %}{% macro add(n, x) %}{% set n.l = [x] %}{% endmacro %}"
        "{% macro add2(m, y) %}{{ add(m, y ~ '!') }}{% endmacro %}{{ add(ns, 'a') }}"
        "{{ ns.l | join(',') }}|{{ ns.l | length }}|{{ add2(ns, 'b') }}{{ ns.l | tojson }}",
    ]
    for template in templates:
        render = chat(template)
        for tools in ([], [{"n": "N"}, {"n": "M", "d": 1}]):
            ref = _reference(template, msgs, False, tools)
            assert ref != -2
            assert render(msgs, tools=json.dumps(tools)) == ref, (template, tools)


def test_chat_float_constants(chat):
    # Float constants of the template, known at the translation (Python's
    # float: its str(), its order and == with ints, its truth, float,
    # string, ~, tests): folded (outputs: jinja2's); one known only at
    # the render refused.
    from test_chat_differential import _reference
    effort = (
        '{%- set effort_map = {"none": 0.0, "low": 0.2, "high": 0.9, "max": 0.99} -%}'
        "{%- macro effort() -%}"
        "{%- set eff = reasoning_effort if reasoning_effort is defined"
        " and reasoning_effort is not none else 0.9 -%}"
        "{%- if eff is string -%}{%- set key = eff | trim -%}"
        "{%- if key not in effort_map -%}{{- raise_exception('Unknown: ' ~ eff) -}}{%- endif -%}"
        "{%- set num = effort_map[key] -%}{%- else -%}{%- set num = eff | float -%}{%- endif -%}"
        "{%- if num < 0.0 or num > 0.99 -%}{{- raise_exception('range') -}}{%- endif -%}"
        "Effort: {% if num == 0.0 %}0{% else %}{{ num }}{% endif %};"
        "{%- endmacro -%}"
        "{% for m in messages %}{% if loop.first %}{{ effort() }}{% endif %}{{ m.content }}"
        "{% endfor %}")
    known = ("{{ 0.5 }}|{{ 1.0 }}|{{ 1e20 }}|{{ 1.5e-7 }}|{{ -0.5 }}|{{ 0.1 + 0.2 }}|{{ 2 * 0.25 }}"
             "|{{ 1 - 0.5 }}|{{ 0.5 < 1 }}|{{ 1 == 1.0 }}|{{ 2 >= 2.5 }}|{{ 0.25 | string }}"
             "|{{ 'x' ~ 0.5 }}|{{ 0.5 is float }}|{{ 0.5 is number }}|{{ 0.5 is integer }}"
             "|{{ 3 | float }}|{{ 0.75 | float }}|{{ 2.5 | int }}"
             "|{% if 0.0 %}T{% else %}F{% endif %}"
             "|{{ 0.0 or 'e' }}|{{ 7 / 2 }}|{{ 7.5 // 2 }}|{{ 7.5 % 2 }}"
             "|{% set f = 0.5 %}{{ f * 4 }}|{{ True < 0.5 }}|{{ 0.5 >= False }}|{{ -0.0 }}"
             "{% for m in messages %},{{ m.content }}{{ 0.5 }}{% endfor %}")
    msgs = [("user", "x"), ("assistant", "y")]
    for template in (effort, known):
        render = chat(template)
        for tools in ([], [{"n": "N"}]):
            ref = _reference(template, msgs, False, tools)
            assert ref != -2
            assert render(msgs, tools=json.dumps(tools)) == ref, (template, tools)
    # (known only at the render: of the messages)
    with pytest.raises(UnsupportedError, match="float"):
        chat("{% for m in messages %}{{ 0.5 if m.role == 'user' else 1.5 }}{% endfor %}")
    # (an item of a list at the render: a value, see test_chat_float_items)
    assert chat("{{ [0.5, 1] | tojson }}")(msgs) == "[0.5, 1]"
    with pytest.raises(UnsupportedError, match="float"):  # (not its repr's value)
        chat("{{ [1e23, 1] | tojson }}")
    # (0.0 or -0.0 by the messages: two values, == but written apart)
    with pytest.raises(UnsupportedError, match="float"):
        chat("{{ 0.0 if messages else -0.0 }}")
    # (an int beyond a float's range: Python's OverflowError, not translated)
    for template in ("{{ (1e308 | int) * 10 / 3 }}", "{{ (1e308 | int) * 10 + 0.5 }}",
                     "{{ ((1e308 | int) * 10) | float }}"):
        with pytest.raises(UnsupportedError):
            chat(template)


def test_chat_value_attribute_set_to_concatenation(chat):
    # A namespace attribute of a value (a dict literal's item, a value of the
    # tools) set to a ~ b of strings: the string as its value (outputs:
    # jinja2's).
    from test_chat_differential import _reference
    templates = [
        "{% set tok = {'user': '<U>', 'assistant': '<A>'} %}{% for m in messages %}"
        "{% set h = namespace(text=tok[m.role]) %}{% if m.role == 'assistant' %}"
        "{% set h.text = h.text ~ m.content %}{% endif %}{% set r = h.text %}"
        "{{ r }}|{{ h.text | length }}|{{ h.text | tojson }};{% endfor %}",
        "{% set h = namespace(v=tools[0] if tools else 'n') %}{% for m in messages %}"
        "{% set h.v = h.v ~ m.role %}{% endfor %}{{ h.v }}|{{ h.v is string }}",
    ]
    msgs = [("user", "x"), ("assistant", "yé"), ("user", "z")]
    for template in templates:
        render = chat(template)
        for tools in ([], ["t1", 2], [{"k": 1}]):
            ref = _reference(template, msgs, False, tools)
            assert ref != -2
            assert render(msgs, tools=json.dumps(tools)) == ref, (template, tools)
    # (grown in a for: linear in scratch, the text's 1200 bytes and its
    # copy fit 4096)
    template = ("{% set h = namespace(v=tools[0]) %}{% for m in messages %}"
                "{% set h.v = h.v ~ m.content %}{% endfor %}{{ h.v | length }}")
    msgs = [("user", "%020d" % i) for i in range(60)]
    ref = _reference(template, msgs, False, ["s"])
    assert ref == "1201"
    assert chat(template)(msgs, tools='["s"]', text_cap=4096) == ref


def test_chat_macro_call_with_for(chat):
    # A macro whose body has a for, called as an output of its own: its
    # body rendered in place (outputs: jinja2's).
    render = chat("{% macro rc(c, what) %}{% if c is string %}{{ c }}{% elif c %}"
                  "{% for b in c %}{% if b.type == 'text' %}{{ b.text }}{% else %}"
                  "{{ raise_exception('only text in ' ~ what) }}{% endif %}{% endfor %}"
                  "{% else %}{{ raise_exception(what ~ ' empty') }}{% endif %}{% endmacro %}"
                  "{% for m in messages %}[{{- rc(m.tool_calls, 'b' ~ loop.index) -}}]"
                  "{{ rc(m.role, 'r') }};{% endfor %}")
    assert render([]) == ""
    assert render([("u", "", {"tool_calls": [{"type": "text", "text": "x"},
                                         {"type": "text", "text": "y"}]}),
                   ("a", "", {"tool_calls": b'"s"'})]) == "[xy]u;[s]a;"
    assert render([("u", "", {"tool_calls": [{"type": "image"}]})]) == -2
    assert render([("u", "", {"tool_calls": []})]) == -2
    render = chat("{% macro m(n) %}{% for i in n %}{{ i.k }}{{ loop.index }}{% endfor %}"
                  "{% endmacro %}{{ m([{'k': 'a'}, {'k': 'b'}]) }}|{{ m([]) }}")
    assert render([]) == "a1b2|"
    render = chat("{% macro f(a) %}{% if a == 'a' %}{% set c = 1 %}{% else %}"
                  "{% set c = 2 %}{% endif %}"
                  "{{ c }}{% endmacro %}{% for m in messages %}{{ f(m.role) }};{% endfor %}")
    assert render([("a", "x"), ("b", "y")]) == "1;2;"
    render = chat("{% macro f(a) %}{% for m in messages %}{% set x = m.role + a %}{{ x }};"
                  "{% set y = [1, 2][m.role | length] %}{{ y is defined }};{% endfor %}"
                  "{% endmacro %}{{ f('!') }}")  # (a set in its for: a + b, maybe undefined)
    assert render([("ab", "x"), ("c", "y")]) == "ab!;False;c!;True;"


_TYPE_MACRO = (
    "{%- macro ts(s, nullable=false) -%}"
    "{%- if s.type == 'array' -%}"
    "{%- if s['items'] and s['items'].type == 'string' -%}string[]"
    "{%- elif s['items'] -%}{%- set inner = ts(s['items']) -%}"
    "{{- 'any[]' if inner | length > 12 else inner + '[]' -}}"
    "{%- else -%}any[]{%- endif -%}"
    "{%- elif s.type == 'object' and s.properties -%}{{ '{' }}"
    "{%- for k, v in s.properties.items() -%}{{ k }}: {{ ts(v, true) }}"
    "{{- ', ' if not loop.last }}{%- endfor -%}}"
    "{%- else -%}{{ s.type }}{%- endif -%}{{ '?' if nullable }}"
    "{%- endmacro -%}")


def test_chat_recursive_macro(chat):
    # A macro calling itself: a C function (its parameters values as of the
    # tools: strings, ints, bools, lists, dicts; a default a constant), its
    # output written in place, as a value in scratch; 64 calls deep the
    # error flag (Jinja: Python's recursion limit; outputs: jinja2's).
    from test_chat_differential import _reference
    template = _TYPE_MACRO + "{%- for t in tools %}{{ ts(t) }};{% endfor %}"
    render = chat(template)
    for tools in ([{"type": "string"}],
                  [{"type": "array"}, {"type": "array", "items": {"type": "string"}}],
                  [{"type": "array", "items": {"type": "array", "items": {"type": "number"}}}],
                  [{"type": "array", "items": {"type": "array", "items": {
                      "type": "array", "items": {"type": "array", "items": {}}}}}],
                  [{"type": "object", "properties": {
                      "a": {"type": "integer"},
                      "b": {"type": "object", "properties": {"c": {"type": "array"}}}}}],
                  [{"type": "object"}, 3, "s"]):
        want = _reference(template, [], False, tools=tools)
        assert render([], tools=tools) == want, tools
    render = chat("{% macro f(x, n=0) %}{{ x[0] }}{{ n }}{% if x | length > 1 %},"
                  "{{ f(x[1], true) }}{% endif %}{% endmacro %}{{ f(['a', ['b', [none]]]) }}|"
                  "{{ f([messages[0].role], 'n') ~ '!' }}|{{ f(['e', ['f']]) | length }}")
    assert render([("u", "x")]) == "a0,bTrue,NoneTrue|un!|8"
    render = chat("{% macro f(n) %}{{ f(n) }}{% endmacro %}{{ f(1) }}")  # (Jinja's error)
    assert render([]) == -2
    render = chat("{% macro a(l) %}{% for x in l %}{{ b(x) }}{% endfor %}{% endmacro %}"
                  "{% macro b(x) %}{% if x is string %}{{ x }}{% else %}({{ a(x) }}){% endif %}"
                  "{% endmacro %}{{ a(['p', ['q', [messages[0].role]], 'r']) }}")
    assert render([("u", "x")]) == "p(q(u))r"
    # A call as a value renders twice (see P_fstr): it counts 8 calls, so a
    # render's time at most 2**8 times Jinja's (the depth of the tools free).
    render = chat("{% macro w(x) %}{% if x is string %}{{ x }}{% else %}{% set i = w(x[0]) %}"
                  "[{{ i }}]{% endif %}{% endmacro %}{% for t in tools %}{{ w(t) }};{% endfor %}")
    assert render([], tools=[[[[[[[["s"]]]]]]], "t"]) == "[[[[[[[s]]]]]]];t;"
    assert render([], tools=[[[[[[[[["s"]]]]]]]]]) == -2


@pytest.mark.parametrize("template, what", [
    ("{% macro f(n) %}{{ add_generation_prompt }}{% if n %}{{ f(none) }}{% endif %}"
     "{% endmacro %}{{ f(1) }}", "macro f reading add_generation_prompt"),
    ("{% macro f(n, m=n) %}{% if n %}{{ f(none) }}{% endif %}{% endmacro %}{{ f(1) }}",
     "macro f with a default not a constant"),
    ("{% set ns = namespace(a=1) %}{% macro f(n) %}{% if n %}{{ f(none) }}{% endif %}"
     "{% endmacro %}{{ f(ns) }}", "argument of macro f of"),
])
def test_chat_recursive_macro_refused(template, what):
    with pytest.raises(UnsupportedError, match=what):
        generate(_BYTES, chat_template=template)


def test_chat_safe_filter(chat):
    # safe: Jinja's Markup of the string of it (autoescape off: written,
    # joined, compared as the string; outputs: jinja2's, tojson
    # transformers').
    render = chat("{% for m in messages %}{% set a = m.content | safe %}{{ a ~ '&' }}|{{ a }}|"
                  "{{ a | length }}|{{ a is string }}|{{ [a, 'y'] | join(',') }}|"
                  "{{ (a ~ '') + '&' }}|{{ a[0] if a else 'e' }};{% endfor %}"
                  "{{ (none | safe) ~ (3 | safe) ~ (true | safe) ~ (x | safe) }}")
    assert render([("u", "<x>"), ("a", None)]) == \
        "<x>&|<x>|3|True|<x>,y|<x>&|<;&||0|True|,y|&|e;None3True"  # (None: no content)
    render = chat("{% for m in messages %}{% for c in m.tool_calls %}"
                  "{% set g = c.function.arguments %}{% if g is not string %}"
                  "{% set g = g | tojson | safe %}{% endif %}{{ '\"a\": ' ~ g ~ ';' }}"
                  "{% endfor %}{% endfor %}")
    assert render([("u", "", {"tool_calls": [{"function": {"arguments": {"x": "<"}}},
                                             {"function": {"arguments": "s"}}]})]) == \
        '"a": {"x": "<"};"a": s;'
    render = chat("{% for m in messages %}{% set c = m.content | safe %}"
                  "{{ ('A' if c else 'B') + '!' }}{% set l = [c] + ['x'] %}{{ l | join(',') }}"
                  "{% for x in c | list %}{{ x + '.' }}{% endfor %};"
                  "{% endfor %}")  # (no Markup: of its test, a list's +, its characters)
    assert render([("u", "<x"), ("a", "")]) == "A!<x,x<.x.;B!,x;"


@pytest.mark.parametrize(("template", "reason"), [
    # Markup escapes the other operand of +, the arguments of its methods
    ("{% for m in messages %}{{ (m.content | safe) + '<' }}{% endfor %}",
     r"\+ of a safe string"),
    ("{% for m in messages %}{% set a = m.content | safe %}{{ a[0] + '<' }}{% endfor %}",
     r"\+ of a safe string"),
    ("{% for m in messages %}{{ (m.content | safe).strip('<') }}{% endfor %}",
     "method strip of a safe string"),
    ("{% for t in tools %}{{ (t.name | safe) + '<' }}{% endfor %}", r"\+ of a safe string"),
    ("{% for m in messages %}{% set l = [m.content | safe] + ['x'] %}{{ l[0] + '<' }}"
     "{% endfor %}", r"\+ of a safe string"),  # (an item of a list's +)
])
def test_chat_safe_refused(template, reason):
    with pytest.raises(UnsupportedError, match=reason):
        generate(_BYTES, chat_template=template)


def test_chat_items_value(chat):
    # Jinja's items filter as a value (not a for's): a generator (Hermes-3's
    # json_to_python_type(json_spec | items)), created of any operand (its
    # error, of no mapping, only when iterated): attributes and items
    # undefined but its methods (send, throw, close; gi_frame, gi_code: the
    # sandbox's undefined), true, iterable, no sequence, mapping, string,
    # none; length, tojson fail (Python's TypeError); outputs: jinja2's.
    from test_chat_differential import _reference
    template = (
        "{%- macro t(s) %}{% if s.type is defined %}D{% endif %}"
        "{% if s.type is iterable %}I{% endif %}{% if s %}T{% endif %}"
        "{% if s is iterable %}i{% endif %}{% if s is sequence %}q{% endif %}"
        "{% if s is mapping %}m{% endif %}{% if s is string %}s{% endif %}"
        "{% if s is none %}n{% endif %}{% if s is defined %}d{% endif %}"
        "{% if s.send is defined %}S{% endif %}{% if s['close'] is defined %}C{% endif %}"
        "{% if s['type'] is defined %}K{% endif %}{% if s.gi_frame is defined %}F{% endif %}"
        "{% if s.keys is defined %}Y{% endif %}{% endmacro %}"
        "{%- for tool in tools %}{{ t(tool.parameters | items) }}|{{ t(tool.parameters) }}|"
        "{{ t(tool.x | items) }}|{{ t(tool.parameters.type | items) }};{% endfor %}"
        "{%- set g = messages[0].role | items %}{{ t(g) }}")
    render = chat(template)
    msgs = [("u", "x")]
    for tools in ([], [{"parameters": {"type": "array", "items": {"type": "string"}}},
                       {"parameters": {"type": ["string", "null"]}}, {"parameters": {}}]):
        assert render(msgs, tools=json.dumps(tools)) == _reference(template, msgs, False, tools)
    # Hermes-3's macro: the type of an array's items read off the generator
    # (undefined: a Union of nothing).
    template = (
        "{%- macro j(s) %}{%- set m = {'string': 'str', 'integer': 'int'} %}"
        "{%- if m[s.type] is defined %}{{- m[s.type] }}"
        "{%- elif s.type == 'array' %}{{- 'list[' + j(s | items) + ']' }}"
        "{%- elif s.type is iterable %}{{- 'Union[' }}{%- for x in s.type %}{{- j({'type': x}) }}"
        "{%- if not loop.last %},{% endif %}{%- endfor %}{{- ']' }}"
        "{%- else %}{{- 'Any' }}{%- endif %}{%- endmacro %}"
        "{%- for tool in tools %}{{ j(tool) }};{% endfor %}")
    render = chat(template)
    tools = [{"type": "array", "items": {"type": "string"}}, {"type": ["string", "integer"]},
             {"type": "integer"}, {"type": "array"}]
    assert render(msgs, tools=json.dumps(tools)) == _reference(template, msgs, False, tools)
    # length, tojson: Jinja's error.
    for op in ("length", "tojson"):
        template = "{% for tool in tools %}{{ (tool | items) | OP }}{% endfor %}".replace(
            "OP", op)
        assert _reference(template, msgs, False, [{}]) == -2
        assert chat(template)(msgs, tools="[{}]") == -2
    # Its str (jinja2: its address) not translated: the render fails.
    assert chat("{% set g = tools[0] | items %}{{ g }}")(msgs, tools='[{"a": 1}]') == -2
    # Its iteration (once: its pairs) not translated: refused, also through
    # a variable, a macro's argument.
    for body in ("{{ g | list }}", "{{ g | join }}", "{{ 'k' in g }}",
                 "{% for p in g %}{{ p[0] }}{% endfor %}",
                 "{% for p in tools[0] | items %}{{ p[0] }}{% endfor %}",
                 "{% macro f(x) %}{{ x | list }}{% endmacro %}{{ f(g) }}",
                 # (also as an item of a list, a dict literal)
                 "{% set l = [g] %}{{ l[0] | list }}",
                 "{% set d = {'a': g} %}{% for p in d.a %}{{ p[0] }}{% endfor %}",
                 # (sum, first, reverse iterate it: of a mapping its pairs)
                 "{{ g | sum }}", "{{ g | sum(attribute=1) }}", "{{ g | first }}",
                 "{{ (g | first)[0] }}", "{{ g | reverse | list }}",
                 "{% if messages | length > 5 %}{{ g | sum }}{% endif %}"):
        with pytest.raises(UnsupportedError, match="generator"):
            chat("{% set g = tools[0] | items %}" + body)

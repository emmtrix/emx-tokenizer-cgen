"""Feature tests of the generator: byte-level BPE, Split, added tokens.

Each test builds a small tokenizer.json; the expected ids were recorded once
with ``tokenizers`` 0.23.3 (``Tokenizer.from_str(...).encode(text).ids``).
The generated C is compiled with the flags of the C code requirements.
"""

from __future__ import annotations

import random
import shutil
import subprocess

import pytest

from emx_tokenizer_cgen import UnsupportedError, generate
from emx_tokenizer_cgen.generator import bytes_to_unicode

CFLAGS = ["-std=c99", "-O1", "-Wall", "-Wextra", "-pedantic", "-Werror"]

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


def _byte_level(use_regex=False):
    return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
            "use_regex": use_regex}


def _split(pattern, behavior, invert=False, kind="Regex"):
    pre = {"type": "Split", "pattern": {kind: pattern}, "behavior": behavior, "invert": invert}
    return {"type": "Sequence", "pretokenizers": [pre, _byte_level()]}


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
    """Compile a tokenizer; returns encode(text, cap=None) -> ids or -1."""

    def build(tokenizer, extra_flags=()):
        c = tmp_path / "tok.c"
        exe = tmp_path / "tok"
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
    # A byte without a token is dropped.
    "dropped_byte": (
        lambda: _tokenizer(["a b"], drop=[0x0B]),
        {"a\x0bb": [96, 97]},
    ),
}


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


def test_invalid_utf8_is_safe(encoder):
    """Any bytes: no out-of-bounds access (sanitizers), always an answer."""
    tokenizer = _tokenizer(
        ["a b"], pre=_split(r"\p{L}+", "Isolated"),
        added=[("<m>", {"lstrip": True, "rstrip": True}), ("\u3000x", {"normalized": True})],
    )
    encode = encoder(tokenizer, ["-g", "-fsanitize=address,undefined",
                                 "-fno-sanitize-recover=all"])
    rnd = random.Random(0)
    pieces = [b"<m>", b" ", b"\xe3\x80\x80", b"\xe3\x80", b"\xf0", b"\x80", b"ab", b"\xff"]
    for _ in range(40):
        text = b"".join(rnd.choice(pieces) if rnd.random() < 0.7 else bytes([rnd.randrange(256)])
                        for _ in range(rnd.randrange(30)))
        assert isinstance(encode(text), list)


@pytest.mark.parametrize("change, reason", [
    (lambda t: t.update(normalizer={"type": "NFC"}), "normalizer NFC"),
    (lambda t: t.update(pre_tokenizer=None), "ByteLevel"),
    (lambda t: t["pre_tokenizer"].update(add_prefix_space=True), "add_prefix_space"),
    (lambda t: t.update(post_processor={"type": "TemplateProcessing"}), "TemplateProcessing"),
    (lambda t: t["model"].update(byte_fallback=True), "byte_fallback"),
    (lambda t: t["pre_tokenizer"].update(type="Metaspace"), "pre-tokenizer Metaspace"),
    (lambda t: t.update(pre_tokenizer=_split("x", "Isolated")["pretokenizers"][0]), "ByteLevel"),
    (lambda t: t.update(pre_tokenizer=_split("x", "Contiguous")), "Split behavior Contiguous"),
])
def test_unsupported(change, reason):
    tokenizer = _tokenizer(["a b"])
    change(tokenizer)
    with pytest.raises(UnsupportedError, match=reason):
        generate(tokenizer)
